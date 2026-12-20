"""Patient-level differentially private training for HALO and MDLM.

Hides whether any ONE patient was in a hospital's training data. Each step:

1. picks every patient independently with probability ``q = batch_size / n``;
2. scales each picked patient's gradient to length at most 1, so no patient can
   move the model by more than that;
3. adds Gaussian noise of std ``sigma`` to the sum, then takes an Adam step.

``sigma`` comes from the target epsilon, the hospital's size and the TOTAL
number of epochs that hospital will train for (federated plus fine-tuning), via
the RDP accountant of Mironov et al. (2019). Hospitals share no patients, so
each one's epsilon is also the epsilon of the federation as a whole.

Gradients are scaled TO length 1 rather than clipped at a threshold (automatic
clipping, Bu et al. 2023). That satisfies the same bound and leaves no clipping
threshold to tune on private data.

FedLIBRA's IRM penalty multiplies statistics of two halves of a batch, so it is
not a sum over patients and cannot be clipped per patient as it stands. Here the
batch-level factor is first released with its own noise; given that number, the
penalty's gradient is a sum over patients again. The extra release is paid for
out of the same step, so the total epsilon is unchanged.

Not protected: the number of patients per hospital, the code vocabulary, and the
training loss printed in logs.
"""

import math
from functools import lru_cache

import torch
import torch.nn.functional as F
from torch.func import functional_call, grad_and_value, vmap

from pyhealth.datasets import get_dataloader

# Share of each step's privacy budget spent on the IRM factor.
IRM_SHARE = 0.1
# Bound on one patient's IRM statistic. Set on random made-up patients, not real data.
IRM_CLIP = {"mdlm": 0.5, "halo": 2e-4}


def _log_comb(n: int, k: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def _rdp(q: float, sigma: float, a: int) -> float:
    """RDP of one Poisson-subsampled Gaussian release at integer order ``a``."""
    if q >= 1.0:
        return a / (2 * sigma ** 2)
    t = [_log_comb(a, k) + (a - k) * math.log1p(-q) + k * math.log(q)
         + k * (k - 1) / (2 * sigma ** 2) for k in range(a + 1)]
    m = max(t)
    return max(0.0, (m + math.log(sum(math.exp(x - m) for x in t))) / (a - 1))


def epsilon(sigma: float, q: float, steps: int, delta: float) -> float:
    """Epsilon of ``steps`` releases at sampling rate ``q``."""
    orders = list(range(2, 64)) + list(range(64, 256, 8))
    return min(steps * _rdp(q, sigma, a) + math.log(1 / delta) / (a - 1)
               for a in orders)


@lru_cache(maxsize=None)
def noise_for(eps: float, delta: float, n: int, batch_size: int, epochs: int):
    """``(sigma, q, steps_per_epoch)`` meeting ``eps`` after ``epochs`` epochs."""
    q, spe = min(1.0, batch_size / n), math.ceil(n / batch_size)
    lo, hi = 1e-3, 500.0
    for _ in range(50):
        mid = math.sqrt(lo * hi)
        if epsilon(mid, q, spe * epochs, delta) > eps:
            lo = mid
        else:
            hi = mid
    return hi, q, spe


def _mdlm_loss(model, net, params, x, rnd):
    """One patient's ``(loss, d loss / d w)``; ``w`` scales the logits."""
    tokens, (t, u, z) = x[0], rnd
    masked = u < t
    xt = torch.where(masked, model.config.mask_id, tokens)
    logits = functional_call(net, params, (xt[None],),
                             {"z": None if z is None else z[None]})[0].float()
    logp = F.log_softmax(logits, -1)
    pick = lambda a: a.gather(-1, tokens[:, None]).squeeze(-1)
    finite = logits.masked_fill(net.never_emit, 0.0)
    # d CE(w * logits) / dw at w = 1 is E_p[logit] - logit of the true token.
    dw = (logp.exp() * finite).sum(-1) - pick(finite)
    scale = masked / t / tokens.shape[0]
    return (-pick(logp) * scale).sum(), (dw * scale).sum()


def _halo_loss(model, net, params, x, rnd):
    """As :func:`_mdlm_loss`, for HALO's masked per-code BCE."""
    ehr, mask = x[0].float(), x[1].float()
    z = rnd[2]
    logits = functional_call(_HaloLogits.of(net), params, (ehr[None],),
                             {"z": None if z is None else z[None]})[0]
    y = ehr[1:]
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    dw = (logits.sigmoid() - y) * logits
    return (bce * mask).mean(), (dw * mask).mean()


class _HaloLogits(torch.nn.Module):
    """HALO's network, returning logits (its own forward returns a loss)."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    @classmethod
    def of(cls, net):
        return cls(net)

    def forward(self, x, z=None):
        return self.net.ehr_head(self.net.transformer(x, None, None, z=z), x)


def _encode(model, dataset, kind):
    """The whole dataset as tensors, one row per patient."""
    cols = []
    for batch in get_dataloader(dataset, batch_size=256, shuffle=False):
        if kind == "mdlm":
            cols.append((model._tokenize(batch["visits"])[0],))
        else:
            e, m = model._encode_visits(batch["visits"])
            cols.append((e.bool(), m.bool()))
    return [torch.cat(c) for c in zip(*cols)]


def patient_grads(model, net, kind, params, buffers, rows, xm_k, coef):
    """Per-patient gradients of ``risk + coef * IRM statistic`` (best of K).

    Returns:
        ``(grads, loss, stat)``; every entry has a leading patient dimension.
    """
    one = _mdlm_loss if kind == "mdlm" else _halo_loss
    pre = "" if kind == "mdlm" else "net."
    fixed = {pre + k: v for k, v in buffers.items()}
    B, dev = rows[0].shape[0], rows[0].device
    d = getattr(model.config, "latent_dim", 0)
    t = 1e-3 + (1 - 1e-3) * torch.rand(B, device=dev)
    u = (torch.rand(B, rows[0].shape[1], device=dev) if kind == "mdlm"
         else torch.zeros(B, 1, device=dev))
    z = torch.randn(B, xm_k, max(d, 1), device=dev)

    def f(p, x, t, u, z):
        q = {**fixed, **{pre + k: v for k, v in p.items()}}
        out = [one(model, net, q, x, (t, u, z[k] if d else None))
               for k in range(xm_k)]
        loss = torch.stack([o[0] for o in out])
        stat = torch.stack([o[1] for o in out])
        # Train on the candidate that fits this patient best.
        win = (torch.arange(xm_k, device=dev)
               == loss.detach().argmin()).to(loss.dtype)
        loss, stat = (loss * win).sum(), (stat * win).sum()
        return loss + coef * stat, (loss, stat)

    g, (_, (loss, stat)) = vmap(grad_and_value(f, has_aux=True),
                                in_dims=(None, 0, 0, 0, 0))(params, rows, t, u, z)
    return g, loss.detach(), stat.detach()


def dp_train(model, dataset, device, on_epoch_end=None, irm_rho=0.0,
             xm_k: int = 1, lr: float = None) -> None:
    """Train ``model`` in place under ``model.dp`` (see :func:`noise_for`)."""
    net, kind = model.halo_model, type(model).__name__.lower()
    n, B, dp = len(dataset), model._batch_size, model.dp
    sigma, q, spe = noise_for(dp["eps"], dp["delta"], n, B, dp["epochs"])
    used = dp.setdefault("used", {})
    used[id(dataset)] = used.get(id(dataset), 0) + model._epochs
    if used[id(dataset)] > dp["epochs"]:
        raise RuntimeError(f"privacy budget covers {dp['epochs']} epochs; this "
                           f"call would make {used[id(dataset)]}")
    cache = model.__dict__.setdefault("_dp_rows", {})
    if id(dataset) not in cache:
        cache[id(dataset)] = _encode(model, dataset, kind)
        print(f"[dp] n={n} eps={dp['eps']:g} delta={dp['delta']:g} "
              f"sigma={sigma:.3f} q={q:.3f} steps/epoch={spe}")
    rows = cache[id(dataset)]
    net.train()
    train = {k: p for k, p in net.named_parameters() if p.requires_grad}
    frozen = {k: p.detach() for k, p in net.named_parameters()
              if not p.requires_grad}
    buffers = {**dict(net.named_buffers()), **frozen}
    opt = torch.optim.Adam(train.values(), lr=lr or model._lr)
    expect = q * n
    # Patients per backward pass; affects speed, never results. Bigger is
    # faster until GPU memory runs out (these peak below 8 GB).
    chunk = 64 if xm_k > 1 else {"mdlm": 160, "halo": 96}[kind]
    cs = IRM_CLIP[kind]
    for epoch in range(model._epochs):
        rho = float(irm_rho(epoch)) if callable(irm_rho) else float(irm_rho)
        s_grad = sigma / math.sqrt(1 - IRM_SHARE) if rho > 0 else sigma
        s_stat = sigma / math.sqrt(IRM_SHARE)
        total = 0.0
        for _ in range(spe):
            pick = (torch.rand(n, device=device) < q).nonzero().squeeze(1)
            params = {k: p.detach() for k, p in train.items()}
            coef = 0.0
            if rho > 0:
                stat = torch.zeros((), device=device)
                with torch.no_grad():
                    for i in pick.split(chunk):
                        stat += _stats(model, net, kind, params, buffers,
                                       [r[i] for r in rows], xm_k
                                       ).clamp(-cs, cs).sum()
                stat = (stat + s_stat * cs * torch.randn((), device=device))
                # d(g1 * g2) = g1 dg2 + g2 dg1, i.e. 2 g dg at the batch mean.
                coef = 2 * rho * stat / expect
            acc = {k: torch.zeros_like(p) for k, p in params.items()}
            for i in pick.split(chunk):
                g, loss, _ = patient_grads(model, net, kind, params, buffers,
                                           [r[i] for r in rows], xm_k, coef)
                norm = torch.sqrt(sum(v.flatten(1).pow(2).sum(1)
                                      for v in g.values()))
                # A non-finite gradient contributes nothing, never a NaN.
                w = torch.where(torch.isfinite(norm),
                                1 / norm.clamp_min(1e-12), 0.0)
                for k in acc:
                    acc[k] += torch.einsum("b,b...->...", w,
                                           torch.nan_to_num(g[k], 0., 0., 0.))
                total += float(loss.sum())
            for k, p in train.items():
                p.grad = (acc[k] + s_grad * torch.randn_like(p)) / expect
            opt.step()
            opt.zero_grad()
        if on_epoch_end is not None and \
                on_epoch_end(epoch, total / (spe * expect)) is False:
            break


def _stats(model, net, kind, params, buffers, rows, xm_k):
    """IRM statistic per patient, without gradients."""
    one = _mdlm_loss if kind == "mdlm" else _halo_loss
    pre = "" if kind == "mdlm" else "net."
    q = {pre + k: v for k, v in {**buffers, **params}.items()}
    B, dev = rows[0].shape[0], rows[0].device
    d = getattr(model.config, "latent_dim", 0)
    t = 1e-3 + (1 - 1e-3) * torch.rand(B, device=dev)
    u = torch.rand(B, rows[0].shape[1], device=dev)
    best = None
    for _ in range(xm_k):
        z = torch.randn(B, max(d, 1), device=dev)
        loss, stat = vmap(lambda x, t, u, z: one(
            model, net, q, x, (t, u, z if d else None)))(rows, t, u, z)
        if best is None:
            best = loss, stat
        else:
            win = loss < best[0]
            best = (torch.where(win, loss, best[0]),
                    torch.where(win, stat, best[1]))
    return torch.nan_to_num(best[1], 0.0, 0.0, 0.0)
