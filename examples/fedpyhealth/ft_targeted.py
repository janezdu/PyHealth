"""Per-hospital fine-tuning of an MDLM generator with targeted masking.

Runs ``train.py --regime local`` (each hospital trains alone on its own data,
early-stopped on its own val fold) with two additions:

* ``--start``: every hospital's model starts from trained weights instead of
  from scratch. Either ``local:<save_dir>`` (hospital h starts from that run's
  ``local_<h>.pt``) or a save dir / ``.pt`` holding one global state
  (``fedavg_state.pt`` or ``centralized_state.pt``).
* targeted masking: for hospital h, tokens whose code matches one of h's
  regexes in ``--targets`` are masked with probability at least
  ``--target-prob`` (the usual MDLM rate t otherwise) and their masked-token
  loss is multiplied by ``--target-weight``. This trains the denoiser's
  "is this code here, given the rest" prediction for h's own specialty codes --
  the same question the downstream task bench asks. ``--target-prob 0
  --target-weight 1`` is plain fine-tuning (the control).

The targeting is applied in validation too, so early stopping selects for the
objective being trained. It changes the training objective only; sampling is
unchanged.

* downstream-proxy loss (``--aux-lambda > 0``): an extra training term that
  asks "would a logistic regression trained on this model's patients learn
  what one trained on real patients learns?" for hospital h's target codes.
  Each step it (1) builds a *soft* synthetic batch by masking a fraction
  t ~ U(aux_tmin, aux_tmax) of the real batch's tokens and taking the
  denoiser's predicted code probabilities at the masked slots (one extra
  forward pass, differentiable, no 128-step sampling); (2) turns real and soft
  batches into bag-of-codes vectors with the target codes removed from the
  input and used as labels, the same setup as the downstream bench; (3) takes
  the gradient of a logreg's BCE loss with respect to its weights on each
  batch, at a few weight settings from a logreg fitted to the hospital's real
  train split; (4) penalises 1 - cosine between the synthetic and real
  gradients, per target code. This is gradient matching from dataset
  condensation. It is added to the training loss only: validation and early
  stopping stay on the plain NELBO, so a run's val numbers compare directly
  with plain fine-tuning. Combine with ``--target-prob 0 --target-weight 1`` to
  test it on its own. Not DP-safe; refused with ``--dp-eps``.

Usage (everything after ``--`` goes to train.py; use --regime local):
    python ft_targeted.py --start local:_outputs/s8_mdlm_local_save \\
        --targets specialties_spec8.json --target-prob 0.5 --target-weight 2 \\
        -- --profile full --model mdlm --regime local --cohort-cache <cache> \\
           --run-name s8_tft_local --n-rounds 40 --local-epochs 2 ...
"""
import argparse
import json
import os
import re
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def parse():
    """Split argv into this wrapper's options and train.py's."""
    argv = sys.argv[1:]
    if "--" not in argv:
        raise SystemExit("usage: ft_targeted.py [options] -- <train.py args>")
    k = argv.index("--")
    p = argparse.ArgumentParser()
    p.add_argument("--start", default=None,
                   help="local:<save_dir> or a save dir / .pt with one global state. "
                        "Required with --regime local; with --regime fedavg, omit it "
                        "to federate from scratch")
    p.add_argument("--targets", required=True,
                   help="JSON {hospital_id: [ICD regex, ...]}")
    p.add_argument("--target-prob", type=float, default=0.5)
    p.add_argument("--target-weight", type=float, default=2.0)
    p.add_argument("--aux-lambda", type=float, default=0.0,
                   help="weight of the downstream-proxy loss (logreg gradient "
                        "matching on the hospital's target codes); 0 = off")
    p.add_argument("--aux-tmin", type=float, default=0.5,
                   help="lowest mask rate for the soft synthetic batch")
    p.add_argument("--aux-tmax", type=float, default=1.0,
                   help="highest mask rate for the soft synthetic batch")
    p.add_argument("--aux-fit-steps", type=int, default=300,
                   help="steps of the real-data logreg fit whose trajectory "
                        "gives the weight settings the gradients are matched at")
    args = p.parse_args(argv[:k])
    if not 0.0 <= args.aux_tmin <= args.aux_tmax <= 1.0:
        raise SystemExit("need 0 <= --aux-tmin <= --aux-tmax <= 1")
    train_args = argv[k + 1:]
    if args.aux_lambda > 0 and "--dp-eps" in train_args:
        raise SystemExit("--aux-lambda is not DP-safe (the real-batch logreg "
                         "gradient mixes patients); drop one of them")
    regime = (train_args[train_args.index("--regime") + 1]
              if "--regime" in train_args else None)
    if regime not in ("local", "fedavg"):
        raise SystemExit("pass --regime local (per-hospital fine-tuning) or --regime "
                         "fedavg (targeting inside each client's local update)")
    if regime == "local" and not args.start:
        raise SystemExit("--regime local needs --start")
    if regime == "fedavg" and args.start:
        raise SystemExit("--start is for --regime local; for a warm-started FedAvg "
                         "pass train.py's --init-from instead")
    if "--resume" in train_args or (args.start and "--init-from" in train_args):
        raise SystemExit("--resume / --init-from would fight --start; leave them out")
    args.regime = regime
    return args, train_args


def load_state(path):
    payload = torch.load(path, map_location="cpu")
    return payload["global_state"] if isinstance(payload, dict) and "global_state" in payload else payload


def start_state_for(start, hid):
    if start.startswith("local:"):
        return load_state(os.path.join(start[len("local:"):], f"local_{hid}.pt"))
    if os.path.isdir(start):
        found = [f for f in ("fedavg_state.pt", "centralized_state.pt")
                 if os.path.exists(os.path.join(start, f))]
        if len(found) != 1:
            raise FileNotFoundError(f"{start}: expected one of fedavg_state.pt / centralized_state.pt")
        return load_state(os.path.join(start, found[0]))
    return load_state(start)


def multi_hot(tokens, n_codes):
    """Token ids ``(B, L)`` -> bag of codes ``(B, n_codes)``. Special tokens
    (sep/pad/mask, ids >= n_codes) and <pad>/<unk> (ids 0, 1) are dropped."""
    keep = (tokens >= 2) & (tokens < n_codes)
    X = torch.zeros(tokens.shape[0], n_codes, device=tokens.device)
    X.scatter_(1, torch.where(keep, tokens, torch.zeros_like(tokens)), keep.float())
    X[:, 0] = 0.0
    return X


def split_xy(X, ids):
    """Bag ``(B, V)`` -> (input with the target columns zeroed, target labels)."""
    Y = X[:, ids]
    X_in = X.clone()
    X_in[:, ids] = 0.0
    return X_in, Y


def logreg_grads(X_in, Y, W, b):
    """Gradient of mean BCE w.r.t. (W, b), stacked per target: ``(T, V + 1)``."""
    R = torch.sigmoid(X_in @ W + b) - Y                    # (B, T)
    gW = X_in.T @ R / X_in.shape[0]                        # (V, T)
    gb = R.mean(0, keepdim=True)                           # (1, T)
    return torch.cat([gW, gb], 0).T


def fit_logreg_pool(model, dataset, ids, steps, device):
    """Fit a logreg (inputs: bag of codes minus targets; outputs: target codes)
    on a hospital's REAL train split, keeping 4 points along its trajectory.

    Matching gradients only at the end point would match the loss surface
    where real-data training has already converged; the trajectory covers what
    a downstream logreg sees on its way there, starting from zero weights.
    """
    from pyhealth.datasets import get_dataloader
    V = model.config.code_vocab_size
    Xs = []
    for batch in get_dataloader(dataset, batch_size=512, shuffle=False):
        tokens, _ = model._tokenize(batch["visits"])
        Xs.append(multi_hot(tokens.to(device), V))
    X_in, Y = split_xy(torch.cat(Xs), ids)
    W = torch.zeros(V, len(ids), device=device, requires_grad=True)
    b = torch.zeros(len(ids), device=device, requires_grad=True)
    opt = torch.optim.Adam([W, b], lr=0.05)
    keep = {0, steps // 10, steps // 3, steps}
    pool = []
    for s in range(steps + 1):
        if s in keep:
            pool.append((W.detach().clone(), b.detach().clone()))
        if s == steps:
            break
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(X_in @ W + b, Y) \
            + 1e-3 * (W ** 2).sum()
        loss.backward()
        opt.step()
    return pool, int(Y.sum().item()), X_in.shape[0]


def aux_loss(model, tokens, ids, pool, tmin, tmax):
    """1 - cos(logreg gradient on a soft synthetic batch, on the real batch),
    averaged over target codes and pool weight settings."""
    cfg = model.config
    V, (B, L) = cfg.code_vocab_size, tokens.shape
    t = tmin + (tmax - tmin) * torch.rand(B, 1, device=tokens.device)
    m = torch.rand(B, L, device=tokens.device) < t
    xt = torch.where(m, torch.full_like(tokens, cfg.mask_id), tokens)
    probs = torch.softmax(model.halo_model(xt).float(), -1)[..., :V]   # (B, L, V)
    real = torch.nn.functional.one_hot(tokens, cfg.total_vocab_size)[..., :V].float()
    q = torch.where(m.unsqueeze(-1), probs, real)
    q[..., :2] = 0.0
    # P(code appears anywhere in the record) = 1 - prod_l (1 - q_l)
    X_syn = 1.0 - torch.exp(torch.log1p(-q.clamp(max=1 - 1e-6)).sum(1))
    Xs_in, Ys = split_xy(X_syn, ids)
    Xr_in, Yr = split_xy(multi_hot(tokens, V), ids)
    total = 0.0
    for W, b in pool:
        gs, gr = logreg_grads(Xs_in, Ys, W, b), logreg_grads(Xr_in, Yr, W, b).detach()
        total = total + (1 - torch.nn.functional.cosine_similarity(gs, gr, dim=1, eps=1e-8)).mean()
    return total / len(pool)


def install(args):
    """Patch MDLM so each per-hospital training starts from --start and targets
    that hospital's codes. Returns the hook train.py's namespace calls."""
    from pyhealth.models.generators import mdlm as M
    targets = {h: [re.compile(r) for r in rx]
               for h, rx in json.load(open(args.targets)).items() if not h.startswith("_")}
    state = {"hid": None, "by_ds": {}, "seen": set()}
    pools = {}   # hid -> aux logreg weight pool, fitted once per hospital

    orig_train, orig_corrupt, orig_nelbo = M.MDLM.train_model, M.MDLM._corrupt, M.MDLM._nelbo
    orig_dl = M.MDLM._diffusion_loss

    def _diffusion_loss(self, tokens, irm_scale=None, generator=None,
                        reduce=True, xm_k=1):
        out = orig_dl(self, tokens, irm_scale=irm_scale, generator=generator,
                      reduce=reduce, xm_k=xm_k)
        aux = getattr(self, "_aux", None)
        # Training steps only: eval_loss runs under no_grad, so validation and
        # early stopping see the plain NELBO.
        if aux is None or not torch.is_grad_enabled() or not self.halo_model.training:
            return out
        a = aux_loss(self, tokens, aux["ids"], aux["pool"], args.aux_tmin, args.aux_tmax)
        aux["log"].append(a.item())
        return out + args.aux_lambda * a   # broadcasts over (B,) when reduce=False

    def train_model(self, *a, **kw):
        ds = a[0] if a else kw["train_dataset"]
        if args.regime == "fedavg":
            # One call per client per round, on that client's own dataset;
            # the server's global state is already loaded, so load nothing.
            hid = state["by_ds"].get(id(ds))
            if hid is None:
                raise RuntimeError("FedAvg client dataset not recognised: run_fedavg hook missing?")
        else:
            hid = state["hid"]
            if hid is None:
                raise RuntimeError("hospital id unknown: was make_site_stopper called?")
            self.load_state_dict(start_state_for(args.start, hid))
        vocab = self.visits_processor.code_vocab
        rx = targets.get(hid, [])
        ids = sorted(i for c, i in vocab.items() if any(r.match(str(c)) for r in rx))
        on = bool(ids) and (args.target_prob > 0 or args.target_weight != 1)
        self._tft_ids = torch.tensor(ids, dtype=torch.long) if on else None
        quiet = args.regime == "fedavg" and hid in state["seen"]
        state["seen"].add(hid)
        if not quiet:   # FedAvg calls this 8x per round: report each hospital once
            print(f"[ft_targeted] hospital {hid}: start={args.start or 'federated'}  "
                  f"target codes={len(ids)}  prob={args.target_prob}  weight={args.target_weight}"
                  f"{'' if on else '  (no targeting)'}", flush=True)
        self._aux = None
        if args.aux_lambda > 0 and ids:
            dev = self._resolve_device(kw.get("device"))
            self.to(dev)
            ids_t = torch.tensor(ids, dtype=torch.long, device=dev)
            if hid not in pools:
                pools[hid] = fit_logreg_pool(self, ds, ids_t, args.aux_fit_steps, dev)
            pool, n_pos, n = pools[hid]
            self._aux = {"ids": ids_t, "pool": pool, "log": []}
            if not quiet:
                print(f"[ft_targeted] hospital {hid}: aux logreg proxy  lambda={args.aux_lambda}  "
                  f"t~U({args.aux_tmin},{args.aux_tmax})  real train n={n}  "
                      f"target positives={n_pos}  pool={len(pool)}", flush=True)
        elif args.aux_lambda > 0 and not quiet:
            print(f"[ft_targeted] hospital {hid}: no target codes, aux loss off", flush=True)
        try:
            out = orig_train(self, *a, **kw)
        finally:
            # Off between calls: FedAvg validates the aggregated model after
            # the round, and that must see the plain NELBO, not the last
            # client's targeting. (Local regime validates inside the call.)
            self._tft_ids = None
        if self._aux is not None and self._aux["log"] and not quiet:
            lg = self._aux["log"]
            k = max(1, len(lg) // 10)
            print(f"[ft_targeted] hospital {hid}: aux loss first10% "
                  f"{sum(lg[:k]) / k:.4f} -> last10% {sum(lg[-k:]) / k:.4f}  "
                  f"({len(lg)} steps)", flush=True)
        self._aux = None
        return out

    def _corrupt(self, tokens, generator=None):
        xt, masked, t = orig_corrupt(self, tokens, generator)
        ids = getattr(self, "_tft_ids", None)
        if ids is None:
            self._tft_tgt = None
            return xt, masked, t
        tgt = torch.isin(tokens, ids.to(tokens.device))
        extra = torch.rand(tokens.shape, device=tokens.device, generator=generator) < args.target_prob
        masked = masked | (tgt & extra)
        xt = torch.where(masked, torch.full_like(tokens, self.config.mask_id), tokens)
        self._tft_tgt = tgt
        return xt, masked, t

    def _nelbo(self, tokens, xt, masked, t, z=None, irm_scale=None):
        tgt = getattr(self, "_tft_tgt", None)
        if tgt is None or args.target_weight == 1:
            return orig_nelbo(self, tokens, xt, masked, t, z=z, irm_scale=irm_scale)
        import torch.nn.functional as F
        logits = self.halo_model(xt, z=z, scale=irm_scale)
        nll = -F.log_softmax(logits.float(), dim=-1).gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
        w = 1.0 + (args.target_weight - 1.0) * tgt.float()
        return (nll * masked * w).sum(1) / t / tokens.shape[1]

    M.MDLM.train_model, M.MDLM._corrupt, M.MDLM._nelbo = train_model, _corrupt, _nelbo
    M.MDLM._diffusion_loss = _diffusion_loss

    def hook(g):
        """Wrap train.py's make_site_stopper, called once per hospital just
        before that hospital's train_model, to learn which hospital it is."""
        orig = g["make_site_stopper"]

        def make_site_stopper(hid, *a, **kw):
            state["hid"] = str(hid)
            return orig(hid, *a, **kw)
        g["make_site_stopper"] = make_site_stopper

        orig_fed = g["run_fedavg"]

        def run_fedavg(model, clients, *a, **kw):
            state["by_ds"] = {id(ds): str(cid) for cid, ds in clients.items()}
            return orig_fed(model, clients, *a, **kw)
        g["run_fedavg"] = run_fedavg
    return hook


def main():
    args, train_args = parse()
    hook = install(args)
    path = os.path.join(HERE, "train.py")
    src = open(path).read()
    marker = '\nif __name__ == "__main__":\n'
    if src.count(marker) != 1:
        raise RuntimeError("train.py layout changed: cannot find its __main__ block")
    src = src.replace(marker, '\n__tft_hook__(globals())\n' + marker)
    sys.argv = [path] + train_args
    g = {"__name__": "__main__", "__file__": path, "__tft_hook__": hook}
    exec(compile(src, path, "exec"), g)


if __name__ == "__main__":
    main()
