"""Cross-site invariance penalties for federated generators: V-REx and Fishr.

Both replace IRMv1 (a per-site test on a dummy logit temperature, see
``HALO._irm_terms``) with a comparison BETWEEN sites, so each needs one
statistic per site per round, averaged by the server and sent back:

* **V-REx** (Krueger et al., ICML 2021) penalises the variance of the risks
  across sites. Federated form: the server broadcasts last round's mean site
  risk ``mu``; each client adds ``(R_e - mu)^2``. Its gradient
  ``2 (R_e - mu) dR_e`` is, up to the 1/E factor, the gradient of the
  across-site variance with respect to this site's risk. Communicated: one
  scalar each way.
* **Fishr** (Rame et al., ICML 2022) matches the per-sample GRADIENT VARIANCE of
  the output layer across sites. Federated form: each client reports the
  variance vector ``v_e`` (one value per output-layer weight and bias), the
  server broadcasts the mean ``v_bar``; each client adds ``||v_e - v_bar||^2``.
  Communicated: one head-sized vector each way.

The reference (``mu`` / ``v_bar``) is one round stale, the standard price of
computing a cross-site statistic in FedAvg without an extra round trip.

A "sample" for Fishr is a PATIENT: per-sample gradients are of each patient's
own loss (all of that patient's positions), which is the unit the site's data
is made of and the unit both models already report losses for.

Per-sample gradients of a linear layer ``out = x W^T + b`` factor as
``G_i = sum_p delta_ip x_ip^T`` with ``delta = d loss_i / d out_i``. ``delta``
comes from autograd (``loss_i`` depends only on row ``i``), so the same code
serves MDLM's softmax head and HALO's masked autoregressive sigmoid head.
"""

from contextlib import contextmanager
from typing import List, Optional, Tuple

import torch

KINDS = ("none", "vrex", "fishr", "probe")


@contextmanager
def capture_io(module: torch.nn.Module):
    """Record ``(input, output)`` of every forward call of ``module``.

    Yields a list that fills as the module runs. Best-of-K calls the head K
    times per batch, so this is a list, not a single pair.
    """
    calls: List[Tuple[torch.Tensor, torch.Tensor]] = []

    def hook(_m, inp, out):
        calls.append((inp[0], out))

    h = module.register_forward_hook(hook)
    try:
        yield calls
    finally:
        h.remove()


def head_grad_variance(per_sample_loss: torch.Tensor,
                       calls: List[Tuple[torch.Tensor, torch.Tensor]],
                       rows: Optional[slice] = None,
                       weight_mask: Optional[torch.Tensor] = None,
                       chunk: int = 32) -> torch.Tensor:
    """Per-sample gradient variance of a linear output layer, differentiable.

    Args:
        per_sample_loss: ``(B,)`` losses, one per patient, built from the
            captured forward calls.
        calls: ``(x, out)`` pairs from :func:`capture_io` on the output layer,
            ``x`` ``(B, P, D_in)``, ``out`` ``(B, P, D_out)``.
        rows: Output rows to keep (HALO's head emits more outputs than there
            are code logits; the rest get zero gradient anyway).
        weight_mask: ``(D_out, D_in)`` 0/1 mask applied to the weight in the
            forward (HALO's autoregressive mask). Masked weights have zero
            gradient, so they are dropped from the statistic.
        chunk: Patients per chunk when materialising per-sample gradients.

    Returns:
        Flat ``(n_weights + n_bias,)`` variance across the batch's patients,
        still attached to the graph (``create_graph``) so a penalty on it trains
        the network.
    """
    outs = [o for _, o in calls]
    deltas = torch.autograd.grad(per_sample_loss.sum(), outs,
                                 create_graph=True, retain_graph=True)
    B = per_sample_loss.shape[0]
    sum_g, sum_g2, sum_b, sum_b2 = 0.0, 0.0, 0.0, 0.0
    for s in range(0, B, chunk):
        sl = slice(s, min(B, s + chunk))
        g, gb = 0.0, 0.0
        for (x, _), d in zip(calls, deltas):
            d = d[sl] if rows is None else d[sl][..., rows]
            g = g + torch.einsum("bpo,bpi->boi", d, x[sl])
            gb = gb + d.sum(1)
        if weight_mask is not None:
            g = g * weight_mask
        sum_g = sum_g + g.sum(0)
        sum_g2 = sum_g2 + g.pow(2).sum(0)
        sum_b = sum_b + gb.sum(0)
        sum_b2 = sum_b2 + gb.pow(2).sum(0)
    var_w = sum_g2 / B - (sum_g / B).pow(2)
    var_b = sum_b2 / B - (sum_b / B).pow(2)
    if weight_mask is not None:
        var_w = var_w[weight_mask.bool()]
    return torch.cat([var_w.flatten(), var_b.flatten()])


def vrex_penalty(risk: torch.Tensor, mu: Optional[float],
                 relative: bool = False) -> torch.Tensor:
    """``(R_e - mu)^2``; zero (no gradient) before the server has a mean.

    ``relative`` divides by ``mu^2``: a scale-free penalty, so its weight means
    the same for models whose losses differ by orders of magnitude (HALO's BCE
    averages over every patient x slot x code and sits near 5e-4).
    """
    if mu is None:
        return risk.new_zeros(())
    pen = (risk - float(mu)).pow(2)
    return pen / max(float(mu) ** 2, 1e-30) if relative else pen


def fishr_penalty(v: torch.Tensor, v_bar: Optional[torch.Tensor],
                  relative: bool = False) -> torch.Tensor:
    """``||v_e - v_bar||^2``; zero before the server has a mean.

    ``relative`` divides by ``||v_bar||^2`` (scale-free, see vrex_penalty).
    """
    if v_bar is None:
        return v.new_zeros(())
    v_bar = v_bar.to(v.device)
    pen = (v - v_bar).pow(2).sum()
    return pen / v_bar.pow(2).sum().clamp_min(1e-30) if relative else pen


class InvStats:
    """Per-call accumulator for what a client reports to the server."""

    def __init__(self) -> None:
        self.risk_sum, self.pen_sum, self.n = 0.0, 0.0, 0
        self.v_sum = None
        self.vrex_probe, self.fishr_probe = 0.0, 0.0

    def reset(self) -> None:
        self.__init__()

    def add(self, risk: float, pen: float, v: Optional[torch.Tensor],
            vrex_probe: float = 0.0, fishr_probe: float = 0.0) -> None:
        self.risk_sum += risk
        self.pen_sum += pen
        self.vrex_probe += vrex_probe
        self.fishr_probe += fishr_probe
        self.n += 1
        if v is not None:
            v = v.detach()
            self.v_sum = v.clone() if self.v_sum is None else self.v_sum + v

    def report(self) -> dict:
        n = max(1, self.n)
        return {"risk": self.risk_sum / n, "penalty": self.pen_sum / n,
                "vrex_probe": self.vrex_probe / n,
                "fishr_probe": self.fishr_probe / n,
                "v": None if self.v_sum is None else self.v_sum / n}
