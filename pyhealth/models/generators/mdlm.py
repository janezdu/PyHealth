"""MDLM: masked (absorbing-state) discrete diffusion for synthetic EHR generation.

Sahoo et al., "Simple and Effective Masked Diffusion Language Models", NeurIPS
2024. A drop-in alternative to :class:`~pyhealth.models.HALO`: same input
(``{"visits": NestedMultiHotProcessor}``), same ``train_model`` / ``generate``
surface, same output format, so a pipeline written for HALO can swap it in.

How it differs from HALO:

* **Representation.** HALO sees one multi-hot vector per visit. MDLM flattens a
  patient into a fixed-length token sequence::

      c c c [SEP] c c [SEP] c c c c [PAD] [PAD] ...

  Codes within a visit are written in vocabulary order (they are a set, and the
  bidirectional denoiser does not care about order). ``[PAD]`` fills the tail,
  and is a real token the model predicts -- that is how it learns a patient's
  length, so there is no separate length model.
* **Generation.** Start from all ``[MASK]``, and over ``sampling_steps`` reveal
  positions in random order, each drawn from the denoiser's prediction given
  everything revealed so far. Every position is filled in parallel at each step;
  there is no left-to-right order.
* **Loss.** The MDLM continuous-time NELBO under a linear schedule
  (``P(masked) = t``): cross-entropy on the masked positions, weighted by
  ``1/t``, normalised per token. It is NOT comparable to HALO's BCE -- compare
  the two models on generated data, not on loss.

No time conditioning: under an absorbing-state process the fraction of masks
already tells the network ``t``, and MDLM reports no loss from dropping it.

The transformer reuses HALO's ``Block`` with the causal mask set to all ones, so
parameter names (``h.N.attn.c_attn.weight`` ...) follow the same layout.
"""

import copy
import math
import os
from typing import Callable, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from pyhealth.datasets import get_dataloader
from pyhealth.models import BaseModel
from pyhealth.models.generators.halo import Block, LayerNorm


class MDLMConfig:
    """Hyperparameters for the MDLM denoiser.

    Carries the attribute names HALO's ``Block`` reads (``n_embd``, ``n_head``,
    ``layer_norm_epsilon``, ``dropout``).
    """

    def __init__(self, code_vocab_size: int, seq_len: int = 256,
                 n_embd: int = 256, n_layer: int = 4, n_head: int = 4,
                 dropout: float = 0.0, sampling_steps: int = 128,
                 latent_dim: int = 0,
                 layer_norm_epsilon: float = 1e-5) -> None:
        self.code_vocab_size = code_vocab_size
        # Special tokens sit just above the processor's code indices.
        self.sep_id = code_vocab_size
        self.pad_id = code_vocab_size + 1
        self.mask_id = code_vocab_size + 2
        self.total_vocab_size = code_vocab_size + 3
        self.seq_len = seq_len
        self.n_embd = n_embd
        self.n_layer = n_layer
        self.n_head = n_head
        self.dropout = dropout
        self.sampling_steps = sampling_steps
        self.latent_dim = latent_dim
        self.layer_norm_epsilon = layer_norm_epsilon


class MDLMNet(nn.Module):
    """Bidirectional transformer: token ids ``(B, L)`` -> logits ``(B, L, K)``."""

    def __init__(self, config: MDLMConfig) -> None:
        super().__init__()
        k, d, L = config.total_vocab_size, config.n_embd, config.seq_len
        self.tok_embed = nn.Embedding(k, d)
        self.pos_embed = nn.Embedding(L, d)
        nn.init.normal_(self.tok_embed.weight, std=0.02)
        nn.init.normal_(self.pos_embed.weight, std=0.01)
        block = Block(L, config, scale=True)
        # HALO's Attention applies ``w * b - 1e10 * (1 - b)`` with b = tril.
        # All ones turns it into full bidirectional attention.
        block.attn.bias.fill_(1.0)
        self.h = nn.ModuleList([copy.deepcopy(block)
                                for _ in range(config.n_layer)])
        self.ln_f = LayerNorm(d, eps=config.layer_norm_epsilon)
        self.head = nn.Linear(d, k)
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)
        self.embed_dropout = nn.Dropout(config.dropout)
        # Optional per-patient latent z ~ N(0, I), added to EVERY position. In
        # HALO it enters at one slot because attention is causal; here every
        # token sees every other, so a global shift is the natural equivalent.
        self.z_proj = (nn.Linear(config.latent_dim, d)
                       if config.latent_dim > 0 else None)

        # Tokens the denoiser may never output: [MASK] (the SUBS
        # parameterisation's "zero masking probability"), and the processor's
        # <pad>=0 / <unk>=1, which are not codes.
        never = torch.zeros(k, dtype=torch.bool)
        never[[config.mask_id, 0, 1]] = True
        self.register_buffer("never_emit", never, persistent=False)

    def forward(self, x: torch.Tensor, z: Optional[torch.Tensor] = None,
                scale: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Logits ``(B, L, K)``; forbidden tokens are set to ``-inf``.

        ``scale`` (IRMv1's dummy classifier) multiplies the logits BEFORE the
        ``-inf`` fill. After it, ``d(w * logits)/dw`` picks up
        ``0 * -inf = NaN`` at every forbidden token and the first IRM step
        turns every weight into NaN.
        """
        pos = torch.arange(x.shape[1], device=x.device)
        h = self.tok_embed(x) + self.pos_embed(pos)[None]
        if self.z_proj is not None and z is not None:
            h = h + self.z_proj(z).unsqueeze(1)
        h = self.embed_dropout(h)
        for block in self.h:
            h, _ = block(h)
        logits = self.head(self.ln_f(h))
        if scale is not None:
            logits = logits * scale
        return logits.masked_fill(self.never_emit, float("-inf"))


class MDLM(BaseModel):
    """Masked-diffusion synthetic-EHR generator, wrapped as a PyHealth model.

    Learns to fill in hidden codes in a patient's record. To generate, it starts
    from a fully hidden record and fills it in a little at a time. A drop-in for
    :class:`~pyhealth.models.HALO`.

    Args:
        dataset: A fitted ``SampleDataset`` whose ``input_schema`` has
            ``{"visits": NestedMultiHotProcessor}`` and an empty
            ``output_schema``.
        embed_dim: Transformer width. Default: 256.
        n_heads: Attention heads; must divide ``embed_dim``. Default: 4.
        n_layers: Transformer layers. Default: 4.
        seq_len: Tokens per patient (codes + one ``[SEP]`` between visits).
            Longer patients are truncated; ``train_model`` prints the length
            distribution and truncated fraction on its first epoch, so pick
            this from that line. Default: 256.
        sampling_steps: Denoising steps at generation. Default: 128.
        batch_size: Training batch size. Default: 64.
        epochs: Epochs per ``train_model`` call. Default: 50.
        lr: Adam learning rate. Default: 3e-4.
        dropout: Dropout inside the transformer. Default: 0.0.
        latent_dim: Width of a per-patient latent ``z ~ N(0, I)`` added to every
            position; ``0`` disables it. Only useful with best-of-K
            (``train_model(xm_k > 1)``), which is what makes the model use z.
            Default: 0.
        save_dir: Where ``train_model`` writes its best checkpoint when given a
            validation set. Default: ``"./save/"``.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset
        >>> ds = create_sample_dataset(
        ...     samples=[{"patient_id": "p1", "visits": [["A", "B"], ["C"]]},
        ...              {"patient_id": "p2", "visits": [["A"], ["B", "C"]]}],
        ...     input_schema={"visits": "nested_multihot"}, output_schema={})
        >>> model = MDLM(ds, embed_dim=16, n_heads=2, n_layers=1, seq_len=8)
        >>> isinstance(model, MDLM)
        True
    """

    def __init__(self, dataset, embed_dim: int = 256, n_heads: int = 4,
                 n_layers: int = 4, seq_len: int = 256,
                 sampling_steps: int = 128, batch_size: int = 64,
                 epochs: int = 50, lr: float = 3e-4, dropout: float = 0.0,
                 latent_dim: int = 0, save_dir: str = "./save/") -> None:
        super().__init__(dataset)
        if "visits" not in dataset.input_processors:
            raise ValueError("MDLM expects an input feature named 'visits' "
                             "backed by a NestedMultiHotProcessor.")
        self.save_dir = save_dir
        self._batch_size = batch_size
        self._epochs = epochs
        self._lr = lr
        self.visits_processor = dataset.input_processors["visits"]
        self.config = MDLMConfig(
            code_vocab_size=self.visits_processor.vocab_size(),
            seq_len=seq_len, n_embd=embed_dim, n_layer=n_layers,
            n_head=n_heads, dropout=dropout, sampling_steps=sampling_steps,
            latent_dim=latent_dim)
        # Named ``halo_model`` on purpose: the federated example's FedAvg,
        # FedProx and checkpoint code address the inner network by this name.
        self.halo_model = MDLMNet(self.config)
        self.last_irm = None
        self.last_inv = None
        self.last_kd = None
        self.last_rate = None
        self.last_sparse = {}
        self.last_xm = None
        self.last_lengths = None
        self.last_generate_stats = None

    # ------------------------------------------------------------------
    # Tokenisation
    # ------------------------------------------------------------------
    def _tokenize(self, visits: torch.Tensor):
        """Multi-hot visits ``(B, V_n, V)`` -> token ids ``(B, L)`` and lengths.

        Vectorised: one ``nonzero`` and two scatters, no Python loop over
        patients. Empty visits are skipped wherever they occur.

        Returns:
            tokens: LongTensor ``(B, seq_len)``.
            lengths: LongTensor ``(B,)`` of UNtruncated lengths, so the caller
                can see how much ``seq_len`` cuts off.
        """
        cfg = self.config
        visits = visits.to(self.device)
        B, Vn, _ = visits.shape
        L = cfg.seq_len
        present = visits > 0
        present[..., :2] = False                         # <pad>, <unk>
        counts = present.sum(-1)                          # (B, Vn)
        nonempty = counts > 0
        vrank = nonempty.long().cumsum(1) - 1             # visit index
        n_vis = nonempty.sum(1)                           # (B,)
        before = counts.cumsum(1) - counts                # codes in earlier visits

        tokens = torch.full((B, L), cfg.pad_id, dtype=torch.long,
                            device=self.device)
        b, v, c = present.nonzero(as_tuple=True)          # sorted by (b, v, c)
        if b.numel():
            flat = counts.reshape(-1)
            group_start = flat.cumsum(0) - flat
            within = (torch.arange(b.numel(), device=self.device)
                      - group_start[b * Vn + v])
            pos = before[b, v] + vrank[b, v] + within
            keep = pos < L
            tokens[b[keep], pos[keep]] = c[keep]

        is_sep = nonempty & (vrank < (n_vis - 1).unsqueeze(1))
        sb, sv = is_sep.nonzero(as_tuple=True)
        if sb.numel():
            sp = before[sb, sv] + counts[sb, sv] + vrank[sb, sv]
            keep = sp < L
            tokens[sb[keep], sp[keep]] = cfg.sep_id

        lengths = counts.sum(1) + (n_vis - 1).clamp(min=0)
        return tokens, lengths

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------
    def _corrupt(self, tokens: torch.Tensor,
                 generator: Optional[torch.Generator] = None):
        """Draw ``t`` (antithetic across the batch) and mask each token w.p. t.

        Returns:
            ``(xt, masked, t)``: the noised ids, the boolean mask, and ``(B,)``.
        """
        B, L = tokens.shape
        eps = 1e-3
        # Low-discrepancy t across the batch (MDLM's antithetic sampling): one
        # uniform offset, then evenly spaced. Cuts loss variance at no cost.
        u = torch.rand((), device=tokens.device, generator=generator)
        t = (u + torch.arange(B, device=tokens.device) / B) % 1.0
        t = eps + (1 - eps) * t
        masked = torch.rand(B, L, device=tokens.device,
                            generator=generator) < t[:, None]
        xt = torch.where(masked, torch.full_like(tokens, self.config.mask_id),
                         tokens)
        return xt, masked, t

    def _nelbo(self, tokens, xt, masked, t, z=None, irm_scale=None
               ) -> torch.Tensor:
        """Per-patient NELBO ``(B,)`` for an already-corrupted batch."""
        logits = self.halo_model(xt, z=z, scale=irm_scale)
        nll = -F.log_softmax(logits.float(), dim=-1).gather(
            -1, tokens.unsqueeze(-1)).squeeze(-1)            # (B, L)
        return (nll * masked).sum(1) / t / tokens.shape[1]

    def _diffusion_loss(self, tokens: torch.Tensor, irm_scale=None,
                        generator: Optional[torch.Generator] = None,
                        reduce: bool = True, xm_k: int = 1) -> torch.Tensor:
        """MDLM NELBO per token, linear schedule.

        Args:
            tokens: Clean token ids ``(B, L)``.
            irm_scale: Optional scalar multiplying the logits -- IRMv1's dummy
                classifier, exactly as in HALO.
            generator: Seeded generator for a deterministic estimate
                (validation). ``None`` draws fresh noise.
            reduce: ``False`` returns the ``(B,)`` per-patient losses.
            xm_k: Best-of-K. The batch is corrupted ONCE and the K candidates
                differ only in their latent z (and dropout), so the per-patient
                minimum selects a phenotype, not a lucky mask draw.
        """
        xt, masked, t = self._corrupt(tokens, generator)
        if xm_k > 1:
            cands = torch.stack([
                self._nelbo(tokens, xt, masked, t,
                            z=self._draw_z(tokens.shape[0], generator),
                            irm_scale=irm_scale) for _ in range(xm_k)])
            best = cands.min(0)
            self._xm_batch = cands.detach(), best.indices
            per = best.values
        else:
            per = self._nelbo(tokens, xt, masked, t,
                              z=self._draw_z(tokens.shape[0], generator),
                              irm_scale=irm_scale)
        return per.mean() if reduce else per

    def _draw_z(self, batch_size: int,
                generator: Optional[torch.Generator] = None):
        """One z ~ N(0, I) per patient, or None when the latent is disabled."""
        d = self.config.latent_dim
        if not d:
            return None
        return torch.randn(batch_size, d, device=self.device,
                           generator=generator)

    def forward(self, visits: torch.Tensor, **kwargs) -> Dict[str, torch.Tensor]:
        """Diffusion loss on one batch (required by ``BaseModel``).

        Returns:
            ``{"loss": scalar, "y_prob": per-patient loss (B,)}`` -- there is no
            per-code probability to report for a diffusion model.
        """
        tokens, _ = self._tokenize(visits)
        per = self._diffusion_loss(tokens, reduce=False)
        return {"loss": per.mean(), "y_prob": per.detach()}

    def eval_loss(self, dataset, device=None, batch_size: int = None,
                  seed: int = 0) -> float:
        """Deterministic validation NELBO (seeded noise), mean over batches.

        The diffusion loss is a Monte-Carlo estimate, so it is drawn with a fixed
        seed here: an early stopper comparing epochs should see the model change,
        not the noise draw.
        """
        if len(dataset) == 0:
            return float("nan")
        device = self._resolve_device(device)
        loader = get_dataloader(dataset, batch_size=batch_size
                                or self._batch_size, shuffle=False)
        g = torch.Generator(device=device).manual_seed(seed)
        was_training = self.halo_model.training
        self.halo_model.eval()
        losses = []
        with torch.no_grad():
            for batch in loader:
                tokens, _ = self._tokenize(batch["visits"])
                losses.append(float(self._diffusion_loss(
                    tokens, generator=g).item()))
        self.halo_model.train(was_training)
        return float(np.mean(losses)) if losses else float("nan")

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_device(device=None) -> torch.device:
        if device is None:
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)

    def _irm_terms(self, tokens, sample_weights=None, xm_k: int = 1):
        """Risk and unbiased (split-batch) IRMv1 penalty; see ``HALO._irm_terms``."""
        n = int(tokens.shape[0])
        if n < 2:
            raise ValueError(f"IRM needs at least 2 patients per batch, got {n}.")
        half = n // 2
        risks, grads = [], []
        for sl in (slice(0, half), slice(half, 2 * half)):
            w = torch.ones(1, device=tokens.device, requires_grad=True)
            per = self._diffusion_loss(tokens[sl], irm_scale=w, reduce=False,
                                       xm_k=xm_k)
            if sample_weights is not None:
                per = per * sample_weights[sl]
            loss = per.mean()
            grads.append(torch.autograd.grad(loss, [w], create_graph=True)[0])
            risks.append(loss)
        return (risks[0] + risks[1]) / 2, (grads[0] * grads[1]).sum()

    def _inv_terms(self, tokens, sample_weights, xm_k, kind, ref, stats):
        """Risk and V-REx / Fishr penalty for one batch (see ``invariance``).

        The head's input and output are captured during the ordinary loss
        forward, so Fishr costs one extra autograd pass over the head, not a
        second forward through the network.
        """
        from pyhealth.models.generators import invariance as inv
        need_v = kind in ("fishr", "probe")
        if need_v:
            with inv.capture_io(self.halo_model.head) as calls:
                per = self._diffusion_loss(tokens, reduce=False, xm_k=xm_k)
        else:
            per = self._diffusion_loss(tokens, reduce=False, xm_k=xm_k)
        if sample_weights is not None:
            per = per * sample_weights
        risk = per.mean()
        v = inv.head_grad_variance(per, calls) if need_v else None
        p_vrex = inv.vrex_penalty(risk, ref.get("mu"), ref.get("relative", False))
        p_fishr = (inv.fishr_penalty(v, ref.get("v_bar"), ref.get("relative", False)) if need_v
                   else risk.new_zeros(()))
        penalty = {"vrex": p_vrex, "fishr": p_fishr}.get(
            kind, risk.new_zeros(()))
        stats.add(float(risk), float(penalty), v,
                  float(p_vrex), float(p_fishr))
        return risk, penalty

    def train_model(self, train_dataset, val_dataset=None, device=None,
                    on_epoch_end: Callable[[int, float], None] = None,
                    sample_weight_fn: Callable[[dict], "torch.Tensor"] = None,
                    irm_rho=0.0, prox_mu: float = 0.0,
                    adapter_lr: float = 0.0, xm_k: int = 1,
                    rate_mu: float = 0.0, kd_lambda: float = 0.0,
                    kd_teacher=None, adapter_mu: float = 0.0,
                    adapter_l1: float = 0.0, adapter_sparsity: float = 0.0,
                    adapter_iht_every: int = 1,
                    adapter_optim: str = "adam",
                    inv_kind: str = "none", inv_lam=0.0,
                    inv_ref: dict = None) -> None:
        """Train with Adam on the diffusion loss.

        ``inv_kind`` in ``{"vrex", "fishr", "probe"}`` turns on a cross-site
        invariance penalty (see :mod:`~pyhealth.models.generators.invariance`):
        ``inv_lam`` (float or ``epoch -> float``) weights it, and ``inv_ref``
        holds the server's last-round reference (``{"mu": float,
        "v_bar": tensor}``, either may be ``None``). ``"probe"`` computes both
        statistics and adds no penalty. What this client reports back is left
        in ``self.last_inv``.

        Same contract as :meth:`HALO.train_model` for the options it supports:
        a fresh optimizer per call (FedAvg's local step), ``on_epoch_end``
        returning ``False`` to stop, ``sample_weight_fn`` for per-patient
        weights, ``irm_rho`` (float or ``epoch -> float``) for IRMv1, and
        ``prox_mu`` for a FedProx pull toward a reference set with
        ``fedreg.set_prox_ref``. Unlike HALO it never reloads a checkpoint from
        ``save_dir`` at the start of a call.

        Raises:
            NotImplementedError: For HALO-only options (best-of-K, KD, the rate
                penalty, adapter regularisers).
        """
        unsupported = {"rate_mu": rate_mu > 0,
                       "kd_lambda": kd_lambda > 0, "adapter_mu": adapter_mu > 0,
                       "adapter_l1": adapter_l1 > 0,
                       "adapter_sparsity": adapter_sparsity > 0,
                       "adapter_optim": adapter_optim != "adam"}
        bad = [k for k, on in unsupported.items() if on]
        if bad:
            raise NotImplementedError(f"MDLM does not implement {bad}")
        from pyhealth.models.generators import invariance as inv
        if inv_kind not in inv.KINDS:
            raise ValueError(f"inv_kind {inv_kind!r} not in {inv.KINDS}")
        if inv_kind != "none" and (callable(irm_rho) or float(irm_rho) > 0):
            raise ValueError("inv_kind and irm_rho are alternative penalties; "
                             "turn one off.")
        inv_ref = inv_ref or {}
        inv_stats = inv.InvStats()

        device = self._resolve_device(device)
        self.to(device)
        print(f"Training on: {device}")
        if getattr(self, "dp", None):
            from pyhealth.models.generators.dpsgd import dp_train
            bad = [k for k, on in {
                "sample_weight_fn": sample_weight_fn is not None,
                "val_dataset": val_dataset is not None,
                "prox_mu": prox_mu > 0, "kd_lambda": kd_lambda > 0,
                "rate_mu": rate_mu > 0, "adapter_mu": adapter_mu > 0,
                "adapter_l1": adapter_l1 > 0,
                "adapter_sparsity": adapter_sparsity > 0,
                "adapter_optim": adapter_optim != "adam",
                "inv_kind": inv_kind != "none"}.items() if on]
            if bad:
                raise NotImplementedError(f"DP training does not support {bad}")
            return dp_train(self, train_dataset, device, on_epoch_end,
                            irm_rho, xm_k, float(adapter_lr) or None)

        if prox_mu > 0.0:
            from pyhealth.models.generators.fedreg import get_prox_ref
            ref = get_prox_ref(self.halo_model)
            if ref is None:
                raise ValueError("prox_mu > 0 but no proximal reference is set; "
                                 "call set_prox_ref() first.")
            ref.to(device)

        trainable = [p for p in self.halo_model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(
            trainable, lr=float(adapter_lr) if adapter_lr else self._lr)
        loader = get_dataloader(train_dataset, batch_size=self._batch_size,
                                shuffle=True)
        best_val = float("inf")
        for epoch in tqdm(range(self._epochs), desc="Epochs"):
            rho = float(irm_rho(epoch)) if callable(irm_rho) else float(irm_rho)
            self.halo_model.train()
            loss_sum, risk_sum, pen_sum, n_b = 0.0, 0.0, 0.0, 0
            xm_spread, xm_ent, xm_n = 0.0, 0.0, 0
            all_lengths = [] if self.last_lengths is None else None
            for batch in tqdm(loader, desc=f"Epoch {epoch}", leave=False):
                tokens, lengths = self._tokenize(batch["visits"])
                if all_lengths is not None:
                    all_lengths.append(lengths.cpu())
                sw = None
                if sample_weight_fn is not None:
                    sw = sample_weight_fn(batch)
                    if sw is not None:
                        sw = sw.to(self.device)
                optimizer.zero_grad()
                if inv_kind != "none":
                    lam = float(inv_lam(epoch)) if callable(inv_lam) \
                        else float(inv_lam)
                    risk, penalty = self._inv_terms(tokens, sw, xm_k, inv_kind,
                                                    inv_ref, inv_stats)
                    loss = risk + lam * penalty
                    if lam > 1.0:
                        loss = loss / lam
                    pen_sum += penalty.item()
                elif rho > 0.0:
                    risk, penalty = self._irm_terms(tokens, sw, xm_k=xm_k)
                    loss = risk + rho * penalty
                    if rho > 1.0:
                        loss = loss / rho
                    pen_sum += penalty.item()
                else:
                    per = self._diffusion_loss(tokens, reduce=False, xm_k=xm_k)
                    risk = (per * sw).mean() if sw is not None else per.mean()
                    loss = risk
                if prox_mu > 0.0:
                    from pyhealth.models.generators.fedreg import prox_penalty
                    loss = loss + (prox_mu / 2.0) * prox_penalty(self.halo_model)
                if not torch.isfinite(loss):
                    # Fail loudly: one NaN step poisons every weight, and the
                    # run would otherwise finish "successfully" and generate
                    # a single repeated code.
                    raise FloatingPointError(
                        f"non-finite MDLM loss {loss.item()} at epoch {epoch} "
                        f"(rho={rho}, xm_k={xm_k})")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                loss_sum += loss.item()
                risk_sum += risk.item()
                n_b += 1
                if xm_k > 1:
                    # Best-of-K fails silently: if z does not separate the
                    # candidates the min is arbitrary. Track it like HALO does.
                    cands, idx = self._xm_batch
                    xm_spread += float((cands.max(0).values
                                        - cands.min(0).values).mean())
                    pk = torch.bincount(idx.flatten(), minlength=xm_k).float()
                    pk = pk / pk.sum()
                    xm_ent += float(-(pk * pk.clamp_min(1e-12).log()).sum()
                                    / math.log(xm_k))
                    xm_n += 1

            if all_lengths:
                # Once per model: how much seq_len truncates. Read this line
                # before trusting a run -- a truncated tail is silently lost.
                lens = torch.cat(all_lengths).float()
                q = torch.quantile(lens, torch.tensor([0.5, 0.9, 0.99]))
                trunc = float((lens > self.config.seq_len).float().mean())
                self.last_lengths = {"p50": q[0].item(), "p90": q[1].item(),
                                     "p99": q[2].item(), "max": lens.max().item(),
                                     "truncated_frac": trunc}
                print(f"[mdlm] tokens/patient p50={q[0]:.0f} p90={q[1]:.0f} "
                      f"p99={q[2]:.0f} max={lens.max():.0f}  seq_len="
                      f"{self.config.seq_len}  truncated={trunc:.2%}")

            n_b = max(1, n_b)
            self.last_irm = {"risk": risk_sum / n_b, "penalty": pen_sum / n_b,
                             "rho": rho}
            self.last_inv = (inv_stats.report() if inv_kind != "none"
                             else None)
            self.last_xm = ({"k": xm_k, "spread": xm_spread / max(1, xm_n),
                             "win_entropy": xm_ent / max(1, xm_n)}
                            if xm_k > 1 else None)
            if self.last_xm is not None:
                print(f"  xm K={xm_k}  spread={self.last_xm['spread']:.3e}  "
                      f"win_entropy={self.last_xm['win_entropy']:.3f}")
            if on_epoch_end is not None:
                if on_epoch_end(epoch, loss_sum / n_b) is False:
                    break
            if val_dataset is not None:
                cur = self.eval_loss(val_dataset, device)
                print(f"Epoch {epoch} Validation NELBO: {cur:.6f}")
                if cur < best_val:
                    best_val = cur
                    os.makedirs(self.save_dir, exist_ok=True)
                    torch.save({"model": self.halo_model.state_dict(),
                                "epoch": epoch},
                               os.path.join(self.save_dir, "mdlm_model"))

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------
    def generate(self, num_samples: int, random_sampling: bool = True,
                 device=None, temperature: float = 1.0,
                 steps: Optional[int] = None) -> List[Dict]:
        """Generate synthetic patients by ancestral masked-diffusion sampling.

        From all ``[MASK]`` at ``t=1`` down to ``t=0`` in ``steps`` equal steps.
        Going from ``t`` to ``s``, each still-masked position is revealed with
        probability ``(t - s) / t`` and takes a token drawn from the denoiser;
        revealed positions never change. The last step reveals everything.

        Args:
            num_samples: Patients to generate.
            random_sampling: ``True`` samples each token; ``False`` takes the
                argmax (which, as with HALO's rounding, cannot emit rare codes).
            device: Torch device; CUDA when available by default.
            temperature: Divides the logits. ``1.0`` is the trained model.
            steps: Denoising steps; defaults to ``config.sampling_steps``.

        Returns:
            ``[{"patient_id": "synthetic_i", "visits": [[code, ...], ...]}]``,
            the same format as :meth:`HALO.generate`.
        """
        device = self._resolve_device(device)
        self.to(device)
        cfg = self.config
        steps = int(steps or cfg.sampling_steps)
        idx_to_code = {v: k for k, v in self.visits_processor.code_vocab.items()}
        self.halo_model.eval()
        out: List[Dict] = []
        stats = {"empty_patients": 0, "dup_codes": 0, "tokens_after_pad": 0,
                 "codes": 0, "visits": 0}
        ts = torch.linspace(1.0, 0.0, steps + 1, device=device)
        with torch.no_grad():
            pbar = tqdm(total=num_samples, desc="Generating patients")
            while len(out) < num_samples:
                bs = min(256, num_samples - len(out))
                x = torch.full((bs, cfg.seq_len), cfg.mask_id, dtype=torch.long,
                               device=device)
                z = self._draw_z(bs)    # one phenotype per patient, held fixed
                for i in range(steps):
                    is_masked = x == cfg.mask_id
                    if not is_masked.any():
                        break
                    logits = self.halo_model(x, z=z).double() / temperature
                    if random_sampling:
                        # float64 Gumbel: in float32 the noise is truncated and
                        # sampling runs measurably colder than temperature 1
                        # (noted by the MDLM authors).
                        g = -torch.log(-torch.log(
                            torch.rand_like(logits).clamp_min(1e-300)))
                        x0 = (logits + g).argmax(-1)
                    else:
                        x0 = logits.argmax(-1)
                    t, s = ts[i], ts[i + 1]
                    reveal = is_masked & (torch.rand(x.shape, device=device)
                                          < (t - s) / t)
                    x = torch.where(reveal, x0, x)
                for row in x.cpu().tolist():
                    out.append(self._decode(row, idx_to_code, len(out), stats))
                pbar.update(bs)
            pbar.close()
        self.last_generate_stats = stats
        print(f"[mdlm] generated {len(out)}: {stats['visits']} visits, "
              f"{stats['codes']} codes, {stats['empty_patients']} empty "
              f"patients, {stats['dup_codes']} duplicate codes dropped, "
              f"{stats['tokens_after_pad']} tokens after first [PAD] ignored")
        return out

    def _decode(self, row: List[int], idx_to_code: Dict[int, str], i: int,
                stats: Dict[str, int]) -> Dict:
        """Token ids -> ``{"patient_id", "visits"}``; split on SEP, stop at PAD."""
        cfg = self.config
        visits, cur, seen = [], [], set()
        end = len(row)
        for j, tok in enumerate(row):
            if tok == cfg.pad_id:
                end = j
                break
            if tok == cfg.sep_id:
                if cur:
                    visits.append(cur)
                cur, seen = [], set()
            elif tok in seen:
                stats["dup_codes"] += 1
            else:
                code = idx_to_code.get(tok)
                if code not in (None, "<pad>", "<unk>"):
                    cur.append(code)
                    seen.add(tok)
        if cur:
            visits.append(cur)
        stats["tokens_after_pad"] += sum(1 for t in row[end:] if t != cfg.pad_id)
        stats["empty_patients"] += int(not visits)
        stats["visits"] += len(visits)
        stats["codes"] += sum(len(v) for v in visits)
        return {"patient_id": f"synthetic_{i}", "visits": visits}
