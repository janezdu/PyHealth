"""Rate tilting: sample a shared (FedAvg or centralized) MDLM generator once per hospital,
with every code's logit shifted toward that hospital's own code frequencies.

    logit'(c) = logit(c) + lambda * log(pi_h(c) / pi(c))

pi(c) is code c's share of all code tokens in the pooled training split; pi_h(c) the
same within hospital h, shrunk toward pi so a code a hospital never recorded is not
driven to zero: pi_h(c) = (n_h(c) + alpha * pi(c)) / (N_h + alpha). lambda = 0 is the
shared model; lambda = 1 is Bayes prior correction (Saerens et al. 2002; the same
adjustment as logit adjustment, Menon et al. 2021, and FedLC, Zhang et al. 2022).
Applied at every denoising step to code tokens only (not PAD / SEP / MASK).

No training: the shared model's weights are untouched. Writes synthetic.json with one
set per hospital (shared_generator = False), in the layout Test 1 / Test 2 and the task
bench read. Never point --save-dir at a run whose synthetic.json you want to keep.

Usage:
    python tilt_generate.py --save-dir _outputs/s8_tilt_l1_save --source-run s8_mdlm_fedavg \\
        --cohort-cache <cache> --lam 1.0 --alpha 500 --synth-per-hospital 40000
(--save-dir must hold the source run's fedavg_state.pt / centralized_state.pt and config.json)
"""
import argparse
import os
from collections import Counter

import pandas as pd
import torch

from generate import GLOBAL_CKPT, build_generator, load_run_config, load_weights, write_synthetic
from utils.cohort import load_fold, load_manifest


class Tilted(torch.nn.Module):
    """Wraps the denoiser and adds a fixed bias to its output logits."""

    def __init__(self, inner, bias):
        super().__init__()
        self.inner = inner
        self.register_buffer("bias", bias)

    def forward(self, *a, **kw):
        return self.inner(*a, **kw) + self.bias.to(dtype=torch.float32)


def code_counts(cache, hospitals):
    per_h = {}
    for h in hospitals:
        d = pd.read_parquet(os.path.join(cache, f"{h}.train.parquet"))
        per_h[h] = Counter(d.code.astype(str))
    return per_h


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--save-dir", required=True)
    p.add_argument("--source-run", required=True, help="run name of the shared generator (for its config)")
    p.add_argument("--cohort-cache", required=True)
    p.add_argument("--lam", type=float, required=True)
    p.add_argument("--alpha", type=float, default=500.0, help="shrinkage of pi_h toward pi, in code tokens")
    p.add_argument("--synth-per-hospital", type=int, default=40000)
    p.add_argument("--num-synth", type=int, default=1000)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()

    cfg = load_run_config(a.save_dir, a.source_run)
    regime = cfg["regime"]
    if regime not in GLOBAL_CKPT:
        raise SystemExit(f"{a.source_run} is regime {regime!r}; rate tilting needs one shared generator")
    hospitals = [str(h) for h in load_manifest(a.cohort_cache)["hospitals"]]
    sample_dataset = load_fold(a.cohort_cache, "train")
    model = build_generator(cfg, sample_dataset, a.save_dir)
    load_weights(model, os.path.join(a.save_dir, GLOBAL_CKPT[regime]), None)
    inner = model.halo_model
    vocab = model.visits_processor.code_vocab          # code string -> token id

    counts = code_counts(a.cohort_cache, hospitals)
    pooled = Counter()
    for c in counts.values():
        pooled.update(c)
    N = sum(pooled.values())
    per_hospital = {}
    for h in hospitals:
        Nh = sum(counts[h].values())
        with torch.no_grad():
            probe = inner(torch.full((1, model.config.seq_len), model.config.mask_id, dtype=torch.long,
                                     device=next(inner.parameters()).device), z=model._draw_z(1))
        bias = torch.zeros(probe.shape[-1])
        for code, idx in vocab.items():
            if idx < 2 or code not in pooled:              # <pad>, <unk>, or never seen in training
                continue
            pi = pooled[code] / N
            pih = (counts[h].get(code, 0) + a.alpha * pi) / (Nh + a.alpha)
            bias[idx] = a.lam * torch.log(torch.tensor(pih / pi))
        model.halo_model = Tilted(inner, bias)
        print(f"[tilt] hospital {h}: lambda={a.lam} alpha={a.alpha}  bias range "
              f"{bias.min():.2f} to {bias.max():.2f}", flush=True)
        per_hospital[h] = model.generate(num_samples=a.synth_per_hospital, device=a.device)
        model.halo_model = inner
    pooled_set = [p for h in hospitals for p in per_hospital[h][: max(1, a.num_synth // len(hospitals))]]
    path = write_synthetic(a.save_dir, pooled_set, per_hospital, shared_generator=False)
    print(f"\nSaved synthetic data -> {path}")


if __name__ == "__main__":
    main()
