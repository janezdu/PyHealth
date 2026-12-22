"""Conditional generation by inpainting: for each task, sample patients who HAVE the
task's disease from an MDLM generator, plus ordinary patients who do not.

MDLM generates by starting from an all-[MASK] sequence and revealing tokens. To condition
on a disease, one of the task's codes is written into the sequence before sampling and
never re-masked; the denoiser fills in everything else around it. This is the model's own
estimate of p(rest of patient | code), the quantity the task bench needs (it masks the
task's codes and classifies on the rest).

Where the code goes: codes are stored visit by visit in vocabulary order, then [SEP],
then [PAD] to the end, so a code's position carries meaning. Each case draws a
(code, position) pair from the generator's own training patients who have the task (one
per patient) --
the hospital's own train split for per-hospital generators, the pooled train split for
shared ones (falling back to pooled when a hospital has no such patient). [PAD] is
forbidden before the fixed position, since padding only ever follows the last code.

Non-cases: ordinary samples with no task code (rejection, exact and cheap).

Writes <save-dir>/cond/<task>/synthetic.json in the usual layout, per hospital:
the first --cases usable cases (at least one non-task code, as the bench needs), then
--noncases usable non-cases. With 500 + 500 the bench (FIXED=500) takes all of them.

Usage:
    python cond_generate.py --save-dir _outputs/s8_tft_fedavg_tgt_save \\
        --run-name s8_tft_fedavg_tgt --cohort-cache <spec8 cache> --tasks <tasks_spec8.json>
Reads only checkpoints; never touches the run's own synthetic.json.
"""
import argparse
import json
import os
import random
import re
import time

import torch

from generate import (GLOBAL_CKPT, PER_HOSPITAL_CKPT, SINGLE_MODEL, build_generator,
                      load_run_config, load_weights, write_synthetic)
from utils.cohort import load_fold, load_manifest, read_trajectories


def tokenize(visits, vocab, L):
    """Code strings -> token ids exactly as MDLM._tokenize lays them out."""
    out = []
    vis = [sorted({vocab[c] for c in v if c in vocab and vocab[c] >= 2}) for v in visits]
    vis = [v for v in vis if v]
    for i, v in enumerate(vis):
        out.extend(v)
        if i < len(vis) - 1:
            out.append(-1)                     # SEP placeholder
    return out[:L]


def anchors(patients, rx, vocab, L, rng):
    """One (token id, position) per patient with the task: a uniformly chosen occurrence
    of a task code in its token row. One per patient, so long patients with the code at
    every visit are not over-represented (that biased cases toward long records)."""
    is_task = {i for c, i in vocab.items() if rx.match(str(c))}
    pairs = []
    for visits in patients:
        occ = [(tok, pos) for pos, tok in enumerate(tokenize(visits, vocab, L)) if tok in is_task]
        if occ:
            pairs.append(rng.choice(occ))
    return pairs


@torch.no_grad()
def inpaint(model, pairs, n, device, rx, batch=256, max_tries=40):
    """Sample until n usable cases, each with one (code, pos) drawn from pairs fixed."""
    cfg = model.config
    idx_to_code = {v: k for k, v in model.visits_processor.code_vocab.items()}
    stats = {"empty_patients": 0, "dup_codes": 0, "tokens_after_pad": 0, "codes": 0, "visits": 0}
    ts = torch.linspace(1.0, 0.0, cfg.sampling_steps + 1, device=device)
    out, tries = [], 0
    while len(out) < n and tries < max_tries:
        tries += 1
        draw = [random.choice(pairs) for _ in range(batch)]
        tok = torch.tensor([d[0] for d in draw], device=device)
        pos = torch.tensor([d[1] for d in draw], device=device)
        x = torch.full((batch, cfg.seq_len), cfg.mask_id, dtype=torch.long, device=device)
        x[torch.arange(batch, device=device), pos] = tok
        no_pad = torch.arange(cfg.seq_len, device=device)[None, :] < pos[:, None]   # (B, L)
        z = model._draw_z(batch)
        for i in range(cfg.sampling_steps):
            is_masked = x == cfg.mask_id
            if not is_masked.any():
                break
            logits = model.halo_model(x, z=z).double()
            logits[..., cfg.pad_id] = logits[..., cfg.pad_id].masked_fill(no_pad, float("-inf"))
            g = -torch.log(-torch.log(torch.rand_like(logits).clamp_min(1e-300)))
            x0 = (logits + g).argmax(-1)
            t, s = ts[i], ts[i + 1]
            reveal = is_masked & (torch.rand(x.shape, device=device) < (t - s) / t)
            x = torch.where(reveal, x0, x)
        for row in x.cpu().tolist():
            p = model._decode(row, idx_to_code, len(out), stats)
            codes = [c for v in p["visits"] for c in v]
            if any(rx.match(c) for c in codes) and any(not rx.match(c) for c in codes):
                out.append(p)
                if len(out) >= n:
                    break
    return out, tries * batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save-dir", required=True)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--cohort-cache", required=True)
    ap.add_argument("--tasks", required=True, help="tasks_spec8.json (task -> regex)")
    ap.add_argument("--only-tasks", default="", help="comma list; default all")
    ap.add_argument("--only-hospitals", default="", help="comma list; default all")
    ap.add_argument("--cases", type=int, default=500)
    ap.add_argument("--noncases", type=int, default=600)
    ap.add_argument("--uncond", type=int, default=3000, help="ordinary samples per generator for non-cases")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed)

    tasks = {k: v for k, v in json.load(open(a.tasks)).items() if not k.startswith("_")}
    if a.only_tasks:
        tasks = {k: tasks[k] for k in a.only_tasks.split(",")}
    cfg = load_run_config(a.save_dir, a.run_name)
    regime = cfg["regime"]
    shared = regime in SINGLE_MODEL
    hospitals = [str(h) for h in load_manifest(a.cohort_cache)["hospitals"]]
    gens = ["*"] if shared else (a.only_hospitals.split(",") if a.only_hospitals else hospitals)
    sample_dataset = load_fold(a.cohort_cache, "train")
    train = read_trajectories(a.cohort_cache, "train")
    pooled_pts = [v for h in hospitals for v in train[h].values()]

    res = {t: {} for t in tasks}
    log = {}
    for g in gens:
        model = build_generator(cfg, sample_dataset, a.save_dir)
        ck = GLOBAL_CKPT[regime] if shared else PER_HOSPITAL_CKPT[regime].format(hid=g)
        load_weights(model, os.path.join(a.save_dir, ck), None)
        model.to(a.device)
        vocab = model.visits_processor.code_vocab
        L = model.config.seq_len
        t0 = time.time()
        base = model.generate(num_samples=a.uncond, device=a.device)
        own_pts = pooled_pts if shared else list(train[g].values())
        for t, pat in tasks.items():
            rx = re.compile(pat)
            pairs = anchors(own_pts, rx, vocab, L, random)
            src = "own"
            if not pairs:
                pairs, src = anchors(pooled_pts, rx, vocab, L, random), "pooled"
            cases, drawn = inpaint(model, pairs, a.cases, a.device, rx) if pairs else ([], 0)
            non = []
            for p in base:
                codes = [c for v in p["visits"] for c in v]
                if codes and not any(rx.match(c) for c in codes):
                    non.append(p)
                    if len(non) >= a.noncases:
                        break
            res[t][g] = cases + non
            log.setdefault(g, {})[t] = {"cases": len(cases), "drawn": drawn, "noncases": len(non),
                                        "anchor_source": src, "anchors": len(pairs)}
            print(f"[cond] gen {g} {t}: {len(cases)} cases from {drawn} draws "
                  f"({src} anchors: {len(pairs)}), {len(non)} non-cases", flush=True)
        print(f"[cond] gen {g} done in {time.time() - t0:.0f}s", flush=True)
        del model
        torch.cuda.empty_cache()

    for t in tasks:
        d = os.path.join(a.save_dir, "cond", t)
        os.makedirs(d, exist_ok=True)
        per_h = {h: res[t]["*"] for h in hospitals} if shared else res[t]
        write_synthetic(d, [], per_h, shared_generator=shared)
    with open(os.path.join(a.save_dir, "cond", "cond_log.json"), "w") as fh:
        json.dump({"regime": regime, "args": vars(a), "per_generator": log}, fh, indent=1)
    print(f"[cond] wrote {len(tasks)} task pools under {os.path.join(a.save_dir, 'cond')}")


if __name__ == "__main__":
    main()
