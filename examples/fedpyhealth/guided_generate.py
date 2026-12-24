"""Classifier-guided conditional generation from a shared MDLM, one pool per hospital.

A shared generator (FedAvg, FedProx, centralized) is steered toward each hospital at
sampling time by a small logistic regression trained on that hospital's own real
training patients. The generator itself is never changed; the guide never leaves the
hospital. Two kinds of guide:

* ``--mode task`` -- one guide per (hospital, task): P(task code | the other codes),
  fit on the hospital's own patients. Cases are inpainted with a task code (as in
  cond_generate.py) and their other codes are pushed toward what predicts the diagnosis
  at that hospital. Non-cases are ordinary unguided samples. (hospital, task) pairs with
  fewer than ``--min-pos`` positive training patients get no guide (plain inpainting).
* ``--mode hospital`` -- one guide per hospital ("discriminator guidance"): the
  hospital's real patients vs the generator's own unguided samples. Its logit estimates
  log p_hospital(x) / p_generator(x), so guiding with it pulls every sample (cases and
  non-cases, every task) toward the hospital. ``--pairs N`` adds the hospital's N most
  frequent code pairs as features, so the guide can steer co-occurrence, not only
  single-code rates.

How the guide enters sampling. Both guides are linear in a bag of codes,
``score = b + sum_c w_c x_c + sum_{u<v} W_uv x_u x_v``, so the change in score from
adding code v to the codes revealed so far is exactly ``w_v + sum_u W_uv x_u``: a
table lookup, no extra model calls. At each denoising step every still-masked
position's distribution over codes is tilted by ``gamma * bonus(v)``:

* task guide (a classifier): ``bonus(v) = log sigmoid(s + d_v) - log sigmoid(s)``,
  the gain in log P(case | codes) -- gamma = 1 is model x classifier (Bayes);
* hospital guide (a density ratio): ``bonus(v) = d_v`` -- gamma = 1 is
  model x ratio, i.e. the hospital's distribution if the ratio were exact.

``--keep-length 1`` (default) applies the tilt only WITHIN the code tokens and keeps the
model's own probability of [SEP]/[PAD] at each position, so guidance cannot make
records longer by piling on positively weighted codes (it only changes WHICH codes).

gamma = 0 is the control: per-hospital pools from the shared model with each
hospital's own anchors and no guidance.

``--sampler svdd`` swaps the exact tilt for SVDD / Best-of-M (soft value-based decoding):
at each step every record proposes ``--svdd-m`` candidate unmaskings, each candidate's
predicted clean record x0-hat (the proposal's full draw of every masked slot) is scored
with the same guide (``reward``: the ratio guide's logit, or the task guide's log P(case)),
and one candidate is kept with probability ~ exp(reward / alpha). alpha 0 keeps the best,
alpha inf picks at random and is the control. Unlike the tilt, a choice is judged by the
whole record it leads to (lookahead), and the reward need not be additive; it costs about
m x the plain sampler. Outputs are named ``<tag>_a<alpha>_s<seed>_save``.

Writes, for each gamma, ``<out-root>/<tag>_g<gamma>_s<seed>_save/cond/<task>/synthetic.json``
(per-hospital layout, ``shared_generator`` false) and ``.../cond/cond_log.json`` with the
guides' fit statistics and per-hospital sanity counts. Aggregates only; no patient rows
are logged.

Usage:
    python guided_generate.py --base-dir _outputs/s8r_fedavg_s0_save --run-name s8r_fedavg_s0 \\
        --cohort-cache <spec8 cache> --tasks <tasks_spec8.json> --mode task \\
        --gammas 0,0.5,1,2,4 --tag s8r_gtask --seed 0 --out-root _outputs
"""
import argparse
import json
import os
import random
import re
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy import sparse
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import roc_auc_score

from cond_generate import anchors, tokenize
from generate import GLOBAL_CKPT, SINGLE_MODEL, build_generator, load_run_config, load_weights, write_synthetic
from utils.cohort import load_fold, load_manifest, read_trajectories


# ----------------------------------------------------------------------------- guide
class Guide:
    """A bag-of-codes logistic regression used as a sampling-time guide.

    Args:
        w: (K,) weights over the full token vocabulary (0 for non-code tokens).
        W: optional (K, K) symmetric pair weights with zero diagonal, or None.
        b: intercept.
        kind: ``"class"`` (bonus = gain in log P(y=1)) or ``"ratio"`` (bonus = gain in logit).
    """

    def __init__(self, w, W, b, kind, device, w_len=0.0, len_mask=None):
        self.w = torch.as_tensor(w, dtype=torch.float64, device=device)
        # weight on the record's number of (feature) codes, so the guide knows how long the
        # hospital's real records are; without it a whole-record reward (SVDD) favours padding.
        self.w_len = float(w_len)
        self.len_mask = None if len_mask is None else torch.as_tensor(len_mask, dtype=torch.float64, device=device)
        self.W = None if W is None else torch.as_tensor(W, dtype=torch.float64, device=device)
        self.b = float(b)
        self.kind = kind

    def score(self, present):
        """Logit for each row of ``present`` (B, K) in {0, 1}."""
        s = self.b + present @ self.w
        if self.w_len and self.len_mask is not None:
            s = s + self.w_len * (present @ self.len_mask)
        if self.W is not None:
            s = s + 0.5 * ((present @ self.W) * present).sum(1)
        return s

    def delta(self, present):
        """(B, K): change in logit from adding each token; 0 where already present."""
        d = self.w.unsqueeze(0).expand_as(present).clone()
        if self.w_len and self.len_mask is not None:
            d = d + self.w_len * self.len_mask.unsqueeze(0)
        if self.W is not None:
            d = d + present @ self.W
        return d * (1 - present)

    def reward(self, present):
        """Per-record reward for SVDD: the logit (ratio guide) or log P(y=1) (class guide)."""
        sc = self.score(present)
        return sc if self.kind == "ratio" else F.logsigmoid(sc)

    def bonus(self, present):
        d = self.delta(present)
        if self.kind == "ratio":
            return d
        s = self.score(present).unsqueeze(1)
        return (F.logsigmoid(s + d) - F.logsigmoid(s)) * (1 - present)


def design(rows, K, pairs=None):
    """Sparse design matrix: one column per token id (K), plus one per pair if given."""
    r, c = [], []
    for i, ids in enumerate(rows):
        r += [i] * len(ids); c += list(ids)
    X = sparse.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(rows), K))
    if pairs:
        pr, pc = [], []
        for i, ids in enumerate(rows):
            s = set(ids)
            for j, (u, v) in enumerate(pairs):
                if u in s and v in s:
                    pr.append(i); pc.append(j)
        X = sparse.hstack([X, sparse.csr_matrix((np.ones(len(pr)), (pr, pc)), shape=(len(rows), len(pairs)))]).tocsr()
    return X


def fit_guide(rows, y, K, code_mask, kind, device, pairs=None, drop=(), Cs=(0.01, 0.1, 1.0), length=True):
    """L2 logistic regression (C by 3-fold CV log loss, balanced classes) -> Guide + stats.

    length: add the record's number of feature codes as one more feature (``Guide.w_len``)."""
    X = design(rows, K, pairs)
    keep = np.zeros(X.shape[1], bool); keep[:K] = code_mask; keep[K:] = True
    for t in drop:
        keep[t] = False
    X = X[:, np.flatnonzero(keep)]
    len_mask = keep[:K].astype(float)
    if length:
        X = sparse.hstack([X, sparse.csr_matrix(X[:, :int(keep[:K].sum())].sum(1))]).tocsr()
    y = np.asarray(y)
    folds = int(min(3, y.sum(), (1 - y).sum()))
    if folds >= 2:
        clf = LogisticRegressionCV(Cs=list(Cs), cv=folds, scoring="neg_log_loss", class_weight="balanced",
                                   max_iter=3000).fit(X, y)
        C = float(np.ravel(clf.C_)[0])
    else:
        C = Cs[0]
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000).fit(X, y)
    raw = clf.coef_[0]
    w_len = float(raw[-1]) if length else 0.0
    if length:
        raw = raw[:-1]
    coef = np.zeros(len(keep)); coef[np.flatnonzero(keep)] = raw
    w = coef[:K]
    W = None
    if pairs:
        W = np.zeros((K, K))
        for j, (u, v) in enumerate(pairs):
            W[u, v] = W[v, u] = coef[K + j]
    auc = float(roc_auc_score(y, clf.decision_function(X)))
    return Guide(w, W, clf.intercept_[0], kind, device, w_len, len_mask), {
        "n": int(len(y)), "pos": int(y.sum()), "C": C, "train_auc": round(auc, 4), "w_len": round(w_len, 4)}


# --------------------------------------------------------------------------- sampler
@torch.no_grad()
def sample(model, batch, device, guide=None, steer=None, anchor=None):
    """One batch of ancestral MDLM samples, optionally inpainted and steered.

    steer: None (plain), {"kind": "tilt", "gamma", "keep_length"} (exact per-token tilt), or
        {"kind": "svdd", "m", "alpha"} -- SVDD / Best-of-M: at every step propose m candidate
        unmaskings per record, score each candidate's predicted clean record x0-hat (the
        proposal's own full sample of every masked slot, i.e. one draw from p(x0 | x_t) that
        agrees with the candidate) with ``guide.reward``, and keep one candidate with
        probability proportional to exp(reward / alpha); alpha 0 keeps the best, alpha inf
        picks at random (= plain sampling).
    anchor: (tok, pos) LongTensors (batch,) to fix before sampling, or None.
    Returns token rows (batch, L) on CPU.
    """
    steer = steer or {}
    kind = steer.get("kind")
    if kind == "svdd" and guide is not None and steer["alpha"] != float("inf"):
        return _sample_svdd(model, batch, device, guide, steer["m"], steer["alpha"], anchor)
    gamma = steer.get("gamma", 0.0) if kind == "tilt" else 0.0
    keep_length = steer.get("keep_length", True)
    cfg = model.config
    K = cfg.total_vocab_size
    code = torch.zeros(K, dtype=torch.bool, device=device)
    code[2:cfg.code_vocab_size] = True
    ts = torch.linspace(1.0, 0.0, cfg.sampling_steps + 1, device=device)
    x = torch.full((batch, cfg.seq_len), cfg.mask_id, dtype=torch.long, device=device)
    no_pad = None
    if anchor is not None:
        tok, pos = anchor
        x[torch.arange(batch, device=device), pos] = tok
        no_pad = torch.arange(cfg.seq_len, device=device)[None, :] < pos[:, None]
    z = model._draw_z(batch)
    guided = guide is not None and gamma != 0
    for i in range(cfg.sampling_steps):
        is_masked = x == cfg.mask_id
        if not is_masked.any():
            break
        logits = model.halo_model(x, z=z).double()
        if no_pad is not None:
            logits[..., cfg.pad_id] = logits[..., cfg.pad_id].masked_fill(no_pad, float("-inf"))
        if guided:
            present = torch.zeros(batch, K, dtype=torch.float64, device=device)
            present.scatter_(1, x, 1.0)
            present[:, ~code] = 0.0
            bon = guide.bonus(present)                                  # (B, K)
            lp = torch.log_softmax(logits, -1)
            if keep_length:
                lc = lp[..., code]
                tot = torch.logsumexp(lc, -1, keepdim=True)
                g = lc + gamma * bon[:, None, code]
                g = g - torch.logsumexp(g, -1, keepdim=True) + tot
                lp = lp.clone()
                lp[..., code] = g
            else:
                lp = lp + gamma * bon[:, None, :]
            logits = lp
        gum = -torch.log(-torch.log(torch.rand_like(logits).clamp_min(1e-300)))
        x0 = (logits + gum).argmax(-1)
        t, s = ts[i], ts[i + 1]
        reveal = is_masked & (torch.rand(x.shape, device=device) < (t - s) / t)
        x = torch.where(reveal, x0, x)
    return x.cpu()


@torch.no_grad()
def _sample_svdd(model, batch, device, guide, m, alpha, anchor=None):
    """SVDD / Best-of-M ancestral sampling (see ``sample``). Costs about m x a plain forward per step."""
    cfg = model.config
    K, L = cfg.total_vocab_size, cfg.seq_len
    code = torch.zeros(K, dtype=torch.bool, device=device)
    code[2:cfg.code_vocab_size] = True
    ts = torch.linspace(1.0, 0.0, cfg.sampling_steps + 1, device=device)
    x = torch.full((batch, L), cfg.mask_id, dtype=torch.long, device=device)
    no_pad = None
    if anchor is not None:
        tok, pos = anchor
        x[torch.arange(batch, device=device), pos] = tok
        no_pad = torch.arange(L, device=device)[None, :] < pos[:, None]
    z = model._draw_z(batch)
    rows = torch.arange(batch, device=device)
    for i in range(cfg.sampling_steps):
        is_masked = x == cfg.mask_id
        if not is_masked.any():
            break
        logits = model.halo_model(x, z=z).double()
        if no_pad is not None:
            logits[..., cfg.pad_id] = logits[..., cfg.pad_id].masked_fill(no_pad, float("-inf"))
        lg = logits.repeat_interleave(m, 0)                                  # (B*m, L, K)
        gum = -torch.log(-torch.log(torch.rand_like(lg).clamp_min(1e-300)))
        x0 = (lg + gum).argmax(-1)                                           # full draw per candidate
        xr, mr = x.repeat_interleave(m, 0), is_masked.repeat_interleave(m, 0)
        t, s = ts[i], ts[i + 1]
        reveal = mr & (torch.rand(xr.shape, device=device) < (t - s) / t)
        xs = torch.where(reveal, x0, xr)                                     # candidate next states
        xhat = torch.where(mr, x0, xr)                                       # their predicted clean records
        present = torch.zeros(batch * m, K, dtype=torch.float64, device=device)
        present.scatter_(1, xhat, 1.0)
        present[:, ~code] = 0.0
        r = guide.reward(present).view(batch, m)
        if alpha == 0:
            pick = r.argmax(1)
        else:
            pick = torch.multinomial(torch.softmax(r / alpha, 1).float(), 1).squeeze(1)
        x = xs.view(batch, m, L)[rows, pick]
    return x.cpu()


def decode_rows(model, rows, idx_to_code, stats, start=0):
    return [model._decode(r, idx_to_code, start + i, stats) for i, r in enumerate(rows.tolist())]


def gen_uncond(model, n, device, guide, steer, idx_to_code, stats, batch=256):
    out = []
    while len(out) < n:
        b = min(batch, n - len(out))
        out += decode_rows(model, sample(model, b, device, guide, steer, None), idx_to_code, stats, len(out))
    return out


def gen_cases(model, pairs, n, device, rx, guide, steer, idx_to_code, stats, batch=256, max_tries=40):
    out, tries = [], 0
    while len(out) < n and tries < max_tries:
        tries += 1
        draw = [random.choice(pairs) for _ in range(batch)]
        anc = (torch.tensor([d[0] for d in draw], device=device), torch.tensor([d[1] for d in draw], device=device))
        for p in decode_rows(model, sample(model, batch, device, guide, steer, anc), idx_to_code, stats, len(out)):
            codes = [c for v in p["visits"] for c in v]
            if any(rx.match(c) for c in codes) and any(not rx.match(c) for c in codes):
                out.append(p)
                if len(out) >= n:
                    break
    return out, tries * batch


def codes_pp(pts):
    return round(float(np.mean([sum(len(v) for v in p["visits"]) for p in pts])), 3) if pts else None


# ------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base-dir", required=True, help="save dir of a SHARED generator run")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--cohort-cache", required=True)
    ap.add_argument("--tasks", required=True, help="tasks_spec8.json (task -> regex)")
    ap.add_argument("--mode", choices=["task", "hospital"], required=True)
    ap.add_argument("--sampler", choices=["tilt", "svdd"], default="tilt",
                    help="tilt: exact per-token tilt (gammas); svdd: Best-of-M with lookahead (alphas)")
    ap.add_argument("--gammas", default="0,0.5,1,2,4", help="tilt strengths; 0 = control")
    ap.add_argument("--svdd-m", type=int, default=4, help="svdd: candidates per step")
    ap.add_argument("--alphas", default="inf,1,0.25,0",
                    help="svdd temperatures: keep a candidate w.p. ~ exp(reward/alpha); 0 = best, inf = control")
    ap.add_argument("--pairs", type=int, default=0, help="hospital mode: top-N code pairs as guide features")
    ap.add_argument("--min-pair-count", type=int, default=5)
    ap.add_argument("--min-pos", type=int, default=20, help="task mode: min positive train patients for a guide")
    ap.add_argument("--n-disc-synth", type=int, default=5000, help="hospital mode: generator samples as negatives")
    ap.add_argument("--keep-length", type=int, default=1)
    ap.add_argument("--tag", required=True, help="output name prefix, e.g. s8r_gtask")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--only-tasks", default="")
    ap.add_argument("--only-hospitals", default="")
    ap.add_argument("--cases", type=int, default=500)
    ap.add_argument("--noncases", type=int, default=600)
    ap.add_argument("--uncond", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0, help="sampling seed; also names the output")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if a.sampler == "tilt":
        settings = [(f"g{float(g):g}", {"kind": "tilt", "gamma": float(g), "keep_length": bool(a.keep_length)}, float(g) != 0)
                    for g in a.gammas.split(",")]
    else:
        settings = [(f"a{float(x):g}", {"kind": "svdd", "m": a.svdd_m, "alpha": float(x)}, float(x) != float("inf"))
                    for x in a.alphas.split(",")]

    tasks = {k: v for k, v in json.load(open(a.tasks)).items() if not k.startswith("_")}
    if a.only_tasks:
        tasks = {k: tasks[k] for k in a.only_tasks.split(",")}
    cfg = load_run_config(a.base_dir, a.run_name)
    if cfg["regime"] not in SINGLE_MODEL:
        raise SystemExit(f"guided generation steers ONE shared model; regime {cfg['regime']} is per-hospital")
    hospitals = [str(h) for h in load_manifest(a.cohort_cache)["hospitals"]]
    if a.only_hospitals:
        hospitals = a.only_hospitals.split(",")
    train = read_trajectories(a.cohort_cache, "train")
    pooled_pts = [v for h in train for v in train[h].values()]

    model = build_generator(cfg, load_fold(a.cohort_cache, "train"), a.base_dir)
    load_weights(model, os.path.join(a.base_dir, GLOBAL_CKPT[cfg["regime"]]), None)
    model.to(a.device)
    model.halo_model.eval()
    mc = model.config
    K, L = mc.total_vocab_size, mc.seq_len
    vocab = model.visits_processor.code_vocab
    idx_to_code = {v: k for k, v in vocab.items()}
    code_mask = np.zeros(K, bool); code_mask[2:mc.code_vocab_size] = True
    bag = lambda visits: sorted({t for t in tokenize(visits, vocab, L) if t >= 2})
    task_ids = {t: {i for c, i in vocab.items() if re.match(p, str(c))} for t, p in tasks.items()}

    t0 = time.time()
    stats0 = {"empty_patients": 0, "dup_codes": 0, "tokens_after_pad": 0, "codes": 0, "visits": 0}
    base = gen_uncond(model, max(a.uncond, a.n_disc_synth if a.mode == "hospital" else 0), a.device,
                      None, None, idx_to_code, stats0)
    base_rows = [bag(p["visits"]) for p in base]
    print(f"[guide] {len(base)} unguided base samples ({codes_pp(base)} codes/patient) in {time.time() - t0:.0f}s", flush=True)

    res = {lab: {t: {} for t in tasks} for lab, _, _ in settings}
    log = {"args": vars(a), "regime": cfg["regime"], "base_codes_pp": codes_pp(base), "hospitals": {}}
    for h in hospitals:
        th = time.time()
        own = list(train[h].values())
        own_rows = [bag(v) for v in own]
        hl = log["hospitals"][h] = {"n_train": len(own), "guides": {}, "gen": {}}
        guides = {}
        if a.mode == "hospital":
            pairs = None
            if a.pairs:
                cnt = {}
                for r in own_rows:
                    for i in range(len(r)):
                        for j in range(i + 1, len(r)):
                            cnt[(r[i], r[j])] = cnt.get((r[i], r[j]), 0) + 1
                pairs = [p for p, c in sorted(cnt.items(), key=lambda kv: -kv[1]) if c >= a.min_pair_count][:a.pairs]
            neg = base_rows[:a.n_disc_synth]
            g, st = fit_guide(own_rows + neg, [1] * len(own_rows) + [0] * len(neg), K, code_mask, "ratio",
                              a.device, pairs=pairs)
            st["pairs"] = len(pairs or [])
            guides["*"] = g; hl["guides"]["*"] = st
            print(f"[guide] h{h} hospital guide: {st}", flush=True)
        else:
            for t in tasks:
                y = [int(bool(set(r) & task_ids[t])) for r in own_rows]
                if sum(y) < a.min_pos or len(y) - sum(y) < a.min_pos:
                    hl["guides"][t] = {"pos": int(sum(y)), "skipped": True}
                    continue
                g, st = fit_guide(own_rows, y, K, code_mask, "class", a.device, drop=task_ids[t])
                guides[t] = g; hl["guides"][t] = st
            print(f"[guide] h{h} task guides for {len(guides)}/{len(tasks)} tasks", flush=True)

        for lab, steer, active in settings:
            ts0 = time.time()
            stats = {"empty_patients": 0, "dup_codes": 0, "tokens_after_pad": 0, "codes": 0, "visits": 0}
            if a.mode == "hospital" and active:
                non_pool = gen_uncond(model, a.uncond, a.device, guides["*"], steer, idx_to_code, stats)
            else:
                non_pool = base
            gl = hl["gen"][lab] = {"noncase_pool_codes_pp": codes_pp(non_pool), "tasks": {}}
            for t, pat in tasks.items():
                rx = re.compile(pat)
                pairs, src = anchors(own, rx, vocab, L, random), "own"
                if not pairs:
                    pairs, src = anchors(pooled_pts, rx, vocab, L, random), "pooled"
                guide = guides.get("*") if a.mode == "hospital" else guides.get(t)
                cases, drawn = gen_cases(model, pairs, a.cases, a.device, rx, guide, steer if active else None,
                                         idx_to_code, stats) if pairs else ([], 0)
                non = []
                for p in non_pool:
                    codes = [c for v in p["visits"] for c in v]
                    if codes and not any(rx.match(c) for c in codes):
                        non.append(p)
                        if len(non) >= a.noncases:
                            break
                res[lab][t][h] = cases + non
                gl["tasks"][t] = {"cases": len(cases), "drawn": drawn, "noncases": len(non), "anchor_source": src,
                                  "guided": guide is not None and active, "case_codes_pp": codes_pp(cases)}
            gl["sampler_stats"] = stats
            gl["seconds"] = round(time.time() - ts0, 1)
            print(f"[guide] h{h} {lab}: {gl['seconds']:.0f}s, case codes/pt "
                  f"{np.mean([v['case_codes_pp'] or 0 for v in gl['tasks'].values()]):.2f}, "
                  f"min cases {min(v['cases'] for v in gl['tasks'].values())}", flush=True)
        print(f"[guide] h{h} done in {time.time() - th:.0f}s", flush=True)

    for lab, steer, _ in settings:
        d0 = os.path.join(a.out_root, f"{a.tag}_{lab}_s{a.seed}_save")
        for t in tasks:
            d = os.path.join(d0, "cond", t)
            os.makedirs(d, exist_ok=True)
            write_synthetic(d, [], {h: res[lab][t][h] for h in hospitals}, shared_generator=False)
        with open(os.path.join(d0, "cond", "cond_log.json"), "w") as fh:
            json.dump({**log, "setting": lab, "steer": steer}, fh, indent=1, default=str)
        print(f"[guide] wrote {d0}/cond ({len(tasks)} tasks)", flush=True)
    print(f"[guide] total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
