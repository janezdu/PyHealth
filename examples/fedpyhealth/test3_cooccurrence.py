"""Test 3: co-occurrence fidelity -- does synthetic data keep which codes go together?

Test 1 scores each code's prevalence on its own, so a generator that samples
every code independently at the right rate scores perfectly there while
destroying every comorbidity. This test scores the pairs.

Per hospital, on a FIXED set of code pairs, real (``--fold``) vs synthetic:

* ``Cooc_*_Prev_{R2,Pearson,RMSE}`` -- pair prevalence (fraction of patients
  carrying both codes at least once; the same patient-level unit as Test 1).
  Pair prevalence is dominated by the two marginals, so read it next to Test 1,
  not instead of it.
* ``Cooc_*_NPMI_{Pearson,MAE}`` -- normalized PMI.
  NPMI = log(p_ab / (p_a p_b)) / -log(p_ab), in [-1, 1]; 0 is independence,
  -1 means the pair never co-occurs (assigned when p_ab = 0). It factors out
  the marginals, so it measures dependence structure that Test 1 cannot see.

Which pairs
-----------
The top ``--n-pairs`` pairs by count in the real TRAIN fold of the same scope
(pooled train, or the site's own train), each carried by >= ``--min-pair-count``
patients there. ``All`` takes them all; ``Rare`` only pairs touching a GLOBAL
rare code (pooled-rare covers ~3/4 of the codes in use, so nearly every pair
touches one and the variant would not differ from All).

Selecting on train, not on the scoring fold, matters: pairs picked because they
co-occur in a 40-500 patient held-out fold have their held-out NPMI inflated by
that same selection, and even real data then scores r ~ 0 against them. The set
is identical for every arm. A synthetic pair that never occurs in real data is
not penalised here. A site with fewer than ``--min-pairs`` qualifying pairs
reports only ``n_pairs``.

Read the generalist target (``--real-scope pooled``). On hilo8 the specialist
target (``--real-scope hospital``) is noise: most sites hold 20-65 qualifying
pairs, the Rare variant is empty almost everywhere, and a shuffled control
(marginals kept, co-occurrence destroyed) scored NPMI r = 0.69 at one site.
Pooled controls: real_val r = +0.37, independence 0, shuffled -0.1 to -0.3.

References (same pairs, same fold)
----------------------------------
* ``independence`` -- the scoring fold's exact marginals, no dependence
  (p_a*p_b, NPMI 0). The floor: an arm at or past it on NPMI_MAE has learned no
  co-occurrence. Its NPMI is constant, so its NPMI_Pearson is NaN (read as 0).
* ``real_val`` -- the real val fold scored as if it were synthetic (only with
  ``--fold test``). The ceiling a finite real sample reaches; on hilo8 pooled it
  is NPMI r ~ 0.4, because a 2,430-patient fold estimates pair dependence
  noisily. Read arms against it, not against 1.

Bootstrap: resample pairs with replacement, as Test 1 resamples codes.

    python examples/fedpyhealth/test3_cooccurrence.py --cohort-cache $CACHE \\
        --run fedavg=_outputs/<run>_save --fold test --synth-cap 8000 \\
        --real-scope pooled --n-bootstraps 200 --bootstrap-seed 0
"""
import argparse
import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse
from sklearn.metrics import r2_score

from utils.cohort import (
    DEFAULT_CACHE_DIR,
    load_manifest,
    load_synthetic,
    parse_run_specs,
    read_trajectories,
)

DEFAULT_OUT = "_outputs/results/tests/test3_cooccurrence.json"


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--cohort-cache", default=DEFAULT_CACHE_DIR)
    p.add_argument("--run", action="append", default=[], metavar="NAME=SAVE_DIR",
                   help="a finished run to score; repeat for several")
    p.add_argument("--fold", default="val", choices=["val", "test"],
                   help="real reference fold (never train)")
    p.add_argument("--real-scope", choices=["hospital", "pooled"],
                   default="pooled",
                   help="pooled (default): every site vs the same pooled fold "
                        "(generalist). hospital: each site vs its own fold "
                        "(specialist) -- too few pairs per site on hilo8 to "
                        "be more than noise; see the module docstring")
    p.add_argument("--n-pairs", type=int, default=1000,
                   help="top real TRAIN-fold pairs by count, per variant")
    p.add_argument("--min-pair-count", type=int, default=10,
                   help="train-fold patients that must carry a pair for it "
                        "to be scored")
    p.add_argument("--min-pairs", type=int, default=20,
                   help="a site/variant with fewer qualifying pairs reports "
                        "n_pairs only; a correlation over a handful of pairs "
                        "is noise")
    p.add_argument("--synth-cap", type=int, default=0,
                   help="score only the first N synthetic patients per "
                        "hospital (0 = all); hold it equal across arms")
    p.add_argument("--n-bootstraps", type=int, default=5)
    p.add_argument("--bootstrap-seed", type=int, default=0,
                   help="shared by every arm; negative leaves it unseeded")
    p.add_argument("--out", default=DEFAULT_OUT)
    return p


# --------------------------------------------------------------------------- #
# Patient x code incidence                                                     #
# --------------------------------------------------------------------------- #
def incidence(patients: Sequence[Sequence[Sequence[str]]],
              index: Dict[str, int]) -> sparse.csr_matrix:
    """Binary patient x code matrix: 1 if the patient carries the code anywhere.

    Codes outside ``index`` are dropped (they cannot form a scored pair).
    """
    rows, cols = [], []
    for i, visits in enumerate(patients):
        codes = {index[c] for v in visits for c in v if c in index}
        rows.extend([i] * len(codes))
        cols.extend(codes)
    data = np.ones(len(rows), dtype=np.float32)
    return sparse.csr_matrix((data, (rows, cols)),
                             shape=(len(patients), len(index)))


def pair_stats(x: sparse.csr_matrix) -> Tuple[np.ndarray, np.ndarray, int]:
    """(pair co-presence counts [C x C], code counts [C], n patients)."""
    co = (x.T @ x).toarray()
    return co, np.diag(co).copy(), x.shape[0]


def npmi(p_ab: np.ndarray, p_a: np.ndarray, p_b: np.ndarray) -> np.ndarray:
    """Normalized PMI; -1 where the pair never co-occurs, 1 at p_ab = 1."""
    out = np.full(p_ab.shape, -1.0)
    ok = p_ab > 0
    full = ok & (p_ab >= 1.0)
    part = ok & ~full
    out[full] = 1.0
    out[part] = (np.log(p_ab[part] / (p_a[part] * p_b[part]))
                 / -np.log(p_ab[part]))
    return out


# --------------------------------------------------------------------------- #
# Pair selection (real side only, so every arm is scored on the same pairs)    #
# --------------------------------------------------------------------------- #
def select_pairs(co: np.ndarray, n_pairs: int, min_count: int,
                 must_touch: Optional[np.ndarray] = None
                 ) -> Tuple[np.ndarray, np.ndarray]:
    """Top real pairs (i < j) by count; ties broken by index for determinism."""
    i, j = np.triu_indices(co.shape[0], k=1)
    keep = co[i, j] >= min_count
    if must_touch is not None:
        keep &= must_touch[i] | must_touch[j]
    i, j = i[keep], j[keep]
    order = np.lexsort((j, i, -co[i, j]))[:n_pairs]
    return i[order], j[order]


# --------------------------------------------------------------------------- #
# Scoring                                                                      #
# --------------------------------------------------------------------------- #
def _metrics(real_prev, syn_prev, real_npmi, syn_npmi) -> Dict[str, float]:
    def pearson(a, b):
        if a.std() < 1e-9 or b.std() < 1e-9:  # constant up to float noise
            return float("nan")
        return float(np.corrcoef(a, b)[0, 1])
    return {
        "Prev_R2": float(r2_score(real_prev, syn_prev)),
        "Prev_Pearson": pearson(real_prev, syn_prev),
        "Prev_RMSE": float(np.sqrt(np.mean((real_prev - syn_prev) ** 2))),
        "NPMI_Pearson": pearson(real_npmi, syn_npmi),
        "NPMI_MAE": float(np.mean(np.abs(real_npmi - syn_npmi))),
    }


def score_pairs(real_stats, syn_stats, pairs, n_bootstraps: int,
                rng: Optional[np.random.Generator],
                min_pairs: int = 20) -> Dict[str, List[float]]:
    """Bootstrap over pairs; returns {metric: [mean, std]} plus n_pairs."""
    i, j = pairs
    if len(i) < max(3, min_pairs):
        return {"n_pairs": [float(len(i)), 0.0]}
    (rco, rcnt, rn), (sco, scnt, sn) = real_stats, syn_stats
    r_ab, r_a, r_b = rco[i, j] / rn, rcnt[i] / rn, rcnt[j] / rn
    s_ab, s_a, s_b = sco[i, j] / sn, scnt[i] / sn, scnt[j] / sn
    r_npmi, s_npmi = npmi(r_ab, r_a, r_b), npmi(s_ab, s_a, s_b)
    draws = []
    for _ in range(max(1, n_bootstraps)):
        k = (rng.choice(len(i), len(i), replace=True) if rng is not None
             else np.random.choice(len(i), len(i), replace=True))
        draws.append(_metrics(r_ab[k], s_ab[k], r_npmi[k], s_npmi[k]))
    out = {m: [float(np.nanmean([d[m] for d in draws])),
               float(np.nanstd([d[m] for d in draws]))] for m in draws[0]}
    out["n_pairs"] = [float(len(i)), 0.0]
    return out


def independence_stats(real_stats) -> Tuple[np.ndarray, np.ndarray, int]:
    """Stats of a generator with the real marginals and no dependence."""
    _, cnt, n = real_stats
    p = cnt / n
    return np.outer(p, p) * n, cnt, n


def main(argv=None) -> None:
    args = _build_arg_parser().parse_args(argv)
    runs = parse_run_specs(args.run)
    if not runs:
        raise SystemExit("nothing to score: pass at least one --run NAME=SAVE_DIR")
    seed = None if args.bootstrap_seed < 0 else args.bootstrap_seed

    manifest = load_manifest(args.cohort_cache)
    folds = {f: read_trajectories(args.cohort_cache, f)
             for f in {"train", "val", args.fold}}
    real = folds[args.fold]
    global_rare = set(manifest["global_rare_codes"])
    codes = sorted({c for fold in folds.values() for pats in fold.values()
                    for tr in pats.values() for v in tr for c in v})
    index = {c: k for k, c in enumerate(codes)}
    is_rare = np.array([c in global_rare for c in codes])

    def stats_by_hospital(fold):
        """Pair stats per hospital, or one pooled set shared by all."""
        if args.real_scope == "pooled":
            shared = pair_stats(incidence(
                [tr for pats in fold.values() for tr in pats.values()], index))
            return {hid: shared for hid in real}
        return {hid: pair_stats(incidence(list(fold[hid].values()), index))
                for hid in real}

    ref = stats_by_hospital(real)                 # what arms are scored against
    sel = stats_by_hospital(folds["train"])       # where the pairs come from
    pairs = {}
    print(f"cohort '{manifest.get('cohort_name')}', {args.fold} fold, real "
          f"scope {args.real_scope.upper()}; {len(codes)} codes; top "
          f"{args.n_pairs} TRAIN pairs with >= {args.min_pair_count} patients "
          f"(Rare: touching one of {len(global_rare)} global-rare codes)")
    for hid in real:
        co = sel[hid][0]
        pairs[hid] = {
            "All": select_pairs(co, args.n_pairs, args.min_pair_count),
            "Rare": select_pairs(co, args.n_pairs, args.min_pair_count,
                                 must_touch=is_rare),
        }
        thin = [v for v, (i, _) in pairs[hid].items() if len(i) < args.min_pairs]
        print(f"  {hid}: {sel[hid][2]} train / {ref[hid][2]} {args.fold} "
              f"patients, {len(pairs[hid]['All'][0])} pairs, "
              f"{len(pairs[hid]['Rare'][0])} rare pairs"
              + (f"  (too few for {', '.join(thin)}: n_pairs only)" if thin else ""))

    def score_hospital(hid, syn_stats):
        rng = np.random.default_rng(seed) if seed is not None else None
        out = {}
        for variant, pr in pairs[hid].items():
            for m, v in score_pairs(ref[hid], syn_stats, pr, args.n_bootstraps,
                                    rng, args.min_pairs).items():
                out[f"Cooc_{variant}_{m}"] = v
        return out

    independence = {hid: score_hospital(hid, independence_stats(ref[hid]))
                    for hid in real}
    real_val = None
    if args.fold == "test":
        val = stats_by_hospital(folds["val"])
        real_val = {hid: score_hospital(hid, val[hid]) for hid in real}

    results = {}
    for name, save_dir in runs.items():
        print(f"\n=== {name}  ({save_dir})", flush=True)
        synth = load_synthetic(save_dir)
        results[name] = {}
        for hid in real:
            pats = synth.get(hid)
            if not pats:
                print(f"  [{hid}] no synthetic patients; skipped")
                continue
            if args.synth_cap > 0:
                if len(pats) < args.synth_cap:
                    raise ValueError(
                        f"{name} hospital {hid} has {len(pats)} synthetic "
                        f"patients but --synth-cap is {args.synth_cap}")
                pats = pats[:args.synth_cap]
            st = pair_stats(incidence([p["visits"] for p in pats], index))
            res = score_hospital(hid, st)
            results[name][hid] = res
            g = lambda k: res.get(k, [float("nan")])[0]
            print(f"  [{hid}] {len(pats)} synthetic  ->  prev R2="
                  f"{g('Cooc_All_Prev_R2'):.4f}  NPMI r={g('Cooc_All_NPMI_Pearson'):.4f}"
                  f"  rare NPMI r={g('Cooc_Rare_NPMI_Pearson'):.4f}"
                  f"  NPMI MAE={g('Cooc_All_NPMI_MAE'):.3f}", flush=True)

    def _ref_line(label, by_hid):
        for hid, res in by_hid.items():
            g = lambda k: res.get(k, [float("nan")])[0]
            print(f"  [{hid}] {label:12s} NPMI r={g('Cooc_All_NPMI_Pearson'):.4f}"
                  f"  rare NPMI r={g('Cooc_Rare_NPMI_Pearson'):.4f}"
                  f"  NPMI MAE={g('Cooc_All_NPMI_MAE'):.3f}")
    print("\n=== references (same pairs, same fold)")
    _ref_line("independence", independence)
    if real_val is not None:
        _ref_line("real_val", real_val)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump({
            "kind": "test",
            "test": "test3_cooccurrence",
            "cohort_cache": args.cohort_cache,
            "cohort_name": manifest.get("cohort_name"),
            "fold": args.fold,
            "real_scope": args.real_scope,
            "n_pairs": args.n_pairs,
            "min_pair_count": args.min_pair_count,
            "min_pairs": args.min_pairs,
            "pair_selection_fold": "train",
            "rare_definition": "global_rare_codes",
            "n_bootstraps": args.n_bootstraps,
            "bootstrap_seed": seed,
            "synth_cap": args.synth_cap,
            "independence": independence,
            "real_val": real_val,
            "runs": results,
        }, fh, indent=2)
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
