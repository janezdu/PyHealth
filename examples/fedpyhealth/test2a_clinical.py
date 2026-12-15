"""Test 2a: would a clinician trust the Test 2 classifiers?

Test 2 asks how well a classifier *ranks* patients (AP, AUROC). This re-scores
the same classifiers, codes and patients with the questions a clinician asks.
Nothing is retrained: it reads predictions saved during Test 2.

Metrics
-------
* ``eo_ratio``: expected / observed cases. 1 is right; 2 means the model
  predicts twice as many cases as there are. Synthetic data with the wrong code
  rates shows up here even when AUROC is fine.
* ``cal_slope``: slope of a logistic recalibration over all codes. 1 is right;
  below 1 means risks are too extreme.
* ``ece``: mean gap between predicted and observed risk over ten risk bins.
* ``brier_skill``: Brier score relative to predicting each code's prevalence.
  Above 0 beats that baseline. The baseline uses the test prevalence, so it is
  a strict one.
* ``nb_<t>``: net benefit at risk threshold t, per 1,000 patients: true alarms
  minus false alarms weighted by t / (1 - t), averaged over codes, MINUS the
  better of "flag everyone" and "flag no one". Above 0 is worth using.
* ``sens_at_<r>`` / ``ppv_at_<r>``: cases caught, and share of alarms that are
  right, when the top r of patients are flagged for each code.
* ``own_auroc``: AUROC at the classifier's own hospital, over (patient, code)
  pairs; ``worst_own_auroc`` is the lowest across hospitals. Pooled over codes,
  so it also rewards knowing which codes are common.

Logistic regression is fitted with balanced class weights, which inflates every
risk. With ``--undo-balanced`` the training prevalence saved for each code is
used to shift the odds back; without it, calibration and net benefit of that
classifier are meaningless.

Expected input, one directory per eval draw (``<test2 output>.preds/``), written
by ``test2_save_preds.py``: ``truth.npz`` (y_true, codes, hospital),
``<arm>.npy`` (patients x codes) and, for ``--undo-balanced``,
``<arm>.trainprev.npy``. These are patient-level, so keep them out of git; the
output here is aggregate only.

Example:
    python examples/fedpyhealth/test2a_clinical.py --reference fedlibra \\
        --preds _outputs/results/tests/test2_x_rnn_seed0.preds \\
        --preds _outputs/results/tests/test2_x_rnn_seed1.preds
"""

import argparse
import glob
import json
import os
from typing import Dict, List, Optional

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

EPS = 1e-6
THRESHOLDS = (0.05, 0.10, 0.20)


def logit(p: np.ndarray) -> np.ndarray:
    """Log-odds, clipped away from 0 and 1."""
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def undo_balanced(prob: np.ndarray, train_prev: np.ndarray) -> np.ndarray:
    """Remove the odds shift that ``class_weight='balanced'`` adds.

    Balanced weights multiply the odds by (1 - prev) / prev, so subtracting that
    log-ratio restores the training prevalence. Exact for an unpenalised model,
    approximate under an L2 penalty.
    """
    return 1 / (1 + np.exp(-(logit(prob) + logit(train_prev)[None, :])))


def net_benefit(y: np.ndarray, flag: np.ndarray, t: float) -> np.ndarray:
    """Per-code net benefit per patient at threshold ``t``."""
    n = len(y)
    tp = (flag & (y == 1)).sum(0) / n
    fp = (flag & (y == 0)).sum(0) / n
    return tp - fp * t / (1 - t)


def clinical_scores(y: np.ndarray, p: np.ndarray,
                    alert_rate: float = 0.10) -> Dict[str, float]:
    """Every metric for one classifier; ``y`` and ``p`` are patients x codes."""
    ok = (y.sum(0) > 0) & (y.sum(0) < len(y))
    y, p = y[:, ok], p[:, ok].astype(np.float64)
    yf, pf = y.ravel(), p.ravel()
    out = {
        "ap": float(np.mean([average_precision_score(y[:, j], p[:, j])
                             for j in range(y.shape[1])])),
        "auroc": float(np.mean([roc_auc_score(y[:, j], p[:, j])
                                for j in range(y.shape[1])])),
        "eo_ratio": float(pf.sum() / yf.sum()),
    }
    x = logit(pf)[:, None]
    out["cal_slope"] = (float(LogisticRegression(C=1e6).fit(x, yf).coef_[0, 0])
                        if x.std() > 1e-9 else float("nan"))
    bins = np.array_split(np.argsort(pf, kind="stable"), 10)
    out["ece"] = float(sum(len(b) * abs(pf[b].mean() - yf[b].mean())
                           for b in bins) / len(pf))
    prev = y.mean(0)
    out["brier_skill"] = float(np.mean(
        1 - ((p - y) ** 2).mean(0) / (prev * (1 - prev))))
    for t in THRESHOLDS:
        best = np.maximum(prev - (1 - prev) * t / (1 - t), 0)
        out[f"nb_{t:g}"] = float(
            1000 * (net_benefit(y, p >= t, t) - best).mean())
    k = max(1, int(round(alert_rate * len(y))))
    top = np.argsort(-p, axis=0, kind="stable")[:k]
    hits = np.take_along_axis(y, top, axis=0).sum(0)
    out[f"sens_at_{alert_rate:g}"] = float((hits / y.sum(0)).mean())
    out[f"ppv_at_{alert_rate:g}"] = float((hits / k).mean())
    return out


def score_draw(path: str, undo: bool) -> Dict[str, Dict[str, float]]:
    """``{family: {metric: mean over its classifiers}}`` for one eval draw."""
    z = np.load(os.path.join(path, "truth.npz"))
    y, hosp = z["y_true"].astype(int), z["hospital"]
    fam: Dict[str, List[dict]] = {}
    for f in sorted(glob.glob(os.path.join(path, "*.npy"))):
        if f.endswith(".trainprev.npy"):
            continue
        arm = os.path.basename(f)[:-4]
        p = np.load(f).astype(np.float64)
        if p.shape != y.shape:
            raise ValueError(f"{f}: predictions {p.shape}, truth {y.shape}")
        if undo:
            tp = f[:-4] + ".trainprev.npy"
            if not os.path.exists(tp):
                raise FileNotFoundError(
                    f"{tp} is needed for --undo-balanced; re-run Test 2 with a "
                    "version that saves training prevalence")
            p = undo_balanced(p, np.load(tp))
        parts = arm.split("__")
        own = parts[-1] if len(parts) > 1 and parts[-1] in set(hosp) else None
        s = clinical_scores(y, p)
        if own is not None:
            m = hosp == own
            s["own_auroc"] = float(roc_auc_score(y[m].ravel(), p[m].ravel()))
        fam.setdefault("__".join(parts[:-1]) if own else arm, []).append(s)
    out = {}
    for name, rows in fam.items():
        out[name] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        if "own_auroc" in rows[0]:
            out[name]["worst_own_auroc"] = min(r["own_auroc"] for r in rows)
        out[name]["n_classifiers"] = len(rows)
    return out


def summarise(draws: List[Dict[str, Dict[str, float]]],
              reference: Optional[str]) -> Dict[str, dict]:
    """Mean and SD over draws, plus the same-codes gap to ``reference``."""
    sd = lambda v: float(np.std(v, ddof=1)) if len(v) > 1 else None
    out = {}
    for name in draws[0]:
        if not all(name in d for d in draws):
            continue
        out[name] = {}
        for m in draws[0][name]:
            v = [d[name][m] for d in draws]
            out[name][m] = {"mean": float(np.mean(v)), "sd": sd(v)}
            if reference and all(m in d.get(reference, {}) for d in draws):
                g = [d[name][m] - d[reference][m] for d in draws]
                out[name][m].update(gap=float(np.mean(g)), gap_sd=sd(g))
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--preds", action="append", required=True,
                   help="a <test2 output>.preds directory; repeat per eval draw")
    p.add_argument("--reference", default=None,
                   help="regime to measure same-codes gaps against, e.g. "
                        "fedlibra (its rlsp arm is used)")
    p.add_argument("--undo-balanced", action="store_true",
                   help="required for logreg; see the module docstring")
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)
    ref = f"rlsp__{args.reference}" if args.reference else None
    draws = [score_draw(d, args.undo_balanced) for d in args.preds]
    if ref and ref not in draws[0]:
        raise SystemExit(f"{ref} not found; have {sorted(draws[0])}")
    res = summarise(draws, ref)
    cols = ["ap", "auroc", "eo_ratio", "cal_slope", "ece", "brier_skill",
            "nb_0.05", "nb_0.1", "nb_0.2", "sens_at_0.1", "ppv_at_0.1",
            "own_auroc", "worst_own_auroc"]
    print(f"{'family':22}" + "".join(f"{c[:11]:>12}" for c in cols))
    for name, r in sorted(res.items()):
        print(f"{name:22}" + "".join(
            f"{r[c]['mean']:12.3f}" if c in r else f"{'-':>12}" for c in cols))
    if args.out:
        with open(args.out, "w") as fh:
            json.dump({"test": "test2a_clinical", "preds": args.preds,
                       "undo_balanced": args.undo_balanced,
                       "reference": ref, "results": res}, fh, indent=2)
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
