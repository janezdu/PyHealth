"""Run Test 2 unchanged and also keep each classifier's predictions.

``test2_rare_efficacy.py`` reports AP, AUROC and F1 and discards the
predictions. Test 2a (``test2a_clinical.py``) needs them, so this runs the same
test with the same arguments and writes them next to ``--out``::

    <out without .json>.preds/truth.npz            y_true, codes, hospital
    <out without .json>.preds/<arm>.npy            patients x codes
    <out without .json>.preds/<arm>.trainprev.npy  training prevalence per code

These files are patient-level. Keep them under a git-ignored directory such as
``_outputs/``. Arms that ``--resume`` takes from a partial file are not
re-trained, so their predictions are only present if an earlier run saved them.

Example:
    python examples/fedpyhealth/test2_save_preds.py --cohort-cache $CACHE \\
        --run fedavg=_outputs/<run>_save --rlsp --classifier rnn --fold test \\
        --n-eval-codes 30 --eval-seed 0 --out _outputs/results/test2_seed0.json
"""

import os
import sys

import numpy as np

import test2_rare_efficacy as t2


def main(argv=None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    out = t2._build_arg_parser().parse_args(argv).out
    pred_dir = os.path.splitext(out)[0] + ".preds"
    os.makedirs(pred_dir, exist_ok=True)
    score = t2.per_code_scores

    def score_and_save(y_true, y_prob, codes):
        # Test 2 also scores the prior and each arm's own-site rows with this
        # function; only the full-fold call has the caller's own ``y_prob``.
        caller = sys._getframe(1).f_locals
        name = caller.get("name")
        if name is not None and caller.get("y_prob") is y_prob:
            stem = os.path.join(pred_dir, name.replace(":", "__"))
            np.save(stem + ".npy", np.asarray(y_prob, dtype=np.float32))
            recs = caller["recs"]
            np.save(stem + ".trainprev.npy", np.array(
                [sum(c in r["rare_labels"] for r in recs) / len(recs)
                 for c in codes]))
            truth = os.path.join(pred_dir, "truth.npz")
            if not os.path.exists(truth):
                site = caller["val_hospital"]
                np.savez(truth, y_true=np.asarray(y_true, dtype=np.int8),
                         codes=np.array(list(codes)),
                         hospital=np.array([str(site.get(r["patient_id"]))
                                            for r in caller["val_records"]]))
        return score(y_true, y_prob, codes)

    t2.per_code_scores = score_and_save
    try:
        t2.main(argv)
    finally:
        t2.per_code_scores = score


if __name__ == "__main__":
    main()
