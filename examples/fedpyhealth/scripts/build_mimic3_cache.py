"""Store MIMIC-III diagnoses as a one-"hospital" cohort cache, for pretraining.

The cache reuses an existing cohort's code list, so a model trained on it can
start any run on that cohort (``train.py --init-from``). Diagnoses outside the
list are dropped, then visits and patients left empty.

    python examples/fedpyhealth/scripts/build_mimic3_cache.py \\
        --mimic3-root $MIMIC3 --like $COHORT_CACHE --out $OUT

MIMIC-III is credentialed: keep the cache, and models trained on it, out of the
repo and share them only as its data use agreement allows.
"""
import argparse
import json
import os
import random
import shutil
import sys

import polars as pl

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from utils.cohort import VOCAB_FILE, write_fold  # noqa: E402

HID = "mimic3"


def dotted(code: str) -> str:
    """MIMIC's undotted ICD-9 diagnosis code, with the dot put back."""
    n = 4 if code.startswith("E") else 3
    return code if len(code) <= n else f"{code[:n]}.{code[n:]}"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mimic3-root", required=True)
    p.add_argument("--like", required=True, help="cohort cache to take codes from")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    with open(os.path.join(a.like, VOCAB_FILE)) as fh:
        vocab = set(json.load(fh)["code_vocab"]) - {"<pad>", "<unk>"}
    dx = pl.read_csv(os.path.join(a.mimic3_root, "DIAGNOSES_ICD.csv.gz"),
                     schema_overrides={"ICD9_CODE": pl.String}
                     ).drop_nulls("ICD9_CODE")
    adm = pl.read_csv(os.path.join(a.mimic3_root, "ADMISSIONS.csv.gz"),
                      columns=["HADM_ID", "ADMITTIME"],
                      schema_overrides={"ADMITTIME": pl.String})
    n_rows = dx.height
    dx = (dx.with_columns(pl.col("ICD9_CODE").str.strip_chars()
                          .map_elements(dotted, return_dtype=pl.String)
                          .alias("code"))
          .filter(pl.col("code").is_in(list(vocab)))
          .join(adm, on="HADM_ID")
          .sort(["SUBJECT_ID", "ADMITTIME", "HADM_ID", "SEQ_NUM"])
          .unique(["HADM_ID", "code"], keep="first", maintain_order=True))
    patients = {}
    last = None
    for pid, hadm, code in dx.select("SUBJECT_ID", "HADM_ID", "code").iter_rows():
        visits = patients.setdefault(f"{HID}_{pid}", [])
        if hadm != last:
            visits.append([])
            last = hadm
        visits[-1].append(code)

    ids = sorted(patients)
    random.Random(a.seed).shuffle(ids)
    n, cut = len(ids), (int(.8 * len(ids)), int(.9 * len(ids)))
    folds = {"train": ids[:cut[0]], "val": ids[cut[0]:cut[1]], "test": ids[cut[1]:]}
    os.makedirs(a.out, exist_ok=True)
    for f, members in folds.items():
        write_fold({i: patients[i] for i in members},
                   os.path.join(a.out, f"{HID}.{f}.parquet"))
    shutil.copyfile(os.path.join(a.like, VOCAB_FILE),
                    os.path.join(a.out, VOCAB_FILE))
    count = {}
    for v in patients.values():
        for c in {c for x in v for c in x}:
            count[c] = count.get(c, 0) + 1
    prev = {c: k / n for c, k in count.items()}
    rare = sorted(c for c, x in prev.items() if x <= 0.05)
    manifest = {
        "kind": "cohort_cache", "cohort_name": "mimic3_pretrain",
        "source": "MIMIC-III v1.4 DIAGNOSES_ICD", "hospitals": [HID],
        "fracs": {"train": .8, "val": .1, "test": .1}, "split_method": "random",
        "guaranteed_folds": [], "seed": a.seed, "rare_prevalence_max": 0.05,
        "vocab_size": len(vocab) + 2, "vocab_from": os.path.basename(a.like),
        "per_hospital": {HID: {
            "n_total": n, **{f"n_{f}": len(m) for f, m in folds.items()},
            "rare_codes": rare, "n_rare_codes": len(rare),
            "min_rare_prevalence": min(prev.values())}}}
    with open(os.path.join(a.out, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    nv = [len(v) for v in patients.values()]
    tok = [sum(map(len, v)) + len(v) - 1 for v in patients.values()]
    print(f"{n} patients, {sum(nv)} visits ({sum(x > 1 for x in nv)/n:.1%} of "
          f"patients have 2+), {dx.height/sum(nv):.1f}"
          f" codes/visit, {len(count)}/{len(vocab)} codes seen, "
          f"{dx.height/n_rows:.1%} of diagnoses kept, "
          f"{sum(t > 32 for t in tok)/n:.1%} of patients over 32 tokens")


if __name__ == "__main__":
    main()
