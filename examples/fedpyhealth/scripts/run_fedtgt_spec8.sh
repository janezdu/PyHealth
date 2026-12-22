#!/bin/bash
# FedAvg on spec8 with targeted masking inside every client's local update (no fine-tuning stage),
# same settings as the spec8 FedAvg run (200 rounds x 2 local epochs, size-weighted, early stopping),
# then a 40,000-patient pool from the global model for the 500 + 500 bench.
# Env: CACHE (spec8 cohort cache, required), PY (python; default <repo>/.venv/bin/python),
#      GPU (default 0), PROB / WEIGHT (targeting strength, default 0.5 / 2).
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../../.." && pwd); cd "$REPO"
: "${CACHE:?set CACHE}"; PY=${PY:-$REPO/.venv/bin/python}; GPU=${GPU:-0}; PROB=${PROB:-0.5}; WEIGHT=${WEIGHT:-2}
R=s8_fedtgt_p${PROB}_w${WEIGHT}; mkdir -p _outputs/tft_logs
CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=$REPO "$PY" examples/fedpyhealth/ft_targeted.py \
  --targets examples/fedpyhealth/specialties_spec8.json --target-prob "$PROB" --target-weight "$WEIGHT" \
  -- --profile full --model mdlm --regime fedavg --cohort-cache "$CACHE" --run-name "$R" \
     --n-rounds 200 --local-epochs 2 --no-eval --synth-per-hospital 2000 --mdlm-seq-len 32 \
     --es-patience 20 --es-min-steps 60 --es-min-val-patients 20 > "_outputs/tft_logs/$R.log" 2>&1
mkdir -p "_outputs/${R}_big_save"; cp "_outputs/${R}_save/fedavg_state.pt" "_outputs/${R}_save/config.json" "_outputs/${R}_big_save/"
CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH=$REPO "$PY" examples/fedpyhealth/generate.py --save-dir "_outputs/${R}_big_save" \
  --run-name "$R" --cohort-cache "$CACHE" --synth-per-hospital 5000 --num-synth 1000 > "_outputs/tft_logs/${R}_big_gen.log" 2>&1
grep -q "Saved synthetic" "_outputs/tft_logs/${R}_big_gen.log" && echo "OK $R" || echo "FAIL $R (see _outputs/tft_logs/)"
