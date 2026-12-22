#!/bin/bash
# Targeted vs plain per-hospital fine-tuning of MDLM on spec8 (5 runs, in parallel).
#   start      | plain FT (control) | targeted FT
#   local      | -  (local is already trained on the same data) | yes
#   fedavg     | yes                | yes
#   centralized| yes                | yes
# Each run fine-tunes all 8 hospitals in turn on their own train split (80-epoch budget,
# early stopping on their own val split) and writes _outputs/<run>_save/synthetic.json.
#
# Env:  SRC   dir holding s8_mdlm_{local,fedavg,centralized}_save   (required)
#       CACHE spec8 cohort cache dir                                   (required)
#       PY    python (default: <repo>/.venv/bin/python)
#       GPUS  space-separated GPU ids to spread the 5 runs over (default "0")
#       PROB / WEIGHT  targeting strength (default 0.5 / 2)
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../../.." && pwd); cd "$REPO"
: "${SRC:?set SRC}"; : "${CACHE:?set CACHE}"
PY=${PY:-$REPO/.venv/bin/python}; GPUS=(${GPUS:-0}); PROB=${PROB:-0.5}; WEIGHT=${WEIGHT:-2}
mkdir -p _outputs/tft_logs
COMMON="--profile full --model mdlm --regime local --cohort-cache $CACHE --n-rounds 40 --local-epochs 2 \
 --no-eval --synth-per-hospital 2000 --mdlm-seq-len 32 --es-patience 20 --es-min-steps 60 --es-min-val-patients 20"
i=0
launch() {  # name start prob weight
  local gpu=${GPUS[$((i % ${#GPUS[@]}))]}; i=$((i + 1))
  echo "$1 -> GPU $gpu"
  CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH=$REPO nohup "$PY" examples/fedpyhealth/ft_targeted.py \
    --start "$2" --targets examples/fedpyhealth/specialties_spec8.json --target-prob "$3" --target-weight "$4" \
    -- $COMMON --run-name "$1" > "_outputs/tft_logs/$1.log" 2>&1 &
}
launch s8_tft_local_tgt   "local:$SRC/s8_mdlm_local_save"   "$PROB" "$WEIGHT"
launch s8_tft_fedavg_plain  "$SRC/s8_mdlm_fedavg_save"      0 1
launch s8_tft_fedavg_tgt    "$SRC/s8_mdlm_fedavg_save"      "$PROB" "$WEIGHT"
launch s8_tft_central_plain "$SRC/s8_mdlm_centralized_save" 0 1
launch s8_tft_central_tgt   "$SRC/s8_mdlm_centralized_save" "$PROB" "$WEIGHT"
wait
for r in s8_tft_local_tgt s8_tft_fedavg_plain s8_tft_fedavg_tgt s8_tft_central_plain s8_tft_central_tgt; do
  [ -f "_outputs/${r}_save/synthetic.json" ] && echo "OK   $r" || echo "FAIL $r (see _outputs/tft_logs/$r.log)"
done
