#!/bin/bash
# One arm x one independent training run at batch 128: train (no eval), then
# generate 8000 synthetic patients per hospital. Resumable; skips finished runs.
#
# Usage: run_one.sh ARM REP
#   ARM  local | fedavg | centralized | ft_full | ft_lora | fedlibra
#   REP  1 | 2 | 3   (independent runs, NOT seeds: train.py fixes SEED=0)
# Env:
#   FEDCOHORT_CACHE  required; directory holding hilo8_random/
#   PREFIX           run-name prefix (default b128)
#   RW=1             add --rare-upweight to every arm
#   ES=1             use early stopping (default: --no-early-stop, full budget)
#
# Arm flags are copied from scripts/sbatch/_reps_fed4.sh and
# _train_v2_allarms.sh. centralized always carries --rare-upweight: that is
# the published figure's centralized_rw anchor (unweighted lands near R2=-44).
set -euo pipefail
cd "$(dirname "$0")/../../../.."
: "${FEDCOHORT_CACHE:?set FEDCOHORT_CACHE to the directory holding hilo8_random}"
ARM=$1; REP=$2; PREFIX=${PREFIX:-b128}; NAME="${PREFIX}_${ARM}_r${REP}"
CACHE="$FEDCOHORT_CACHE/hilo8_random"
SAVE="_outputs/${NAME}_save"; LOGDIR="_outputs/${PREFIX}/logs"; LOG="$LOGDIR/${NAME}.log"
mkdir -p "$LOGDIR"
[ -f "$SAVE/.b128_done" ] && { echo "skip $NAME (done)"; exit 0; }
BASE="--config examples/fedpyhealth/sweeps/b128.yaml --cohort-cache $CACHE
      --local-epochs 2 --n-rounds 50 --metrics privacy --no-eval"
[ "${ES:-0}" = 1 ] || BASE+=" --no-early-stop"
[ "${RW:-0}" = 1 ] && BASE+=" --rare-upweight"
case "$ARM" in
 local)       ARGS="--regime local" ;;
 fedavg)      ARGS="--regime fedavg" ;;
 centralized) ARGS="--regime centralized --rare-upweight" ;;
 ft_full)     ARGS="--regime fedavg_ft --ft-epochs 20 --adapter none --adapter-rank 8" ;;
 ft_lora)     ARGS="--regime fedavg_ft --ft-epochs 20 --adapter lora_head --adapter-rank 8" ;;
 fedlibra)    ARGS="--regime fedavg_ft --ft-epochs 20 --irm-rho 100 --irm-warmup 17
                    --latent-dim 16 --xm-k 4 --adapter lora_head --adapter-rank 8" ;;
 *) echo "bad arm $ARM" >&2; exit 1 ;;
esac
{
echo "### $NAME train $(date)"
.venv/bin/python examples/fedpyhealth/train.py $BASE $ARGS --run-name "$NAME" --resume
echo "### $NAME generate $(date)"
.venv/bin/python examples/fedpyhealth/generate.py --save-dir "$SAVE" \
    --cohort-cache "$CACHE" --synth-per-hospital 8000
touch "$SAVE/.b128_done"; echo "### $NAME done $(date)"
} > "$LOG" 2>&1 || { echo "FAILED $NAME (see $LOG)"; exit 1; }
echo "ok $NAME"
