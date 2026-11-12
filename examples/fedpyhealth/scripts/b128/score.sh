#!/bin/bash
# Test 1 specialist (--real-scope hospital) and generalist (--real-scope pooled)
# for every finished run, same flags as scripts/sbatch/_score_reps_fed4.sh,
# then the frontier figure. CPU only.
set -uo pipefail
cd "$(dirname "$0")/../../../.."
: "${FEDCOHORT_CACHE:?set FEDCOHORT_CACHE to the directory holding hilo8_random}"
export CUDA_VISIBLE_DEVICES=
PREFIX=${PREFIX:-b128}; CACHE="$FEDCOHORT_CACHE/hilo8_random"
T=_outputs/results/tests; LOGDIR="_outputs/${PREFIX}/logs"; mkdir -p "$T" "$LOGDIR"
RUNS=""
for a in local fedavg centralized ft_full ft_lora fedlibra; do for r in 1 2 3; do
  d="_outputs/${PREFIX}_${a}_r${r}_save"
  if [ -f "$d/.b128_done" ]; then RUNS+=" --run ${a}_r${r}=$d"
  else echo "MISSING ${a}_r${r} -- not scored"; fi
done; done
for scope in hospital pooled; do tag=$([ $scope = hospital ] && echo spec || echo gen)
  echo "=== Test 1 $tag $(date)"
  .venv/bin/python examples/fedpyhealth/test1_prevalence.py --cohort-cache "$CACHE" $RUNS \
    --fold test --synth-cap 8000 --rare-scope pooled --real-scope $scope \
    --n-bootstraps 200 --bootstrap-seed 0 \
    --out "$T/test1_${PREFIX}_${tag}_b200.json" > "$LOGDIR/score_${tag}.log" 2>&1 \
    || echo "SCORING FAILED $tag (see $LOGDIR/score_${tag}.log)"
done
.venv/bin/python examples/fedpyhealth/scripts/fig_frontier_b128.py \
    --spec "$T/test1_${PREFIX}_spec_b200.json" --gen "$T/test1_${PREFIX}_gen_b200.json" \
    --out "_outputs/results/frontier_${PREFIX}.png" ${TITLE:+--title "$TITLE"} \
  && echo "=== ALL DONE $(date)"
