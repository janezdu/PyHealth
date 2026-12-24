#!/bin/bash
# Classifier-guided conditional pools from the converged spec8 FedAvg (s8r_fedavg_s{0,1,2}).
# SUITE=tilt (default), per seed, three jobs (guided_generate.py, exact per-token tilt):
#   task                -- one guide per (hospital, task), gammas 0 (control), 0.5, 1, 2, 4
#   hospital            -- one guide per hospital, single codes,  gammas 0.5, 1, 2
#   hospital + 300 pairs-- one guide per hospital, codes + pairs, gammas 0.5, 1, 2
# SUITE=svdd, per seed, two jobs (SVDD / Best-of-M, 4 candidates, same guides as reward):
#   task                -- alphas 1, 0.25, 0
#   hospital + 300 pairs-- alphas 1, 0.25, 0
#   (alpha inf = control is the tilt suite's gamma 0, s8r_gtask_g0_s*)
# Writes $OUT/<tag>_g<gamma>_s<seed>_save/cond/<task>/synthetic.json (+ cond_log.json).
# Jobs run $JOBS at a time, round-robin over $GPUS. Logs in $OUT/guide_logs/.
#
# Env (defaults are sunlab's layout):
#   OUT    run outputs, holding s8r_fedavg_s*_save      (~/PyHealth/_outputs)
#   CACHE  spec8 cohort cache                            (~/PyHealth/.cache/fedcohort/spec8_icd9)
#   TASKS  tasks_spec8.json                              (~/fedtgt_bench/specialists/tasks_spec8.json)
#   PY     python with torch + sklearn                   (~/PyHealth/.venv/bin/python)
#   GPUS   comma list of GPU ids                          (0)
#   JOBS   concurrent jobs                                (number of GPUs)
#   SEEDS  space list                                     (0 1 2)
set -u
cd "$(dirname "$0")/.."
OUT=${OUT:-$HOME/PyHealth/_outputs}
CACHE=${CACHE:-$HOME/PyHealth/.cache/fedcohort/spec8_icd9}
TASKS=${TASKS:-$HOME/fedtgt_bench/specialists/tasks_spec8.json}
PY=${PY:-$HOME/PyHealth/.venv/bin/python}
GPUS=${GPUS:-0}; IFS=, read -ra G <<< "$GPUS"
JOBS=${JOBS:-${#G[@]}}
SEEDS=${SEEDS:-"0 1 2"}
SUITE=${SUITE:-tilt}
export PYTHONPATH="$(cd ../.. && pwd)${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUT/guide_logs"
for f in "$CACHE" "$TASKS"; do [ -e "$f" ] || { echo "missing $f"; exit 1; }; done
for s in $SEEDS; do [ -f "$OUT/s8r_fedavg_s${s}_save/config.json" ] || { echo "missing $OUT/s8r_fedavg_s${s}_save"; exit 1; }; done

jobs_list() {
  for s in $SEEDS; do
    if [ "$SUITE" = svdd ]; then
      echo "$s task 1,0.25,0 0 s8r_svtask svdd"
      echo "$s hospital 1,0.25,0 300 s8r_svhosp_pairs svdd"
    else
      echo "$s task 0,0.5,1,2,4 0 s8r_gtask tilt"
      echo "$s hospital 0.5,1,2 0 s8r_ghosp tilt"
      echo "$s hospital 0.5,1,2 300 s8r_ghosp_pairs tilt"
    fi
  done
}
i=0
while read -r s mode strengths pairs tag sampler; do
  [ "$sampler" = svdd ] && sflag=(--sampler svdd --alphas "$strengths") || sflag=(--sampler tilt --gammas "$strengths")
  gpu=${G[$((i % ${#G[@]}))]}; i=$((i + 1))
  log="$OUT/guide_logs/${tag}_s${s}.log"
  (
    CUDA_VISIBLE_DEVICES=$gpu "$PY" guided_generate.py --base-dir "$OUT/s8r_fedavg_s${s}_save" \
      --run-name "s8r_fedavg_s${s}" --cohort-cache "$CACHE" --tasks "$TASKS" --mode "$mode" \
      "${sflag[@]}" --pairs "$pairs" --tag "$tag" --seed "$s" --out-root "$OUT" > "$log" 2>&1 \
      && echo "OK ${tag}_s${s}" || echo "FAIL ${tag}_s${s} (see $log)"
  ) &
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 10; done
done < <(jobs_list)
wait
echo "### done $(date +%H:%M)"
ls -d "$OUT"/s8r_g*_save 2>/dev/null | wc -l
