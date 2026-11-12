#!/bin/bash
# All 6 arms x 3 independent runs, PARALLEL (default 2) at a time on one GPU,
# then score (score.sh) and plot. Same env vars as run_one.sh. Safe to rerun:
# finished runs are skipped and unfinished ones resume.
cd "$(dirname "$0")/../../../.."
HERE=examples/fedpyhealth/scripts/b128
JOBS=""
for r in 1 2 3; do for a in local fedavg centralized ft_full ft_lora fedlibra; do
  JOBS+="$a $r"$'\n'; done; done
echo "=== training $(date)"
printf "%s" "$JOBS" | xargs -P "${PARALLEL:-2}" -L 1 bash "$HERE/run_one.sh"
echo "=== training finished $(date)"
bash "$HERE/score.sh"
