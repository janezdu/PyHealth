#!/bin/bash
# Test 1 (synth-cap 2000: local arms generate 2000/hospital) (specialist + generalist, 200 bootstraps) for the five MDLM arms next
# to their HALO references on hilo8_random. Same flags as _score_reps_fed4.sh.
#
# HALO refs: fedavg / ft_full / fedlibra are the rep2 retrains (batch 256, same
# as MDLM); centralized / local are the older batch-128 runs -- read those two
# rows with that in mind.
#
# Aggregate as the main table does: mean over the 8 hospitals of
# PrevVal_All_Prevalence_R2.
#
# CPU ONLY. Masked CUDA so this cannot take a device.
#SBATCH --mem=32g
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --partition=cpu
#SBATCH --account=bgyw-delta-cpu
#SBATCH --job-name=score-mdlm
#SBATCH --time=03:00:00
#SBATCH --output=_outputs/slurm/%x-%j.out
set -euo pipefail
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=
: "${FEDCOHORT_CACHE:?set FEDCOHORT_CACHE to the directory holding your cohort caches}"
CACHE="$FEDCOHORT_CACHE/hilo8_random"
O=_outputs
S=_localepochs2_nrounds50_modelmdlm_mdlmseqlen32

RUNS="--run mdlm_fedavg=$O/fedavg_full_hilo8_random_nes${S}_save
      --run mdlm_centralized=$O/centralized_full_hilo8_random_nes${S}_save
      --run mdlm_local=$O/local_full_hilo8_random_nes${S}_save
      --run mdlm_ft_full=$O/fedavg_ft_full_hilo8_random_nes${S}_ftepochs20_save
      --run mdlm_fedlibra=$O/fedavg_ft_full_hilo8_random_nes${S}_ftepochs20_irmrho100_irmwarmup17_latentdim16_xmk4_adapterlora_head_save
      --run halo_fedavg=$O/rep2_fedavg_save
      --run halo_ft_full=$O/rep2_ft_full_save
      --run halo_fedlibra=$O/rep2_fedlibra_save
      --run halo_centralized=$O/centralized_full_hilo8_random_nes_save
      --run halo_local=$O/local_full_hilo8_random_nes_save"

for d in $(echo "$RUNS" | grep -o '_outputs/[^ ]*_save'); do
    [ -f "$d/synthetic.json" ] || { echo "missing $d/synthetic.json" >&2; exit 1; }
done

for scope in hospital pooled; do
    tag=$([ $scope = hospital ] && echo spec || echo gen)
    echo "############ Test 1, real-scope $scope, 200 bootstraps"
    python examples/fedpyhealth/test1_prevalence.py --cohort-cache "$CACHE" $RUNS \
        --fold test --synth-cap 2000 --rare-scope pooled --real-scope $scope \
        --n-bootstraps 200 --bootstrap-seed 0 \
        --out $O/results/tests/test1_mdlm_${tag}_b200.json
done
echo done
