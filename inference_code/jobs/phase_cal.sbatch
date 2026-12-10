#!/bin/bash
# Phase-skew controls for the per-GPU differential, under 10 kHz counters.
#SBATCH --job-name=vstack_phase_cal
#SBATCH --gres=gpu:8
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
export GPM_HZ=${GPM_HZ:-10000}
BASE=${VSTACK_BASE:-$SLURM_SUBMIT_DIR}
df -h /tmp | tail -1
nvidia-smi --query-gpu=index,memory.used,clocks.sm --format=csv

echo "=== phase_cal ==="; date
LABEL=${LABEL:-phase_cal} CAL_SCRIPT=phase_cal.py bash $BASE/scripts/traced_nccl_cal.sh
echo "PHASE_CAL_RC=$?"; date
pkill -KILL -f phase_cal.py 2>/dev/null
