#!/bin/bash
# Burst-mode power calibration on DeepSeek-V4-Pro, TP=8.
#SBATCH --job-name=vstack_burst_cal
#SBATCH --gres=gpu:8
#SBATCH --nodes=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=1000G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
export LABEL=burst_cal MODEL=deepseek-ai/DeepSeek-V4-Pro TP=8 PORT=8441 \
       PREFILL_IN=8192 DECODE_IN=128 DECODE_CONC=128 \
       MAXLEN=32768 EXTRA_SERVE='--kv-cache-dtype fp8'
bash ${VSTACK_BASE:-$SLURM_SUBMIT_DIR}/scripts/traced_burst.sh
