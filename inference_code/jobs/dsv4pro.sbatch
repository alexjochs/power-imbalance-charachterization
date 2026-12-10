#!/bin/bash
#SBATCH --job-name=vstack_dsv4pro_tp8
#SBATCH --gres=gpu:8
#SBATCH --nodes=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=1000G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# ~865 GB download to /tmp (~5-8 min at observed rates); first boot may JIT-compile
export LABEL=dsv4pro_tp8 MODEL=deepseek-ai/DeepSeek-V4-Pro TP=8 PORT=8431 \
       DATASET=sharegpt SWEEP=1 PREFILL=1 DECODE=1 \
       CAPTURE_S=40 RAMP_S=30 WARMUP_PROMPTS=150 MAXLEN=32768 \
       EXTRA_SERVE='--kv-cache-dtype fp8'
bash ${VSTACK_BASE:-$SLURM_SUBMIT_DIR}/scripts/traced_serve.sh
