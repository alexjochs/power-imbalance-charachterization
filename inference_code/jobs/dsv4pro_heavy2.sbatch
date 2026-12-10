#!/bin/bash
# Heavy-load capture, second attempt: prefill and decode kernel logs at the
#SBATCH --job-name=vstack_dsv4pro_heavy2
#SBATCH --gres=gpu:8
#SBATCH --nodes=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=1000G
#SBATCH --time=03:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
export LABEL=dsv4pro_heavy2 MODEL=deepseek-ai/DeepSeek-V4-Pro TP=8 PORT=8452 \
       DATASET=sharegpt SWEEP=0 PREFILL=1 DECODE=1 \
       PREFILL_IN=24576 PREFILL_NP=512 \
       DECODE_IN=128 DECODE_OUT=2048 DECODE_NP=2048 \
       CAPTURE_S=60 RAMP_S=30 DECODE_RAMP_S=90 WARMUP_PROMPTS=150 MAXLEN=32768 \
       EXTRA_SERVE='--kv-cache-dtype fp8' \
       HF_CACHE=${VSTACK_BASE:-$SLURM_SUBMIT_DIR}/hf_cache
bash ${VSTACK_BASE:-$SLURM_SUBMIT_DIR}/scripts/traced_serve.sh
