#!/bin/bash
# One-shot 8-GPU capture with per-GPU hardware counters at 10 kHz.
#SBATCH --job-name=vstack_dsv4pro_gpm
#SBATCH --gres=gpu:8
#SBATCH --nodes=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=1000G
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
export GPM_HZ=${GPM_HZ:-10000}
BASE=${VSTACK_BASE:-$SLURM_SUBMIT_DIR}
df -h $BASE | tail -1
df -h /tmp | tail -1

echo "=== phase A: nccl_gpm ==="; date
LABEL=nccl_gpm bash $BASE/scripts/traced_nccl_cal.sh
echo "PHASE_A_RC=$?"; date
# the calibration's torchrun workers must be gone before the serve starts
pkill -KILL -f nccl_cal.py 2>/dev/null; sleep 10
nvidia-smi --query-gpu=index,memory.used --format=csv

echo "=== phase B: dsv4pro_gpm ==="; date
export LABEL=dsv4pro_gpm MODEL=deepseek-ai/DeepSeek-V4-Pro TP=8 PORT=8471 \
       DATASET=sharegpt SWEEP=1 QPS_FRACS="0.9" PREFILL=1 DECODE=1 \
       PREFILL_IN=24576 PREFILL_NP=512 \
       DECODE_IN=128 DECODE_OUT=2048 DECODE_NP=2048 \
       CAPTURE_S=60 RAMP_S=30 DECODE_RAMP_S=90 WARMUP_PROMPTS=150 MAXLEN=32768 \
       EXTRA_SERVE='--kv-cache-dtype fp8' \
       HF_CACHE=$BASE/hf_cache COPY_SQLITE=0
bash $BASE/scripts/traced_serve.sh
echo "PHASE_B_RC=$?"; date
