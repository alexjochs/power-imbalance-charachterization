#!/bin/bash
# Rank-permutation capture on DeepSeek-V4-Pro, TP=8.
#SBATCH --job-name=vstack_dsv4pro_perm
#SBATCH --gres=gpu:8
#SBATCH --nodes=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=1000G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
export CUDA_VISIBLE_DEVICES=7,6,5,4,3,2,1,0
export LABEL=dsv4pro_perm76543210 MODEL=deepseek-ai/DeepSeek-V4-Pro TP=8 PORT=8461 \
       DATASET=sharegpt SWEEP=1 QPS_FRACS="0.9" PREFILL=1 DECODE=1 \
       CAPTURE_S=40 RAMP_S=30 WARMUP_PROMPTS=150 MAXLEN=32768 \
       EXTRA_SERVE='--kv-cache-dtype fp8' \
       HF_CACHE=${VSTACK_BASE:-$SLURM_SUBMIT_DIR}/hf_cache
bash ${VSTACK_BASE:-$SLURM_SUBMIT_DIR}/scripts/traced_serve.sh
