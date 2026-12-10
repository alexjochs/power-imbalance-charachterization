#!/bin/bash
# 8-GPU NCCL all-reduce power calibration on the H200 node.
#SBATCH --job-name=vstack_nccl_cal
#SBATCH --gres=gpu:8
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -x
BASE=${VSTACK_BASE:-$SLURM_SUBMIT_DIR}
TOOLBASE=${VSTACK_TOOLBASE:-$BASE/toolchain}
VENV=${VENV:-$TOOLBASE/venvs/vllm}
export VIRTUAL_ENV=$VENV PATH=$VENV/bin:$PATH
export CUDA_HOME=$VENV/lib/python3.12/site-packages/nvidia/cu13
export PATH=$CUDA_HOME/bin:$PATH LD_LIBRARY_PATH=$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}
export NCCL_DEBUG=WARN
LABEL=${LABEL:-nccl_cal}
MASTER_PORT=$(( 29500 + ${SLURM_JOB_ID:-0} % 1000 ))

SCRATCH=/tmp/vstack_nccl_${SLURM_JOB_ID}
RUN=$SCRATCH/run
OUT=$BASE/traces/$LABEL
mkdir -p $RUN $OUT
cleanup() {
  pkill -KILL -f "nccl_cal.py" 2>/dev/null
  cp -f $RUN/*.csv $RUN/*.json $RUN/*.log $RUN/*.txt $OUT/ 2>/dev/null
  rm -rf $SCRATCH
}
trap cleanup EXIT TERM INT
cd $RUN

echo "=== env ===" > env.txt
nvidia-smi -L >> env.txt 2>&1
nvidia-smi topo -m >> env.txt 2>&1
nvidia-smi -q -d POWER | grep -E "Power Limit|Draw" >> env.txt 2>&1
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >> env.txt
$VENV/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'nccl', torch.cuda.nccl.version())" >> env.txt 2>&1
cat env.txt

NGPU=$($VENV/bin/python -c "import torch; print(torch.cuda.device_count())" 2>/dev/null)
echo "gpu_count=${NGPU:-none} need=8"
if [ "${NGPU:-0}" -lt 8 ]; then
  echo GPU_PREFLIGHT_FAILED
  nvidia-smi --query-gpu=index,uuid,compute_mode,memory.used --format=csv
  exit 2
fi

$VENV/bin/python $BASE/scripts/power_sampler.py $RUN/power.csv 0.05 &
PWPID=$!
sleep 5
if awk -F, 'NR>1 && $4 != "" {ok=1; exit} END {exit !ok}' $RUN/power.csv; then
  echo "POWER_SAMPLER_OK rows=$(wc -l < $RUN/power.csv)"
else
  echo POWER_SAMPLER_DEAD; head -3 $RUN/power.csv
  kill -TERM $PWPID 2>/dev/null; exit 4
fi

TORCHRUN="$VENV/bin/torchrun"
[ -x "$TORCHRUN" ] || TORCHRUN="$VENV/bin/python -m torch.distributed.run"

date
timeout -k 30 1200 $TORCHRUN \
  --nnodes=1 --nproc_per_node=8 \
  --master_addr=127.0.0.1 --master_port=$MASTER_PORT \
  $BASE/scripts/nccl_cal.py $RUN/segments.json ${NCCL_CAL_ARGS:-} \
  > nccl_cal.log 2>&1
RC=$?
echo "TORCHRUN_RC=$RC"; date
tail -40 nccl_cal.log
grep -E "^\[rank 0 .*segment |^\[FAIL\]|^\[SKIP\]|^\[ABORT\]|NCCL_CAL_DONE" nccl_cal.log

sleep 2
kill -TERM $PWPID 2>/dev/null
sleep 2

cp -f $RUN/power.csv $RUN/segments.json $RUN/*.log $RUN/env.txt $OUT/ 2>/dev/null
ls -la $RUN $OUT
echo "power_rows=$(wc -l < $RUN/power.csv)"
$VENV/bin/python -c "
import json,sys
d=json.load(open('$RUN/segments.json'))
for s in d.get('segments',[]):
    print(s['name'], round(s['t_stop']-s['t_start'],1), 's ok=', s.get('ok'))
print('failures:', d.get('failures'))
" 2>&1
echo RUN_DONE
