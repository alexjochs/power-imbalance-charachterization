#!/bin/bash
# 8-GPU NCCL all-reduce calibration under nsys GPU-metrics sampling.
# Env (defaults): LABEL (nccl_gpm) GPM_HZ (10000) NCCL_CAL_ARGS () NVLINK_LOG (1)
#   CAL_SCRIPT (nccl_cal.py) NEED_GPUS (8)
set -x
BASE=${BASE:-${VSTACK_BASE:-$(cd "$(dirname "$0")/.." && pwd)}}
TOOLBASE=${TOOLBASE:-${VSTACK_TOOLBASE:-$BASE/toolchain}}
VENV=${VENV:-$TOOLBASE/venvs/vllm}
export VIRTUAL_ENV=$VENV PATH=$VENV/bin:$PATH
export CUDA_HOME=$VENV/lib/python3.12/site-packages/nvidia/cu13
export PATH=$CUDA_HOME/bin:$PATH LD_LIBRARY_PATH=$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}
export NCCL_DEBUG=${NCCL_DEBUG:-INFO}
NSYS=${NSYS:-$TOOLBASE/tools/nsys-2026.1.3/opt/nvidia/nsight-systems/2026.1.3/bin/nsys}
LABEL=${LABEL:-nccl_gpm}
CAL_SCRIPT=${CAL_SCRIPT:-nccl_cal.py}
GPM_HZ=${GPM_HZ:-10000}
GPM_DEVS=all; [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && GPM_DEVS=cuda-visible
GPM_ARGS=""; [ "$GPM_HZ" -gt 0 ] && GPM_ARGS="--gpu-metrics-devices=${GPM_DEVICES:-$GPM_DEVS} --gpu-metrics-frequency=$GPM_HZ"
MASTER_PORT=$(( 29500 + ${SLURM_JOB_ID:-0} % 1000 ))

SCRATCH=/tmp/vstack_ncclgpm_${SLURM_JOB_ID}
RUN=$SCRATCH/run
OUT=$BASE/traces/$LABEL
mkdir -p $RUN $OUT
cleanup() {
  pkill -KILL -f "$CAL_SCRIPT" 2>/dev/null
  cp -f $RUN/*.csv $RUN/*.csv.gz $RUN/*.json $RUN/*.log $RUN/*.txt $OUT/ 2>/dev/null
  rm -rf $SCRATCH
}
trap cleanup EXIT TERM INT
cd $RUN

echo "=== env ===" > env.txt
nvidia-smi -L >> env.txt 2>&1
nvidia-smi topo -m >> env.txt 2>&1
nvidia-smi -q -d POWER | grep -E "Power Limit|Draw" >> env.txt 2>&1
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >> env.txt
$NSYS profile --gpu-metrics-devices=help >> env.txt 2>&1
$VENV/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'nccl', torch.cuda.nccl.version())" >> env.txt 2>&1
cat env.txt

NGPU=$($VENV/bin/python -c "import ctypes; cu=ctypes.CDLL('libcuda.so.1'); cu.cuInit(0); n=ctypes.c_int(-1); cu.cuDeviceGetCount(ctypes.byref(n)); print(n.value)" 2>/dev/null)
NEED=${NEED_GPUS:-8}
echo "gpu_count=${NGPU:-none} need=$NEED"
[ "${NGPU:-0}" -ge "$NEED" ] || { echo GPU_PREFLIGHT_FAILED; exit 2; }

$VENV/bin/python $BASE/scripts/power_sampler.py $RUN/power.csv 0.05 &
PWPID=$!
sleep 5
awk -F, 'NR>1 && $4 != "" {ok=1; exit} END {exit !ok}' $RUN/power.csv \
  && echo POWER_SAMPLER_OK || { echo POWER_SAMPLER_DEAD; head -3 power.csv; kill -TERM $PWPID; exit 4; }
NVLPID=""
if [ "${NVLINK_LOG:-1}" = 1 ]; then
  ( while :; do echo "T $(date +%s.%N)"; nvidia-smi nvlink -gt d; sleep 2; done ) \
    > $RUN/nvlink_counters.log 2>&1 &
  NVLPID=$!
fi

TORCHRUN="$VENV/bin/torchrun"
[ -x "$TORCHRUN" ] || TORCHRUN="$VENV/bin/python -m torch.distributed.run"

date +%s.%N > idle_nosampler_start.txt; sleep 20; date +%s.%N > idle_nosampler_stop.txt

SESS=${LABEL}_${SLURM_JOB_ID}
date +%s.%N > capture_wall_launch.txt
$NSYS launch --session-new=$SESS -t cuda --cuda-graph-trace=node \
  timeout -k 30 1500 $TORCHRUN --nnodes=1 --nproc_per_node=$NEED \
    --master_addr=127.0.0.1 --master_port=$MASTER_PORT \
    $BASE/scripts/$CAL_SCRIPT $RUN/segments.json ${NCCL_CAL_ARGS:-} \
  > nccl_cal.log 2>&1 &
APPPID=$!
for i in $(seq 1 90); do
  grep -q "segment idle start" nccl_cal.log 2>/dev/null && break
  kill -0 $APPPID 2>/dev/null || break
  sleep 1
done
date +%s.%N > capture_wall_start.txt
$NSYS start --session=$SESS -s none --cpuctxsw=none $GPM_ARGS \
  -o $RUN/trace_${LABEL} --force-overwrite=true \
  || { echo "NSYS_START_FAILED retrying"; sleep 3;
       $NSYS start --session=$SESS -s none --cpuctxsw=none $GPM_ARGS \
         -o $RUN/trace_${LABEL} --force-overwrite=true || echo NSYS_START_FAILED_TWICE; }
wait $APPPID; echo "APP_RC=$?"; date
$NSYS stop --session=$SESS || echo "NSYS_STOP_RC=$?"
date +%s.%N > capture_wall_stop.txt
for i in $(seq 1 24); do [ -f $RUN/trace_${LABEL}.nsys-rep ] && break; sleep 5; done
[ -f $RUN/trace_${LABEL}.nsys-rep ] && echo REPORT_OK || echo NO_REPORT
grep -E "segment .* start|\[FAIL\]|\[ABORT\]|NCCL_CAL_DONE" nccl_cal.log | cut -c1-160
grep -E "NCCL INFO (Channel 0[0-9]/0|Trees|Connected)" nccl_cal.log | head -40 > nccl_topology.txt

# post-capture idle floor without the sampler
date +%s.%N > idle_end_nosampler_start.txt; sleep 20; date +%s.%N > idle_end_nosampler_stop.txt
sleep 1; kill -TERM $PWPID 2>/dev/null; [ -n "$NVLPID" ] && kill $NVLPID 2>/dev/null; sleep 2

REP=trace_${LABEL}.nsys-rep
if [ -f $REP ]; then
  $NSYS export --type sqlite --force-overwrite true -o trace_${LABEL}.sqlite $REP
  $VENV/bin/python $BASE/scripts/extract_kernels.py trace_${LABEL}.sqlite $RUN/kernels_${LABEL}.csv.gz 2>&1 | tee -a extract.log
  [ "$GPM_HZ" -gt 0 ] && $VENV/bin/python $BASE/scripts/extract_gpu_metrics.py trace_${LABEL}.sqlite $RUN/gpumetrics_${LABEL}.csv.gz 2>&1 | tee -a extract.log
  zstd -q -3 -T8 $REP -o $OUT/$REP.zst
fi
cp -f $RUN/*.csv $RUN/*.csv.gz $RUN/*.json $RUN/*.log $RUN/*.txt $OUT/ 2>/dev/null
ls -la $OUT
$VENV/bin/python -c "
import json
d=json.load(open('$RUN/segments.json'))
for s in d.get('segments',[]): print(s['name'], round(s['t_stop']-s['t_start'],1), 's ok=', s.get('ok'))
print('failures:', d.get('failures'))" 2>&1
echo NCCL_GPM_DONE
