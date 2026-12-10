#!/bin/bash
# Traced vLLM serving run for the voltage-stacking PDN study.
# Env (defaults): LABEL (run) MODEL (required) TP (1) PORT (8311) QPS () SWEEP (1)
#   QPS_FRACS (0.3 0.6 0.9) PREFILL (1) DECODE (1) PREFILL_IN (8192) PREFILL_NP (384)
#   DECODE_IN (128) DECODE_OUT (1024) DECODE_NP (512) DATASET (sharegpt)
#   CAPTURE_S (40) RAMP_S (30) DECODE_RAMP_S (90) BENCH_WAIT_S (1200)
#   WARMUP_PROMPTS (100) MAXLEN () EXTRA_SERVE () HEALTH_ITERS (720)
#   HF_CACHE (/tmp) GRAPH_TRACE (node) NVLINK_LOG (1) GPM_HZ (0) COPY_SQLITE (1)
set -x
BASE=${VSTACK_BASE:-$(cd "$(dirname "$0")/.." && pwd)}
TOOLBASE=${VSTACK_TOOLBASE:-$BASE/toolchain}
VENV=${VENV:-$TOOLBASE/venvs/vllm}
export VIRTUAL_ENV=$VENV PATH=$VENV/bin:$PATH
# user-space CUDA toolchain (DeepGEMM etc. JIT-compile with nvcc at runtime)
export CUDA_HOME=$VENV/lib/python3.12/site-packages/nvidia/cu13
export PATH=$CUDA_HOME/bin:$PATH LD_LIBRARY_PATH=$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}
export DG_JIT_CACHE_DIR=$BASE/dg_cache
NSYS=${NSYS:-$TOOLBASE/tools/nsys-2026.1.3/opt/nvidia/nsight-systems/2026.1.3/bin/nsys}
LABEL=${LABEL:-run}; TP=${TP:-1}; PORT=${PORT:-8311}
DATASET=${DATASET:-sharegpt}; CAPTURE_S=${CAPTURE_S:-40}; RAMP_S=${RAMP_S:-30}
WARMUP_PROMPTS=${WARMUP_PROMPTS:-100}; QPS_FRACS=${QPS_FRACS:-"0.3 0.6 0.9"}
SWEEP=${SWEEP:-1}; PREFILL=${PREFILL:-1}; DECODE=${DECODE:-1}
PREFILL_IN=${PREFILL_IN:-8192}; PREFILL_NP=${PREFILL_NP:-384}
DECODE_IN=${DECODE_IN:-128}; DECODE_OUT=${DECODE_OUT:-1024}; DECODE_NP=${DECODE_NP:-512}
HEALTH_ITERS=${HEALTH_ITERS:-720}
GRAPH_TRACE=${GRAPH_TRACE:-node}
GPM_HZ=${GPM_HZ:-0}
GPM_ARGS=""; [ "$GPM_HZ" -gt 0 ] && GPM_ARGS="--gpu-metrics-devices=all --gpu-metrics-frequency=$GPM_HZ"

SCRATCH=/tmp/vstack_${SLURM_JOB_ID}
RUN=$SCRATCH/run
OUT=$BASE/traces/$LABEL
mkdir -p $RUN $OUT $BASE/dg_cache
cleanup() {
  pkill -KILL -f "vllm serve.*--port $PORT" 2>/dev/null
  pkill -KILL -f "VLLM::" 2>/dev/null
  cp -f $RUN/*.txt $RUN/*.log $RUN/*.csv $RUN/*.json $RUN/*.csv.gz $OUT/ 2>/dev/null
  rm -rf $SCRATCH
}
trap cleanup EXIT
export HF_HOME=${HF_CACHE:-$SCRATCH/hf}
[ -f $BASE/hf_token ] && export HF_TOKEN=$(cat $BASE/hf_token)
SESS=${LABEL}_$SLURM_JOB_ID
cd $RUN

echo "=== env ===" > env.txt
nvidia-smi -L >> env.txt; nvidia-smi topo -m >> env.txt 2>&1
$VENV/bin/python - >> env.txt <<'PY'
import torch
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"cuda{i}: {p.name} sm_count={p.multi_processor_count} mem={p.total_memory>>30}GiB cc={p.major}.{p.minor}")
PY
$VENV/bin/python -c "import vllm; print('vllm', vllm.__version__)" >> env.txt
$NSYS --version >> env.txt
nvidia-smi -q -d POWER | grep -E "Power Limit|Draw" >> env.txt

drv_gpu_count() {
  $VENV/bin/python -c "import ctypes; cu=ctypes.CDLL('libcuda.so.1'); cu.cuInit(0); n=ctypes.c_int(-1); cu.cuDeviceGetCount(ctypes.byref(n)); print(n.value)" 2>/dev/null
}
gpu_snapshot() {
  { echo "driver_device_count=$(drv_gpu_count) need=$TP date=$(date +%s)";
    nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv;
    nvidia-smi --query-gpu=index,uuid,compute_mode,memory.used,ecc.errors.uncorrected.volatile.total --format=csv; } >> preflight.txt 2>&1
}
wait_for_gpus() {
  for i in $(seq 1 ${GPU_WAIT_ITERS:-40}); do
    N=$(drv_gpu_count)
    echo "gpu_check driver_n=${N:-none} need=$TP"
    [ "${N:-0}" -ge "$TP" ] && return 0
    sleep 30
  done
  return 1
}
kill_serve() {
  pkill -KILL -f "vllm serve.*--port $PORT" 2>/dev/null
  pkill -KILL -f "VLLM::" 2>/dev/null
}
wait_gpu_free() {
  for i in $(seq 1 ${GPU_FREE_ITERS:-30}); do
    MAXMEM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
    [ "${MAXMEM:-0}" -lt 2048 ] && return 0
    echo "gpu_mem_wait max_used_mib=${MAXMEM}"
    pkill -KILL -f "VLLM::" 2>/dev/null
    sleep 10
  done
  return 1
}
gpu_snapshot; cat preflight.txt

date; $VENV/bin/hf download "$MODEL" > download.log 2>&1 || { echo DOWNLOAD_FAILED; tail -20 download.log; exit 1; }
date; df -h /tmp | tail -1

# --- 20 Hz power sampler for the rest of the run ---
$VENV/bin/python $BASE/scripts/power_sampler.py $RUN/power.csv 0.05 &
PWPID=$!

# --- NVLink data counters, whole run (parsed by nvlink_rates.py) ---
NVLPID=""
if [ "${NVLINK_LOG:-1}" = 1 ]; then
  ( while :; do echo "T $(date +%s.%N)"; nvidia-smi nvlink -gt d; sleep 2; done ) \
    > $RUN/nvlink_counters.log 2>&1 &
  NVLPID=$!
fi

MAXLEN_ARG=""; [ -n "${MAXLEN:-}" ] && MAXLEN_ARG="--max-model-len $MAXLEN"
LAUNCH_N=0
launch_server() {
  SRV_OK=0
  for ATTEMPT in 1 2 3; do
    wait_for_gpus || { echo GPU_PREFLIGHT_FAILED; gpu_snapshot; return 2; }
    LAUNCH_N=$((LAUNCH_N+1))
    SESS=${LABEL}_${SLURM_JOB_ID}_l$LAUNCH_N
    $NSYS launch --session-new=$SESS -t cuda --cuda-graph-trace=$GRAPH_TRACE \
      $VENV/bin/vllm serve "$MODEL" --tensor-parallel-size $TP --port $PORT $MAXLEN_ARG ${EXTRA_SERVE:-} \
      > serve_l$LAUNCH_N.log 2>&1 &
    SRVPID=$!
    ln -sf serve_l$LAUNCH_N.log serve.log
    for i in $(seq 1 $HEALTH_ITERS); do
      curl -sf localhost:$PORT/health > /dev/null && break
      kill -0 $SRVPID 2>/dev/null || break
      sleep 10
    done
    curl -sf localhost:$PORT/health > /dev/null && { SRV_OK=1; return 0; }
    echo "SERVE_ATTEMPT_${LAUNCH_N}_FAILED"; gpu_snapshot; tail -60 serve_l$LAUNCH_N.log
    kill_serve
    wait_gpu_free || { echo GPU_MEM_NOT_FREED; gpu_snapshot; }
  done
  return 1
}
LAST_REPORT_OK=1
session_alive() { $NSYS sessions list 2>/dev/null | grep -q "$SESS"; }
ensure_session() {
  if [ "$LAST_REPORT_OK" = 1 ] && session_alive; then return 0; fi
  echo "NSYS_SESSION_DEAD_${SESS} relaunching server under a fresh session"
  kill_serve
  wait_gpu_free || { echo GPU_MEM_NOT_FREED; gpu_snapshot; }
  launch_server && LAST_REPORT_OK=1
}
launch_server || { echo SERVER_NEVER_HEALTHY; exit 1; }
echo SERVER_UP; date

running_reqs() {
  curl -sf localhost:$PORT/metrics 2>/dev/null \
    | awk '/^vllm:num_requests_running/ {s+=$NF} END {printf "%d", s+0}'
}

if [ "$DATASET" = sharegpt ]; then
  DSARGS="--dataset-name sharegpt --dataset-path $BASE/datasets/ShareGPT_V3_unfiltered_cleaned_split.json"
else
  DSARGS="--dataset-name random --random-input-len 512 --random-output-len 128"
fi
BENCH="$VENV/bin/vllm bench serve --model $MODEL --port $PORT --seed 42"

# warmup + capacity probe (unthrottled)
timeout 1800 $BENCH $DSARGS --num-prompts $WARMUP_PROMPTS --request-rate inf > bench_warmup.log 2>&1
CAP=$(grep -iE "request throughput" bench_warmup.log | grep -oE "[0-9]+\.?[0-9]*" | head -1)
echo "capacity_probe_req_s=$CAP" | tee capacity.txt

capture_window() {
  TAG=$1; RATE=$2; NP=$3; WDS=$4; RAMP=${5:-$RAMP_S}
  ensure_session || { echo "WINDOW_${TAG}_SKIPPED_NO_SESSION"; return 1; }
  timeout 2400 $BENCH $WDS --num-prompts $NP --request-rate $RATE \
    --save-result --result-filename bench_$TAG.json > bench_$TAG.log 2>&1 &
  BENCHPID=$!
  T0=$(date +%s)
  while :; do
    R=$(running_reqs)
    [ "${R:-0}" -gt 0 ] && break
    kill -0 $BENCHPID 2>/dev/null || { echo "BENCH_${TAG}_EXITED_BEFORE_FIRST_REQUEST"; break; }
    [ $(( $(date +%s) - T0 )) -ge ${BENCH_WAIT_S:-1200} ] && { echo "WINDOW_${TAG}_TRIGGER_TIMEOUT"; break; }
    sleep 2
  done
  date +%s.%N > capture_wall_${TAG}_trigger.txt
  sleep $RAMP
  date +%s.%N > capture_wall_${TAG}_start.txt
  $NSYS start --session=$SESS -s none --cpuctxsw=none $GPM_ARGS -o $RUN/trace_${LABEL}_${TAG} --force-overwrite=true \
    || { echo "NSYS_START_FAILED_$TAG retrying"; sleep 5;
         $NSYS start --session=$SESS -s none --cpuctxsw=none $GPM_ARGS -o $RUN/trace_${LABEL}_${TAG} --force-overwrite=true \
           || echo "WINDOW_${TAG}_UNTRACED"; }
  sleep $CAPTURE_S
  $NSYS stop --session=$SESS || echo "NSYS_STOP_FAILED_$TAG"
  date +%s.%N > capture_wall_${TAG}_stop.txt
  LAST_REPORT_OK=0
  for i in $(seq 1 24); do
    [ -f $RUN/trace_${LABEL}_${TAG}.nsys-rep ] && { LAST_REPORT_OK=1; break; }
    sleep 5
  done
  [ "$LAST_REPORT_OK" = 1 ] || echo "WINDOW_${TAG}_NO_REPORT"
  echo "CAPTURE_DONE_$TAG"
  wait $BENCHPID
  grep -iE "request throughput|Mean TTFT|Mean TPOT" bench_$TAG.log | head -6
  sleep 5
}

if [ -n "${QPS:-}" ]; then
  NP=$(python3 -c "import math; print(min(4000, max(200, math.ceil(float('$QPS')*(${RAMP_S}+${CAPTURE_S}+90)))))")
  capture_window "q${QPS}" $QPS $NP "$DSARGS"
else
  if [ "$SWEEP" = 1 ]; then
    for FRAC in $QPS_FRACS; do
      RATE=$(python3 -c "print(max(0.5, round($FRAC*float('${CAP:-1}'),1)))")
      TAG=q$(python3 -c "print(int($FRAC*100))")
      NP=$(python3 -c "import math; print(min(4000, max(150, math.ceil($RATE*(${RAMP_S}+${CAPTURE_S}+60)))))")
      echo "window $TAG rate=$RATE nprompts=$NP"
      capture_window $TAG $RATE $NP "$DSARGS"
    done
  fi
  if [ "$PREFILL" = 1 ]; then
    capture_window prefill inf $PREFILL_NP \
      "--dataset-name random --random-input-len $PREFILL_IN --random-output-len 1"
  fi
  if [ "$DECODE" = 1 ]; then
    capture_window decode inf $DECODE_NP \
      "--dataset-name random --random-input-len $DECODE_IN --random-output-len $DECODE_OUT" \
      ${DECODE_RAMP_S:-90}
  fi
fi

# shutdown: vllm server (child of nsys launch), then samplers
pkill -TERM -f "vllm serve.*--port $PORT"; sleep 20; kill_serve
kill -TERM $SRVPID 2>/dev/null; sleep 5
kill -TERM $PWPID
[ -n "$NVLPID" ] && kill $NVLPID 2>/dev/null

for REP in trace_${LABEL}_*.nsys-rep; do
  T=${REP%.nsys-rep}; T=${T#trace_${LABEL}_}
  $NSYS export --type sqlite --force-overwrite true -o ${REP%.nsys-rep}.sqlite $REP
  $VENV/bin/python $BASE/scripts/extract_kernels.py ${REP%.nsys-rep}.sqlite $RUN/kernels_${LABEL}_${T}.csv.gz
  $VENV/bin/python $BASE/scripts/extract_memcpy.py ${REP%.nsys-rep}.sqlite $RUN/memcpy_${LABEL}_${T}.csv.gz
  [ "$GPM_HZ" -gt 0 ] && $VENV/bin/python $BASE/scripts/extract_gpu_metrics.py ${REP%.nsys-rep}.sqlite $RUN/gpumetrics_${LABEL}_${T}.csv.gz
done
ls -la $RUN

# copy compact artifacts; compress raw traces if they fit the quota headroom
cp -f $RUN/kernels_*.csv.gz $RUN/memcpy_*.csv.gz $RUN/gpumetrics_*.csv.gz $RUN/*.meta.json $RUN/power.csv $RUN/env.txt \
      $RUN/capacity.txt $RUN/nvlink_counters.log \
      $RUN/capture_wall_*.txt $RUN/bench_*.log $RUN/bench_*.json $OUT/ 2>/dev/null
tail -c 2M serve.log > $OUT/serve_tail.log
# NCCL ring layout, present only when the job exports NCCL_DEBUG=INFO
grep -hE "NCCL INFO (Channel [0-9]+/[0-9]+ :|Trees|Connected all rings|Channel [0-9]+/0 : [0-9]+\[)" serve_l*.log > $OUT/nccl_topology.txt 2>/dev/null
[ -s $OUT/nccl_topology.txt ] || rm -f $OUT/nccl_topology.txt
RAWSET="trace_${LABEL}_*.sqlite trace_${LABEL}_*.nsys-rep"
[ "${COPY_SQLITE:-1}" = 0 ] && RAWSET="trace_${LABEL}_*.nsys-rep"
for f in $RAWSET; do
  SZ=$(stat -c %s $f 2>/dev/null) || continue
  [ $SZ -lt 20000000000 ] && zstd -q -3 -T8 $f -o $OUT/$f.zst
done
ls -la $OUT
echo RUN_DONE
