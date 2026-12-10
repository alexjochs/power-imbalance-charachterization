#!/bin/bash
# Burst-mode calibration run: the real model, driven hard on/off, traced.
# Env (defaults): LABEL (burst_cal) MODEL (required) TP (8) PORT (8441)
#   PREFILL_IN (8192) DECODE_IN (128) DECODE_CONC (128) MAXLEN () EXTRA_SERVE ()
#   HEALTH_ITERS (720) GRAPH_TRACE (node) MIN_TMP_GB (1000) SHARE_KEEP_GB (60)
#   HF_CACHE (/tmp)
set -x
BASE=${VSTACK_BASE:-$(cd "$(dirname "$0")/.." && pwd)}
TOOLBASE=${VSTACK_TOOLBASE:-$BASE/toolchain}
VENV=${VENV:-$TOOLBASE/venvs/vllm}
export VIRTUAL_ENV=$VENV PATH=$VENV/bin:$PATH
export CUDA_HOME=$VENV/lib/python3.12/site-packages/nvidia/cu13
export PATH=$CUDA_HOME/bin:$PATH LD_LIBRARY_PATH=$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}
export DG_JIT_CACHE_DIR=$BASE/dg_cache
NSYS=${NSYS:-$TOOLBASE/tools/nsys-2026.1.3/opt/nvidia/nsight-systems/2026.1.3/bin/nsys}
LABEL=${LABEL:-burst_cal}; TP=${TP:-8}; PORT=${PORT:-8441}
PREFILL_IN=${PREFILL_IN:-8192}; DECODE_IN=${DECODE_IN:-128}
DECODE_CONC=${DECODE_CONC:-128}
HEALTH_ITERS=${HEALTH_ITERS:-720}
GRAPH_TRACE=${GRAPH_TRACE:-node}
MIN_TMP_GB=${MIN_TMP_GB:-1000}
SHARE_KEEP_GB=${SHARE_KEEP_GB:-60}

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
trap cleanup EXIT TERM INT
export HF_HOME=${HF_CACHE:-$SCRATCH/hf}
[ -f $BASE/hf_token ] && export HF_TOKEN=$(cat $BASE/hf_token)
cd $RUN

echo "=== env ===" > env.txt
nvidia-smi -L >> env.txt; nvidia-smi topo -m >> env.txt 2>&1
$VENV/bin/python -c "import vllm; print('vllm', vllm.__version__)" >> env.txt
$NSYS --version >> env.txt
nvidia-smi -q -d POWER | grep -E "Power Limit|Draw" >> env.txt

drv_gpu_count() {
  $VENV/bin/python -c "import ctypes; cu=ctypes.CDLL('libcuda.so.1'); cu.cuInit(0); n=ctypes.c_int(-1); cu.cuDeviceGetCount(ctypes.byref(n)); print(n.value)" 2>/dev/null
}
gpu_snapshot() {
  { echo "driver_device_count=$(drv_gpu_count) need=$TP date=$(date +%s)";
    nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv;
    nvidia-smi --query-gpu=index,uuid,compute_mode,memory.used --format=csv; } >> preflight.txt 2>&1
}
wait_for_gpus() {
  for i in $(seq 1 ${GPU_WAIT_ITERS:-40}); do
    N=$(drv_gpu_count); echo "gpu_check driver_n=${N:-none} need=$TP"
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
    pkill -KILL -f "VLLM::" 2>/dev/null; sleep 10
  done
  return 1
}
gpu_snapshot; cat preflight.txt

for d in /tmp/vstack_[0-9]*; do
  [ "$d" = "$SCRATCH" ] || rm -rf "$d" 2>/dev/null   # our own crashed jobs
done
df -h /tmp | tail -1
TMP_FREE_GB=$(df -BG --output=avail /tmp | tail -1 | tr -dc '0-9')
echo "tmp_free_gb=${TMP_FREE_GB:-unknown} need=$MIN_TMP_GB"
if [ "${TMP_FREE_GB:-0}" -lt "$MIN_TMP_GB" ]; then
  echo "TMP_TOO_FULL free=${TMP_FREE_GB}G need=${MIN_TMP_GB}G"
  du -sh /tmp/* 2>/dev/null | sort -h | tail -15
  exit 3
fi

date
for ATTEMPT in 1 2; do
  $VENV/bin/hf download "$MODEL" > download.log 2>&1 && { DL_OK=1; break; }
  echo "DOWNLOAD_ATTEMPT_${ATTEMPT}_FAILED"; tail -20 download.log
  df -h /tmp | tail -1
done
[ "${DL_OK:-0}" = 1 ] || { echo DOWNLOAD_FAILED; exit 1; }
date; df -h /tmp | tail -1

$VENV/bin/python $BASE/scripts/power_sampler.py $RUN/power.csv 0.05 &
PWPID=$!
sleep 5
if awk -F, 'NR>1 && $4 != "" {ok=1; exit} END {exit !ok}' $RUN/power.csv; then
  echo "POWER_SAMPLER_OK rows=$(wc -l < $RUN/power.csv)"
else
  echo POWER_SAMPLER_DEAD; head -3 $RUN/power.csv
  kill -TERM $PWPID 2>/dev/null; exit 4
fi

MAXLEN_ARG=""; [ -n "${MAXLEN:-}" ] && MAXLEN_ARG="--max-model-len $MAXLEN"
SRV_OK=0
for ATTEMPT in 1 2 3; do
  wait_for_gpus || { echo GPU_PREFLIGHT_FAILED; gpu_snapshot; exit 2; }
  SESS=${LABEL}_${SLURM_JOB_ID}_a$ATTEMPT
  $NSYS launch --session-new=$SESS -t cuda --cuda-graph-trace=$GRAPH_TRACE \
    $VENV/bin/vllm serve "$MODEL" --tensor-parallel-size $TP --port $PORT $MAXLEN_ARG ${EXTRA_SERVE:-} \
    > serve_a$ATTEMPT.log 2>&1 &
  SRVPID=$!
  ln -sf serve_a$ATTEMPT.log serve.log
  for i in $(seq 1 $HEALTH_ITERS); do
    curl -sf localhost:$PORT/health > /dev/null && break
    kill -0 $SRVPID 2>/dev/null || break
    sleep 10
  done
  curl -sf localhost:$PORT/health > /dev/null && { SRV_OK=1; break; }
  echo "SERVE_ATTEMPT_${ATTEMPT}_FAILED"; gpu_snapshot; tail -60 serve_a$ATTEMPT.log
  kill_serve; wait_gpu_free || { echo GPU_MEM_NOT_FREED; gpu_snapshot; }
done
[ "$SRV_OK" = 1 ] || { echo SERVER_NEVER_HEALTHY; exit 1; }
echo SERVER_UP; date

DRIVE="$VENV/bin/python $BASE/scripts/burst_driver.py"
DRVARGS="--port $PORT --model $MODEL --prefill-in $PREFILL_IN --decode-in $DECODE_IN --decode-concurrency $DECODE_CONC"

$DRIVE $RUN/segments_warmup.json $DRVARGS --warmup 3 > drive_warmup.log 2>&1
WRC=$?
echo "WARMUP_DONE rc=$WRC"; date
[ "$WRC" = 0 ] || { echo WARMUP_FAILED; tail -20 drive_warmup.log; exit 5; }

if [ "${SMOKE:-0}" = 1 ]; then
  PATTERNS="idle:5 pf_steady:10 idle:5 pf_burst:2:2:2 dec_burst:2:2:2 \
            dec_steady:10 pf_len:512:5 dec_bs:8:5 idle:5"
else
  PATTERNS="idle:15 pf_steady:45 idle:15 \
            pf_burst:4:4:6 pf_burst:1:1:20 idle:10 \
            dec_steady:40 idle:10 \
            dec_burst:4:4:5 dec_burst:1:1:20 idle:15 \
            pf_len:1024:25 pf_len:24576:25 idle:10 \
            dec_bs:8:25 dec_bs:32:25 dec_bs:384:25 idle:15"
fi
PATARGS=""
for P in $PATTERNS; do PATARGS="$PATARGS --pattern $P"; done

TAG=all
date +%s.%N > capture_wall_${TAG}_start.txt
NSYS_OK=0
for A in 1 2; do
  $NSYS start --session=$SESS -s none --cpuctxsw=none \
    -o $RUN/trace_${LABEL}_${TAG} --force-overwrite=true > nsys_start.log 2>&1
  RC=$?; echo "--- nsys start attempt $A rc=$RC ---"; cat nsys_start.log
  [ $RC = 0 ] && { NSYS_OK=1; break; }
  sleep 10
done
[ "$NSYS_OK" = 1 ] || echo "NSYS_START_FAILED (program will run untraced)"

$DRIVE $RUN/segments_${TAG}.json $DRVARGS --warmup 0 $PATARGS > drive_${TAG}.log 2>&1
echo "DRIVE_RC=$?"; tail -5 drive_${TAG}.log

$NSYS stop --session=$SESS > nsys_stop.log 2>&1
echo "--- nsys stop rc=$? ---"; cat nsys_stop.log
date +%s.%N > capture_wall_${TAG}_stop.txt

for i in $(seq 1 60); do
  [ -s "$RUN/trace_${LABEL}_${TAG}.nsys-rep" ] && break
  sleep 5
done
if [ -s "$RUN/trace_${LABEL}_${TAG}.nsys-rep" ]; then
  echo "CAPTURE_DONE size=$(stat -c %s $RUN/trace_${LABEL}_${TAG}.nsys-rep)"
else
  echo "CAPTURE_MISSING (no .nsys-rep produced)"
fi
date

pkill -TERM -f "vllm serve.*--port $PORT"; sleep 20; kill_serve
kill -TERM $SRVPID 2>/dev/null; sleep 5
kill -TERM $PWPID

case "$HF_HOME" in "$SCRATCH"/*) rm -rf "$HF_HOME";; esac
df -h /tmp | tail -1

for REP in trace_${LABEL}_*.nsys-rep; do
  T=${REP%.nsys-rep}; T=${T#trace_${LABEL}_}
  $NSYS export --type sqlite --force-overwrite true -o ${REP%.nsys-rep}.sqlite $REP
  $VENV/bin/python $BASE/scripts/extract_kernels.py ${REP%.nsys-rep}.sqlite $RUN/kernels_${LABEL}_${T}.csv.gz
  [ -f $BASE/scripts/extract_memcpy.py ] && \
    $VENV/bin/python $BASE/scripts/extract_memcpy.py ${REP%.nsys-rep}.sqlite $RUN/memcpy_${LABEL}_${T}.csv.gz
done
ls -la $RUN

cp -f $RUN/kernels_*.csv.gz $RUN/memcpy_*.csv.gz $RUN/*.meta.json $RUN/power.csv \
      $RUN/env.txt $RUN/preflight.txt $RUN/download.log $RUN/nsys_*.log \
      $RUN/capture_wall_*.txt $RUN/segments_*.json $RUN/drive_*.log $OUT/ 2>/dev/null
tail -c 2M serve.log > $OUT/serve_tail.log

copy_trace() {
  f=$1
  SZ=$(stat -c %s "$f" 2>/dev/null) || return 0
  AVAIL=$(df -B1 --output=avail $OUT | tail -1 | tr -dc '0-9')
  NEED=$(( SZ / 2 + SHARE_KEEP_GB * 1000000000 ))   # zstd -3 gets ~2x on these
  if [ "${AVAIL:-0}" -gt "$NEED" ]; then
    zstd -q -3 -T8 "$f" -o $OUT/$f.zst && echo "TRACE_COPIED $f raw=$SZ"
  else
    echo "TRACE_SKIPPED $f raw=$SZ share_avail=${AVAIL:-unknown} need=$NEED"
  fi
}
for f in trace_${LABEL}_*.sqlite; do copy_trace "$f"; done
for f in trace_${LABEL}_*.nsys-rep; do copy_trace "$f"; done
ls -la $OUT
echo RUN_DONE
