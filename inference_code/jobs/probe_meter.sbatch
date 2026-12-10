#!/bin/bash
#SBATCH --job-name=vstack_probe_meter
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# Meter and counter probe at the millisecond scale, 2 GPUs.
set -x
BASE=${VSTACK_BASE:-$SLURM_SUBMIT_DIR}
TOOLBASE=${VSTACK_TOOLBASE:-$BASE/toolchain}
VENV=${VENV:-$TOOLBASE/venvs/vllm}
export VIRTUAL_ENV=$VENV PATH=$VENV/bin:$PATH
export CUDA_HOME=$VENV/lib/python3.12/site-packages/nvidia/cu13
export PATH=$CUDA_HOME/bin:$PATH LD_LIBRARY_PATH=$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}
NSYS=${NSYS:-$TOOLBASE/tools/nsys-2026.1.3/opt/nvidia/nsight-systems/2026.1.3/bin/nsys}
LABEL=${LABEL:-probe_meter}
SCRATCH=/tmp/vstack_probe_${SLURM_JOB_ID}
RUN=$SCRATCH/run
OUT=$BASE/traces/$LABEL
mkdir -p $RUN $OUT
cleanup() { cp -f $RUN/*.csv $RUN/*.csv.gz $RUN/*.json $RUN/*.log $RUN/*.txt $OUT/ 2>/dev/null; rm -rf $SCRATCH; }
trap cleanup EXIT TERM INT
cd $RUN
nvidia-smi -L > env.txt; nvidia-smi topo -m >> env.txt 2>&1
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >> env.txt
GPUS=${CUDA_VISIBLE_DEVICES:-0,1}
$VENV/bin/python $BASE/scripts/power_sampler.py $RUN/power.csv 0.05 &
PWPID=$!
$VENV/bin/python $BASE/scripts/power_sampler_fast.py $RUN/power_fast.csv "$GPUS" 0 &
PFPID=$!
sleep 8
PY="$VENV/bin/python $BASE/scripts/meter_probe.py"
# 1. no nsys: the meter alone against the known programme
SEG_S=12 $PY $RUN/segments_plain.json plain > run_plain.log 2>&1; echo "RC_plain=$?"
sleep 5
# 2. under 10 kHz counters (metrics only, no CUDA trace): counters vs meter
$NSYS profile -o $RUN/trace_gpm --force-overwrite=true -s none --cpuctxsw=none -t none \
   --gpu-metrics-devices=all --gpu-metrics-frequency=10000 \
   $PY $RUN/segments_gpm.json gpm > run_gpm.log 2>&1; echo "RC_gpm=$?"
sleep 3; kill -TERM $PFPID $PWPID; sleep 3
$NSYS export --type=sqlite --force-overwrite=true -o $RUN/trace_gpm.sqlite $RUN/trace_gpm.nsys-rep
$VENV/bin/python $BASE/scripts/extract_gpu_metrics.py $RUN/trace_gpm.sqlite $RUN/gpumetrics_${LABEL}.csv.gz
$VENV/bin/python - <<'PYEOF'
import pandas as pd
d = pd.read_csv("power_fast.csv")
print("fast sampler rows", len(d), "distinct timestamps per gpu",
      d.dropna(subset=["ts_us"]).groupby("gpu").ts_us.nunique().to_dict())
for g, x in d.dropna(subset=["ts_us"]).groupby("gpu"):
    ts = x.ts_us.drop_duplicates().sort_values().diff().dropna() / 1e3
    print(f"gpu {g}: update interval ms median {ts.median():.3f} p10 {ts.quantile(.1):.3f} p90 {ts.quantile(.9):.3f}; "
          f"calls/s {len(x)/(x.t_call.max()-x.t_call.min()):.0f}; latency_us median {x.latency_us.median()}")
PYEOF
gzip -f $RUN/power_fast.csv
grep -h METER_PROBE_DONE run_*.log
cp -f $RUN/*.csv $RUN/*.csv.gz $RUN/*.json $RUN/*.log $RUN/*.txt $OUT/
ls -la $OUT; echo RUN_DONE
