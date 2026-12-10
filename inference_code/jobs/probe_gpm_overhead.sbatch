#!/bin/bash
# Power overhead of nsys GPU-metrics sampling versus sampling rate, 2 GPUs.
#SBATCH --job-name=vstack_probe_gpmoh
#SBATCH --gres=gpu:2
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -x
BASE=${VSTACK_BASE:-$SLURM_SUBMIT_DIR}
TOOLBASE=${VSTACK_TOOLBASE:-$BASE/toolchain}
VENV=${VENV:-$TOOLBASE/venvs/vllm}
export VIRTUAL_ENV=$VENV PATH=$VENV/bin:$PATH
export CUDA_HOME=$VENV/lib/python3.12/site-packages/nvidia/cu13
export PATH=$CUDA_HOME/bin:$PATH LD_LIBRARY_PATH=$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}
NSYS=${NSYS:-$TOOLBASE/tools/nsys-2026.1.3/opt/nvidia/nsight-systems/2026.1.3/bin/nsys}
LABEL=${LABEL:-probe_gpm_overhead}
SCRATCH=/tmp/vstack_probe_${SLURM_JOB_ID}
RUN=$SCRATCH/run
OUT=$BASE/traces/$LABEL
mkdir -p $RUN $OUT
cleanup() { cp -f $RUN/*.csv $RUN/*.json $RUN/*.log $RUN/*.txt $OUT/ 2>/dev/null; rm -rf $SCRATCH; }
trap cleanup EXIT TERM INT
cd $RUN
nvidia-smi -L > env.txt; nvidia-smi topo -m >> env.txt 2>&1
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" >> env.txt
$VENV/bin/python $BASE/scripts/power_sampler.py $RUN/power.csv 0.05 &
PWPID=$!
sleep 8
PY="$VENV/bin/python $BASE/scripts/gpm_overhead.py $RUN/segments.json"
run_plain()   { $PY "$1" > run_$1.log 2>&1; echo "RC_$1=$?"; sleep 5; }
run_nsys()    { $NSYS profile -o $RUN/trace_$1 --force-overwrite=true -s none --cpuctxsw=none "${@:2}" $PY "$1" > run_$1.log 2>&1; echo "RC_$1=$?"; sleep 5; }
run_plain nonsys
run_nsys  cudatrace     -t cuda
run_nsys  gpm100        -t cuda --gpu-metrics-devices=all --gpu-metrics-frequency=100
run_nsys  gpm1k         -t cuda --gpu-metrics-devices=all --gpu-metrics-frequency=1000
run_nsys  gpm10k        -t cuda --gpu-metrics-devices=all --gpu-metrics-frequency=10000
run_nsys  gpm10k_only   -t none --gpu-metrics-devices=all --gpu-metrics-frequency=10000
run_nsys  gpm1k_only    -t none --gpu-metrics-devices=all --gpu-metrics-frequency=1000
run_plain nonsys_end
sleep 3; kill -TERM $PWPID; sleep 2
grep -h GPM_OVERHEAD_DONE run_*.log
cp -f $RUN/*.csv $RUN/*.json $RUN/*.log $RUN/*.txt $OUT/
ls -la $OUT; echo RUN_DONE
