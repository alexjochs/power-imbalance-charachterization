#!/bin/bash
# Single-GPU power calibration on the real serving kernels (Marlin, DeepGEMM
#SBATCH --job-name=vstack_kernel_cal
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -x
BASE=${VSTACK_BASE:-$SLURM_SUBMIT_DIR}
TOOLBASE=${VSTACK_TOOLBASE:-$BASE/toolchain}
VENV=${VENV:-$TOOLBASE/venvs/vllm}
NSYS=${NSYS:-$TOOLBASE/tools/nsys-2026.1.3/opt/nvidia/nsight-systems/2026.1.3/bin/nsys}
export CUDA_HOME=$VENV/lib/python3.12/site-packages/nvidia/cu13
export PATH=$CUDA_HOME/bin:$VENV/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}
export DG_JIT_CACHE_DIR=$BASE/dg_cache
SCRATCH=/tmp/vstack_kcal_$SLURM_JOB_ID
RUN=$SCRATCH/run
OUT=$BASE/traces/kernel_cal
mkdir -p $RUN $OUT
cleanup() {
  cp -f $RUN/*.csv $RUN/*.json $RUN/*.csv.gz $RUN/*.txt $RUN/*.log $OUT/ 2>/dev/null
  rm -rf $SCRATCH
}
trap cleanup EXIT
cd $RUN

{ nvidia-smi -L; echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES";
  nvidia-smi -q -d POWER | grep -E "Power Limit|Draw"; } > env.txt 2>&1

$VENV/bin/python $BASE/scripts/calibrate_kernels.py $RUN/warmup_segments.json \
  --seg-s 1 --burst-total-s 1 > warmup.log 2>&1
echo "WARMUP_RC=$?"; tail -20 warmup.log

$VENV/bin/python $BASE/scripts/power_sampler.py $RUN/power.csv 0.05 &
PWPID=$!
sleep 2

$NSYS profile -t cuda --cuda-graph-trace=node -s none --cpuctxsw=none \
  -o $RUN/trace_kernel_cal --force-overwrite=true \
  $VENV/bin/python $BASE/scripts/calibrate_kernels.py $RUN/segments.json \
  > calibrate.log 2>&1
RC=$?

sleep 2
kill -TERM $PWPID
[ $RC -ne 0 ] && { echo CALIBRATE_FAILED rc=$RC; tail -40 calibrate.log; exit 1; }

$NSYS export --type sqlite --force-overwrite true -o $RUN/trace_kernel_cal.sqlite $RUN/trace_kernel_cal.nsys-rep
$VENV/bin/python $BASE/scripts/extract_kernels.py $RUN/trace_kernel_cal.sqlite $RUN/kernels_kernel_cal_all.csv.gz
grep -E "^\[SKIP\]|workloads available|segments," calibrate.log
ls -la $RUN
echo RUN_DONE
