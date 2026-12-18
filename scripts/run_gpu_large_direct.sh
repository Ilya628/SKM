#!/bin/bash
# Direct large-grid GPU measurements; no pilot or correctness reruns.
set -eu
cd "$(dirname "$0")/.."
module load SpectrumMPI/10.1.0
export OMP_NUM_THREADS=1 OMP_DYNAMIC=FALSE
out="$PWD/results/gpu_large_${LSB_JOBID}"
mkdir -p "$out"
hostname > "$out/host.txt"
cp stage4_cuda/src/poisson_cuda.cu "$out/poisson_cuda.cu"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv > "$out/gpus.csv"
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.total --format=csv -l 1 > "$out/gpu_load.csv" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT
for p in 1 2; do
    for r in 1 2 3; do
        echo "Starting GPU=$p repeat=$r at $(date -Iseconds)"
        date -Iseconds > "$out/gpu${p}_r${r}.start"
        mpiexec -n "$p" ./stage4_cuda/build/poisson_cuda --nx 13000 --ny 19500 --benchmark-iterations 1000 \
            > "$out/gpu${p}_r${r}.json" 2> "$out/gpu${p}_r${r}.err"
        date -Iseconds > "$out/gpu${p}_r${r}.end"
        echo "Completed GPU=$p repeat=$r"
    done
done
python3 scripts/summarize_gpu_large.py "$out"
