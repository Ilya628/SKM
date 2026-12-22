#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
module load SpectrumMPI/10.1.0
export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE OMP_THREAD_LIMIT=160
hostname
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
./build/seq --nx 80 --ny 80 --profile --output results/check_seq.csv > results/check_seq.json 2> results/check_seq.err
./build/omp --nx 80 --ny 80 --threads 4 --profile --output results/check_omp.csv > results/check_omp.json 2> results/check_omp.err
mpiexec -n 4 ./build/mpi --nx 80 --ny 80 --profile --output results/check_mpi.csv > results/check_mpi.json 2> results/check_mpi.err
mpiexec -n 2 ./build/hybrid --nx 80 --ny 80 --threads 4 --profile --output results/check_hybrid.csv > results/check_hybrid.json 2> results/check_hybrid.err
mpiexec -n 1 ./stage4_cuda/build/poisson_cuda --nx 80 --ny 80 --profile --output results/check_cuda1.csv > results/check_cuda1.json 2> results/check_cuda1.err
mpiexec -n 2 ./stage4_cuda/build/poisson_cuda --nx 80 --ny 80 --profile --output results/check_cuda2.csv > results/check_cuda2.json 2> results/check_cuda2.err
python3 - <<'PY'
import csv,json
from pathlib import Path
r=Path('results')
a=[float(v['u']) for v in csv.DictReader(open(str(r/'check_seq.csv')))]
for stage in ('omp','mpi','hybrid','cuda1','cuda2'):
    info=json.load(open(str(r/('check_'+stage+'.json'))))
    assert info['converged'],stage
    b=[float(v['u']) for v in csv.DictReader(open(str(r/('check_'+stage+'.csv'))))]
    error=max(abs(x-y) for x,y in zip(a,b)); assert len(a)==len(b) and error<1e-9,(stage,error)
    print(stage,'max_difference',error)
PY
