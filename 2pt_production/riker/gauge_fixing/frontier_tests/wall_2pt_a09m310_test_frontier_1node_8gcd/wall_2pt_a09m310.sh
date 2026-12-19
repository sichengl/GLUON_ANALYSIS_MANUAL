#!/bin/bash
# Inside a Frontier interactive allocation, one node. No nested job submission.
set -eo pipefail
cd "$(dirname "$0")"
src=$PWD
mode=${1:-all}
retry=${2:-}
if [[ $# -gt 2 || ! "$mode" =~ ^(all|pair|check)$ || ( -n "$retry" && ( "$retry" != --retry || "$mode" == check ) ) ]]; then
    echo "usage: bash wall_2pt_a09m310.sh check | {pair|all} [--retry]" >&2
    exit 2
fi
md5sum --quiet -c md5sums.txt
export PYTHONDONTWRITEBYTECODE=1
python3 -B setup_wall_2pt_a09m310.py
[[ "$mode" == check ]] && exit 0
if [[ ! "${SLURM_JOB_ID:-}" =~ ^[1-9][0-9]*$ || "${SLURM_JOB_NUM_NODES:-${SLURM_NNODES:-0}}" != 1 ]]; then
    echo "First obtain a one-node Frontier allocation with salloc. No job launched." >&2
    exit 2
fi
cluster=${SLURM_CLUSTER_NAME:-}
if [[ -z $cluster ]]; then cluster=$(scontrol show config | awk '$1=="ClusterName"{print tolower($3)}'); fi
[[ "$cluster" == *frontier* ]] || { echo "Wrong Slurm cluster: $cluster" >&2; exit 2; }
root=$(python3 -B setup_wall_2pt_a09m310.py --root)
seed=$(python3 -B setup_wall_2pt_a09m310.py --seed)
run=$root/$SLURM_JOB_ID
mkdir -p "$root"
if [[ "$retry" == --retry ]]; then
    # Never run another set of solves on top of an active job step.
    [[ -d "$run" ]] || { echo "No prior attempt in $run. Omit --retry." >&2; exit 2; }
    steps=$(squeue --steps -h -j "$SLURM_JOB_ID" -o '%i')
    if grep -Eq '^[[:space:]]*[0-9]+\.[0-9]+' <<< "$steps"; then
        echo "An srun step is active. Check squeue --steps before retrying." >&2
        exit 2
    fi
    run=$(mktemp -d "$run/retry.XXXXXX")
elif ! mkdir "$run"; then
    echo "Refusing to overwrite $run. Inspect session.log and existing steps. For a fresh attempt use $mode --retry." >&2
    exit 1
fi
echo "RUN=$run"
cp ./*.py wall_2pt_a09m310.sh md5sums.txt README.txt "$run/"
cd "$run"
mkdir quda cupy tmp
exec > >(tee -a "$run/session.log") 2>&1
echo "Frontier | lgt132 | milca09m310_32c96 | e cfg204 | t0=0 | p=0 | mode=$mode | Riker=239951 cpu64/trial1 | 1 node 8 GCDs | job=$SLURM_JOB_ID | $src/wall_2pt_a09m310.sh | $(date -u +%FT%TZ)"
if [[ -s "$seed" && -r "$seed" ]]; then
    cp "$seed" quda/tunecache.tsv
    chmod u+w quda/tunecache.tsv
    echo "Copied production tunecache.tsv into $run/quda/"
fi
# A legacy cray-python module load may fail even with the working Python 3.10
# myenv. Finish the site script and test the actual runtime before any inversions.
[[ -r /ccs/home/syritsyn/build/frontier/pyquda-2025/env.sh ]] || { echo "Missing Frontier environment" >&2; exit 1; }
set +e
. /ccs/home/syritsyn/build/frontier/pyquda-2025/env.sh </dev/null
env_status=$?
set -euo pipefail
if (( env_status != 0 )); then
    echo "Environment script returned $env_status. Checking actual Python, PyQUDA and GPU bindings." >&2
fi
cd "$run"
unset PYTHONOPTIMIZE QUDA_RESOURCE_PATH HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES
export PYTHONPATH="$run:${PYTHONPATH:-}:/ccs/home/$USER/packages"
export QUDA_ENABLE_TUNING=1 QUDA_ENABLE_P2P=0 QUDA_ENABLE_MPS=1 QUDA_ENABLE_DEVICE_MEMORY_POOL=0
export QUDA_ENABLE_GDR=0
export CUPY_CACHE_DIR="$run/cupy" TMPDIR="$run/tmp"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
gtl=/opt/cray/pe/mpich/8.1.31/gtl/lib/libmpi_gtl_hsa.so
if [[ -r "$gtl" ]]; then export LD_PRELOAD="$gtl"; fi

# Use the same bindings as the measurement, with no access to the caller's stdin.
launch=(srun --input=none -u -N1 -n8 --ntasks-per-node=8 -c7 --gpus-per-task=1 --gpu-bind=verbose,closest
        --cpu-bind=verbose --kill-on-bad-exit=1 python3 -B -u -m mpi4py)
echo "$(date -u +%FT%TZ) Checking PyQUDA and GPU visibility on 8 ranks"
if "${launch[@]}" -c '
import sys, cupy
from mpi4py import MPI
from pyquda_utils import core, gamma, io
comm = MPI.COMM_WORLD
n = cupy.cuda.runtime.getDeviceCount()
print("PROBE", comm.rank, "Python", sys.executable, "core", core.__file__, "visible GCDs", n, flush=True)
if comm.size != 8 or n != 1 or not hasattr(io, "readNERSCGauge") or not hasattr(core, "invert"):
    raise RuntimeError("Require PyQUDA with NERSC support, 8 MPI ranks and one GCD per rank")
' > probe.log 2>&1; then
    echo "GPU PROBE PASS | $run/probe.log"
else
    rc=$?
    tail -40 probe.log >&2
    echo "Runtime probe failed. No measurement started. Inspect $run/probe.log" >&2
    exit "$rc"
fi

cases=(raw glu)
if [[ "$mode" == all ]]; then cases+=(ovr); fi
for word in "${cases[@]}"; do
    mkdir "$word"
    export QUDA_PROFILE_OUTPUT_BASE="$run/$word/profile_"
    echo "$(date -u +%FT%TZ) START $word"
    if "${launch[@]}" wall_2pt_a09m310.py "$word" \
        > "$word/step.log" 2>&1; then
        test -s "$word/correlators.npz" && test -s "$word/result.json" || exit 1
        touch "$word/step.ok"
        grep -E 'pre-HYP:|after 1 HYP:|MG setup |END_INVERT|MEASURED' "$word/step.log" || true
    else
        code=$?
        echo "FAILED $word srun=$code. See $run/$word/step.log" >&2
        tail -40 "$word/step.log" >&2
        exit "$code"
    fi
    # Publish a raw vs GLU comparison before spending time on the OVR run.
    if [[ "$word" == glu ]]; then
        if python3 -B compare_wall_2pt_a09m310.py "$run" pair; then
            echo "Raw/GLU report ready"
        else
            rc=$?
            if [[ $rc != 3 || $mode != all ]]; then exit "$rc"; fi
            echo "Pair needs review. Continuing with OVR, final report checks all controls."
        fi
    elif [[ "$word" == ovr ]]; then
        python3 -B compare_wall_2pt_a09m310.py "$run" all
    fi
done
echo "DONE $(date -u +%FT%TZ) | $run/$mode/summary.txt | $run/$mode/report.html"
