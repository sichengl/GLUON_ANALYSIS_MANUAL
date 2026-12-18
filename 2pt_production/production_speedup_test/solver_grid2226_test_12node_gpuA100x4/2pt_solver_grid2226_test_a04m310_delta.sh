#!/bin/bash
#SBATCH --account=biqz-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --time=02:00:00
#SBATCH --nodes=12
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=4
#SBATCH --mem=208G
#SBATCH --exclusive
#SBATCH --no-requeue
#SBATCH --array=0
#SBATCH -J a04_grid_ab
#SBATCH -o /work/hdd/biqz/%u/2pt_production/production_speedup_test/solver_grid2226_test_12node_gpuA100x4/logs/solver_grid2226_test_a04m310_delta_direction_z_%A_%a.out
#SBATCH -e /work/hdd/biqz/%u/2pt_production/production_speedup_test/solver_grid2226_test_12node_gpuA100x4/logs/solver_grid2226_test_a04m310_delta_direction_z_%A_%a.err

# SOLVER GRID TEST: copy of 2pt_production_a04m310_unknownstream_delta.sh (md5 1b975aa0).
# One array task on the same 12 nodes runs t48, split and xfast in that order.
# t48 fixes cfg 1002 and saves one HYP gauge. The other two grids read its exact links.
# Use separate MPI processes to make only one MG setup per process, as in production.
# Slurm opens both logs before the job starts. Submit from this folder:
#   mkdir -p "/work/hdd/biqz/$USER/2pt_production/production_speedup_test/solver_grid2226_test_12node_gpuA100x4/logs"
#   BOOST_DIRECTION=z sbatch --time=02:00:00 --array=0 --exclude=gpua068,gpua084 2pt_solver_grid2226_test_a04m310_delta.sh
cd "$SLURM_SUBMIT_DIR" || exit 1
TESTDIR="/work/hdd/biqz/$USER/2pt_production/production_speedup_test/solver_grid2226_test_12node_gpuA100x4"
[ -d "$TESTDIR/logs" ] || { echo "Missing Slurm log directory $TESTDIR/logs"; exit 1; }
SCRIPT=2pt_solver_grid2226_test_a04m310_delta.py
SETUP=setup_2pt_solver_grid2226_test_a04m310_delta.py
SUBMIT=2pt_solver_grid2226_test_a04m310_delta.sh
SMEAR=coulomb_smearing_myownfft.py
COMM=pt2_comm_tools_Equal_energy_perp_q.py          # SOLVER GRID TEST: unmodified local production copy
COMPARE=compare_2pt_solver_grid2226_with_t48.py

# fail fast if a file the script imports is missing
for f in "$SCRIPT" "$SETUP" "$SMEAR" "$COMM" "$COMPARE" md5sums.txt; do
    [ -f "$f" ] || { echo "missing $f in $SLURM_SUBMIT_DIR"; exit 1; }
done

# SOLVER GRID TEST: cfg_list[0] is pinned to 1002 in the setup.
[ "${BOOST_DIRECTION:-z}" = z ] || { echo "This folder tests direction z only"; exit 1; }
BOOST_DIRECTION=z
[ "$SLURM_ARRAY_TASK_ID" = 0 ] && [ "$SLURM_NNODES" = 12 ] || {
    echo "Expected --array=0 on 12 nodes"; exit 1
}
md5sum -c md5sums.txt --quiet || exit 1
export PYTHONDONTWRITEBYTECODE=1
export SOLVER_GRID=t48

# SAFETY (2026-12-02): no core files: a crash of 8 ranks writes ~6 GB per rank into the run folder on /projects (the quota filled up that way on 2026-11-29/30)
ulimit -c 0

# run folder: copies of exactly what runs (python imports these copies), this sbatch script, links to the two log files
mkdir -p "$TESTDIR/runs" || exit 1
RUNDIR="$TESTDIR/runs/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir "$RUNDIR" || exit 1
cp "$SCRIPT" "$SETUP" "$SMEAR" "$COMM" "$COMPARE" README.txt md5sums.txt "$RUNDIR"/ || exit 1
cp "$0" "$RUNDIR/$SUBMIT" || cp "$SUBMIT" "$RUNDIR/$SUBMIT"      # $0 is the copy of this script that Slurm is running
ln -s "$TESTDIR/logs/solver_grid2226_test_a04m310_delta_direction_z_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out" "$TESTDIR/logs/solver_grid2226_test_a04m310_delta_direction_z_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err" "$RUNDIR"/
date; hostname

# environment: conda env pyquda, QUDA_PATH, LD_LIBRARY_PATH (Cray PE defaults: PrgEnv-gnu, cray-mpich, cudatoolkit)
source ~/env_pyquda.sh || exit 1
cd "$RUNDIR" || exit 1
export PYTHONPATH=$RUNDIR:$PYTHONPATH
set -eo pipefail
md5sum -c md5sums.txt --quiet

# QUDA
export CUPY_CACHE_DIR="$RUNDIR/cupy_cache"
export CUDA_CACHE_PATH="$RUNDIR/cuda_cache"
mkdir -p "$CUPY_CACHE_DIR" "$CUDA_CACHE_PATH"
export QUDA_ENABLE_TUNING=1
export QUDA_ENABLE_P2P=3
export QUDA_ENABLE_DEVICE_MEMORY_POOL=0

# run parameters: PRODUCTION: array task i measures one cfg, cfg_list[i] of the setup
ICFG=$SLURM_ARRAY_TASK_ID
# fail fast if this task's first gauge file is not there (the setup builds the name from gauge_file_prefix and cfg_list)
GAUGE=$(python -c "from ${SETUP%.py} import cfg_list, gauge_file_prefix; print(f'{gauge_file_prefix}.{cfg_list[$ICFG]}')")
[ -f "$GAUGE" ] || { echo "missing gauge file $GAUGE"; exit 1; }
echo "task $ICFG: gauge file $GAUGE, boost direction $BOOST_DIRECTION"
echo "Run directory: $RUNDIR"
echo "Delta | milca04m310_64c192 | cfg1002 | 9 src/grid | t48 split xfast | 48 GPUs | $RUNDIR | $(date -u)"
python -B -c "from ${SETUP%.py} import gauge_file_bytes
import os, shutil, sys
if os.path.getsize(sys.argv[1]) != gauge_file_bytes: raise SystemExit('Incomplete MILC gauge')
if shutil.disk_usage(os.getcwd()).free < 30 * 2**30: raise SystemExit('Need 30 GiB free for the shared HYP gauge')" "$GAUGE"
# versions, and the modules the script imports, without starting MPI outside srun (importing pyquda calls MPI_Init)
python -c "import importlib.metadata as m; print(*(f'{p} {m.version(p)}' for p in ['pyquda', 'pyquda-utils', 'cupy-cuda13x', 'mpi4py', 'numpy', 'h5py', 'opt_einsum', 'tqdm']), sep=', ')" || exit 1
nvidia-smi -L
nvidia-smi topo -m

# GPU memory of the 4 GPUs of the first node every 2 s, to see the peak (QUDA and cupy together) on the 40 GB A100s
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total --format=csv,noheader -lms 2000 > "$RUNDIR/gpu_mem_${SLURM_JOB_ID}.csv" &
MONITOR=$!

# cray-mpich has Slurm PMI: launch with srun. --gpu-bind=none: PyQUDA gives node-local rank i GPU i, so every rank must see all GPUs of its node.
# SOLVER GRID TEST: 4 ranks per node on 12 gpuA100x4 nodes; mask_cpu is the production line: rank i on the 16 cores next to GPU i on every node
# (Delta gpuA100x4: GPU0 cores 48-63, GPU1 32-47, GPU2 16-31, GPU3 0-15; check with nvidia-smi topo -m above)
# SAFETY (2026-12-02): --kill-on-bad-exit=1: a rank that dies without a python exception (e.g. killed for host memory) ends all ranks at once.
# SOLVER GRID TEST: only clean the intermediate made in this newly created task directory.
cleanup_grid_test() {
    kill "$MONITOR" 2>/dev/null || true
    if [ -f "$RUNDIR/hyp.npy" ]; then
        python -B -c 'import os, sys; os.unlink(sys.argv[1])' "$RUNDIR/hyp.npy"
    fi
}
trap cleanup_grid_test EXIT

for SOLVER_GRID in t48 split xfast; do
    export SOLVER_GRID
    QUDA_RESOURCE_PATH=$(python -B -c "from ${SETUP%.py} import quda_resource_path; print(quda_resource_path)")
    export QUDA_RESOURCE_PATH
    mkdir "$QUDA_RESOURCE_PATH"
    echo "BEGIN $SOLVER_GRID at $(date -u)"
    srun -N $SLURM_NNODES -n $((SLURM_NNODES * 4)) --ntasks-per-node=4 --distribution=block:block --kill-on-bad-exit=1 --gpu-bind=none --cpu-bind=mask_cpu:0xffff000000000000,0xffff00000000,0xffff0000,0xffff \
        python -u -B -m mpi4py "$SCRIPT" --icfg $ICFG --n 1 --boost_direction $BOOST_DIRECTION > "$SOLVER_GRID.out" 2> "$SOLVER_GRID.err" || {
        echo "$SOLVER_GRID failed, see $RUNDIR/$SOLVER_GRID.out and .err" >&2
        tail -n 24 "$SOLVER_GRID.out" "$SOLVER_GRID.err" >&2
        exit 1
    }
    python -B -c "from ${COMPARE%.py} import read_gcr, POSITIONS; import sys; read_gcr(sys.argv[1], len(POSITIONS)-1)" "$SOLVER_GRID.out"
    echo "END $SOLVER_GRID at $(date -u)"
    if [ "$SOLVER_GRID" = split ]; then
        python -B "$COMPARE" . --split-only | tee summary_split.txt
    fi
done
python -B "$COMPARE" . | tee summary.txt
date
