#!/bin/bash
#SBATCH --account=biqz-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --time=30:00:00
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=4
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --no-requeue
#SBATCH --exclude=gpua005,gpua046,gpua053,gpua068,gpua084
#SBATCH -J pt2pairmo_a06_a_xyz
#SBATCH -o ./logs/pt2_pair_mem_optimized_a06m310_streama_delta_direction_xyz_%A_%a.out
#SBATCH -e ./logs/pt2_pair_mem_optimized_a06m310_streama_delta_direction_xyz_%A_%a.err

# 2pt production with (p_f, p_i) pairs, memory-optimized version: a06m310 stream a, boost directions x, y and z in one run (JOINT), on Delta. Runs 2pt_production_pair_mem_optimized_a06m310_streama_delta.py with setup_2pt_production_pair_a06m310_streama_delta.py.
# Submit from this folder:  mkdir -p logs && sbatch --time=30:00:00 --array=<first>-<last> 2pt_production_pair_mem_optimized_a06m310_streama_delta.sh      (first test: --array=0)
# JOINT: one task measures the boost directions x, y and z of one cfg. Output: current_dir of the setup, one folder per direction, /work/hdd/biqz/sliu54/2pt_production/a06m310_final_production_pair_mem_opt_1536src_streama_delta_direction_{x,y,z}
# README.txt: what is computed, the output size, what is checked, and the comments of the earlier versions of this script (times, batches, history).

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
SCRIPT=2pt_production_pair_mem_optimized_a06m310_streama_delta.py
SETUP=setup_2pt_production_pair_a06m310_streama_delta.py
SUBMIT=2pt_production_pair_mem_optimized_a06m310_streama_delta.sh               # name of this file, used for its copy in the run folder
SMEAR=coulomb_smearing_boost_direction_tchunk.py      # in this folder: the production smearing + sink smearing on nt_chunk time slices at a time
COMM=../../../../tools/final_production_tools/pt2_comm_tools_pair.py          # the shared TwoPtParams class, imported by the setup (only copy, in 2pt_production/tools/final_production_tools, four levels up from this folder; COMBINED TEST)
LIST=cfg_list.txt      # the cfgs, one per line; read by the setup. New cfgs only at the end

# fail fast if a file the script imports is missing
for f in "$SCRIPT" "$SETUP" "$SMEAR" "$COMM" "$LIST"; do
    [ -f "$f" ] || { echo "missing $f in $SLURM_SUBMIT_DIR"; exit 1; }
done

# z only, checked before the run folder is made
BOOST_DIRECTION=xyz                               # JOINT: the directions of this run (for the log lines)

# an array job, one cfg per task; checked before the run folder is made
[ -n "$SLURM_ARRAY_TASK_ID" ] || { echo "submit as an array: sbatch --array=<first>-<last> $SUBMIT (task i measures cfg_list[i] of the setup)"; exit 1; }

# SAFETY (2026-12-02): no core files: a crash of 8 ranks writes ~6 GB per rank into the run folder on /projects (the quota filled up that way on 2026-11-29/30)
ulimit -c 0

# run folder: copies of exactly what runs (python imports these copies), this sbatch script, links to the two log files
RUNDIR=/projects/biqz/$USER/2pt_production/testruns/pair_mem_optimized_a06m310_streama_delta_direction_xyz_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}      # one run folder per array task
mkdir -p "$RUNDIR" || exit 1
cp "$SCRIPT" "$SETUP" "$SMEAR" "$COMM" "$LIST" "$RUNDIR"/ || exit 1
cp "$0" "$RUNDIR/$SUBMIT" || cp "$SUBMIT" "$RUNDIR/$SUBMIT"      # $0 is the copy of this script that Slurm is running
ln -s "$SLURM_SUBMIT_DIR/logs/pt2_pair_mem_optimized_a06m310_streama_delta_direction_xyz_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out" "$SLURM_SUBMIT_DIR/logs/pt2_pair_mem_optimized_a06m310_streama_delta_direction_xyz_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err" "$RUNDIR"/
date; hostname

# environment: conda env pyquda, QUDA_PATH, LD_LIBRARY_PATH (Cray PE defaults: PrgEnv-gnu, cray-mpich, cudatoolkit)
source ~/env_pyquda.sh
cd "$RUNDIR" || exit 1
export PYTHONPATH=$RUNDIR:$PYTHONPATH

# QUDA
export QUDA_ENABLE_TUNING=1
export QUDA_RESOURCE_PATH=$(python -c "from ${SETUP%.py} import quda_resource_path; print(quda_resource_path)")   # same string as resource_path in core.init
export QUDA_ENABLE_P2P=3
export QUDA_ENABLE_DEVICE_MEMORY_POOL=0
mkdir -p "$QUDA_RESOURCE_PATH"

# run parameters: array task i measures one cfg, cfg_list[i] of the setup
ICFG=$SLURM_ARRAY_TASK_ID
# fail fast if this task's first gauge file is not there (the setup builds the name from gauge_file_prefix and cfg_list)
GAUGE=$(python -c "from ${SETUP%.py} import cfg_list, gauge_file_prefix; print(f'{gauge_file_prefix}.{cfg_list[$ICFG]}')")
[ -f "$GAUGE" ] || { echo "missing gauge file $GAUGE"; exit 1; }
BYTES=$(python -c "from ${SETUP%.py} import gauge_file_bytes; print(gauge_file_bytes)")
[ "$(stat -c %s "$GAUGE")" -ge "$BYTES" ] || { echo "$GAUGE is not complete ($(stat -c %s "$GAUGE") bytes, at least $BYTES expected)"; exit 1; }
echo "task $ICFG: gauge file $GAUGE, boost direction $BOOST_DIRECTION"
# versions, and the modules the script imports, without starting MPI outside srun (importing pyquda calls MPI_Init)
python -c "import importlib.metadata as m; print(*(f'{p} {m.version(p)}' for p in ['pyquda', 'pyquda-utils', 'cupy-cuda13x', 'mpi4py', 'numpy', 'h5py', 'opt_einsum', 'tqdm']), sep=', ')" || exit 1
nvidia-smi -L
nvidia-smi topo -m

# GPU memory of the 4 GPUs of the first node every 2 s, to see the peak (QUDA and cupy together) on the 40 GB A100s
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total --format=csv,noheader -lms 2000 > "$RUNDIR/gpu_mem_${SLURM_JOB_ID}.csv" &
MONITOR=$!

# cray-mpich has Slurm PMI: launch with srun. --gpu-bind=none: PyQUDA gives node-local rank i GPU i, so every rank must see all GPUs of its node.
# 4 ranks per node on 2 gpuA100x4 node(s); mask_cpu is the production line: rank i on the 16 cores next to GPU i on every node
# (Delta gpuA100x4: GPU0 cores 48-63, GPU1 32-47, GPU2 16-31, GPU3 0-15; check with nvidia-smi topo -m above)
# SAFETY (2026-12-02): --kill-on-bad-exit=1: a rank that dies without a python exception (e.g. killed for host memory) ends all ranks at once.
srun -N $SLURM_NNODES -n $((SLURM_NNODES * 4)) --ntasks-per-node=4 --kill-on-bad-exit=1 --gpu-bind=none --cpu-bind=mask_cpu:0xffff000000000000,0xffff00000000,0xffff0000,0xffff \
    python -m mpi4py "$SCRIPT" --icfg $ICFG --n 1 --boost_directions $BOOST_DIRECTION     # --n 1, one cfg. -m mpi4py: an exception on any rank aborts all ranks
STATUS=$?                                             # exit code of the run, so that sacct shows FAILED instead of COMPLETED when python fails
kill $MONITOR
date
exit $STATUS
