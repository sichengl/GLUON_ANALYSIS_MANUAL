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
#SBATCH -J a04_meff_d
#SBATCH -o ./logs/meff_test_a04m310_delta_direction_z_%A_%a.out
#SBATCH -e ./logs/meff_test_a04m310_delta_direction_z_%A_%a.err

# MEFF TEST (2026-12-15): renamed copy of delta/final_decision_for_production_delta/a04m310/delta_2pt_production_a04m310_unknownstream_direction_z/
# 2pt_production_a04m310_unknownstream_delta.sh (md5 1b975aa0): 32 sources per cfg on the same 10 cfgs and sources as the Frontier test
# frontier_meff_test_a04m310_direction_z (job 6186641), to time the Delta a04 production code at the tuned mass and compare the clusters.
# Changed (marked MEFF TEST): --time 02:00:00, -J, the file, log and run-folder names, the TIME comments. Output folder: current_dir
# a04m310_meff_test_32src_unknownstream_delta_direction_z of the setup. The production comments below still describe the production job
# where they speak of 3072 sources and 40 h; the rule 'never measure one cfg on both clusters' is for the production folders, this test
# measures the same cfgs on both clusters on purpose (separate test folders).
#
# DELTA PRODUCTION (2026-12-08): the Delta 2pt production of a04m310 (l64192f211b700m00316m0158m188, 64^3 x 192, no stream letter), direction z.
# Code: job 24715815 (a04m310/12node_gpuA100x4/method_1_mrhs1, the 12-node production code: mrhs 1, nt_chunk 1, no second multigrid setup
# pass, no nu_post, no cache switch). 12 gpuA100x4 nodes per cfg, 4 ranks per node, grid [1, 1, 1, 48] (4 local time slices), 3072 sources.
# Copy of delta/a06m310/delta_2pt_production_a06m310_stream_a_direction_z/2pt_production_a06m310_streama_delta.sh (md5 c2745380):
# the same array job, run folder, environment, QUDA variables and srun line (--kill-on-bad-exit=1, --n 1; the srun line of the a04 12-node
# tests). Changed (marked DELTA PRODUCTION): --nodes 12, --mem 208G (the a04 12-node tests), --time, -J, the file, log and run-folder names,
# the smearing file and these comments.
# ONE CFG PER ARRAY TASK, on purpose: on Delta a04 the first multigrid setup of a process has never failed, but a later one in the same
# process (refresh for the next cfg, second setup pass, destroy + new) diverged often ("MG level 1: Solver appears to have diverged"),
# most at the light masses. Never raise --n.
# Array task i measures cfg_list[i] of the setup = the i-th complete gauge file l64192f211b700m00316m0158m188.<N> with N >= 1002, in order
# (the list is read from the gauge folder when each task starts: upload every gauge file before submitting, add none while tasks run):
#     mkdir -p logs && BOOST_DIRECTION=z sbatch --array=0-9 2pt_production_a04m310_unknownstream_delta.sh
#     one task alone: sbatch --array=3 ...      at most K tasks (12 K nodes) at a time: --array=0-9%K
# TIME (MEFF TEST): 32 sources per cfg = 4 t_src of 8 sources. Job 24715815 took 24.5 s per source at the old mass -0.022; the tuned -0.0358
# needs more iterations (count ~25-35 s): 32 sources = 13-19 min, plus ~50 min at the start (read, Coulomb gauge fixing 80000 steps ~45 min on
# 48 GPUs, HYP, multigrid setup) = ~65-70 min per task: --time 02:00:00. 10 tasks = ~10 x 12 nodes x 1.2 h x 4 = ~580 charged GPU h.
#     mkdir -p logs && BOOST_DIRECTION=z sbatch --array=0-9 2pt_meff_test_a04m310_delta.sh      (at most K tasks at a time: --array=0-9%K)
# Output: current_dir a04m310_final_production_3072src_unknownstream_delta_direction_z of the setup (/work/hdd); folder and file names start with
# a04m310_unknownstream_delta_m<mass> (smear_tag of the setup) and carry _direction_z.
# NOT FINAL in the setup: the smearings (a09's scaled in fm), as in the Frontier a04 production. The mass is the tuned -0.0358 (2026-12-08).
# Delta and Frontier a04 give a cfg the same sources: never measure one cfg on both clusters.
# Every task runs in its own folder testruns/a04m310_unknownstream_delta_direction_z_<jobid>_<task>, on copies of the python files; the folder also keeps this sbatch script.
# Slurm opens the -o/-e files before this script starts: run "mkdir -p logs" in the submit directory before the first sbatch.
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
SCRIPT=2pt_meff_test_a04m310_delta.py      # MEFF TEST
SETUP=setup_2pt_meff_test_a04m310_delta.py      # MEFF TEST
SUBMIT=2pt_meff_test_a04m310_delta.sh               # MEFF TEST: name of this file, used for its copy in the run folder
SMEAR=coulomb_smearing_boost_direction.py      # in this folder: the production smearing (job 24715815)
COMM=../../../../tools/pt2_comm_tools_Equal_energy_perp_q.py          # the shared TwoPtParams class, imported by the setup (only copy, in 2pt_production/tools, four levels up from this folder; COMBINED TEST)

# fail fast if a file the script imports is missing
for f in "$SCRIPT" "$SETUP" "$SMEAR" "$COMM"; do
    [ -f "$f" ] || { echo "missing $f in $SLURM_SUBMIT_DIR"; exit 1; }
done

# z only, checked before the run folder is made
[ "${BOOST_DIRECTION:-z}" = z ] || { echo "BOOST_DIRECTION=$BOOST_DIRECTION refused: this folder is the z m_eff test (current_dir ends in _direction_z)"; exit 1; }      # MEFF TEST
BOOST_DIRECTION=z                                 # lattice axis of the boost: z only in this folder (PRODUCTION 2026-12-08)

# PRODUCTION: an array job, one cfg per task; checked before the run folder is made
[ -n "$SLURM_ARRAY_TASK_ID" ] || { echo "submit as an array: sbatch --array=<first>-<last> $SUBMIT (task i measures cfg_list[i] of the setup)"; exit 1; }

# SAFETY (2026-12-02): no core files: a crash of 8 ranks writes ~6 GB per rank into the run folder on /projects (the quota filled up that way on 2026-11-29/30)
ulimit -c 0

# run folder: copies of exactly what runs (python imports these copies), this sbatch script, links to the two log files
RUNDIR=/projects/biqz/$USER/2pt_production/testruns/meff_test_a04m310_delta_direction_z_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}      # MEFF TEST: one run folder per array task
mkdir -p "$RUNDIR" || exit 1
cp "$SCRIPT" "$SETUP" "$SMEAR" "$COMM" "$RUNDIR"/ || exit 1
cp "$0" "$RUNDIR/$SUBMIT" || cp "$SUBMIT" "$RUNDIR/$SUBMIT"      # $0 is the copy of this script that Slurm is running
ln -s "$SLURM_SUBMIT_DIR/logs/meff_test_a04m310_delta_direction_z_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out" "$SLURM_SUBMIT_DIR/logs/meff_test_a04m310_delta_direction_z_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err" "$RUNDIR"/      # MEFF TEST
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

# run parameters: PRODUCTION: array task i measures one cfg, cfg_list[i] of the setup
ICFG=$SLURM_ARRAY_TASK_ID
# fail fast if this task's first gauge file is not there (the setup builds the name from gauge_file_prefix and cfg_list)
GAUGE=$(python -c "from ${SETUP%.py} import cfg_list, gauge_file_prefix; print(f'{gauge_file_prefix}.{cfg_list[$ICFG]}')")
[ -f "$GAUGE" ] || { echo "missing gauge file $GAUGE"; exit 1; }
echo "task $ICFG: gauge file $GAUGE, boost direction $BOOST_DIRECTION"
# versions, and the modules the script imports, without starting MPI outside srun (importing pyquda calls MPI_Init)
python -c "import importlib.metadata as m; print(*(f'{p} {m.version(p)}' for p in ['pyquda', 'pyquda-utils', 'cupy-cuda13x', 'mpi4py', 'numpy', 'h5py', 'opt_einsum', 'tqdm']), sep=', ')" || exit 1
nvidia-smi -L
nvidia-smi topo -m

# GPU memory of the 4 GPUs of the first node every 2 s, to see the peak (QUDA and cupy together) on the 40 GB A100s
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total --format=csv,noheader -lms 2000 > "$RUNDIR/gpu_mem_${SLURM_JOB_ID}.csv" &
MONITOR=$!

# cray-mpich has Slurm PMI: launch with srun. --gpu-bind=none: PyQUDA gives node-local rank i GPU i, so every rank must see all GPUs of its node.
# NODE TEST: 4 ranks per node on 2 gpuA100x4 node(s); mask_cpu is the production line: rank i on the 16 cores next to GPU i on every node
# (Delta gpuA100x4: GPU0 cores 48-63, GPU1 32-47, GPU2 16-31, GPU3 0-15; check with nvidia-smi topo -m above)
# SAFETY (2026-12-02): --kill-on-bad-exit=1: a rank that dies without a python exception (e.g. killed for host memory) ends all ranks at once.
srun -N $SLURM_NNODES -n $((SLURM_NNODES * 4)) --ntasks-per-node=4 --kill-on-bad-exit=1 --gpu-bind=none --cpu-bind=mask_cpu:0xffff000000000000,0xffff00000000,0xffff0000,0xffff \
    python -m mpi4py "$SCRIPT" --icfg $ICFG --n 1 --boost_direction $BOOST_DIRECTION     # SOLVER TEST: --n 1, one cfg. -m mpi4py: an exception on any rank aborts all ranks
STATUS=$?                                             # exit code of the run, so that sacct shows FAILED instead of COMPLETED when python fails
kill $MONITOR
date
exit $STATUS
