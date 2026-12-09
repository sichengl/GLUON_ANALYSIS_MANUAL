#!/bin/bash
#SBATCH --account=biqz-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --time=12:00:00
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=4
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --no-requeue
#SBATCH -J pt2_a06_a_z
#SBATCH -o ./logs/pt2_a06m310_streama_delta_direction_z_%A_%a.out
#SBATCH -e ./logs/pt2_a06m310_streama_delta_direction_z_%A_%a.err

# PRODUCTION (2026-12-08): the Delta 2pt production of a06m310 (l48144f211b672m0048m024m286a, 48^3 x 144) stream a, direction z, with the
# setting decided 2026-12-08: the code of job 25038828 (a06m310/techniques_together_test_2node_gpuA100x4/method_1_cache_switch_nu_post: second
# multigrid setup pass + cache switch + nu_post [8, 4, 8]; until the NU_POST change of 2026-12-08 the code of job 25015660, the same without
# nu_post). Its job script differs from 25015660's only in names and a QUDA profile variable of the test. Renamed copy of that folder's 2pt_delta_a06m310_second_pass_cache_switch_test.sh (md5 d9408e29); changed (marked
# PRODUCTION): --time, -J, the log, file and run-folder names, these comments, and the array lines (one cfg per array task). Nodes, ranks, CPU
# binding, QUDA variables and the srun line (--kill-on-bad-exit=1, --n 1) are those of 25015660.
# 2 gpuA100x4 nodes per cfg, 4 ranks per node, grid [1, 1, 1, 8] (18 local time slices), hostpark code, mrhs 1, nt_chunk 1, 972 sources per cfg (36 t_src x 3 x 3 x 3; SOURCES 2026-12-08).
# Array task i measures cfg_list[i] of the setup = the i-th complete gauge file l48144f211b672m0048m024m286a.<N> with N >= 1002, in order:
#     mkdir -p logs && BOOST_DIRECTION=z sbatch --array=0-9 2pt_production_a06m310_streama_delta.sh
#     one task alone: sbatch --array=3 ...      at most K tasks (2 K nodes) at a time: --array=0-99%K
# TIME (job 25038828: 31.61 s per source; SOURCES 2026-12-08: 972 per cfg): one t_src = 27 sources = about 14 min; one cfg = 36 t_src = about 8.5 h,
# plus about 25 min at the start (read, Coulomb gauge fixing ~19 min, HYP, two multigrid setup passes) and a few minutes of saves = about 9.0 h
# = about 72 GPU hours (2 nodes x 4 GPUs). --time 12 h leaves ~33 %.
# A task stopped at the time limit continues from its saved t_src when its index is submitted again (sbatch --array=<i> ...).
# Output: current_dir a06m310_final_production_972src_streama_delta_direction_z of the setup (/work/hdd); folder and file names start with a06m310_streama_delta
# (smear_tag of the setup) and carry _direction_z.
# Every task runs in its own folder testruns/a06m310_streama_delta_direction_z_<jobid>_<task>, on copies of the python files; the folder also keeps this sbatch script.
# Slurm opens the -o/-e files before this script starts: run "mkdir -p logs" in the submit directory before the first sbatch.
# PRODUCTION (2026-12-08): job script of delta/a06m310/delta_2pt_production_a06m310_stream_a_direction_z: job array, one cfg per task on 2 gpuA100x4 nodes. Copy of delta/final_decision_for_production_delta/a06m310/delta_2pt_production_a06m310_stream_a_direction_x/2pt_coulomb_boosted_sepq_3072srcs_delta_final_a06m310_streama.sh (md5 335c350d);
# changed (lines marked PRODUCTION 2026-12-08): the file names, -J, the log and run-folder names, the tools copy pt2_comm_tools_Equal_energy_perp_q.py,
# and the direction: only BOOST_DIRECTION=z (comments above updated to this folder on 2026-12-08).
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
SCRIPT=2pt_production_a06m310_streama_delta.py      # PRODUCTION
SETUP=setup_2pt_production_a06m310_streama_delta.py      # PRODUCTION
SUBMIT=2pt_production_a06m310_streama_delta.sh               # name of this file, used for its copy in the run folder
SMEAR=coulomb_smearing_boost_direction_tchunk.py      # in this folder: the production smearing + sink smearing on nt_chunk time slices at a time
COMM=../../../../tools/pt2_comm_tools_Equal_energy_perp_q.py          # the shared TwoPtParams class, imported by the setup (only copy, in 2pt_production/tools, four levels up from this folder; COMBINED TEST)

# fail fast if a file the script imports is missing
for f in "$SCRIPT" "$SETUP" "$SMEAR" "$COMM"; do
    [ -f "$f" ] || { echo "missing $f in $SLURM_SUBMIT_DIR"; exit 1; }
done

# z only, checked before the run folder is made
[ "${BOOST_DIRECTION:-z}" = z ] || { echo "BOOST_DIRECTION=$BOOST_DIRECTION refused: this folder is the z production (current_dir ends in _direction_z)"; exit 1; }      # PRODUCTION 2026-12-08
BOOST_DIRECTION=z                                 # lattice axis of the boost: z only in this folder (PRODUCTION 2026-12-08)

# PRODUCTION: an array job, one cfg per task; checked before the run folder is made
[ -n "$SLURM_ARRAY_TASK_ID" ] || { echo "submit as an array: sbatch --array=<first>-<last> $SUBMIT (task i measures cfg_list[i] of the setup)"; exit 1; }

# SAFETY (2026-12-02): no core files: a crash of 8 ranks writes ~6 GB per rank into the run folder on /projects (the quota filled up that way on 2026-11-29/30)
ulimit -c 0

# run folder: copies of exactly what runs (python imports these copies), this sbatch script, links to the two log files
RUNDIR=/projects/biqz/$USER/2pt_production/testruns/a06m310_streama_delta_direction_z_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}      # PRODUCTION: one run folder per array task
mkdir -p "$RUNDIR" || exit 1
cp "$SCRIPT" "$SETUP" "$SMEAR" "$COMM" "$RUNDIR"/ || exit 1
cp "$0" "$RUNDIR/$SUBMIT" || cp "$SUBMIT" "$RUNDIR/$SUBMIT"      # $0 is the copy of this script that Slurm is running
ln -s "$SLURM_SUBMIT_DIR/logs/pt2_a06m310_streama_delta_direction_z_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out" "$SLURM_SUBMIT_DIR/logs/pt2_a06m310_streama_delta_direction_z_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err" "$RUNDIR"/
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
