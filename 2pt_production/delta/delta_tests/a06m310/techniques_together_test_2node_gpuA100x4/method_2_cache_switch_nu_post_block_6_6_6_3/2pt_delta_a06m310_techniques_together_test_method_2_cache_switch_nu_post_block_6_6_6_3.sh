#!/bin/bash
#SBATCH --account=biqz-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --time=01:15:00
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=4
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --no-requeue
#SBATCH -J tog_a06_m2
#SBATCH -o ./logs/pt2_a06m310_techniques_together_test_method_2_cache_switch_nu_post_block_6_6_6_3_%j.out
#SBATCH -e ./logs/pt2_a06m310_techniques_together_test_method_2_cache_switch_nu_post_block_6_6_6_3_%j.err

# TOGETHER TEST (2026-12-06), method_2_cache_switch_nu_post_block_6_6_6_3: renamed copy of a06m310/second_pass_cache_switch_test_2node_gpuA100x4/2pt_delta_a06m310_second_pass_cache_switch_test.sh
# (md5 d9408e29, job 25015660) for the techniques together test (../README.txt): the same cfg 1002, 24 sources and 80000 gauge-fixing steps.
# Changed (marked TOGETHER TEST): --time 01:15:00, -J, SCRIPT, SETUP, SUBMIT, COMM one level further up, the log and run-folder names, and one line that names
# QUDA's profile files.
# This method: method 1 + first multigrid blocks 6 x 6 x 6 x 3 (one setup line). The job script has the settings of job 25015660.
# Submit from this folder:  mkdir -p logs && BOOST_DIRECTION=x sbatch 2pt_delta_a06m310_techniques_together_test_method_2_cache_switch_nu_post_block_6_6_6_3.sh
# The comments below are those of the earlier tests:
# COMBINED TEST (2026-12-05): renamed copy of ../multigrid_setup_test_2node_gpuA100x4/method_2_second_setup_pass/2pt_delta_a06m310_multigrid_setup_test_method_2_second_setup_pass.sh
# (md5 1b5f5750, job 24901487) for the test of the second setup pass together with the cache switch (README.txt). Changed (marked COMBINED TEST):
# --time 01:00:00, -J, SCRIPT, SETUP, SUBMIT, COMM one level up, the log and run-folder names. Its comments below are those of 24901487's script:
# SOLVER TEST (2026-12-03), method_2_second_setup_pass: renamed copy of a06m310/2node_gpuA100x4/method_3_hostpark/2pt_delta_a06m310_2node_gpuA100x4_method_3_hostpark.sh
# (md5 46f4b798) for the multigrid setup test (../README.txt): ONE cfg (cfg_list[0] = 1002) with the 24 sources of the node test, gauge fixing 80000 steps.
# Changed: --time, -J, --n 1, the file, log and run-folder names, and the two SAFETY lines of the newer job scripts.
# Submit from this folder:  mkdir -p logs && BOOST_DIRECTION=x sbatch 2pt_delta_a06m310_second_pass_cache_switch_test.sh
# The comments below are those of the node test:
# NODE TEST: the Delta direction-x production 2pt for a06m310 (l48144f211b672m0048m024m286a, 48^3 x 144) on 2 gpuA100x4 node(s),
# 4 ranks per node, grid [1, 1, 1, 8] (18 local time slices). Method method_3_hostpark: hostpark code, mrhs 1, nt_chunk 1.
# gpuA100x4 TEST (2026-11-30): renamed copy of a06m310/1node/method_3_hostpark/2pt_delta_a06m310_1node_method_3_hostpark.sh, moved from gpuA100x8 to gpuA100x4 nodes (charged 1.0 per
# GPU-hour against 1.5 on gpuA100x8). Same grid, setup values and code, so every GPU has the same 48^3 x 18 piece of the lattice as there;
# only the partition, node count, ranks per node, CPU binding and names differ (gauge fixing 25000 steps, as there).
# Copy of a09m310/delta_2pt_production_a09m310_stream_e_direction_x/2pt_coulomb_boosted_sepq_3072srcs_delta_final.sh (md5 678ebda9): one job
# measures five cfgs (--n 5), cfg_list[ICFG] .. cfg_list[ICFG + 4] of the setup (default ICFG=0: cfgs 1002 .. 1026), 24 sources each,
# with no array; a job stopped at the time limit continues from the saved t_src when submitted again. The output folder (current_dir of the setup) is
# separate for every node count and method, so the results of the methods can be compared with each other.
# Test:  BOOST_DIRECTION=x sbatch 2pt_delta_a06m310_2node_gpuA100x4_method_3_hostpark.sh        another cfg: ICFG=3 BOOST_DIRECTION=x sbatch 2pt_delta_a06m310_2node_gpuA100x4_method_3_hostpark.sh
# Memory: every inversion logs "AFTER INVERT: GPU used ..." (rank 0), and gpu_mem_<jobid>.csv in the run folder has the 4 GPUs of the
# first node every 2 s; QUDA prints its peak ("Device memory used") at the end of the .out log.
# Every job runs in its own folder testruns/<name>_<jobid>, on copies of the python files; the folder also keeps this sbatch script.
# Slurm opens the -o/-e files before this script starts: run "mkdir -p logs" in the submit directory before the first sbatch.
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
SCRIPT=2pt_coulomb_boosted_sepq_delta_a06m310_streama_hostpark_second_pass_cache_switch_nu_post_8_4_8.py      # TOGETHER TEST
SETUP=sepq_2pt_setup_delta_a06m310_streama_techniques_together_test.py      # TOGETHER TEST
SUBMIT=2pt_delta_a06m310_techniques_together_test_method_2_cache_switch_nu_post_block_6_6_6_3.sh               # name of this file, used for its copy in the run folder
SMEAR=coulomb_smearing_boost_direction_tchunk.py      # in this folder: the production smearing + sink smearing on nt_chunk time slices at a time
COMM=../../../../../tools/pt2_comm_tools.py          # the shared TwoPtParams class, imported by the setup (only copy, in 2pt_production/tools, five levels up from this folder; TOGETHER TEST)

# fail fast if a file the script imports is missing
for f in "$SCRIPT" "$SETUP" "$SMEAR" "$COMM"; do
    [ -f "$f" ] || { echo "missing $f in $SLURM_SUBMIT_DIR"; exit 1; }
done

# x only, checked before the run folder is made
[ "${BOOST_DIRECTION:-x}" = x ] || { echo "BOOST_DIRECTION=$BOOST_DIRECTION refused: this folder is the x production (current_dir ends in _direction_x)"; exit 1; }
BOOST_DIRECTION=x                                 # lattice axis of the boost: x only in this folder

# SAFETY (2026-12-02): no core files: a crash of 8 ranks writes ~6 GB per rank into the run folder on /projects (the quota filled up that way on 2026-11-29/30)
ulimit -c 0

# run folder: copies of exactly what runs (python imports these copies), this sbatch script, links to the two log files
RUNDIR=/projects/biqz/$USER/2pt_production/testruns/pt2_a06m310_techniques_together_test_method_2_cache_switch_nu_post_block_6_6_6_3_${SLURM_JOB_ID}
mkdir -p "$RUNDIR" || exit 1
cp "$SCRIPT" "$SETUP" "$SMEAR" "$COMM" "$RUNDIR"/ || exit 1
cp "$0" "$RUNDIR/$SUBMIT" || cp "$SUBMIT" "$RUNDIR/$SUBMIT"      # $0 is the copy of this script that Slurm is running
ln -s "$SLURM_SUBMIT_DIR/logs/pt2_a06m310_techniques_together_test_method_2_cache_switch_nu_post_block_6_6_6_3_${SLURM_JOB_ID}.out" "$SLURM_SUBMIT_DIR/logs/pt2_a06m310_techniques_together_test_method_2_cache_switch_nu_post_block_6_6_6_3_${SLURM_JOB_ID}.err" "$RUNDIR"/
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
export QUDA_PROFILE_OUTPUT_BASE=profile_method_2_cache_switch_nu_post_block_6_6_6_3_${SLURM_JOB_ID}      # TOGETHER TEST: QUDA's kernel profile of this job goes to <tuning cache>/profile_method_2_cache_switch_nu_post_block_6_6_6_3_<jobid>_0.tsv
                                                                    # and ..._0_async.tsv (without this line every job overwrites profile_0.tsv)
mkdir -p "$QUDA_RESOURCE_PATH"

# run parameters: SOLVER TEST: the job measures one cfg, cfg_list[ICFG] of the setup (ICFG from the environment, default 0: cfg 1002)
ICFG=${ICFG:-0}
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
