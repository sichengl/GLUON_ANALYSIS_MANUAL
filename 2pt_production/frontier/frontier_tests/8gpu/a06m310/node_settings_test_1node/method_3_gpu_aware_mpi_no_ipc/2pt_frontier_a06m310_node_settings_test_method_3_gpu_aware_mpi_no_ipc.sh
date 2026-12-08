#!/bin/bash
#SBATCH -A lgt132
#SBATCH -p batch
#SBATCH -t 02:00:00
#SBATCH -N 1
#SBATCH -J node_set_m3
#SBATCH -o ./logs/pt2_a06m310_node_settings_test_method_3_gpu_aware_mpi_no_ipc_%j.out
#SBATCH -e ./logs/pt2_a06m310_node_settings_test_method_3_gpu_aware_mpi_no_ipc_%j.err

# SETTINGS TEST (2026-12-06), method_3_gpu_aware_mpi_no_ipc: renamed copy of a06m310/multigrid_middle_level_test_1node/method_0_reference/
# 2pt_frontier_a06m310_multigrid_middle_level_test_method_0_reference.sh (md5 a1eae855, job 6092744) for the node settings test (../README.txt): the same cfg 1002,
# 24 sources and 80000 gauge-fixing steps. Changed: -J, the file, log, run-folder and profile names, and the lines marked SETTINGS TEST.
# The ONE change of the method is in this file: GPU-aware MPI without the direct GPU-to-GPU copy inside the node (four export lines).
# Submit from this folder:  mkdir -p logs && BOOST_DIRECTION=x sbatch 2pt_frontier_a06m310_node_settings_test_method_3_gpu_aware_mpi_no_ipc.sh
# The comments below are those of the multigrid middle level test and of the node test:
# LEVEL TEST (2026-12-05), method_0_reference: renamed copy of a06m310/1node/method_1_mrhs1/2pt_frontier_a06m310_1node_method_1_mrhs1.sh (md5 487b8e21, job 6015480)
# for the multigrid middle level test (../README.txt): ONE cfg (cfg_list[0] = 1002) with the 24 sources of the node test, gauge fixing 80000 steps.
# Changed: -J, --n 1, the file, log and run-folder names, and the lines marked LEVEL TEST.
# Submit from this folder:  mkdir -p logs && BOOST_DIRECTION=x sbatch 2pt_frontier_a06m310_multigrid_middle_level_test_method_0_reference.sh
# The comments below are those of the node test:
# NODE TEST on Frontier: the direction-x production 2pt for a06m310 (l48144f211b672m0048m024m286a, 48^3 x 144) on 1 Frontier node(s) (8 GCDs of 64 GB each),
# 8 ranks per node, grid [1, 1, 1, 8] (18 local time slices). Method method_1_mrhs1: production code, mrhs 1, nt_chunk 1.
# FRONTIER copy of delta/final_decision_for_production_delta/a06m310/1node/method_1_mrhs1/2pt_delta_a06m310_1node_method_1_mrhs1.sh: the same python files (the setup with Orion
# paths, the main script with that setup's name); the Frontier lines (environment, QUDA settings, srun with one GCD per rank, rocm-smi) are the
# ones of 8gpu/a09m310/frontier_stream_d_directionxyz/test_2pt_same_as_production.sh.
# One job measures five cfgs (--n 5), cfg_list[ICFG] .. cfg_list[ICFG + 4] of the setup (default ICFG=0: the first cfgs from 1002 on, as on Delta),
# 24 sources each, in at most 2 h (the Frontier limit for 1-91 nodes); a job stopped at the time limit continues from the saved t_src when submitted
# again. The output folder (current_dir of the setup) is separate for every node count and method, so the methods can be compared with each other.
# Test:  BOOST_DIRECTION=x sbatch 2pt_frontier_a06m310_1node_method_1_mrhs1.sh        another cfg: ICFG=3 BOOST_DIRECTION=x sbatch 2pt_frontier_a06m310_1node_method_1_mrhs1.sh
# Memory: every inversion logs "AFTER INVERT: GPU used ..." (rank 0), and gpu_mem.csv in the run folder has the 8 GCDs of the first node every 2 s
# (rocm-smi); QUDA prints its peak ("Device memory used") at the end of the .out log.
# Every job runs in its own folder runs/<name>_<jobid>, on copies of the python files; the folder also keeps this sbatch script.
# Slurm opens the -o/-e files before this script starts: run "mkdir -p logs" in the submit directory before the first sbatch.
cd $SLURM_SUBMIT_DIR
mkdir -p logs
SCRIPT=2pt_coulomb_boosted_sepq_frontier_a06m310_streama_second_setup_pass_node_settings_test.py
SETUP=sepq_2pt_setup_frontier_a06m310_streama_node_settings_test.py
SUBMIT=2pt_frontier_a06m310_node_settings_test_method_3_gpu_aware_mpi_no_ipc.sh               # name of this file, used for its copy in the run folder
SMEAR=coulomb_smearing_boost_direction.py      # in this folder: the production smearing
COMM=../../../../../../tools/pt2_comm_tools.py       # the shared TwoPtParams class, imported by the setup (only copy, in 2pt_production/tools, six levels up from this folder)

# fail fast if a file the script imports is missing
for f in "$SCRIPT" "$SETUP" "$SMEAR" "$COMM"; do
    [ -f "$f" ] || { echo "missing $f in $SLURM_SUBMIT_DIR"; exit 1; }
done

# x only, checked before the run folder is made
[ "${BOOST_DIRECTION:-x}" = x ] || { echo "BOOST_DIRECTION=$BOOST_DIRECTION refused: this folder is the x production (current_dir ends in _direction_x)"; exit 1; }
BOOST_DIRECTION=x                                 # lattice axis of the boost: x only in this folder

# run folder: copies of exactly what runs (python imports these copies), this sbatch script, links to the two log files
RUNDIR=$SLURM_SUBMIT_DIR/runs/pt2_a06m310_node_settings_test_method_3_gpu_aware_mpi_no_ipc_${SLURM_JOB_ID}
mkdir -p "$RUNDIR" || exit 1
cp "$SCRIPT" "$SETUP" "$SMEAR" "$COMM" "$RUNDIR"/ || exit 1
cp "$0" "$RUNDIR/$SUBMIT" || cp "$SUBMIT" "$RUNDIR/$SUBMIT"      # $0 is the copy of this script that Slurm is running
ln -s "$SLURM_SUBMIT_DIR/logs/pt2_a06m310_node_settings_test_method_3_gpu_aware_mpi_no_ipc_${SLURM_JOB_ID}.out" "$SLURM_SUBMIT_DIR/logs/pt2_a06m310_node_settings_test_method_3_gpu_aware_mpi_no_ipc_${SLURM_JOB_ID}.err" "$RUNDIR"/
date; hostname

# environment (Sergey's PyQUDA build)
. /ccs/home/syritsyn/build/frontier/pyquda-2025/env.sh

# QUDA: its own tuning cache (quda_resource_path of the setup)
TUNE_DIR=$(cd "$RUNDIR" && python3 -c "from ${SETUP%.py} import quda_resource_path; print(quda_resource_path)")
[ -n "$TUNE_DIR" ] || { echo "could not read quda_resource_path from $SETUP"; exit 1; }
export QUDA_ENABLE_TUNING=1
export QUDA_PROFILE_OUTPUT_BASE=profile_method_3_gpu_aware_mpi_no_ipc_${SLURM_JOB_ID}      # LEVEL TEST (was ${TUNE_DIR}/profile_, a full path that QUDA appends to the tuning cache path, so no
                                                                       # profile was written): QUDA's kernel profile of this job goes to <tuning cache>/profile_method_3_gpu_aware_mpi_no_ipc_<jobid>_0.tsv and ..._0_async.tsv
echo "QUDA_ENABLE_ZERO_COPY=${QUDA_ENABLE_ZERO_COPY:-not set} QUDA_PROFILE_OUTPUT_BASE=$QUDA_PROFILE_OUTPUT_BASE"      # LEVEL TEST: recorded in the .out log
export QUDA_ENABLE_P2P=0                  # must stay 0 on Frontier: ROCm IPC gives silent halo errors
export QUDA_ENABLE_MPS=1                  # one GCD visible per rank: PyQUDA then uses device 0 on every rank
export QUDA_ENABLE_DEVICE_MEMORY_POOL=0
# SETTINGS TEST, GPU-aware MPI: QUDA hands MPI the halo while it is still in GPU memory, and MPI moves it to the neighbour GPU. Without these
# lines every halo is first copied to host memory, sent, and copied back to the GPU. QUDA times every halo method in the first solves and keeps
# the fastest for the Dirac operator (the host-memory methods stay available); the gauge fixing has no such choice and always uses the GPU path.
# The three lines are the ones of the Frontier user guide (GPU-Aware MPI); QUDA_ENABLE_P2P stays 0 (QUDA's own GPU-to-GPU copy is not used).
export QUDA_ENABLE_GDR=1                          # SETTINGS TEST: QUDA passes GPU buffers to MPI
export MPICH_GPU_SUPPORT_ENABLED=1                # SETTINGS TEST: Cray MPICH accepts GPU buffers (needs the GTL library, LD_PRELOAD below)
export HSA_ENABLE_IPC_MODE_LEGACY=1               # SETTINGS TEST: the GPU-to-GPU copy mechanism this Cray MPICH supports (the guide: 1 is also the default)
# SETTINGS TEST, method_3: MPI does NOT copy directly from one GPU to another GPU of the node; it goes through host memory inside MPI instead.
# The guide says this is slower. It is here to tell where a failure of method_2 comes from: if method_2 hangs or gives wrong numbers and this
# job does not, the direct GPU-to-GPU copy is the cause.
export MPICH_GPU_IPC_ENABLED=0                    # SETTINGS TEST
echo "QUDA_ENABLE_GDR=${QUDA_ENABLE_GDR:-not set} MPICH_GPU_SUPPORT_ENABLED=${MPICH_GPU_SUPPORT_ENABLED:-not set} MPICH_GPU_IPC_ENABLED=${MPICH_GPU_IPC_ENABLED:-not set} HSA_ENABLE_IPC_MODE_LEGACY=${HSA_ENABLE_IPC_MODE_LEGACY:-not set}"      # SETTINGS TEST: recorded in the .out log
export PYTHONPATH=$RUNDIR:$PYTHONPATH:/ccs/home/sicheng/packages      # the run folder first, so python imports the copies
export CUPY_CACHE_DIR=/lustre/orion/lgt132/scratch/sicheng/cupy_cache/${SLURM_JOB_ID}
export TMPDIR=/lustre/orion/lgt132/scratch/sicheng/tmp/${SLURM_JOB_ID}
mkdir -p $TUNE_DIR $CUPY_CACHE_DIR $TMPDIR
export LD_PRELOAD=/opt/cray/pe/mpich/8.1.31/gtl/lib/libmpi_gtl_hsa.so   # GPU transport layer for Cray MPICH GPU support; harmless with GDR off (GDR hangs intermittently on this build, keep it off)
# SETTINGS TEST: the modules and the MPI / GPU variables this job runs with (what env.sh sets was never recorded), into the .out log
echo "SETTINGS TEST environment:"; module list 2>&1; env | grep -E "^(MPICH_|HSA_|GTL_|QUDA_|FI_|CRAY_MPICH|ROCM_|LD_PRELOAD)" | sort; echo "SETTINGS TEST environment end"

cd "$RUNDIR" || exit 1
# run parameters: LEVEL TEST: the job measures one cfg, cfg_list[ICFG] of the setup (ICFG from the environment, default 0: cfg 1002)
ICFG=${ICFG:-0}
# fail fast if this task's first gauge file is not there (the setup builds the name from gauge_file_prefix and cfg_list)
GAUGE=$(python3 -c "from ${SETUP%.py} import cfg_list, gauge_file_prefix; print(f'{gauge_file_prefix}.{cfg_list[$ICFG]}')")
[ -f "$GAUGE" ] || { echo "missing gauge file $GAUGE"; exit 1; }
echo "task $ICFG: gauge file $GAUGE, boost direction $BOOST_DIRECTION"
python3 -c "from ${SETUP%.py} import delta_params; print('solver tol', delta_params.tol, ' grid', delta_params.grid_size, ' multigrid', delta_params.multigrid, ' mrhs', delta_params.mrhs, ' nt_chunk', delta_params.nt_chunk)"

# GPU memory of the 8 GCDs of the first node every 2 s, to see the peak (QUDA and cupy together) on the 64 GB GCDs
( while true; do rocm-smi --showmeminfo vram --csv 2>/dev/null | awk -F, '/^card/ {print $1 "," $NF}'; sleep 2; done ) > "$RUNDIR/gpu_mem.csv" &
MONITOR=$!

# 8 ranks per node on 1 node(s): each rank gets 7 cores (one L3 region) and the GCD closest to them (Slurm sets ROCR_VISIBLE_DEVICES per rank).
# verbose: Slurm writes each rank's GCD and cores into the job's .err log. -m mpi4py: an exception on any rank aborts all ranks
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES                          # the GCD of each rank comes from Slurm only (ROCR_VISIBLE_DEVICES)
srun -u -N $SLURM_NNODES -n $((SLURM_NNODES * 8)) --ntasks-per-node=8 -c 7 --gpus-per-task=1 --gpu-bind=verbose,closest --cpu-bind=verbose --kill-on-bad-exit=1 \
    python3 -m mpi4py "$SCRIPT" --icfg $ICFG --n 1 --boost_direction $BOOST_DIRECTION     # LEVEL TEST: --n 1, one cfg
STATUS=$?                                 # exit code of the run, so that sacct shows FAILED instead of COMPLETED when python fails
kill $MONITOR
date
exit $STATUS
