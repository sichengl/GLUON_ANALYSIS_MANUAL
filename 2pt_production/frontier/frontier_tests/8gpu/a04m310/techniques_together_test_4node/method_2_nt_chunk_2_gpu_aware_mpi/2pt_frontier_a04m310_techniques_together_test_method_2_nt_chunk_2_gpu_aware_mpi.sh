#!/bin/bash
#SBATCH -A lgt132
#SBATCH -p batch
#SBATCH -t 02:00:00
#SBATCH -N 4
#SBATCH -J tog_a04_m2
#SBATCH -o ./logs/pt2_a04m310_techniques_together_test_method_2_nt_chunk_2_gpu_aware_mpi_%j.out
#SBATCH -e ./logs/pt2_a04m310_techniques_together_test_method_2_nt_chunk_2_gpu_aware_mpi_%j.err

# TOGETHER TEST (2026-12-06), method_2_nt_chunk_2_gpu_aware_mpi: renamed copy of a04m310/nu_post_nt_chunk_test_4node/method_2_nt_chunk_2/
# 2pt_frontier_a04m310_nu_post_nt_chunk_test_method_2_nt_chunk_2.sh (md5 8033f913, job 6097266) for the techniques together test (../README.txt): the same
# cfg 1002, 24 sources and 80000 gauge-fixing steps. Changed: -J, SCRIPT, SETUP, SUBMIT, the log, run-folder and profile names, and the lines
# marked TOGETHER TEST.
# This method: second setup pass (main) + nt_chunk 2 (setup, as job 6097266) + GPU-aware MPI (three export lines in this file).
# Submit from this folder:  mkdir -p logs && BOOST_DIRECTION=x sbatch 2pt_frontier_a04m310_techniques_together_test_method_2_nt_chunk_2_gpu_aware_mpi.sh
# The comments below are those of the earlier tests:
# NU POST TEST (2026-12-06), method_2_nt_chunk_2: renamed copy of a04m310/multigrid_setup_test_4node/method_2_second_setup_pass/
# 2pt_frontier_a04m310_multigrid_setup_test_method_2_second_setup_pass.sh (md5 c174f3d8, job 6092661) for the a04 nu_post and nt_chunk test
# (../README.txt): the same cfg 1002, 24 sources and 80000 gauge-fixing steps. Changed: -J, SCRIPT, SETUP, SUBMIT, the log and run-folder
# names, and the profile name (marked NU POST TEST).
# Submit from this folder:  mkdir -p logs && BOOST_DIRECTION=x sbatch 2pt_frontier_a04m310_nu_post_nt_chunk_test_method_2_nt_chunk_2.sh
# The comments below are those of the multigrid setup test and of the node test:
# FRONTIER MG TEST (2026-12-05), method_2_second_setup_pass: renamed copy of ../../4node/method_1_mrhs1/2pt_frontier_a04m310_4node_method_1_mrhs1.sh for the multigrid setup test (../README.txt).
# Changed (marked FRONTIER MG TEST): -J, --n 1 (cfg 1002 only), SCRIPT, SETUP, SUBMIT, the log and run-folder names. Its comments below are the node test's:
# NODE TEST on Frontier: the direction-x production 2pt for a04m310 (l64192f211b700m00316m0158m188, 64^3 x 192) on 4 Frontier node(s) (8 GCDs of 64 GB each),
# 8 ranks per node, grid [1, 1, 1, 32] (6 local time slices). Method method_1_mrhs1: production code, mrhs 1, nt_chunk 1.
# FRONTIER copy of delta/final_decision_for_production_delta/a04m310/4node/method_1_mrhs1/2pt_delta_a04m310_4node_method_1_mrhs1.sh: the same python files (the setup with Orion
# paths, the main script with that setup's name); the Frontier lines (environment, QUDA settings, srun with one GCD per rank, rocm-smi) are the
# ones of 8gpu/a09m310/frontier_stream_d_directionxyz/test_2pt_same_as_production.sh.
# One job measures five cfgs (--n 5), cfg_list[ICFG] .. cfg_list[ICFG + 4] of the setup (default ICFG=0: the first cfgs from 1002 on, as on Delta),
# 24 sources each, in at most 2 h (the Frontier limit for 1-91 nodes); a job stopped at the time limit continues from the saved t_src when submitted
# again. The output folder (current_dir of the setup) is separate for every node count and method, so the methods can be compared with each other.
# Test:  BOOST_DIRECTION=x sbatch 2pt_frontier_a04m310_4node_method_1_mrhs1.sh        another cfg: ICFG=3 BOOST_DIRECTION=x sbatch 2pt_frontier_a04m310_4node_method_1_mrhs1.sh
# Memory: every inversion logs "AFTER INVERT: GPU used ..." (rank 0), and gpu_mem.csv in the run folder has the 8 GCDs of the first node every 2 s
# (rocm-smi); QUDA prints its peak ("Device memory used") at the end of the .out log.
# Every job runs in its own folder runs/<name>_<jobid>, on copies of the python files; the folder also keeps this sbatch script.
# Slurm opens the -o/-e files before this script starts: run "mkdir -p logs" in the submit directory before the first sbatch.
cd $SLURM_SUBMIT_DIR
mkdir -p logs
SCRIPT=2pt_coulomb_boosted_sepq_frontier_a04m310_asis_second_setup_pass_techniques_together_test.py      # TOGETHER TEST
SETUP=sepq_2pt_setup_frontier_a04m310_techniques_together_test.py      # TOGETHER TEST
SUBMIT=2pt_frontier_a04m310_techniques_together_test_method_2_nt_chunk_2_gpu_aware_mpi.sh               # name of this file, used for its copy in the run folder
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
RUNDIR=$SLURM_SUBMIT_DIR/runs/pt2_a04m310_techniques_together_test_method_2_nt_chunk_2_gpu_aware_mpi_${SLURM_JOB_ID}
mkdir -p "$RUNDIR" || exit 1
cp "$SCRIPT" "$SETUP" "$SMEAR" "$COMM" "$RUNDIR"/ || exit 1
cp "$0" "$RUNDIR/$SUBMIT" || cp "$SUBMIT" "$RUNDIR/$SUBMIT"      # $0 is the copy of this script that Slurm is running
ln -s "$SLURM_SUBMIT_DIR/logs/pt2_a04m310_techniques_together_test_method_2_nt_chunk_2_gpu_aware_mpi_${SLURM_JOB_ID}.out" "$SLURM_SUBMIT_DIR/logs/pt2_a04m310_techniques_together_test_method_2_nt_chunk_2_gpu_aware_mpi_${SLURM_JOB_ID}.err" "$RUNDIR"/
date; hostname

# environment (Sergey's PyQUDA build)
. /ccs/home/syritsyn/build/frontier/pyquda-2025/env.sh

# QUDA: its own tuning cache (quda_resource_path of the setup)
TUNE_DIR=$(cd "$RUNDIR" && python3 -c "from ${SETUP%.py} import quda_resource_path; print(quda_resource_path)")
[ -n "$TUNE_DIR" ] || { echo "could not read quda_resource_path from $SETUP"; exit 1; }
export QUDA_ENABLE_TUNING=1
export QUDA_PROFILE_OUTPUT_BASE=profile_method_2_nt_chunk_2_gpu_aware_mpi_${SLURM_JOB_ID}      # NU POST TEST (was ${TUNE_DIR}/profile_, a full path that QUDA appends to the tuning cache path, so no
                                                                       # profile was written): QUDA's kernel profile of this job goes to <tuning cache>/profile_method_2_nt_chunk_2_gpu_aware_mpi_<jobid>_0.tsv and ..._0_async.tsv
export QUDA_ENABLE_P2P=0                  # must stay 0 on Frontier: ROCm IPC gives silent halo errors
export QUDA_ENABLE_MPS=1                  # one GCD visible per rank: PyQUDA then uses device 0 on every rank
export QUDA_ENABLE_DEVICE_MEMORY_POOL=0
# TOGETHER TEST, GPU-aware MPI: QUDA hands MPI the halo while it is still in GPU memory, and MPI moves it to the neighbour GPU. Without these
# lines every halo is first copied to host memory, sent, and copied back to the GPU. QUDA times every halo method in the first solves and keeps
# the fastest for the Dirac operator (the host-memory methods stay available); the gauge fixing has no such choice and always uses the GPU path.
# The three lines are those of the a06 node settings test (job 6096870, one node: the same 2pt bit for bit, 2.5 % less time per column solve);
# QUDA_ENABLE_P2P stays 0 (QUDA's own GPU-to-GPU copy is not used).
export QUDA_ENABLE_GDR=1                          # TOGETHER TEST: QUDA passes GPU buffers to MPI
export MPICH_GPU_SUPPORT_ENABLED=1                # TOGETHER TEST: Cray MPICH accepts GPU buffers (needs the GTL library, LD_PRELOAD below)
export HSA_ENABLE_IPC_MODE_LEGACY=1               # TOGETHER TEST: the GPU-to-GPU copy mechanism this Cray MPICH supports (the guide: 1 is also the default)
echo "QUDA_ENABLE_GDR=${QUDA_ENABLE_GDR:-not set} MPICH_GPU_SUPPORT_ENABLED=${MPICH_GPU_SUPPORT_ENABLED:-not set} MPICH_GPU_IPC_ENABLED=${MPICH_GPU_IPC_ENABLED:-not set} HSA_ENABLE_IPC_MODE_LEGACY=${HSA_ENABLE_IPC_MODE_LEGACY:-not set}"      # TOGETHER TEST: recorded in the .out log
export PYTHONPATH=$RUNDIR:$PYTHONPATH:/ccs/home/sicheng/packages      # the run folder first, so python imports the copies
export CUPY_CACHE_DIR=/lustre/orion/lgt132/scratch/sicheng/cupy_cache/${SLURM_JOB_ID}
export TMPDIR=/lustre/orion/lgt132/scratch/sicheng/tmp/${SLURM_JOB_ID}
mkdir -p $TUNE_DIR $CUPY_CACHE_DIR $TMPDIR
export LD_PRELOAD=/opt/cray/pe/mpich/8.1.31/gtl/lib/libmpi_gtl_hsa.so   # GPU transport layer for Cray MPICH GPU support; harmless with GDR off (GDR hangs intermittently on this build, keep it off)
# TOGETHER TEST: the modules and the MPI / GPU variables this job runs with, into the .out log
echo "TOGETHER TEST environment:"; module list 2>&1; env | grep -E "^(MPICH_|HSA_|GTL_|QUDA_|FI_|CRAY_MPICH|ROCM_|LD_PRELOAD)" | sort; echo "TOGETHER TEST environment end"

cd "$RUNDIR" || exit 1
# run parameters: the job measures cfg_list[ICFG] .. cfg_list[ICFG + 4] of the setup (ICFG from the environment, default 0)
ICFG=${ICFG:-0}
# fail fast if this task's first gauge file is not there (the setup builds the name from gauge_file_prefix and cfg_list)
GAUGE=$(python3 -c "from ${SETUP%.py} import cfg_list, gauge_file_prefix; print(f'{gauge_file_prefix}.{cfg_list[$ICFG]}')")
[ -f "$GAUGE" ] || { echo "missing gauge file $GAUGE"; exit 1; }
echo "task $ICFG: gauge file $GAUGE, boost direction $BOOST_DIRECTION"
python3 -c "from ${SETUP%.py} import delta_params; print('solver tol', delta_params.tol, ' grid', delta_params.grid_size, ' multigrid', delta_params.multigrid, ' mrhs', delta_params.mrhs, ' nt_chunk', delta_params.nt_chunk)"

# GPU memory of the 8 GCDs of the first node every 2 s, to see the peak (QUDA and cupy together) on the 64 GB GCDs
( while true; do rocm-smi --showmeminfo vram --csv 2>/dev/null | awk -F, '/^card/ {print $1 "," $NF}'; sleep 2; done ) > "$RUNDIR/gpu_mem.csv" &
MONITOR=$!

# 8 ranks per node on 4 node(s): each rank gets 7 cores (one L3 region) and the GCD closest to them (Slurm sets ROCR_VISIBLE_DEVICES per rank).
# verbose: Slurm writes each rank's GCD and cores into the job's .err log. -m mpi4py: an exception on any rank aborts all ranks
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES                          # the GCD of each rank comes from Slurm only (ROCR_VISIBLE_DEVICES)
srun -u -N $SLURM_NNODES -n $((SLURM_NNODES * 8)) --ntasks-per-node=8 -c 7 --gpus-per-task=1 --gpu-bind=verbose,closest --cpu-bind=verbose --kill-on-bad-exit=1 \
    python3 -m mpi4py "$SCRIPT" --icfg $ICFG --n 1 --boost_direction $BOOST_DIRECTION      # FRONTIER MG TEST: --n 1, cfg 1002
STATUS=$?                                 # exit code of the run, so that sacct shows FAILED instead of COMPLETED when python fails
kill $MONITOR
date
exit $STATUS
