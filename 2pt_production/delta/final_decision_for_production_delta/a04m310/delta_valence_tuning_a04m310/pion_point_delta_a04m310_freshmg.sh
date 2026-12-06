#!/bin/bash
#SBATCH --account=biqz-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --time=03:00:00
#SBATCH --nodes=12
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=4
#SBATCH --mem=208G
#SBATCH --exclusive
#SBATCH --no-requeue
#SBATCH -J pion_a04
#SBATCH -o ./logs/pion_a04m310_%j.out
#SBATCH -e ./logs/pion_a04m310_%j.err

# FRESH MG (2026-12-05): renamed copy of pion_point_delta_a04m310.sh (md5 5a91c812) that runs pion_point_delta_a04m310_freshmg.py (a new multigrid
# setup for every cfg); only the script names changed (marked FRESH MG). Output folders, log names and run folders as before.
# a04m310 pion mass tuning: the pion 2pt with point sources (pion_point_delta_a04m310_freshmg.py) at ONE bare light mass MASS, on 12 gpuA100x4 nodes,
# 4 ranks per node, grid [1, 1, 1, 48] (4 local time slices), setup setup_pion_mass_tuning_delta_a04m310.py (c_SW 1.03144, 32 point sources per cfg).
# Copy of a04m310/12node_gpuA100x4/method_1_mrhs1/2pt_delta_a04m310_12node_gpuA100x4_method_1_mrhs1.sh (the same nodes, ranks, cpu masks, QUDA settings)
# without the smearing file and the direction lines, with MASS and NCFG from the environment and no core dumps.
# One job measures NCFG cfgs (default all 10), cfg_list[ICFG] .. cfg_list[ICFG + NCFG - 1] (default ICFG=0: cfgs 1002 .. 1056), at the mass MASS;
# every t_src is saved when done, so a job stopped at the time limit continues from the saved t_src when submitted again with the same MASS.
# Use, from this folder (one job per mass):   MASS=-0.022 sbatch pion_point_delta_a04m310_freshmg.sh
#        a quick test, one cfg:              MASS=-0.022 NCFG=1 sbatch --time=00:40:00 pion_point_delta_a04m310_freshmg.sh
# Output: pion_dir of the setup, /work/hdd/biqz/sliu54/2pt_production/a04m310_valence_tuning/pion_a04m310_point_m<MASS, 4 decimals>_csw1.03144/cfg<N>/*.npz
# (8 files per cfg). Check the solves afterwards: python3 ../../../../tools/check_solver_convergence.py logs/pion_a04m310_<jobid>.out
# Every job runs in its own folder testruns/pion_a04m310_m<MASS>_<jobid>, on copies of the python files; the folder also keeps this sbatch script.
# Slurm opens the -o/-e files before this script starts: run "mkdir -p logs" in the submit directory before the first sbatch.
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
SCRIPT=pion_point_delta_a04m310_freshmg.py      # FRESH MG
SETUP=setup_pion_mass_tuning_delta_a04m310.py
SUBMIT=pion_point_delta_a04m310_freshmg.sh         # FRESH MG: name of this file, used for its copy in the run folder
COMM=../../../../tools/pt2_comm_tools.py          # the shared TwoPtParams class, imported by the setup (only copy, in 2pt_production/tools, four levels up from this folder)

# fail fast if a file the script imports is missing
for f in "$SCRIPT" "$SETUP" "$COMM"; do
    [ -f "$f" ] || { echo "missing $f in $SLURM_SUBMIT_DIR"; exit 1; }
done

# the bare light mass of this job: required, a negative decimal such as -0.022 (the setup reads it from the environment)
[[ "$MASS" =~ ^-?0\.[0-9]+$ ]] || { echo "MASS='$MASS' refused: set the bare mass, e.g. MASS=-0.022 sbatch $SUBMIT"; exit 1; }
export MASS

# no core files: a crash of 48 ranks writes ~6 GB per rank into the run folder on /projects (the quota filled up that way on 2026-11-29/30)
ulimit -c 0

# run folder: copies of exactly what runs (python imports these copies), this sbatch script, links to the two log files
RUNDIR=/projects/biqz/$USER/2pt_production/testruns/pion_a04m310_m${MASS}_${SLURM_JOB_ID}
mkdir -p "$RUNDIR" || exit 1
cp "$SCRIPT" "$SETUP" "$COMM" "$RUNDIR"/ || exit 1
cp "$0" "$RUNDIR/$SUBMIT" || cp "$SUBMIT" "$RUNDIR/$SUBMIT"      # $0 is the copy of this script that Slurm is running
ln -s "$SLURM_SUBMIT_DIR/logs/pion_a04m310_${SLURM_JOB_ID}.out" "$SLURM_SUBMIT_DIR/logs/pion_a04m310_${SLURM_JOB_ID}.err" "$RUNDIR"/
date; hostname

# environment: conda env pyquda, QUDA_PATH, LD_LIBRARY_PATH (Cray PE defaults: PrgEnv-gnu, cray-mpich, cudatoolkit)
source ~/env_pyquda.sh
cd "$RUNDIR" || exit 1
export PYTHONPATH=$RUNDIR:$PYTHONPATH

# QUDA. Importing the setup also checks the gauge files (all complete, enough of them): it stops here if they are not
export QUDA_ENABLE_TUNING=1
export QUDA_RESOURCE_PATH=$(python -c "from ${SETUP%.py} import quda_resource_path; print(quda_resource_path)")   # same string as resource_path in core.init
[ -n "$QUDA_RESOURCE_PATH" ] || { echo "could not read quda_resource_path from $SETUP"; exit 1; }
export QUDA_ENABLE_P2P=3
export QUDA_ENABLE_DEVICE_MEMORY_POOL=0
mkdir -p "$QUDA_RESOURCE_PATH"

# run parameters: the job measures cfg_list[ICFG] .. cfg_list[ICFG + NCFG - 1] of the setup
ICFG=${ICFG:-0}
NCFG=${NCFG:-10}
# fail fast if the first gauge file is not there (the setup builds the name from gauge_file_prefix and cfg_list)
GAUGE=$(python -c "from ${SETUP%.py} import cfg_list, gauge_file_prefix; print(f'{gauge_file_prefix}.{cfg_list[$ICFG]}')")
[ -f "$GAUGE" ] || { echo "missing gauge file $GAUGE"; exit 1; }
python -c "from ${SETUP%.py} import tune_params, cfg_list, pion_dir; print('mass', tune_params.mass, 'c_SW', tune_params.clover_coeff_t, 'cfgs', cfg_list[$ICFG:$ICFG + $NCFG].tolist(), 'output', pion_dir)"
# versions, and the modules the script imports, without starting MPI outside srun (importing pyquda calls MPI_Init)
python -c "import importlib.metadata as m; print(*(f'{p} {m.version(p)}' for p in ['pyquda', 'pyquda-utils', 'cupy-cuda13x', 'mpi4py', 'numpy', 'opt_einsum']), sep=', ')" || exit 1
nvidia-smi -L
nvidia-smi topo -m

# GPU memory of the 4 GPUs of the first node every 2 s, to see the peak (QUDA and cupy together) on the 40 GB A100s
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total --format=csv,noheader -lms 2000 > "$RUNDIR/gpu_mem_${SLURM_JOB_ID}.csv" &
MONITOR=$!

# cray-mpich has Slurm PMI: launch with srun. --gpu-bind=none: PyQUDA gives node-local rank i GPU i, so every rank must see all GPUs of its node.
# 4 ranks per node on 12 gpuA100x4 nodes; mask_cpu is the production line: rank i on the 16 cores next to GPU i on every node
# (Delta gpuA100x4: GPU0 cores 48-63, GPU1 32-47, GPU2 16-31, GPU3 0-15; check with nvidia-smi topo -m above)
srun -N $SLURM_NNODES -n $((SLURM_NNODES * 4)) --ntasks-per-node=4 --gpu-bind=none --cpu-bind=mask_cpu:0xffff000000000000,0xffff00000000,0xffff0000,0xffff \
    python -m mpi4py "$SCRIPT" --icfg $ICFG --n $NCFG     # -m mpi4py: an exception on any rank aborts all ranks
STATUS=$?                                             # exit code of the run, so that sacct shows FAILED instead of COMPLETED when python fails
kill $MONITOR
date
exit $STATUS
