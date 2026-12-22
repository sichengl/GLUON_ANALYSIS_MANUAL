#!/bin/bash
#SBATCH -A lgt132
#SBATCH -p batch
#SBATCH -t 02:00:00
#SBATCH -N 10
#SBATCH -J FF_pair
#SBATCH -o ./logs/FF_pair_%j.out
#SBATCH -e ./logs/FF_pair_%j.err

# Gluon operator with the q list of the pair-layout 2pt (133 q) on Frontier, any ensemble and stream of setup_FF_pair_frontier.py, any boost
# direction, from the Coulomb-gauge-fixed files in gauge_<stream>_coulomb (gauge_format of the setup: GLU or PyQUDA). Runs FF_covshift_pair_frontier.py.
# Workers: one per MPI grid of the ensemble (a09m310 and a06m310 1 node, a04m310 2 nodes), all at the same time; worker w does CFGS_PER_WORKER
# cfgs from ICFG_START + w * CFGS_PER_WORKER (positions in cfg_list of the setup, the same as in the gauge-fixing job). Cfgs that are done, or
# whose gauge-fixed file does not exist yet, are skipped, so a job can be resubmitted over the same range.
# Submit from this folder:
#   mkdir -p logs && ENSEMBLE=a09m310 STREAM=e BOOST_DIRECTION=z SMEAR=hyp ICFG_START=0 sbatch --time=02:00:00 -N 10 FF_covshift_pair_frontier.sh
# README.txt: first test, output size, what is checked and what is not.

cd $SLURM_SUBMIT_DIR
mkdir -p logs
SCRIPT=FF_covshift_pair_frontier.py
SETUP=setup_FF_pair_frontier.py
SUBMIT=FF_covshift_pair_frontier.sh             # name of this file, used for its copy in the run folder
CFGS_PER_WORKER=${CFGS_PER_WORKER:-5}           # a guess: no time is measured yet
STEP_TIME=${STEP_TIME:-01:50:00}                # srun time limit of every worker: ends before the job

# no defaults: a forgotten variable would silently run something else
EXAMPLE="ENSEMBLE=a09m310 STREAM=e BOOST_DIRECTION=z SMEAR=hyp ICFG_START=0 sbatch --time=02:00:00 $SUBMIT"
[ -n "$ENSEMBLE" ] && [ -n "$STREAM" ] && [ -n "$ICFG_START" ] || { echo "set ENSEMBLE, STREAM and ICFG_START, e.g. $EXAMPLE"; exit 1; }
[ "$BOOST_DIRECTION" = x ] || [ "$BOOST_DIRECTION" = y ] || [ "$BOOST_DIRECTION" = z ] || { echo "set BOOST_DIRECTION (x, y or z), e.g. $EXAMPLE"; exit 1; }      # lattice axis of the Wilson line
[ "$SMEAR" = hyp ] || [ "$SMEAR" = flow ] || { echo "set SMEAR (hyp or flow), e.g. $EXAMPLE"; exit 1; }
for f in "$SCRIPT" "$SETUP"; do
    [ -f "$f" ] || { echo "missing $f in $SLURM_SUBMIT_DIR"; exit 1; }
done

# run folder: copies of exactly what runs (python imports these copies), this sbatch script, links to the two log files
RUNDIR=$SLURM_SUBMIT_DIR/runs/FF_pair_${ENSEMBLE}_${STREAM}_direction_${BOOST_DIRECTION}_${SMEAR}_${SLURM_JOB_ID}
mkdir -p "$RUNDIR" || exit 1
cp "$SCRIPT" "$SETUP" "$RUNDIR"/ || exit 1
cp "$0" "$RUNDIR/$SUBMIT" || cp "$SUBMIT" "$RUNDIR/$SUBMIT"      # $0 is the copy of this script that Slurm is running
ln -s "$SLURM_SUBMIT_DIR/logs/FF_pair_${SLURM_JOB_ID}.out" "$SLURM_SUBMIT_DIR/logs/FF_pair_${SLURM_JOB_ID}.err" "$RUNDIR"/
date; hostname

# environment: the own PyQUDA build (QUDA f4af6b974, PyQUDA 0.10.54), as the gauge-fixing job
source $HOME/sw/pyquda-own/env.sh
cd "$RUNDIR"
RANKS=$(python3 -c "from ${SETUP%.py} import ensembles; print(ensembles['$ENSEMBLE']['grid_size'][3])")          # one GCD per rank
TUNE_DIR=$(python3 -c "from ${SETUP%.py} import quda_resource_path; print(quda_resource_path('$ENSEMBLE'))")
[ -n "$RANKS" ] && [ -n "$TUNE_DIR" ] || { echo "ENSEMBLE $ENSEMBLE is not in $SETUP"; exit 1; }
NODES_PER_WORKER=$((RANKS / 8))
[ $((SLURM_NNODES % NODES_PER_WORKER)) -eq 0 ] || { echo "-N must be a multiple of $NODES_PER_WORKER"; exit 1; }
WORKERS=$((SLURM_NNODES / NODES_PER_WORKER))
export QUDA_ENABLE_TUNING=1
export QUDA_ENABLE_P2P=0                  # must stay 0 on Frontier: ROCm IPC gives silent halo errors
export QUDA_ENABLE_MPS=1                  # one GCD visible per rank: PyQUDA then uses device 0 on every rank
export QUDA_ENABLE_DEVICE_MEMORY_POOL=0   # QUDA allocates with hipMalloc and cannot use the blocks cupy keeps cached
export PYTHONPATH=$RUNDIR                 # the run folder only, so python imports the copies
export CUPY_CACHE_DIR=/lustre/orion/lgt132/scratch/sicheng/cupy_cache/${SLURM_JOB_ID}
export TMPDIR=/lustre/orion/lgt132/scratch/sicheng/tmp/${SLURM_JOB_ID}
mkdir -p $TUNE_DIR $CUPY_CACHE_DIR $TMPDIR
export LD_PRELOAD=/opt/cray/pe/mpich/8.1.31/gtl/lib/libmpi_gtl_hsa.so   # as the gauge-fixing job (GDR stays off)
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES                        # the GCD of each rank comes from Slurm only (ROCR_VISIBLE_DEVICES)
echo "$ENSEMBLE stream $STREAM, $SMEAR, boost direction $BOOST_DIRECTION: $WORKERS workers x $CFGS_PER_WORKER cfgs from icfg $ICFG_START, $NODES_PER_WORKER node(s) per worker, step time $STEP_TIME"

# the workers, each on its own nodes, all at the same time; each writes its own log
NODES=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
PIDS=""
for ((w = 0; w < WORKERS; w++)); do
    W_NODES=$(IFS=,; echo "${NODES[*]:$((w * NODES_PER_WORKER)):$NODES_PER_WORKER}")
    W_ICFG=$((ICFG_START + w * CFGS_PER_WORKER))
    srun -u -N $NODES_PER_WORKER -n $RANKS -w "$W_NODES" --ntasks-per-node=8 -c 7 --gpus-per-task=1 --gpu-bind=closest \
        --kill-on-bad-exit=1 -t $STEP_TIME \
        python3 -m mpi4py "$SCRIPT" --ensemble $ENSEMBLE --stream $STREAM --smear $SMEAR --boost_direction $BOOST_DIRECTION --icfg $W_ICFG --n $CFGS_PER_WORKER \
        > "$SLURM_SUBMIT_DIR/logs/FF_pair_${SLURM_JOB_ID}_w${w}.out" 2>&1 &
    PIDS="$PIDS $!"
    sleep 5                               # the workers start one after the other
done
STATUS=0
for P in $PIDS; do
    wait $P; CODE=$?
    echo "worker pid $P: exit code $CODE"
    [ $CODE -eq 0 ] || STATUS=1           # one failed worker makes the job FAILED in sacct
done
date
exit $STATUS
