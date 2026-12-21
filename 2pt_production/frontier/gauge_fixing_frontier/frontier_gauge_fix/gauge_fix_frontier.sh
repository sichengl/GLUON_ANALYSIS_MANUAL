#!/bin/bash
#SBATCH -A lgt132
#SBATCH -p batch
#SBATCH -t 02:00:00
#SBATCH -N 10
#SBATCH -J gfix
#SBATCH -o ./logs/gauge_fix_frontier_%j.out
#SBATCH -e ./logs/gauge_fix_frontier_%j.err

# Offline Coulomb gauge fixing on Frontier for ENSEMBLE a09m310, a06m310 or a04m310: runs gauge_fix_frontier.py with setup_gauge_fix_frontier.py.
# Reads /lustre/orion/lgt132/world-shared/DATA/MILC/<ENSEMBLE>/gauge_<STREAM>, writes the fixed files to gauge_<STREAM>_coulomb.
# Workers: one per NODES_PER_WORKER nodes, all at the same time; worker w fixes CFGS_PER_WORKER cfgs from ICFG_START + w * CFGS_PER_WORKER
# (positions in the sorted list of complete raw files of the stream). Cfgs whose fixed file exists are skipped, so a job can be resubmitted.
# Submit from this folder:  mkdir -p logs && ENSEMBLE=a09m310 STREAM=e ICFG_START=0 sbatch --time=02:00:00 -N 10 gauge_fix_frontier.sh
# README.txt: what is done, times, the checks and the record file.

cd $SLURM_SUBMIT_DIR
mkdir -p logs
SCRIPT=gauge_fix_frontier.py
SETUP=setup_gauge_fix_frontier.py
SUBMIT=gauge_fix_frontier.sh                    # name of this file, used for its copy in the run folder
THETA=coulomb_smearing_boost_direction.py       # coulomb_gauge_theta, byte copy of the 2pt production's

# no default ensemble, stream or start: a forgotten ICFG_START would silently redo position 0
[ -n "$ENSEMBLE" ] || { echo "set ENSEMBLE, e.g. ENSEMBLE=a09m310 STREAM=e ICFG_START=0 sbatch $SUBMIT"; exit 1; }
[ -n "$STREAM" ] || { echo "set STREAM, e.g. ENSEMBLE=a09m310 STREAM=e ICFG_START=0 sbatch $SUBMIT"; exit 1; }
[ -n "$ICFG_START" ] || { echo "set ICFG_START, e.g. ENSEMBLE=a09m310 STREAM=e ICFG_START=0 sbatch $SUBMIT"; exit 1; }

# nodes per cfg (the grid_size of the setup) and the default cfgs per worker for a 2-hour job, per ensemble
case $ENSEMBLE in
    a09m310) NODES_PER_WORKER=1; DEFAULT_CFGS=20 ;;   # [1, 1, 1, 8]; about 4 min per cfg at 80000 steps (2.9 ms per step on 8 GCDs)
    a06m310) NODES_PER_WORKER=1; DEFAULT_CFGS=6 ;;    # [1, 1, 1, 8]; about 13 min per cfg (estimate: the a09 time x the volume ratio 3.4)
    a04m310) NODES_PER_WORKER=2; DEFAULT_CFGS=2 ;;    # [1, 1, 1, 16]; about 33 min per cfg (estimate: 613 s for 25000 steps on 2 nodes, cfg 1002)
    *) echo "ENSEMBLE=$ENSEMBLE: use a09m310, a06m310 or a04m310"; exit 1 ;;
esac
CFGS_PER_WORKER=${CFGS_PER_WORKER:-$DEFAULT_CFGS}
STEP_TIME=${STEP_TIME:-01:50:00}                # srun time limit of every worker: ends before the job
[ $((SLURM_NNODES % NODES_PER_WORKER)) -eq 0 ] || { echo "-N must be a multiple of $NODES_PER_WORKER for $ENSEMBLE"; exit 1; }
WORKERS=$((SLURM_NNODES / NODES_PER_WORKER))

for f in "$SCRIPT" "$SETUP" "$THETA"; do
    [ -f "$f" ] || { echo "missing $f in $SLURM_SUBMIT_DIR"; exit 1; }
done

# run folder: copies of exactly what runs (python imports these copies), this sbatch script, links to the two log files
RUNDIR=$SLURM_SUBMIT_DIR/runs/gauge_fix_${ENSEMBLE}_stream${STREAM}_${SLURM_JOB_ID}
mkdir -p "$RUNDIR" || exit 1
cp "$SCRIPT" "$SETUP" "$THETA" "$RUNDIR"/ || exit 1
cp "$0" "$RUNDIR/$SUBMIT" || cp "$SUBMIT" "$RUNDIR/$SUBMIT"      # $0 is the copy of this script that Slurm is running
ln -s "$SLURM_SUBMIT_DIR/logs/gauge_fix_frontier_${SLURM_JOB_ID}.out" "$SLURM_SUBMIT_DIR/logs/gauge_fix_frontier_${SLURM_JOB_ID}.err" "$RUNDIR"/
date; hostname

# environment: the own PyQUDA build (QUDA f4af6b974, PyQUDA 0.10.54; nothing from ~/packages), QUDA variables as the 2pt production
source $HOME/sw/pyquda-own/env.sh
TUNE_DIR=$(cd "$RUNDIR" && python3 -c "from ${SETUP%.py} import quda_resource_path; print(quda_resource_path('$ENSEMBLE'))")
[ -n "$TUNE_DIR" ] || { echo "could not read quda_resource_path from $SETUP"; exit 1; }
export QUDA_ENABLE_TUNING=1
export QUDA_PROFILE_OUTPUT_BASE=${TUNE_DIR}/profile_
export QUDA_ENABLE_P2P=0                  # must stay 0 on Frontier: ROCm IPC gives silent halo errors
export QUDA_ENABLE_MPS=1                  # one GCD visible per rank: PyQUDA then uses device 0 on every rank
export QUDA_ENABLE_DEVICE_MEMORY_POOL=0
export PYTHONPATH=$RUNDIR                 # the run folder only, so python imports the copies
export CUPY_CACHE_DIR=/lustre/orion/lgt132/scratch/sicheng/cupy_cache/${SLURM_JOB_ID}
export TMPDIR=/lustre/orion/lgt132/scratch/sicheng/tmp/${SLURM_JOB_ID}
mkdir -p $TUNE_DIR $CUPY_CACHE_DIR $TMPDIR
export LD_PRELOAD=/opt/cray/pe/mpich/8.1.31/gtl/lib/libmpi_gtl_hsa.so   # as the 2pt production job script (GDR stays off)
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES                        # the GCD of each rank comes from Slurm only (ROCR_VISIBLE_DEVICES)
cd "$RUNDIR"
echo "ensemble $ENSEMBLE, stream $STREAM, $WORKERS workers x $CFGS_PER_WORKER cfgs from icfg $ICFG_START, $NODES_PER_WORKER node(s) per worker, step time $STEP_TIME"

# the workers, each on its own nodes, all at the same time; each writes its own log
NODES=($(scontrol show hostnames "$SLURM_JOB_NODELIST"))
PIDS=""
for ((w = 0; w < WORKERS; w++)); do
    W_NODES=$(IFS=,; echo "${NODES[*]:$((w * NODES_PER_WORKER)):$NODES_PER_WORKER}")
    W_ICFG=$((ICFG_START + w * CFGS_PER_WORKER))
    srun -u -N $NODES_PER_WORKER -n $((NODES_PER_WORKER * 8)) -w "$W_NODES" --ntasks-per-node=8 -c 7 --gpus-per-task=1 --gpu-bind=closest \
        --kill-on-bad-exit=1 -t $STEP_TIME \
        python3 -m mpi4py "$SCRIPT" --ensemble $ENSEMBLE --stream $STREAM --icfg $W_ICFG --n $CFGS_PER_WORKER \
        > "$SLURM_SUBMIT_DIR/logs/gauge_fix_${ENSEMBLE}_stream${STREAM}_${SLURM_JOB_ID}_w${w}.out" 2>&1 &
    PIDS="$PIDS $!"
    sleep 5                               # the workers start one after the other
done
for P in $PIDS; do
    wait $P
    echo "worker pid $P: exit code $?"
done
date
