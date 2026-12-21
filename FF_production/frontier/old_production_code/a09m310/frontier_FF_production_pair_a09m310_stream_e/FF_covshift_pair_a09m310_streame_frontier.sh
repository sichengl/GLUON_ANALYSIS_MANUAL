#!/bin/bash
#SBATCH -A lgt132
#SBATCH -p batch
#SBATCH -t 02:00:00
#SBATCH -N 20
#SBATCH -J FF_pair_a09_e
#SBATCH -o ./logs/FF_pair_flux_%j.out
#SBATCH -e ./logs/FF_pair_flux_%j.err

# Gluon operator with the q list of the pair-layout 2pt (133 q): a09m310 streame on frontier, any boost direction. Runs FF_covshift_pair_a09m310_streame_frontier.py.
# Submit from this folder:  mkdir -p logs && BOOST_DIRECTION=z SMEAR=hyp sbatch --time=02:00:00 FF_covshift_pair_a09m310_streame_frontier.sh      (first test: NCFG=1 FIRST_RUN=0 LAST_RUN=0 ... sbatch --time=02:00:00 -N 1 ...)
# SMEAR hyp or flow and BOOST_DIRECTION x, y or z are both required; the direction is in the output folder and file names.
# README.txt: output size, what is checked, and the comments of the earlier versions of this script (cfgs per task, times, history).

cd $SLURM_SUBMIT_DIR
mkdir -p logs
SCRIPT=FF_covshift_pair_a09m310_streame_frontier.py
SUBMIT=FF_covshift_pair_a09m310_streame_frontier.sh                # name of this file, used for its copy in the run folder
NCFG=${NCFG:-5}
FIRST_RUN=${FIRST_RUN:-0}
LAST_RUN=${LAST_RUN:-$((799 / NCFG))}
[ -f "$SCRIPT" ] || { echo "missing $SCRIPT in $SLURM_SUBMIT_DIR"; exit 1; }
[ "$BOOST_DIRECTION" = x ] || [ "$BOOST_DIRECTION" = y ] || [ "$BOOST_DIRECTION" = z ] || { echo "set BOOST_DIRECTION (x, y or z), e.g. BOOST_DIRECTION=z SMEAR=hyp sbatch $0"; exit 1; }      # lattice axis of the Wilson line
if [ -z "$SMEAR" ]; then
    echo "set SMEAR (hyp or flow):  BOOST_DIRECTION=z SMEAR=hyp sbatch $SUBMIT"
    exit 1
fi

# run folder: a copy of exactly what runs, this sbatch script, links to the two log files
RUNDIR=$SLURM_SUBMIT_DIR/runs/pair_a09m310_streame_direction_${BOOST_DIRECTION}_${SMEAR}_flux_${SLURM_JOB_ID}
mkdir -p "$RUNDIR/flux_logs" || exit 1
cp "$SCRIPT" "$RUNDIR"/ || exit 1
cp "$0" "$RUNDIR/$SUBMIT" || cp "$SUBMIT" "$RUNDIR/$SUBMIT"      # $0 is the copy of this script that Slurm is running
ln -s "$SLURM_SUBMIT_DIR/logs/FF_pair_flux_${SLURM_JOB_ID}.out" "$SLURM_SUBMIT_DIR/logs/FF_pair_flux_${SLURM_JOB_ID}.err" "$RUNDIR"/
date; hostname

# environment (Sergey's PyQUDA build), then Flux and the GPU-aware hwloc it needs to see the GPUs (as in the stream-d 2pt Flux job)
. /ccs/home/syritsyn/build/frontier/pyquda-2025/env.sh
module load hwloc/2.9.1-gpu flux
command -v flux > /dev/null || { echo "flux not found after module load"; exit 1; }
flux --version

# QUDA: the tuning cache is resource_path in the python script (core.init)
export QUDA_ENABLE_TUNING=1
export QUDA_ENABLE_P2P=0                  # must stay 0 on Frontier: ROCm IPC gives silent halo errors
export QUDA_ENABLE_MPS=1                  # one GCD visible per run: PyQUDA then uses device 0
export QUDA_ENABLE_DEVICE_MEMORY_POOL=0   # QUDA allocates with hipMalloc and cannot use the blocks cupy keeps cached
export CUPY_CACHE_DIR=/lustre/orion/lgt132/scratch/sicheng/cupy_cache/${SLURM_JOB_ID}
export RUN_TMPDIR=/lustre/orion/lgt132/scratch/sicheng/tmp/${SLURM_JOB_ID}     # TMPDIR of the python runs (set in each run below); Flux itself keeps the node-local /tmp
mkdir -p $CUPY_CACHE_DIR $RUN_TMPDIR
export LD_PRELOAD=/opt/cray/pe/mpich/8.1.31/gtl/lib/libmpi_gtl_hsa.so   # GPU transport layer for Cray MPICH GPU support; harmless with GDR off (GDR hangs intermittently on this build, keep it off)
export SCRIPT SMEAR BOOST_DIRECTION

# runs of this job: run k does N = NCFG cfgs from CFG = 204 + 6 * NCFG * k (fewer at the end of the stream; a run without cfgs is left out)
RUN_LIST=""
for K in $(seq $FIRST_RUN $LAST_RUN); do
    CFG=$((204 + 6 * NCFG * K))
    [ $CFG -le 4998 ] || continue
    N=$(( (4998 - CFG) / 6 + 1 ))
    [ $N -le $NCFG ] || N=$NCFG
    RUN_LIST="$RUN_LIST $K:$CFG:$N"
done
export RUN_LIST
echo "smear $SMEAR, boost direction $BOOST_DIRECTION, NCFG $NCFG, nodes $SLURM_NNODES ($((8 * SLURM_NNODES)) GCDs), runs $FIRST_RUN .. $LAST_RUN: $(echo $RUN_LIST | wc -w) runs"
[ -n "$RUN_LIST" ] || { echo "no run has cfgs"; exit 1; }

# the script Flux runs on the first node: one Flux job per run (1 rank, 7 cores and one GCD), then wait for all of them.
# Flux copies this environment into every job. The run takes its GCD from CUDA_VISIBLE_DEVICES, which gpu-affinity=per-task sets.
cd "$RUNDIR"
cat > flux_submit.sh << 'EOF'
flux resource list
for RUN in $RUN_LIST; do
    K=$(echo $RUN | cut -d: -f1); CFG=$(echo $RUN | cut -d: -f2); N=$(echo $RUN | cut -d: -f3)
    flux submit -n 1 -c 7 --gpus-per-task=1 -o gpu-affinity=per-task -o cpu-affinity=per-task \
        --job-name=run${K} --output=flux_logs/run${K}_cfg${CFG}.log \
        bash -c 'export ROCR_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES; unset CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES; export TMPDIR=$RUN_TMPDIR
                 echo "run '$K': cfgs '$CFG' .. $(('$CFG' + 6 * ('$N' - 1))) on $(hostname), GCD $ROCR_VISIBLE_DEVICES"
                 exec python3 $SCRIPT --config "{\"cfg_n\": '$CFG', \"num_cfg\": '$N'}" --smear $SMEAR --boost_direction $BOOST_DIRECTION'
done
flux queue drain                          # returns when every run has finished or failed
flux jobs -a                              # one line per run: ST = CD finished, F failed, CA canceled
EOF

# one Flux broker per node (all 56 free cores and 8 GCDs of the node), started by a single srun; only this srun talks to the Slurm controller
srun -N $SLURM_NNODES -n $SLURM_NNODES -c 56 --gpus-per-node=8 env TMPDIR=/tmp flux start bash "$RUNDIR/flux_submit.sh"
STATUS=$?                                 # exit code of the Flux instance: 0 even when single runs failed, so check the flux jobs table above
date
exit $STATUS
