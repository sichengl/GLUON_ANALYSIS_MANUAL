#!/bin/bash
#SBATCH -A lgt132
#SBATCH -p batch
#SBATCH -t 12:00:00
#SBATCH -N 184
#SBATCH -J pt2pairmo_a06_a_x_flux
#SBATCH -o ./logs/pt2_pair_mem_optimized_a06m310_streama_frontier_direction_x_flux_%j.out
#SBATCH -e ./logs/pt2_pair_mem_optimized_a06m310_streama_frontier_direction_x_flux_%j.err

# 2pt production with (p_f, p_i) pairs, memory-optimized version: a06m310 stream a, boost direction x, on Frontier. Runs 2pt_production_pair_mem_optimized_a06m310_streama_frontier.py with setup_2pt_production_pair_a06m310_streama_frontier.py.
# Submit from this folder:  mkdir -p logs && BOOST_DIRECTION=x ICFG_START=0 sbatch --time=12:00:00 -N <cfgs> 2pt_production_pair_mem_optimized_a06m310_streama_frontier.sh      (a second job with --dependency=afterany:<first job id> finishes the cfgs)
# Only BOOST_DIRECTION=x is accepted. Output: current_dir of the setup, /lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/a06m310_final_production_pair_mem_opt_972src_streama_frontier_direction_x
# README.txt: what is computed, the output size, what is checked, and the comments of the earlier versions of this script (times, batches, history).

cd $SLURM_SUBMIT_DIR
mkdir -p logs
SCRIPT=2pt_production_pair_mem_optimized_a06m310_streama_frontier.py
SETUP=setup_2pt_production_pair_a06m310_streama_frontier.py
SUBMIT=2pt_production_pair_mem_optimized_a06m310_streama_frontier.sh          # name of this file, used for its copy in the run folder
SMEAR=coulomb_smearing_boost_direction.py      # in this folder: the copy of 2pt_production/tools/coulomb_smearing.py with the boost_direction argument
COMM=../../../../../tools/final_production_tools/pt2_comm_tools_pair.py       # the shared TwoPtParams class, imported by the setup (only copy, in 2pt_production/tools/final_production_tools)

# no default batch: a forgotten ICFG_START would silently rerun batch 0
[ -n "$ICFG_START" ] || { echo "set ICFG_START, e.g. ICFG_START=0 sbatch $SUBMIT"; exit 1; }
[ "${BOOST_DIRECTION:-x}" = x ] || { echo "BOOST_DIRECTION=$BOOST_DIRECTION refused: this folder is the x production (current_dir ends in _direction_x)"; exit 1; }
BOOST_DIRECTION=x                                 # lattice axis of the boost: x only in this folder

# fail fast if a file the script imports is missing
for f in "$SCRIPT" "$SETUP" "$SMEAR" "$COMM"; do
    [ -f "$f" ] || { echo "missing $f in $SLURM_SUBMIT_DIR"; exit 1; }
done

# run folder: copies of exactly what runs (python imports these copies), this sbatch script, links to the two log files
RUNDIR=$SLURM_SUBMIT_DIR/runs/pair_mem_optimized_a06m310_streama_frontier_direction_x_flux_${SLURM_JOB_ID}
mkdir -p "$RUNDIR/flux_logs" || exit 1
cp "$SCRIPT" "$SETUP" "$SMEAR" "$COMM" "$RUNDIR"/ || exit 1
cp "$0" "$RUNDIR/$SUBMIT" || cp "$SUBMIT" "$RUNDIR/$SUBMIT"      # $0 is the copy of this script that Slurm is running
ln -s "$SLURM_SUBMIT_DIR/logs/pt2_pair_mem_optimized_a06m310_streama_frontier_direction_x_flux_${SLURM_JOB_ID}.out" "$SLURM_SUBMIT_DIR/logs/pt2_pair_mem_optimized_a06m310_streama_frontier_direction_x_flux_${SLURM_JOB_ID}.err" "$RUNDIR"/
date; hostname

# environment: our own PyQUDA build (2026-12-23, user: always the own build), then Flux and the GPU-aware hwloc it needs to see the GPUs (modules of the
# Frontier guide's Flux example). env.sh unloads other modules and empties PYTHONPATH
source $HOME/sw/pyquda-own/env.sh
module load hwloc/2.9.1-gpu flux
command -v flux > /dev/null || { echo "flux not found after module load"; exit 1; }
flux --version

# QUDA: the tuning cache is set by core.init(resource_path=quda_resource_path) from the setup file, so QUDA_RESOURCE_PATH is not exported here;
# its path is read from the setup file only to create the folder and to place the profile files next to the tuning files
export QUDA_CACHE_DIR=/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/.cache/quda_a06m310_final_8gcd_own_build      # the tuning cache of the own build, read by the setup
TUNE_DIR=$(cd "$RUNDIR" && python3 -c "from ${SETUP%.py} import quda_resource_path; print(quda_resource_path)")
[ -n "$TUNE_DIR" ] || { echo "could not read quda_resource_path from $SETUP"; exit 1; }
export QUDA_ENABLE_TUNING=1
export QUDA_PROFILE_OUTPUT_BASE=${TUNE_DIR}/profile_
export QUDA_ENABLE_P2P=0                  # must stay 0 on Frontier: ROCm IPC gives silent halo errors
export QUDA_ENABLE_MPS=1                  # one GCD visible per rank: PyQUDA then uses device 0 on every rank
export QUDA_ENABLE_DEVICE_MEMORY_POOL=0
export PYTHONPATH=$RUNDIR      # the run folder only, so python imports the copies (~/packages holds another numpy)
export CUPY_CACHE_DIR=/lustre/orion/lgt132/scratch/sicheng/cupy_cache/${SLURM_JOB_ID}
export RUN_TMPDIR=/lustre/orion/lgt132/scratch/sicheng/tmp/${SLURM_JOB_ID}     # TMPDIR of the python runs (set in each run below); Flux itself keeps the node-local /tmp
mkdir -p $TUNE_DIR $CUPY_CACHE_DIR $RUN_TMPDIR
# without a tuning cache every run would tune on its own (many minutes on every node): the first job with the own build is one cfg
[ -s "$TUNE_DIR/tunecache.tsv" ] || [ "$SLURM_NNODES" -eq 1 ] || { echo "no tuning cache in $TUNE_DIR: run one cfg first (one node)"; exit 1; }
export LD_PRELOAD=/opt/cray/pe/mpich/8.1.31/gtl/lib/libmpi_gtl_hsa.so   # GPU transport layer for Cray MPICH GPU support; harmless with GDR off (GDR hangs intermittently on this build, keep it off)
export SCRIPT STEP_TIME BOOST_DIRECTION

# cfgs of this job: one per node from cfg_list[ICFG_START]; skip the ones whose gauge file is missing (the setup builds the name from gauge_file_prefix and cfg_list)
cd "$RUNDIR"
python3 -c "
from ${SETUP%.py} import cfg_list, gauge_file_prefix
for i in range($ICFG_START, min($ICFG_START + $SLURM_NNODES, len(cfg_list))): print(i, cfg_list[i], f'{gauge_file_prefix}.{cfg_list[i]}')" > gauge_files.txt || exit 1
RUN_LIST=""
while read ICFG CFG GAUGE; do
    if [ -f "$GAUGE" ]; then RUN_LIST="$RUN_LIST $ICFG:$CFG"; else echo "missing gauge file $GAUGE: icfg $ICFG skipped"; fi
done < gauge_files.txt
export RUN_LIST
NCFG_JOB=$SLURM_NNODES                    # one node per cfg
# a node without a run is charged for the whole job. Stop before anything starts if this job has more room than runs
# (ICFG_START + cfgs per job goes past the last cfg of the setup's list), unless ALLOW_IDLE_NODES=1 is given on purpose.
NRUN=$(echo $RUN_LIST | wc -w)
[ "$NRUN" -gt 0 ] || { echo "no cfg to run from icfg $ICFG_START"; exit 1; }
if [ "$NRUN" -lt "$NCFG_JOB" ] && [ "${ALLOW_IDLE_NODES:-0}" != 1 ]; then
    echo "only $NRUN runs for the $NCFG_JOB cfgs this job has nodes for: submit with fewer nodes, or with ALLOW_IDLE_NODES=1"; exit 1
fi
echo "nodes $SLURM_NNODES, icfg from $ICFG_START, runs: $(echo $RUN_LIST | wc -w), step time limit: ${STEP_TIME:-none}, boost direction $BOOST_DIRECTION"

# the script Flux runs on the first node: one Flux job per cfg (1 node, 8 ranks, 7 cores and the closest GCD per rank), then wait for all of them.
# Flux copies this environment into every job. Each rank takes its GCD from CUDA_VISIBLE_DEVICES, which gpu-affinity=per-task sets (Frontier guide:
# --gpus-per-task alone leaves all 8 GCDs visible). -t: Flux kills a run that passes STEP_TIME; the other runs go on.
cat > flux_submit.sh << 'EOF'
flux resource list
for PAIR in $RUN_LIST; do
    ICFG=${PAIR%%:*}; CFG=${PAIR##*:}
    flux submit -N 1 -n 8 -c 7 --gpus-per-task=1 -o gpu-affinity=per-task -o cpu-affinity=per-task ${STEP_TIME:+-t $STEP_TIME} \
        --job-name=cfg$CFG --output=flux_logs/icfg${ICFG}_cfg${CFG}.log \
        bash -c 'export ROCR_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES; unset CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES; export TMPDIR=$RUN_TMPDIR
                 exec python3 -m mpi4py $SCRIPT --icfg '$ICFG' --n 1 --boost_direction $BOOST_DIRECTION'
done
flux queue drain                          # returns when every run has finished, failed or timed out
flux jobs -a                              # one line per cfg: ST = CD finished, F failed, TO timed out, CA canceled
EOF

# one Flux broker per node (all 56 free cores and 8 GCDs of the node), started by a single srun; only this srun talks to the Slurm controller
srun -N $SLURM_NNODES -n $SLURM_NNODES -c 56 --gpus-per-node=8 env TMPDIR=/tmp flux start bash "$RUNDIR/flux_submit.sh"
STATUS=$?                                 # exit code of the Flux instance: 0 even when single runs failed, so check the flux jobs table above
date
exit $STATUS
