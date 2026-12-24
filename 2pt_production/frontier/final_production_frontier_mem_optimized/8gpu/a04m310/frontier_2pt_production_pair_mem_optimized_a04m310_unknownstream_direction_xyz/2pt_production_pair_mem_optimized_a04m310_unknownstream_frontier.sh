#!/bin/bash
#SBATCH -A lgt132
#SBATCH -p batch
#SBATCH -t 12:00:00
#SBATCH -N 184
#SBATCH -J pt2pairmo_a04_u_xyz_srun
#SBATCH -o ./logs/pt2_pair_mem_optimized_a04m310_unknownstream_frontier_direction_xyz_srun_%j.out
#SBATCH -e ./logs/pt2_pair_mem_optimized_a04m310_unknownstream_frontier_direction_xyz_srun_%j.err

# 2pt production with (p_f, p_i) pairs, memory-optimized version: a04m310 unknown stream, boost directions x, y and z in one run (JOINT), on Frontier. Runs 2pt_production_pair_mem_optimized_a04m310_unknownstream_frontier.py with setup_2pt_production_pair_a04m310_unknownstream_frontier.py.
# Submit from this folder:  mkdir -p logs && ICFG_START=0 sbatch --time=12:00:00 -N <4 x cfgs> 2pt_production_pair_mem_optimized_a04m310_unknownstream_frontier.sh      (a second job with --dependency=afterany:<first job id> finishes the cfgs)
# JOINT: one run measures x, y and z of one cfg; its sums are saved after every 4 positions (CHECKPOINT), so a job that ends loses about 14 minutes. Output: current_dir of the setup, /lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/a04m310_final_production_pair_mem_opt_1536src_unknownstream_frontier_direction_{x,y,z}
# README.txt: what is computed, the output size, what is checked, and the comments of the earlier versions of this script (times, batches, history).

cd $SLURM_SUBMIT_DIR
mkdir -p logs
SCRIPT=2pt_production_pair_mem_optimized_a04m310_unknownstream_frontier.py
SETUP=setup_2pt_production_pair_a04m310_unknownstream_frontier.py
SUBMIT=2pt_production_pair_mem_optimized_a04m310_unknownstream_frontier.sh          # name of this file, used for its copy in the run folder
SMEAR=coulomb_smearing_boost_direction_tchunk.py      # in this folder: the copy of 2pt_production/tools/coulomb_smearing.py with the boost_direction argument
COMM=../../../../../tools/final_production_tools/pt2_comm_tools_pair.py       # the shared TwoPtParams class, imported by the setup (only copy, in 2pt_production/tools/final_production_tools)
LIST=cfg_list.txt      # the cfgs, one per line; read by the setup. New cfgs only at the end

# no default batch: a forgotten ICFG_START would silently rerun batch 0
[ -n "$ICFG_START" ] || { echo "set ICFG_START, e.g. ICFG_START=0 sbatch $SUBMIT"; exit 1; }
BOOST_DIRECTION=xyz                               # JOINT: the directions of this run (for the log lines)

# fail fast if a file the script imports is missing
for f in "$SCRIPT" "$SETUP" "$SMEAR" "$COMM" "$LIST"; do
    [ -f "$f" ] || { echo "missing $f in $SLURM_SUBMIT_DIR"; exit 1; }
done

# run folder: copies of exactly what runs (python imports these copies), this sbatch script, links to the two log files
RUNDIR=$SLURM_SUBMIT_DIR/runs/pair_mem_optimized_a04m310_unknownstream_frontier_direction_xyz_srun_${SLURM_JOB_ID}
mkdir -p "$RUNDIR/srun_logs" || exit 1      # one log per cfg
cp "$SCRIPT" "$SETUP" "$SMEAR" "$COMM" "$LIST" "$RUNDIR"/ || exit 1
cp "$0" "$RUNDIR/$SUBMIT" || cp "$SUBMIT" "$RUNDIR/$SUBMIT"      # $0 is the copy of this script that Slurm is running
ln -s "$SLURM_SUBMIT_DIR/logs/pt2_pair_mem_optimized_a04m310_unknownstream_frontier_direction_xyz_srun_${SLURM_JOB_ID}.out" "$SLURM_SUBMIT_DIR/logs/pt2_pair_mem_optimized_a04m310_unknownstream_frontier_direction_xyz_srun_${SLURM_JOB_ID}.err" "$RUNDIR"/
date; hostname

# environment: our own PyQUDA build (2026-12-23, user: always the own build). env.sh unloads other modules and empties PYTHONPATH      (no Flux modules)
source $HOME/sw/pyquda-own/env.sh

# QUDA: the tuning cache is set by core.init(resource_path=quda_resource_path) from the setup file, so QUDA_RESOURCE_PATH is not exported here;
# its path is read from the setup file only to create the folder and to place the profile files next to the tuning files
export QUDA_CACHE_DIR=/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/.cache/quda_a04m310_final_32gcd_own_build      # the tuning cache of the own build, read by the setup
TUNE_DIR=$(cd "$RUNDIR" && python3 -c "from ${SETUP%.py} import quda_resource_path; print(quda_resource_path)")
[ -n "$TUNE_DIR" ] || { echo "could not read quda_resource_path from $SETUP"; exit 1; }
export QUDA_ENABLE_TUNING=1
export QUDA_PROFILE_OUTPUT_BASE=${TUNE_DIR}/profile_
export QUDA_ENABLE_P2P=0                  # must stay 0 on Frontier: ROCm IPC gives silent halo errors
export QUDA_ENABLE_MPS=1                  # one GCD visible per rank: PyQUDA then uses device 0 on every rank
export QUDA_ENABLE_DEVICE_MEMORY_POOL=0
export PYTHONPATH=$RUNDIR      # the run folder only, so python imports the copies (~/packages holds another numpy)
export CUPY_CACHE_DIR=/lustre/orion/lgt132/scratch/sicheng/cupy_cache/${SLURM_JOB_ID}
export TMPDIR=/lustre/orion/lgt132/scratch/sicheng/tmp/${SLURM_JOB_ID}      # as in the 4-node tests
mkdir -p $TUNE_DIR $CUPY_CACHE_DIR $TMPDIR
# without a tuning cache every run would tune on its own (many minutes on every node): the first job with the own build is one cfg
[ -s "$TUNE_DIR/tunecache.tsv" ] || [ "$SLURM_NNODES" -eq 4 ] || { echo "no tuning cache in $TUNE_DIR: run one cfg first (4 nodes)"; exit 1; }
export LD_PRELOAD=/opt/cray/pe/mpich/8.1.31/gtl/lib/libmpi_gtl_hsa.so   # GPU transport layer for Cray MPICH GPU support; harmless with GDR off (GDR hangs intermittently on this build, keep it off)
export SCRIPT STEP_TIME BOOST_DIRECTION

# 4 nodes per cfg
NODES_PER_CFG=4
[ $((SLURM_NNODES % NODES_PER_CFG)) -eq 0 ] || { echo "$SLURM_NNODES nodes: the node count must be a multiple of $NODES_PER_CFG"; exit 1; }
NCFG_JOB=$((SLURM_NNODES / NODES_PER_CFG))
[ "$NCFG_JOB" -le 100 ] || { echo "$NCFG_JOB cfgs in one job: more than 100 simultaneous sruns are not recommended on Frontier"; exit 1; }
# cfgs of this job: one per 4 nodes from cfg_list[ICFG_START]; skip the ones whose gauge file is missing (the setup builds the name from gauge_file_prefix and cfg_list)
cd "$RUNDIR"
python3 -c "
from ${SETUP%.py} import cfg_list, gauge_file_prefix
for i in range($ICFG_START, min($ICFG_START + $NCFG_JOB, len(cfg_list))): print(i, cfg_list[i], f'{gauge_file_prefix}.{cfg_list[i]}')" > gauge_files.txt || exit 1
RUN_LIST=""
BYTES=$(python3 -c "from ${SETUP%.py} import gauge_file_bytes; print(gauge_file_bytes)")
while read ICFG CFG GAUGE; do
    if [ -f "$GAUGE" ] && [ "$(stat -c %s "$GAUGE")" -ge "$BYTES" ]; then RUN_LIST="$RUN_LIST $ICFG:$CFG"; else echo "missing or incomplete gauge file $GAUGE: icfg $ICFG skipped"; fi
done < gauge_files.txt
export RUN_LIST
# a node without a run is charged for the whole job. Stop before anything starts if this job has more room than runs
# (ICFG_START + cfgs per job goes past the last cfg of the setup's list), unless ALLOW_IDLE_NODES=1 is given on purpose.
NRUN=$(echo $RUN_LIST | wc -w)
[ "$NRUN" -gt 0 ] || { echo "no cfg to run from icfg $ICFG_START"; exit 1; }
if [ "$NRUN" -lt "$NCFG_JOB" ] && [ "${ALLOW_IDLE_NODES:-0}" != 1 ]; then
    echo "only $NRUN runs for the $NCFG_JOB cfgs this job has nodes for: submit with fewer nodes, or with ALLOW_IDLE_NODES=1"; exit 1
fi
echo "nodes $SLURM_NNODES, $NODES_PER_CFG per cfg, icfg from $ICFG_START, runs: $(echo $RUN_LIST | wc -w), step time limit: ${STEP_TIME:-none}, boost direction $BOOST_DIRECTION"

# one srun per cfg, in the background: 4 nodes, 8 ranks per node, each rank 7 cores (one L3 region) and the GCD closest to them (Slurm
# sets ROCR_VISIBLE_DEVICES per rank). The srun line is that of the 4-node tests (job 6097266) with -N 4 -n 32 written out; its output goes to one
# log per cfg. A step uses every GCD of its 4 nodes, so Slurm gives every srun nodes of its own. -m mpi4py: an exception on any rank aborts all
# ranks of that run; the other runs go on. -t: Slurm kills a run that passes STEP_TIME.
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES                          # the GCD of each rank comes from Slurm only (ROCR_VISIBLE_DEVICES)
PIDS=""
for PAIR in $RUN_LIST; do
    ICFG=${PAIR%%:*}; CFG=${PAIR##*:}
    srun -u -N $NODES_PER_CFG -n $((NODES_PER_CFG * 8)) --ntasks-per-node=8 -c 7 --gpus-per-task=1 --gpu-bind=verbose,closest --cpu-bind=verbose --kill-on-bad-exit=1 ${STEP_TIME:+-t $STEP_TIME} \
        python3 -m mpi4py "$SCRIPT" --icfg $ICFG --n 1 --boost_directions $BOOST_DIRECTION > srun_logs/icfg${ICFG}_cfg${CFG}.log 2>&1 &
    PIDS="$PIDS $!:$ICFG:$CFG"
    sleep 1                               # the Frontier guide's example: give Slurm time to launch each step
done
# wait for every run; one line per cfg with its exit code (0 = finished normally)
STATUS=0
for P in $PIDS; do
    PID=${P%%:*}; REST=${P#*:}
    wait $PID; CODE=$?
    echo "icfg ${REST%%:*} cfg ${REST##*:}: exit code $CODE"
    [ $CODE -eq 0 ] || STATUS=1
done
date
exit $STATUS
