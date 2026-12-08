#!/bin/bash
#SBATCH -A lgt132
#SBATCH -p batch
#SBATCH -t 01:00:00
#SBATCH -N 40
#SBATCH -J pion_a04_fr
#SBATCH -o ./logs/pion_a04m310_srun_%j.out
#SBATCH -e ./logs/pion_a04m310_srun_%j.err

# FRONTIER a04 PION MASS TUNING (2026-12-08): the pion 2pt with point sources (pion_point_frontier_a04m310.py) at ONE bare mass MASS for the cfgs
# cfg_list[ICFG_START], ..., cfg_list[ICFG_START + nodes / 4 - 1] of the setup (10 cfgs: 1002 .. 1056), one srun per cfg on 4 nodes, side by side.
# Renamed copy of the Frontier a04 production job script (frontier_2pt_production_a04m310_direction_x/2pt_coulomb_boosted_sepq_3072srcs_frontier_final_32gcd_a04m310_srun.sh,
# md5 454a2d5a, 12-07); changed (marked FRONTIER a04): -t, -N, -J, the file, log and run-folder names, these comments, MASS required and passed on,
# no boost direction and no smearing file (the pion script uses neither). Every srun runs ONE cfg (--n 1, as the base), so every cfg gets the first
# multigrid setup of its own process (on Delta only later setups in a process diverged).
#   test, one cfg:       mkdir -p logs && MASS=-0.033 ICFG_START=0 sbatch -N 4 -t 00:30:00 pion_point_frontier_a04m310_srun.sh
#   one mass, 10 cfgs:   MASS=-0.034 ICFG_START=0 sbatch -N 40 pion_point_frontier_a04m310_srun.sh
# TIME (estimate, not measured): 32 sources x 12 columns per cfg, about 15-20 min per cfg including the start; the 10 cfgs of a job run together.
# Output: pion_dir of the setup, /lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/a04m310_valence_tuning/pion_a04m310_point_m<MASS, 4 decimals>_csw1.03144/cfg<N>/*.npz (8 files per cfg).
# Every job runs in its own folder runs/pion_a04m310_m<MASS>_srun_<jobid>, on copies of the python files; the folder also keeps this sbatch script
# and one log per cfg (srun_logs/). STEP_TIME (srun's format) is a time limit for each cfg's run.
# Slurm opens the -o/-e files before this script starts: run "mkdir -p logs" in the submit directory before the first sbatch.
cd $SLURM_SUBMIT_DIR
mkdir -p logs
SCRIPT=pion_point_frontier_a04m310.py      # FRONTIER a04
SETUP=setup_pion_mass_tuning_frontier_a04m310.py      # FRONTIER a04
SUBMIT=pion_point_frontier_a04m310_srun.sh          # name of this file, used for its copy in the run folder
COMM=../../../../../tools/pt2_comm_tools.py       # the shared TwoPtParams class, imported by the setup (only copy, in 2pt_production/tools)

# no default batch: a forgotten ICFG_START would silently rerun batch 0
[ -n "$ICFG_START" ] || { echo "set ICFG_START, e.g. ICFG_START=0 sbatch $SUBMIT"; exit 1; }
# FRONTIER a04: the bare light mass of this job: required, a negative decimal such as -0.033 (the setup reads it from the environment)
[[ "$MASS" =~ ^-?0\.[0-9]+$ ]] || { echo "MASS='$MASS' refused: set the bare mass, e.g. MASS=-0.033 ICFG_START=0 sbatch $SUBMIT"; exit 1; }
export MASS

# fail fast if a file the script imports is missing
for f in "$SCRIPT" "$SETUP" "$COMM"; do      # FRONTIER a04: no smearing file
    [ -f "$f" ] || { echo "missing $f in $SLURM_SUBMIT_DIR"; exit 1; }
done

# run folder: copies of exactly what runs (python imports these copies), this sbatch script, links to the two log files
RUNDIR=$SLURM_SUBMIT_DIR/runs/pion_a04m310_m${MASS}_srun_${SLURM_JOB_ID}      # FRONTIER a04
mkdir -p "$RUNDIR/srun_logs" || exit 1      # PRODUCTION: one log per cfg
cp "$SCRIPT" "$SETUP" "$COMM" "$RUNDIR"/ || exit 1      # FRONTIER a04: no smearing file
cp "$0" "$RUNDIR/$SUBMIT" || cp "$SUBMIT" "$RUNDIR/$SUBMIT"      # $0 is the copy of this script that Slurm is running
ln -s "$SLURM_SUBMIT_DIR/logs/pion_a04m310_srun_${SLURM_JOB_ID}.out" "$SLURM_SUBMIT_DIR/logs/pion_a04m310_srun_${SLURM_JOB_ID}.err" "$RUNDIR"/
date; hostname

# environment (Sergey's PyQUDA build)      (PRODUCTION: no Flux modules)
. /ccs/home/syritsyn/build/frontier/pyquda-2025/env.sh

# QUDA: the tuning cache is set by core.init(resource_path=quda_resource_path) from the setup file, so QUDA_RESOURCE_PATH is not exported here;
# its path is read from the setup file only to create the folder and to place the profile files next to the tuning files
TUNE_DIR=$(cd "$RUNDIR" && python3 -c "from ${SETUP%.py} import quda_resource_path; print(quda_resource_path)")
[ -n "$TUNE_DIR" ] || { echo "could not read quda_resource_path from $SETUP"; exit 1; }
export QUDA_ENABLE_TUNING=1
export QUDA_PROFILE_OUTPUT_BASE=${TUNE_DIR}/profile_
export QUDA_ENABLE_P2P=0                  # must stay 0 on Frontier: ROCm IPC gives silent halo errors
export QUDA_ENABLE_MPS=1                  # one GCD visible per rank: PyQUDA then uses device 0 on every rank
export QUDA_ENABLE_DEVICE_MEMORY_POOL=0
export PYTHONPATH=$RUNDIR:$PYTHONPATH:/ccs/home/sicheng/packages      # the run folder first, so python imports the copies
export CUPY_CACHE_DIR=/lustre/orion/lgt132/scratch/sicheng/cupy_cache/${SLURM_JOB_ID}
export TMPDIR=/lustre/orion/lgt132/scratch/sicheng/tmp/${SLURM_JOB_ID}      # PRODUCTION: as in the 4-node tests
mkdir -p $TUNE_DIR $CUPY_CACHE_DIR $TMPDIR
export LD_PRELOAD=/opt/cray/pe/mpich/8.1.31/gtl/lib/libmpi_gtl_hsa.so   # GPU transport layer for Cray MPICH GPU support; harmless with GDR off (GDR hangs intermittently on this build, keep it off)
export SCRIPT STEP_TIME      # FRONTIER a04: no boost direction

# PRODUCTION: 4 nodes per cfg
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
while read ICFG CFG GAUGE; do
    if [ -f "$GAUGE" ]; then RUN_LIST="$RUN_LIST $ICFG:$CFG"; else echo "missing gauge file $GAUGE: icfg $ICFG skipped"; fi
done < gauge_files.txt
export RUN_LIST
# PRODUCTION: a node without a run is charged for the whole job. Stop before anything starts if this job has more room than runs
# (ICFG_START + cfgs per job goes past the last cfg of the setup's list), unless ALLOW_IDLE_NODES=1 is given on purpose.
NRUN=$(echo $RUN_LIST | wc -w)
[ "$NRUN" -gt 0 ] || { echo "no cfg to run from icfg $ICFG_START"; exit 1; }
if [ "$NRUN" -lt "$NCFG_JOB" ] && [ "${ALLOW_IDLE_NODES:-0}" != 1 ]; then
    echo "only $NRUN runs for the $NCFG_JOB cfgs this job has nodes for: submit with fewer nodes, or with ALLOW_IDLE_NODES=1"; exit 1
fi
echo "nodes $SLURM_NNODES, $NODES_PER_CFG per cfg, icfg from $ICFG_START, runs: $(echo $RUN_LIST | wc -w), step time limit: ${STEP_TIME:-none}, mass $MASS"      # FRONTIER a04

# PRODUCTION: one srun per cfg, in the background: 4 nodes, 8 ranks per node, each rank 7 cores (one L3 region) and the GCD closest to them (Slurm
# sets ROCR_VISIBLE_DEVICES per rank). The srun line is that of the 4-node tests (job 6097266) with -N 4 -n 32 written out; its output goes to one
# log per cfg. A step uses every GCD of its 4 nodes, so Slurm gives every srun nodes of its own. -m mpi4py: an exception on any rank aborts all
# ranks of that run; the other runs go on. -t: Slurm kills a run that passes STEP_TIME.
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES                          # the GCD of each rank comes from Slurm only (ROCR_VISIBLE_DEVICES)
PIDS=""
for PAIR in $RUN_LIST; do
    ICFG=${PAIR%%:*}; CFG=${PAIR##*:}
    srun -u -N $NODES_PER_CFG -n $((NODES_PER_CFG * 8)) --ntasks-per-node=8 -c 7 --gpus-per-task=1 --gpu-bind=verbose,closest --cpu-bind=verbose --kill-on-bad-exit=1 ${STEP_TIME:+-t $STEP_TIME} \
        python3 -m mpi4py "$SCRIPT" --icfg $ICFG --n 1 > srun_logs/icfg${ICFG}_cfg${CFG}.log 2>&1 &      # FRONTIER a04: one cfg, no boost direction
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
