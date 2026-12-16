#!/bin/bash
#SBATCH -A lgt132
#SBATCH -p batch
#SBATCH -t 02:00:00
#SBATCH -N 40
#SBATCH -J a04_meff_z
#SBATCH -o ./logs/meff_test_a04m310_frontier_direction_z_%j.out
#SBATCH -e ./logs/meff_test_a04m310_frontier_direction_z_%j.err

# MEFF TEST (2026-12-15): renamed copy of frontier/final_production_frontier/8gpu/a04m310/frontier_2pt_production_a04m310_unknownstream_direction_z/
# 2pt_production_a04m310_unknownstream_frontier.sh (md5 9b41bf79) for a short m_eff test of the current a04 settings (32 sources per cfg).
# Changed (marked MEFF TEST): -t 02:00:00, -N 40 (10 cfgs), -J, the file, log and run-folder names, the TIME comments. Output folder:
# current_dir a04m310_meff_test_32src_unknownstream_frontier_direction_z of the setup.
# The production comments below still describe the production job where they speak of 3072 sources, 12 h jobs and chains.
#
# PRODUCTION on Frontier, a04m310, direction z, many cfgs at once: 4 nodes per cfg, each run 32 ranks on the 32 GCDs of its 4 nodes (grid
# [1, 1, 1, 32]), one srun per cfg inside the Slurm job. Renamed copy of a09m310/frontier_2pt_production_a09m310_stream_d_direction_x/
# 2pt_coulomb_boosted_sepq_3072srcs_frontier_final_8gcd_flux.sh (md5 53c51455, the script of the a09 x production); changed (marked PRODUCTION):
# no Flux (a run on more than one node was never tried under Flux): each cfg is started with the srun line of the 4-node tests (job 6097266) in
# the background, as the Frontier guide shows for up to 100 simultaneous sruns; -N, -J, the file, log and run-folder names, these comments, and a
# stop when the job has room for more cfgs than there are runs.
# The code is the decided setting (job 6097266): second multigrid setup pass + nt_chunk 2, no GPU-aware MPI, 59.05 s per source.
# The job measures cfg_list[ICFG_START], ..., cfg_list[ICFG_START + nodes / 4 - 1] of the setup (the complete gauge files on Orion, in order).
# The node count must be a multiple of 4; at most 400 nodes (100 cfgs, the guide's limit for simultaneous sruns).
# TIME (MEFF TEST): 32 sources per cfg = 4 t_src of 8 sources. Job 6097266 took 59.05 s per source at the old mass -0.022; the tuned -0.0358 needs
# more solver iterations, so count ~60-80 s: 32 sources = 32-43 min, plus ~35 min start (read, Coulomb gauge fixing 80000 steps, HYP, multigrid
# setup) = ~70-80 min per cfg. All cfgs run side by side, so the job takes about that long: -t 02:00:00 (the 2 h bin of 91 nodes or fewer).
#   BOOST_DIRECTION=z ICFG_START=0 sbatch -N 40 2pt_meff_test_a04m310_frontier.sh      (10 cfgs: cfg_list[0..9], 4 nodes each)
# STEP_TIME (srun's format, e.g. STEP_TIME=11:30:00) is a time limit for each cfg's run: a stuck run is killed at that time instead of keeping
# the other nodes waiting (charged) until the job limit; its saved t_src stay on disk for a later job.
# Every job runs in its own folder runs/a04m310_unknownstream_frontier_direction_z_srun_<jobid>, on copies of the python files; the folder also keeps this sbatch script
# and one log per cfg (srun_logs/).
# Only z is accepted (current_dir of the setup ends in _direction_z). Output: current_dir a04m310_final_production_3072src_unknownstream_frontier_direction_z;
# folder and file names start with a04m310_unknownstream_frontier_m<mass> (smear_tag of the setup) and carry _direction_z.
# NOT FINAL in the setup: the smearings (a09's scaled in fm). The mass is the tuned -0.0358 (2026-12-08, Frontier pion scan).
# Slurm opens the -o/-e files before this script starts: run "mkdir -p logs" in the submit directory before the first sbatch.
# PRODUCTION (2026-12-08): job script of frontier/a04m310/frontier_2pt_production_a04m310_unknownstream_direction_z: one srun per cfg, 4 nodes each. Copy of frontier/final_production_frontier/8gpu/a04m310/frontier_2pt_production_a04m310_direction_x (12-07, scratchpad only)/2pt_coulomb_boosted_sepq_3072srcs_frontier_final_32gcd_a04m310_srun.sh (md5 454a2d5a);
# changed (lines marked PRODUCTION 2026-12-08): the file names, -J, the log and run-folder names, the tools copy pt2_comm_tools_Equal_energy_perp_q.py,
# and the direction: only BOOST_DIRECTION=z (comments above updated to this folder on 2026-12-08).
cd $SLURM_SUBMIT_DIR
mkdir -p logs
SCRIPT=2pt_meff_test_a04m310_frontier.py      # MEFF TEST
SETUP=setup_2pt_meff_test_a04m310_frontier.py      # MEFF TEST
SUBMIT=2pt_meff_test_a04m310_frontier.sh          # MEFF TEST: name of this file, used for its copy in the run folder
SMEAR=coulomb_smearing_boost_direction.py      # in this folder: the copy of 2pt_production/tools/coulomb_smearing.py with the boost_direction argument
COMM=../../../../../tools/pt2_comm_tools_Equal_energy_perp_q.py       # the shared TwoPtParams class, imported by the setup (only copy, in 2pt_production/tools)

# no default batch: a forgotten ICFG_START would silently rerun batch 0
[ -n "$ICFG_START" ] || { echo "set ICFG_START, e.g. ICFG_START=0 sbatch $SUBMIT"; exit 1; }
[ "${BOOST_DIRECTION:-z}" = z ] || { echo "BOOST_DIRECTION=$BOOST_DIRECTION refused: this folder is the z m_eff test (current_dir ends in _direction_z)"; exit 1; }      # MEFF TEST
BOOST_DIRECTION=z                                 # lattice axis of the boost: z only in this folder (PRODUCTION 2026-12-08)

# fail fast if a file the script imports is missing
for f in "$SCRIPT" "$SETUP" "$SMEAR" "$COMM"; do
    [ -f "$f" ] || { echo "missing $f in $SLURM_SUBMIT_DIR"; exit 1; }
done

# run folder: copies of exactly what runs (python imports these copies), this sbatch script, links to the two log files
RUNDIR=$SLURM_SUBMIT_DIR/runs/meff_test_a04m310_frontier_direction_z_${SLURM_JOB_ID}      # MEFF TEST
mkdir -p "$RUNDIR/srun_logs" || exit 1      # PRODUCTION: one log per cfg
cp "$SCRIPT" "$SETUP" "$SMEAR" "$COMM" "$RUNDIR"/ || exit 1
cp "$0" "$RUNDIR/$SUBMIT" || cp "$SUBMIT" "$RUNDIR/$SUBMIT"      # $0 is the copy of this script that Slurm is running
ln -s "$SLURM_SUBMIT_DIR/logs/meff_test_a04m310_frontier_direction_z_${SLURM_JOB_ID}.out" "$SLURM_SUBMIT_DIR/logs/meff_test_a04m310_frontier_direction_z_${SLURM_JOB_ID}.err" "$RUNDIR"/      # MEFF TEST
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
export SCRIPT STEP_TIME BOOST_DIRECTION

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
echo "nodes $SLURM_NNODES, $NODES_PER_CFG per cfg, icfg from $ICFG_START, runs: $(echo $RUN_LIST | wc -w), step time limit: ${STEP_TIME:-none}, boost direction $BOOST_DIRECTION"

# PRODUCTION: one srun per cfg, in the background: 4 nodes, 8 ranks per node, each rank 7 cores (one L3 region) and the GCD closest to them (Slurm
# sets ROCR_VISIBLE_DEVICES per rank). The srun line is that of the 4-node tests (job 6097266) with -N 4 -n 32 written out; its output goes to one
# log per cfg. A step uses every GCD of its 4 nodes, so Slurm gives every srun nodes of its own. -m mpi4py: an exception on any rank aborts all
# ranks of that run; the other runs go on. -t: Slurm kills a run that passes STEP_TIME.
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES                          # the GCD of each rank comes from Slurm only (ROCR_VISIBLE_DEVICES)
PIDS=""
for PAIR in $RUN_LIST; do
    ICFG=${PAIR%%:*}; CFG=${PAIR##*:}
    srun -u -N $NODES_PER_CFG -n $((NODES_PER_CFG * 8)) --ntasks-per-node=8 -c 7 --gpus-per-task=1 --gpu-bind=verbose,closest --cpu-bind=verbose --kill-on-bad-exit=1 ${STEP_TIME:+-t $STEP_TIME} \
        python3 -m mpi4py "$SCRIPT" --icfg $ICFG --n 1 --boost_direction $BOOST_DIRECTION > srun_logs/icfg${ICFG}_cfg${CFG}.log 2>&1 &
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
