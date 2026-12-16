#!/bin/bash
#SBATCH -A lgt132
#SBATCH -p extended
#SBATCH -t 08:00:00
#SBATCH -N 64
#SBATCH -J a06_psmear
#SBATCH -o ./logs/proton_smearing_test_a06m310_streama_frontier_direction_x_flux_%j.out
#SBATCH -e ./logs/proton_smearing_test_a06m310_streama_frontier_direction_x_flux_%j.err

# PROTON SMEAR TEST (2026-12-15): renamed copy of frontier/final_production_frontier/8gpu/a06m310/frontier_2pt_production_a06m310_stream_a_direction_x/2pt_production_a06m310_streama_frontier.sh (md5 581f9b35), the a06 x production
# Flux script. Changed: -p extended, -t 08:00:00, -N 64, -J, the file, log and run-folder names, these lines. Ten smearings (setup), 32 sources
# per cfg (the sources of the 2026-12-06 Delta smearing tuning), the first 64 complete gauge files on Orion (one node each).
# TIME: per source 16 propagators x 16.3 s + 100 source x sink pairs x 3.35 s = ~600 s (production setting job 6099220: 3 x 16.3 + 4 x 3.35 =
# 62.3 s, measured 62.5); 32 sources = ~5.3 h, + ~15 min start (80000-step gauge fixing ~12 min) + saving = ~5.7 h per cfg. That is past the
# 2 h (<= 91 nodes) and 6 h (92-183 nodes) limits, so the job runs in the extended partition (<= 64 nodes, 24 h, one running job per user).
# A run saves after each t_src (~2.7 h); a later job with the same ICFG_START skips the saved ones.
#     mkdir -p logs && BOOST_DIRECTION=x ICFG_START=0 sbatch 2pt_proton_smearing_test_a06m310_streama_frontier.sh
# The production comments below still describe the 972-source production jobs.

# PRODUCTION on Frontier, a06m310 stream a, direction x, many nodes at once: one cfg per node, each run 8 ranks on the 8 GCDs of its node (grid
# [1, 1, 1, 8]), launched through Flux inside the Slurm job. Renamed copy of a09m310/frontier_2pt_production_a09m310_stream_d_direction_x/
# 2pt_coulomb_boosted_sepq_3072srcs_frontier_final_8gcd_flux.sh (md5 53c51455, the script of the a09 x production); changed: -N, -J, the file, log
# and run-folder names, these comments, and the lines marked PRODUCTION (a stop when the job has more nodes than runs).
# The code is the decided setting (job 6099220): second multigrid setup pass + nu_post [8, 4, 8] + nt_chunk 4, 62.5 s per source.
# The job measures cfg_list[ICFG_START], ..., cfg_list[ICFG_START + nodes - 1] of the setup (the complete gauge files on Orion, in order).
# TIME (SOURCES 2026-12-08: 972 sources per cfg): one t_src = 27 sources = about 28 min; a run saves after every t_src and a later job skips the
# saved ones. A job start costs about 15 min (read, Coulomb gauge fixing, HYP, multigrid setup). One cfg = 36 t_src = about 17.1 node-hours:
#   12 h jobs (184 nodes or more):  about 25 t_src per job  ->  2 jobs per batch of cfgs (A, then B for the last ~11 t_src: -t 06:30:00)
#   24 h jobs (-p extended, at most 64 nodes, one running job per user): the whole cfg in one job
#   a 6 h job (92-183 nodes) gets about 12 t_src (3 jobs per batch), a 2 h job (91 nodes or fewer) about 3: do not use 2 h jobs for production.
#   job A:  BOOST_DIRECTION=x ICFG_START=0 sbatch -N <cfgs> 2pt_production_a06m310_streama_frontier.sh
#   job B:  BOOST_DIRECTION=x ICFG_START=0 sbatch -N <cfgs> --dependency=afterany:<job A id> 2pt_production_a06m310_streama_frontier.sh      (and so on)
# STEP_TIME (e.g. STEP_TIME=11.5h) is a time limit for each cfg's run: a stuck run is killed at that time instead of keeping the other nodes
# waiting (charged) until the job limit; its saved t_src stay on disk for a later job.
# Every job runs in its own folder runs/a06m310_streama_frontier_direction_x_flux_<jobid>, on copies of the python files; the folder also keeps this sbatch script,
# the Flux submit script and one log per cfg (flux_logs/).
# Only x is accepted (current_dir of the setup ends in _direction_x). Output: current_dir a06m310_final_production_972src_streama_frontier_direction_x;
# folder and file names start with a06m310_streama_frontier (smear_tag of the setup) and carry _direction_x.
# Slurm opens the -o/-e files before this script starts: run "mkdir -p logs" in the submit directory before the first sbatch.
# PRODUCTION (2026-12-08): job script of frontier/a06m310/frontier_2pt_production_a06m310_stream_a_direction_x: Flux, one cfg per node. Copy of frontier/final_production_frontier/8gpu/a06m310/frontier_2pt_production_a06m310_stream_a_direction_x (12-07, scratchpad only)/2pt_coulomb_boosted_sepq_3072srcs_frontier_final_8gcd_a06m310_streama_flux.sh (md5 0787cd8d);
# changed (lines marked PRODUCTION 2026-12-08): the file names, -J, the log and run-folder names, the tools copy pt2_comm_tools_Equal_energy_perp_q.py,
# and the direction: only BOOST_DIRECTION=x (comments above updated to this folder on 2026-12-08).
cd $SLURM_SUBMIT_DIR
mkdir -p logs
SCRIPT=2pt_proton_smearing_test_a06m310_streama_frontier.py      # PROTON SMEAR TEST
SETUP=setup_2pt_proton_smearing_test_a06m310_streama_frontier.py      # PROTON SMEAR TEST
SUBMIT=2pt_proton_smearing_test_a06m310_streama_frontier.sh          # PROTON SMEAR TEST: name of this file, used for its copy in the run folder
SMEAR=coulomb_smearing_boost_direction.py      # in this folder: the copy of 2pt_production/tools/coulomb_smearing.py with the boost_direction argument
COMM=../../../../../tools/pt2_comm_tools_Equal_energy_perp_q.py       # the shared TwoPtParams class, imported by the setup (only copy, in 2pt_production/tools)

# no default batch: a forgotten ICFG_START would silently rerun batch 0
[ -n "$ICFG_START" ] || { echo "set ICFG_START, e.g. ICFG_START=0 sbatch $SUBMIT"; exit 1; }
[ "${BOOST_DIRECTION:-x}" = x ] || { echo "BOOST_DIRECTION=$BOOST_DIRECTION refused: this folder is the x proton smearing test (current_dir ends in _direction_x)"; exit 1; }      # PRODUCTION 2026-12-08
BOOST_DIRECTION=x                                 # lattice axis of the boost: x only in this folder (PRODUCTION 2026-12-08)

# fail fast if a file the script imports is missing
for f in "$SCRIPT" "$SETUP" "$SMEAR" "$COMM"; do
    [ -f "$f" ] || { echo "missing $f in $SLURM_SUBMIT_DIR"; exit 1; }
done

# run folder: copies of exactly what runs (python imports these copies), this sbatch script, links to the two log files
RUNDIR=$SLURM_SUBMIT_DIR/runs/proton_smearing_test_a06m310_streama_frontier_direction_x_flux_${SLURM_JOB_ID}      # PROTON SMEAR TEST
mkdir -p "$RUNDIR/flux_logs" || exit 1
cp "$SCRIPT" "$SETUP" "$SMEAR" "$COMM" "$RUNDIR"/ || exit 1
cp "$0" "$RUNDIR/$SUBMIT" || cp "$SUBMIT" "$RUNDIR/$SUBMIT"      # $0 is the copy of this script that Slurm is running
ln -s "$SLURM_SUBMIT_DIR/logs/proton_smearing_test_a06m310_streama_frontier_direction_x_flux_${SLURM_JOB_ID}.out" "$SLURM_SUBMIT_DIR/logs/proton_smearing_test_a06m310_streama_frontier_direction_x_flux_${SLURM_JOB_ID}.err" "$RUNDIR"/      # PROTON SMEAR TEST
date; hostname

# environment (Sergey's PyQUDA build), then Flux and the GPU-aware hwloc it needs to see the GPUs (modules of the Frontier guide's Flux example)
. /ccs/home/syritsyn/build/frontier/pyquda-2025/env.sh
module load hwloc/2.9.1-gpu flux
command -v flux > /dev/null || { echo "flux not found after module load"; exit 1; }
flux --version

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
export RUN_TMPDIR=/lustre/orion/lgt132/scratch/sicheng/tmp/${SLURM_JOB_ID}     # TMPDIR of the python runs (set in each run below); Flux itself keeps the node-local /tmp
mkdir -p $TUNE_DIR $CUPY_CACHE_DIR $RUN_TMPDIR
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
NCFG_JOB=$SLURM_NNODES                    # PRODUCTION: one node per cfg
# PRODUCTION: a node without a run is charged for the whole job. Stop before anything starts if this job has more room than runs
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
