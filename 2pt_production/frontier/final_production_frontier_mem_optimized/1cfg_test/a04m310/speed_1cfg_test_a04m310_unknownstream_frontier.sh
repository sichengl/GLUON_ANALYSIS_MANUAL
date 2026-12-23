#!/bin/bash
#SBATCH -A lgt132
#SBATCH -p batch
#SBATCH -t 02:00:00
#SBATCH -N 4
#SBATCH -J speed_a04
#SBATCH -o ./logs/speed_a04_%j.out
#SBATCH -e ./logs/speed_a04_%j.err

# SPEED TEST on one cfg (2026-12-23): a04m310 on Frontier, 4 nodes. Six arms, one after the other on the same nodes, same cfg (TEST_CFG) and the same 4 source
# positions; every arm changes one thing (list: compare_speed_1cfg_a04m310_frontier.py). The environment, the QUDA variables and the srun line are those of the
# production job script. How to submit and what to look at: README.txt.

cd $SLURM_SUBMIT_DIR
PRESENT_MAIN=2pt_pair_present_code_test_a04m310_unknownstream_frontier.py
JOINT_MAIN=2pt_pair_joint_test_a04m310_unknownstream_frontier.py
SETUP=setup_speed_1cfg_test_a04m310_unknownstream_frontier.py
SMEAR=coulomb_smearing_boost_direction_tchunk.py       # new code
PRESENT_SMEAR=coulomb_smearing_boost_direction.py      # present code
COMM=pt2_comm_tools_pair.py
COMPARE=compare_speed_1cfg_a04m310_frontier.py
SUBMIT=speed_1cfg_test_a04m310_unknownstream_frontier.sh
SEED_CACHE=/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/.cache/quda_a04m310_final_32gcd      # its tunecache.tsv is copied into the cache of every arm
OUT=/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/speed_1cfg_test/frontier_a04_speed_1cfg_6arms_4src_test_4node_8gcd_v2/$SLURM_JOB_ID
for f in "$PRESENT_MAIN" "$JOINT_MAIN" "$SETUP" "$SMEAR" "$PRESENT_SMEAR" "$COMM" "$COMPARE"; do
    [ -f "$f" ] || { echo "missing $f in $SLURM_SUBMIT_DIR"; exit 1; }
done
ulimit -c 0                                           # no core files

RUNDIR=$OUT/run
mkdir -p "$RUNDIR" || exit 1
cp "$PRESENT_MAIN" "$JOINT_MAIN" "$SETUP" "$SMEAR" "$PRESENT_SMEAR" "$COMM" "$COMPARE" "$RUNDIR"/ || exit 1
cp "$0" "$RUNDIR/$SUBMIT"                             # $0 is the copy of this script that Slurm is running
date; hostname; echo "job $SLURM_JOB_ID, nodes $SLURM_JOB_NODELIST, output $OUT"

# environment (Sergey's PyQUDA build), as the production job script
. /ccs/home/syritsyn/build/frontier/pyquda-2025/env.sh
export QUDA_ENABLE_TUNING=1
export QUDA_ENABLE_P2P=0                  # must stay 0 on Frontier: ROCm IPC gives silent halo errors
export QUDA_ENABLE_MPS=1                  # one GCD visible per rank: PyQUDA then uses device 0 on every rank
export QUDA_ENABLE_DEVICE_MEMORY_POOL=0
export PYTHONPATH=$RUNDIR:$PYTHONPATH:/ccs/home/sicheng/packages
export CUPY_CACHE_DIR=/lustre/orion/lgt132/scratch/sicheng/cupy_cache/${SLURM_JOB_ID}
export TMPDIR=/lustre/orion/lgt132/scratch/sicheng/tmp/${SLURM_JOB_ID}
mkdir -p $CUPY_CACHE_DIR $TMPDIR
export LD_PRELOAD=/opt/cray/pe/mpich/8.1.31/gtl/lib/libmpi_gtl_hsa.so      # as the production job script
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES                          # the GCD of each rank comes from Slurm only (ROCR_VISIBLE_DEVICES)
cd "$RUNDIR" || exit 1

# the two PyQUDA calls the new code needs: arms B to F use invertMultiSrc, arm C setPrecision
PYQUDA_DIR=$(python3 -c "import importlib.util as u; print(u.find_spec('pyquda').submodule_search_locations[0])")
for name in invertMultiSrc setPrecision; do
    grep -rqE "def $name\b" "$PYQUDA_DIR" --include='*.py' && echo "PyQUDA has $name" || echo "WARNING: PyQUDA has no $name"
done

# the gauge file must be there (the setup reads the TEST variables, so they are set for this check too)
export TEST_CFG=${TEST_CFG:-1002} TEST_ARM=A TEST_OUTPUT_DIR=$OUT/arm_A TEST_QUDA_RESOURCE_PATH=$OUT/quda_cache_A
GAUGE=$(python3 -c "from ${SETUP%.py} import cfg_list, gauge_file_prefix; print(f'{gauge_file_prefix}.{cfg_list[0]}')")
[ -f "$GAUGE" ] || { echo "no complete gauge file of cfg $TEST_CFG"; exit 1; }
echo "gauge file $GAUGE"

# GPU memory of the 8 GCDs of the first node every 2 s: unix time, card, bytes used
( while true; do rocm-smi --showmeminfo vram --csv 2>/dev/null | awk -F, -v t=$(date +%s) '/^card/ {print t "," $1 "," $NF}'; sleep 2; done ) > "$OUT/gpu_mem.csv" &
MONITOR=$!

# one arm: its own output folder and tuning cache. An arm that hangs is stopped after its limit (minutes); no arm starts later than 90 minutes into the job
run_arm() {
    ARM=$1; SCRIPT=$2; DIRECTION=$3; LIMIT=$4
    export QUDA_ENABLE_DEVICE_MEMORY_POOL=${5:-0}      # 0 = off (production), 1 = on
    [ $SECONDS -lt 5400 ] || { echo "arm $ARM not started: $((SECONDS / 60)) minutes are used"; return; }
    export TEST_ARM=$ARM TEST_OUTPUT_DIR=$OUT/arm_$ARM TEST_QUDA_RESOURCE_PATH=$OUT/quda_cache_$ARM
    mkdir -p "$TEST_OUTPUT_DIR" "$TEST_QUDA_RESOURCE_PATH"
    if [ -f "$SEED_CACHE/tunecache.tsv" ]; then cp "$SEED_CACHE/tunecache.tsv" "$TEST_QUDA_RESOURCE_PATH"/; else echo "no tunecache.tsv in $SEED_CACHE: arm $ARM tunes"; fi
    echo "ARM $ARM START $(date +%s)" >> "$OUT/arm_times.txt"
    srun -u -N 4 -n 32 -t $LIMIT --ntasks-per-node=8 -c 7 --gpus-per-task=1 --gpu-bind=closest --kill-on-bad-exit=1 \
        python3 -m mpi4py "$SCRIPT" --icfg 0 --n 1 $DIRECTION > "$OUT/arm_$ARM.log" 2>&1
    CODE=$?
    echo "ARM $ARM END $(date +%s) EXIT $CODE" >> "$OUT/arm_times.txt"
    echo "arm $ARM ($SCRIPT): exit code $CODE, $((SECONDS / 60)) minutes used"
}
run_arm A "$PRESENT_MAIN" "--boost_direction z" 25
run_arm B "$JOINT_MAIN" "--boost_directions xyz" 35
run_arm C "$JOINT_MAIN" "--boost_directions z" 25
run_arm F "$JOINT_MAIN" "--boost_directions z" 20 1
run_arm E "$JOINT_MAIN" "--boost_directions z" 20
run_arm D "$JOINT_MAIN" "--boost_directions z" 20
kill $MONITOR

python3 "$COMPARE" "$OUT"                              # the table of all arms; also $OUT/compare_result.json
date
