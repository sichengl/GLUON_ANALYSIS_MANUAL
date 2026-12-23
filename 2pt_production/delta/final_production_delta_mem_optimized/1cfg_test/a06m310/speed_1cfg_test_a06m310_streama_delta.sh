#!/bin/bash
#SBATCH --account=biqz-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --time=01:30:00
#SBATCH --exclude=gpua005,gpua046,gpua053,gpua068,gpua084
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=4
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --no-requeue
#SBATCH -J speed_a06a
#SBATCH -o /work/hdd/biqz/%u/2pt_production/speed_1cfg_test/delta_a06a_speed_1cfg_4arms_8src_test_2node_gpuA100x4_v2/logs/%x_%j.out
#SBATCH -e /work/hdd/biqz/%u/2pt_production/speed_1cfg_test/delta_a06a_speed_1cfg_4arms_8src_test_2node_gpuA100x4_v2/logs/%x_%j.err

# SPEED TEST on one cfg (2026-12-23): a06m310 stream a on Delta, 2 gpuA100x4 nodes. Four arms, one after the other on the same nodes, same cfg (TEST_CFG) and
# the same 8 source positions (list: compare_speed_1cfg_a06m310_delta.py). The environment, the QUDA variables and the srun line are those of the production
# job script. How to submit and what to look at: README.txt.
# Everything the job writes goes to /work/hdd/biqz/$USER/2pt_production/speed_1cfg_test/<package>/<job id>/.

cd "$SLURM_SUBMIT_DIR"
PRESENT_MAIN=2pt_pair_present_code_test_a06m310_streama_delta.py
JOINT_MAIN=2pt_pair_joint_test_a06m310_streama_delta.py
SETUP=setup_speed_1cfg_test_a06m310_streama_delta.py
SMEAR=coulomb_smearing_boost_direction_tchunk.py
COMM=pt2_comm_tools_pair.py
COMPARE=compare_speed_1cfg_a06m310_delta.py
SUBMIT=speed_1cfg_test_a06m310_streama_delta.sh               # name of this file, used for its copy in the run folder
SEED_CACHE=/u/sliu54/QUDA_resources/.cache/quda_a06m310_final_8gpu_2node_gpuA100x4      # the production tuning cache: its tunecache.tsv is copied into each arm's own cache

# fail fast if a file is missing
for f in "$PRESENT_MAIN" "$JOINT_MAIN" "$SETUP" "$SMEAR" "$COMM" "$COMPARE"; do
    [ -f "$f" ] || { echo "missing $f in $SLURM_SUBMIT_DIR"; exit 1; }
done
ulimit -c 0                                           # no core files

# job folder on /work/hdd: run folder with copies of exactly what runs, one output folder and one tuning cache per arm, logs, memory samples
OUT=/work/hdd/biqz/$USER/2pt_production/speed_1cfg_test/delta_a06a_speed_1cfg_4arms_8src_test_2node_gpuA100x4_v2/$SLURM_JOB_ID
RUNDIR=$OUT/run
mkdir -p "$RUNDIR" || exit 1
cp "$PRESENT_MAIN" "$JOINT_MAIN" "$SETUP" "$SMEAR" "$COMM" "$COMPARE" "$RUNDIR"/ || exit 1
cp "$0" "$RUNDIR/$SUBMIT" || cp "$SUBMIT" "$RUNDIR/$SUBMIT"      # $0 is the copy of this script that Slurm is running
date; hostname; echo "job $SLURM_JOB_ID, nodes $SLURM_JOB_NODELIST, output $OUT"

# environment: conda env pyquda, QUDA_PATH, LD_LIBRARY_PATH (as the production job script)
source ~/env_pyquda.sh
cd "$RUNDIR" || exit 1
export PYTHONPATH=$RUNDIR:$PYTHONPATH
export QUDA_ENABLE_TUNING=1
export QUDA_ENABLE_P2P=3
export QUDA_ENABLE_DEVICE_MEMORY_POOL=0
python -c "import importlib.metadata as m; print(*(f'{p} {m.version(p)}' for p in ['pyquda', 'pyquda-utils', 'cupy-cuda13x', 'mpi4py', 'numpy', 'h5py', 'opt_einsum']), sep=', ')" || exit 1
nvidia-smi -L

# the gauge file of cfg_list[0] must be there (the setup reads TEST_OUTPUT_DIR and TEST_QUDA_RESOURCE_PATH, so they are set for this check too)
export TEST_ARM=A TEST_CFG=${TEST_CFG:-1008} TEST_OUTPUT_DIR=$OUT/arm_A TEST_QUDA_RESOURCE_PATH=$OUT/quda_cache_A
GAUGE=$(python -c "from ${SETUP%.py} import cfg_list, gauge_file_prefix; print(f'{gauge_file_prefix}.{cfg_list[0]}')")
[ -f "$GAUGE" ] || { echo "missing gauge file $GAUGE"; exit 1; }
echo "gauge file $GAUGE"

# GPU memory of the 4 GPUs of the first node every second: unix time, GPU, bytes used
( while true; do nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F, -v t=$(date +%s) '{print t "," $1 "," $2 * 1048576}'; sleep 1; done ) > "$OUT/gpu_mem.csv" &
MONITOR=$!

# one arm: its own output folder and tuning cache, then the production srun line on cfg_list[0] (--icfg 0 --n 1). An arm that hangs is stopped after 20 minutes, or
# 5 minutes before the end of the job, so that the comparison still runs
run_arm() {
    ARM=$1; SCRIPT=$2; DIRECTION=$3
    export QUDA_ENABLE_DEVICE_MEMORY_POOL=${4:-0}      # 0 = off (production), 1 = on
    LEFT=$((85 - SECONDS / 60))      # minutes left, 5 of them for the comparison
    [ $LEFT -lt 20 ] || LEFT=20
    [ $LEFT -ge 6 ] || { echo "arm $ARM not started: $((SECONDS / 60)) minutes are used"; return; }
    export TEST_ARM=$ARM
    export TEST_OUTPUT_DIR=$OUT/arm_$ARM
    export TEST_QUDA_RESOURCE_PATH=$OUT/quda_cache_$ARM
    export QUDA_RESOURCE_PATH=$TEST_QUDA_RESOURCE_PATH
    mkdir -p "$TEST_OUTPUT_DIR" "$TEST_QUDA_RESOURCE_PATH"
    if [ -f "$SEED_CACHE/tunecache.tsv" ]; then cp "$SEED_CACHE/tunecache.tsv" "$TEST_QUDA_RESOURCE_PATH"/; else echo "no tunecache.tsv in $SEED_CACHE: arm $ARM tunes"; fi
    echo "ARM $ARM START $(date +%s)" >> "$OUT/arm_times.txt"
    srun -N $SLURM_NNODES -n $((SLURM_NNODES * 4)) -t $LEFT --ntasks-per-node=4 --kill-on-bad-exit=1 --gpu-bind=none --cpu-bind=mask_cpu:0xffff000000000000,0xffff00000000,0xffff0000,0xffff \
        python -m mpi4py "$SCRIPT" --icfg 0 --n 1 $DIRECTION > "$OUT/arm_$ARM.log" 2>&1
    CODE=$?
    echo "ARM $ARM END $(date +%s) EXIT $CODE" >> "$OUT/arm_times.txt"
    echo "arm $ARM ($SCRIPT): exit code $CODE, $((SECONDS / 60)) minutes used"
}
run_arm A "$PRESENT_MAIN" "--boost_direction z"                                # arm B runs even if arm A fails (for example out of GPU memory)
run_arm B "$JOINT_MAIN" "--boost_directions xyz"
run_arm C "$JOINT_MAIN" "--boost_directions z" 1
run_arm D "$JOINT_MAIN" "--boost_directions z"
kill $MONITOR

python "$COMPARE" "$OUT"                              # the table of all arms; also $OUT/compare_result.json
date
