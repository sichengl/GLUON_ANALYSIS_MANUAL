#!/bin/bash
#SBATCH -A lgt132
#SBATCH -p batch
#SBATCH -t 00:50:00
#SBATCH -N 3
#SBATCH -J final_a09e
#SBATCH -o ./logs/final_glu_xyz_test_%j.out
#SBATCH -e ./logs/final_glu_xyz_test_%j.err

# TEST of the final Frontier a09m310 2pt code (2026-12-22): GLU-fixed NERSC input, fixing after HYP, memory-optimized contraction, nu_post, 2570 pairs.
# a09m310 stream e, cfg 210, 32 sources, boost directions z, x and y at the same time, one node each, started by Flux as in the production job script.
# The y run is cancelled after its first t_src is saved and started again, as a production job that reaches its time limit.
# At the end the compare script checks the output against arm E of the six-arm test and the three directions against each other. README.txt: details.
# Submit from this folder:  mkdir -p logs && sbatch --time=00:50:00 -N 3 final_glu_xyz_test_a09m310_streame_frontier.sh

cd "$SLURM_SUBMIT_DIR"
SCRIPT=2pt_final_glu_xyz_test_a09m310_streame_frontier.py
SETUP=setup_final_glu_xyz_test_a09m310_streame_frontier.py
SMEAR=coulomb_smearing_boost_direction.py
COMM=pt2_comm_tools_pair.py
COMPARE=compare_final_glu_xyz_a09m310_frontier.py
STORAGE=check_2pt_storage_pair.py               # the production storage check
REFERENCE=reference_arm_E_cfg210.txt
SUBMIT=final_glu_xyz_test_a09m310_streame_frontier.sh             # name of this file, used for its copy in the run folder
SEED_CACHE=/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/.cache/quda_final_8gcd      # the production tuning cache, copied for this test
for f in "$SCRIPT" "$SETUP" "$SMEAR" "$COMM" "$COMPARE" "$STORAGE" "$REFERENCE"; do
    [ -f "$f" ] || { echo "missing $f in $SLURM_SUBMIT_DIR"; exit 1; }
done
[ "$SLURM_NNODES" -eq 3 ] || { echo "submit with -N 3: one node per boost direction"; exit 1; }

# job folder: copies of exactly what runs, one output folder per direction, one tuning cache, logs
export OUT=/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/final_2pt_glu_xyz_test/$SLURM_JOB_ID
RUNDIR=$OUT/run
mkdir -p "$RUNDIR" "$OUT/flux_logs" "$OUT/quda_cache" "$OUT"/direction_{x,y,z} || exit 1
cp "$SCRIPT" "$SETUP" "$SMEAR" "$COMM" "$COMPARE" "$STORAGE" "$REFERENCE" "$RUNDIR"/ || exit 1
cp "$0" "$RUNDIR/$SUBMIT" || cp "$SUBMIT" "$RUNDIR/$SUBMIT"      # $0 is the copy of this script that Slurm is running
[ -f "$SEED_CACHE/tunecache.tsv" ] && cp "$SEED_CACHE/tunecache.tsv" "$OUT/quda_cache"/ || echo "no tunecache.tsv in $SEED_CACHE: this run tunes"
date; hostname; echo "job $SLURM_JOB_ID, nodes $SLURM_JOB_NODELIST, output $OUT"

# environment and variables of the production job script (Sergey's PyQUDA build, then Flux)
. /ccs/home/syritsyn/build/frontier/pyquda-2025/env.sh
module load hwloc/2.9.1-gpu flux
command -v flux > /dev/null || { echo "flux not found after module load"; exit 1; }
flux --version
export QUDA_ENABLE_TUNING=1
export QUDA_PROFILE_OUTPUT_BASE=$OUT/quda_cache/profile_
export QUDA_ENABLE_P2P=0                  # must stay 0 on Frontier: ROCm IPC gives silent halo errors
export QUDA_ENABLE_MPS=1                  # one GCD visible per rank: PyQUDA then uses device 0 on every rank
export QUDA_ENABLE_DEVICE_MEMORY_POOL=0
export PYTHONPATH=$RUNDIR:$PYTHONPATH:/ccs/home/sicheng/packages      # the run folder first, so python imports the copies
export CUPY_CACHE_DIR=$OUT/cupy_cache
export RUN_TMPDIR=/lustre/orion/lgt132/scratch/sicheng/tmp/${SLURM_JOB_ID}
mkdir -p $CUPY_CACHE_DIR $RUN_TMPDIR
export LD_PRELOAD=/opt/cray/pe/mpich/8.1.31/gtl/lib/libmpi_gtl_hsa.so
export TEST_CFG=210 TEST_QUDA_RESOURCE_PATH=$OUT/quda_cache SCRIPT

# the GLU file of this cfg must be there (the setup stops otherwise)
cd "$RUNDIR"
TEST_OUTPUT_DIR=$OUT/direction_z python3 -c "from ${SETUP%.py} import cfg_list, gauge_file_prefix, gauge_format; print('gauge file', gauge_format, f'{gauge_file_prefix}.{cfg_list[0]}')" || exit 1

# the script Flux runs on the first node: the production flux submit line, one run per direction
cat > flux_submit.sh << 'EOF'
flux resource list
run() {                                   # $1 direction, $2 name of the log; prints the Flux job id
    flux submit -N 1 -n 8 -c 7 --gpus-per-task=1 -o gpu-affinity=per-task -o cpu-affinity=per-task --job-name=$2 --output=$OUT/flux_logs/$2.log \
        bash -c 'export TEST_OUTPUT_DIR='$OUT/direction_$1'; export ROCR_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES; unset CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES; export TMPDIR=$RUN_TMPDIR
                 exec python3 -m mpi4py $SCRIPT --icfg 0 --n 1 --boost_direction '$1
}
run z direction_z
run x direction_x
Y=$(run y direction_y_first)
echo "y run $Y: cancelled when its first t_src is saved"
# a t_src is saved when its 28 parts are there (14 files, forward and backward); stop waiting if the run ends or after 25 minutes
for i in $(seq 300); do
    [ "$(find $OUT/direction_y -name '*_t0_*.npy' | wc -l)" -ge 28 ] && break
    flux jobs -no {status_abbrev} $Y | grep -q '^\(CD\|F\|CA\|TO\)' && break
    sleep 5
done
flux cancel $Y || flux job cancel $Y          # the second form is that of older Flux versions
echo "parts of y after the cancel: $(find $OUT/direction_y -name '*.npy' | wc -l), started again"
run y direction_y_second
flux queue drain                          # returns when every run has finished, failed or timed out
flux jobs -a                              # one line per run: ST = CD finished, F failed, CA canceled (direction_y_first must be CA)
EOF
srun -N 3 -n 3 -c 56 --gpus-per-node=8 env TMPDIR=/tmp flux start bash "$RUNDIR/flux_submit.sh"
echo "flux exit code $?"
date

# the production storage check, then the comparison (on the first node, CPU only)
python3 $STORAGE --workers 8 --all $OUT/direction_?/*_GEVP_sepq_* > "$OUT/storage_check.txt" 2>&1
tail -n 6 "$OUT/storage_check.txt"
python3 $COMPARE "$OUT"
STATUS=$?                                 # 0: every check passed
date
exit $STATUS
