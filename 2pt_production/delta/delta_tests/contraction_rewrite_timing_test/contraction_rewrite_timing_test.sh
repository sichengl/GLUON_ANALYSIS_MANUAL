#!/bin/bash
#SBATCH --account=biqz-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --mem=60G
#SBATCH --no-requeue
#SBATCH -J contract_rewrite
#SBATCH -o ./logs/contraction_rewrite_timing_test_%j.out
#SBATCH -e ./logs/contraction_rewrite_timing_test_%j.err

# TEST: (1) how fast is the contraction section with the same numbers when its lines are rewritten (ordering C against the production's ordering A),
#       at the a06m310, a04m310 and a09m310 sizes of one GPU; (2) why do the production lines take 1.8 times longer inside the production than alone.
# Runs contraction_rewrite_timing_test.py (in this folder; read its header) on ONE A100 with random propagators of the production shape of one GPU.
# No gauge field, no production file is read or changed, nothing is written but the log (and, in runs 9 to 11, two small profile files that
# QUDA leaves in its tuning folder inside the run folder).
#     sbatch contraction_rewrite_timing_test.sh
# Eleven runs, a few minutes in all (1 GPU, 16 cores, 60 GB: charged as 1 GPU, at most 0.5 h for the 30 minutes asked):
#     1. a06m310 size of one GPU of 8:   48 x 48 x 48 x 18, nt_chunk 1, sink gammas in one call      (production CONTRACT ALL on Delta: 2.52 s)
#     2. the same, sink gammas one at a time (less memory)
#     3. a04m310 size of one GPU of 48:  64 x 64 x 64 x 4,  nt_chunk 1, sink gammas in one call      (production CONTRACT ALL on Delta: 1.32 s)
#     4. the same, sink gammas one at a time
#     5. a09m310 size of one GPU of 4:   32 x 32 x 32 x 24, nt_chunk 4, sink gammas in one call      (production CONTRACT ALL on Delta: 1.06 s)
#     6. a06m310 size of one GPU of 24:  48 x 48 x 48 x 6,  nt_chunk 1, sink gammas one at a time    (production CONTRACT ALL on Delta: 0.84 s)
#     7. the same with nt_chunk 4 (the largest contraction step of the job: 4 time slices of 48^3)   (production CONTRACT ALL on Delta: 0.91 s)
#     8. run 1 with QUDA's cache setting put on the GPU by hand                (--state prefer_l1)
#     9. run 1 with PyQUDA + QUDA initialized in the process as the production (--state quda; started with srun and mpi4py as the production)
#    10. run 9 with the cache setting put back to the driver's default         (--state quda_prefer_none)
#    11. run 3 (a04m310 size) with PyQUDA + QUDA initialized                   (--state quda)
# Runs 1 to 7 decide the exit status of the job. A failure of runs 8 to 11 is printed and does not fail the job.
# The result is the table at the end of each run in logs/contraction_rewrite_timing_test_<jobid>.out.
# The job runs in its own folder testruns/contraction_rewrite_timing_test_<jobid>, on a copy of the python file; the folder also keeps this sbatch script.
# Slurm opens the -o/-e files before this script starts: run "mkdir -p logs" in the submit directory before the first sbatch.
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
SCRIPT=contraction_rewrite_timing_test.py
SUBMIT=contraction_rewrite_timing_test.sh               # name of this file, used for its copy in the run folder

# fail fast if the script is missing
[ -f "$SCRIPT" ] || { echo "missing $SCRIPT in $SLURM_SUBMIT_DIR"; exit 1; }

# run folder: a copy of exactly what runs, this sbatch script, links to the two log files
RUNDIR=/projects/biqz/$USER/2pt_production/testruns/contraction_rewrite_timing_test_${SLURM_JOB_ID}
mkdir -p "$RUNDIR" || exit 1
cp "$SCRIPT" "$RUNDIR"/ || exit 1
cp "$0" "$RUNDIR/$SUBMIT" || cp "$SUBMIT" "$RUNDIR/$SUBMIT"      # $0 is the copy of this script that Slurm is running
ln -s "$SLURM_SUBMIT_DIR/logs/contraction_rewrite_timing_test_${SLURM_JOB_ID}.out" "$SLURM_SUBMIT_DIR/logs/contraction_rewrite_timing_test_${SLURM_JOB_ID}.err" "$RUNDIR"/
date; hostname

# environment: conda env pyquda (cupy, numpy, opt_einsum, pyquda, mpi4py), the same as the production
source ~/env_pyquda.sh
cd "$RUNDIR" || exit 1
ulimit -c 0                                           # no core file in the run folder (/projects) if python crashes
python -c "import importlib.metadata as m; print(*(f'{p} {m.version(p)}' for p in ['pyquda', 'pyquda-utils', 'cupy-cuda13x', 'mpi4py', 'numpy', 'opt_einsum']), sep=', ')" || exit 1
python -c "import cupy; print('cupy', cupy.__version__, 'sees', cupy.cuda.runtime.getDeviceCount(), 'GPU'); cupy.zeros(1); cupy.show_config()" || exit 1      # stop here if cupy cannot be imported or sees no GPU (the python file would then run on numpy, on the CPU)
env | grep -E "^(CUPY|QUDA|CUDA|OMP)_" | sort         # the variables that env_pyquda.sh and Slurm set for cupy, QUDA, CUDA and OpenMP (nothing printed: none set)
nvidia-smi -L

A06="--L 48 --Lt_local 18 --nt_chunk 1"
A04="--L 64 --Lt_local 4 --nt_chunk 1"
A09="--L 32 --Lt_local 24 --nt_chunk 4"
A06_6SLICES="--L 48 --Lt_local 6"                     # a06m310 on 24 GPUs: the one lattice piece the production ran with both nt_chunk 1 and 4

echo "################ run 1: a06m310 size, sink gammas in one call ################"
python "$SCRIPT" $A06 --gamma_group 3
STATUS=$?                                             # exit code of the runs that count (1 to 7), so that sacct shows FAILED when python fails
echo "################ run 2: a06m310 size, sink gammas one at a time ################"
python "$SCRIPT" $A06 --gamma_group 1 || STATUS=1
echo "################ run 3: a04m310 size, sink gammas in one call ################"
python "$SCRIPT" $A04 --gamma_group 3 || STATUS=1
echo "################ run 4: a04m310 size, sink gammas one at a time ################"
python "$SCRIPT" $A04 --gamma_group 1 || STATUS=1
echo "################ run 5: a09m310 size, sink gammas in one call ################"
python "$SCRIPT" $A09 --gamma_group 3 || STATUS=1
echo "################ run 6: a06m310 size with 6 local time slices, nt_chunk 1 ################"
python "$SCRIPT" $A06_6SLICES --nt_chunk 1 --gamma_group 1 || STATUS=1
echo "################ run 7: a06m310 size with 6 local time slices, nt_chunk 4 ################"
python "$SCRIPT" $A06_6SLICES --nt_chunk 4 --gamma_group 1 || STATUS=1

echo "################ run 8: a06m310 size, QUDA's cache setting by hand (state prefer_l1) ################"
python "$SCRIPT" $A06 --gamma_group 3 --state prefer_l1 || echo "run 8 (prefer_l1) failed: not counted"

# runs 9 to 11: PyQUDA + QUDA in the process. The QUDA variables of the production job scripts; the tuning folder is new (no QUDA kernel runs, nothing is tuned)
export QUDA_ENABLE_TUNING=1
export QUDA_RESOURCE_PATH=$RUNDIR/quda_resource       # same string as resource_path in core.init (the python file reads this variable)
export QUDA_ENABLE_P2P=3
export QUDA_ENABLE_DEVICE_MEMORY_POOL=0
mkdir -p "$QUDA_RESOURCE_PATH"
echo "################ run 9: a06m310 size, PyQUDA + QUDA initialized (state quda) ################"
srun -N 1 -n 1 --cpus-per-task=$SLURM_CPUS_PER_TASK --gpu-bind=none python -m mpi4py "$SCRIPT" $A06 --gamma_group 3 --state quda || echo "run 9 (quda) failed: not counted"
echo "################ run 10: a06m310 size, PyQUDA + QUDA initialized, cache setting put back (state quda_prefer_none) ################"
srun -N 1 -n 1 --cpus-per-task=$SLURM_CPUS_PER_TASK --gpu-bind=none python -m mpi4py "$SCRIPT" $A06 --gamma_group 3 --state quda_prefer_none || echo "run 10 (quda_prefer_none) failed: not counted"
echo "################ run 11: a04m310 size, PyQUDA + QUDA initialized (state quda) ################"
srun -N 1 -n 1 --cpus-per-task=$SLURM_CPUS_PER_TASK --gpu-bind=none python -m mpi4py "$SCRIPT" $A04 --gamma_group 3 --state quda || echo "run 11 (quda) failed: not counted"
date
exit $STATUS
