#!/bin/bash
#SBATCH --account=biqz-delta-gpu
#SBATCH --partition=gpuA100x4
#SBATCH --time=00:20:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --mem=60G
#SBATCH --no-requeue
#SBATCH -J contract_timing
#SBATCH -o ./logs/contraction_line_timing_test_%j.out
#SBATCH -e ./logs/contraction_line_timing_test_%j.err

# TEST: where do the seconds of one contraction section of the 2pt production go, and what does reordering the einsums gain?
# Runs contraction_line_timing_test.py (in this folder; read its header) on ONE A100: random propagators of the production shape of one GPU,
# the five production contraction lines with a timer around each (ordering A), and the reordered lines (ordering B). No QUDA, no MPI,
# no gauge field, no production file is read or changed, nothing is written but the log.
#     sbatch contraction_line_timing_test.sh
# Four runs, a few minutes in all (1 GPU, 16 cores, 60 GB: charged as 1 GPU, at most 0.33 h for the 20 minutes asked):
#     1. a09m310 size of one GPU of 4:  32 x 32 x 32 x 24, nt_chunk 4      (production CONTRACT ALL on Delta: 1.06 s)
#     2. a06m310 size of one GPU of 8:  48 x 48 x 48 x 18, nt_chunk 1      (hostpark CONTRACT ALL on Delta: 2.52 s)
#     3. and 4. the same two with CUPY_ACCELERATORS=cub,cutensor (cupy's default is cub alone): if this cupy has the cuTENSOR library, part of
#        the einsum steps use it; the log shows whether the times change. If "cuTENSOR Version" in the configuration block printed at the top
#        of a run is None, the library is not there and runs 3 and 4 are plain repeats of runs 1 and 2.
#        A failure of runs 3 and 4 is printed and does not fail the job.
# The result is the table at the end of each run in logs/contraction_line_timing_test_<jobid>.out.
# The job runs in its own folder testruns/contraction_line_timing_test_<jobid>, on a copy of the python file; the folder also keeps this sbatch script.
# Slurm opens the -o/-e files before this script starts: run "mkdir -p logs" in the submit directory before the first sbatch.
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
SCRIPT=contraction_line_timing_test.py
SUBMIT=contraction_line_timing_test.sh               # name of this file, used for its copy in the run folder

# fail fast if the script is missing
[ -f "$SCRIPT" ] || { echo "missing $SCRIPT in $SLURM_SUBMIT_DIR"; exit 1; }

# run folder: a copy of exactly what runs, this sbatch script, links to the two log files
RUNDIR=/projects/biqz/$USER/2pt_production/testruns/contraction_line_timing_test_${SLURM_JOB_ID}
mkdir -p "$RUNDIR" || exit 1
cp "$SCRIPT" "$RUNDIR"/ || exit 1
cp "$0" "$RUNDIR/$SUBMIT" || cp "$SUBMIT" "$RUNDIR/$SUBMIT"      # $0 is the copy of this script that Slurm is running
ln -s "$SLURM_SUBMIT_DIR/logs/contraction_line_timing_test_${SLURM_JOB_ID}.out" "$SLURM_SUBMIT_DIR/logs/contraction_line_timing_test_${SLURM_JOB_ID}.err" "$RUNDIR"/
date; hostname

# environment: conda env pyquda (cupy, numpy, opt_einsum), the same as the production
source ~/env_pyquda.sh
cd "$RUNDIR" || exit 1
ulimit -c 0                                           # no core file in the run folder (/projects) if python crashes
python -c "import importlib.metadata as m; print(*(f'{p} {m.version(p)}' for p in ['cupy-cuda13x', 'numpy', 'opt_einsum']), sep=', ')" || exit 1
python -c "import cupy; print('cupy', cupy.__version__, 'sees', cupy.cuda.runtime.getDeviceCount(), 'GPU'); cupy.zeros(1)" || exit 1      # stop here if cupy cannot be imported or sees no GPU (the python file would then run on numpy, on the CPU)
nvidia-smi -L

echo "################ run 1: a09m310 size, one GPU of 4 ################"
python "$SCRIPT" --L 32 --Lt_local 24 --nt_chunk 4
STATUS=$?                                             # exit code of the runs that count (1 and 2), so that sacct shows FAILED when python fails
echo "################ run 2: a06m310 size, one GPU of 8 ################"
python "$SCRIPT" --L 48 --Lt_local 18 --nt_chunk 1 || STATUS=1

echo "################ run 3: a09m310 size with CUPY_ACCELERATORS=cub,cutensor ################"
CUPY_ACCELERATORS=cub,cutensor python "$SCRIPT" --L 32 --Lt_local 24 --nt_chunk 4 || echo "run 3 (cuTENSOR) failed: not counted"
echo "################ run 4: a06m310 size with CUPY_ACCELERATORS=cub,cutensor ################"
CUPY_ACCELERATORS=cub,cutensor python "$SCRIPT" --L 48 --Lt_local 18 --nt_chunk 1 || echo "run 4 (cuTENSOR) failed: not counted"
date
exit $STATUS
