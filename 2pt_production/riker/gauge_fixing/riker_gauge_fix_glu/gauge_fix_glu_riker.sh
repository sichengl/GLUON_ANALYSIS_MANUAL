#!/bin/bash
#SBATCH -A lgt132
#SBATCH -p batch
#SBATCH -t 02:00:00
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=16
#SBATCH -J gfix_glu
#SBATCH -o ./logs/gauge_fix_glu_riker_%j.out
#SBATCH -e ./logs/gauge_fix_glu_riker_%j.err

# Offline Coulomb gauge fixing with GLU on Riker (CPU) for ENSEMBLE a09m310, a06m310 or a04m310: runs gauge_fix_glu_riker.py.
# Reads /lustre/orion/lgt132/world-shared/DATA/MILC/<ENSEMBLE>/gauge_<STREAM>, writes <name>_nersc.<cfg> to gauge_<STREAM>_coulomb.
# 8 GLU runs at the same time per node, 16 cores each. Cfgs that already have a GLU file are left out, so a job can be resubmitted.
# Submit on riker.olcf.ornl.gov from this folder:
#   mkdir -p logs && ENSEMBLE=a09m310 STREAM=e ICFG_START=0 NCFG=8 sbatch --time=01:00:00 gauge_fix_glu_riker.sh
# NCFG=all: every cfg from ICFG_START on.
# README.txt: what is done, times, the checks and the record file.

cd $SLURM_SUBMIT_DIR
mkdir -p logs
SCRIPT=gauge_fix_glu_riker.py
SETUP=setup_gauge_fix_glu_riker.py
SUBMIT=gauge_fix_glu_riker.sh                   # name of this file, used for its copy in the run folder

# Riker only: the Frontier shell sees the same folder, but GLU and the python environment are built for Riker
[[ $(hostname -s) == riker* ]] || { echo "$(hostname -s) is not Riker: submit from riker.olcf.ornl.gov"; exit 1; }
# no default ensemble, stream, start or number of cfgs
[ -n "$ENSEMBLE" ] && [ -n "$STREAM" ] && [ -n "$ICFG_START" ] && [ -n "$NCFG" ] || { echo "set ENSEMBLE, STREAM, ICFG_START and NCFG, e.g. ENSEMBLE=a09m310 STREAM=e ICFG_START=0 NCFG=8 sbatch $SUBMIT"; exit 1; }
[ "$NCFG" = all ] && NCFG=1000000

# environment: numpy of the Riker packer environment, nothing from ~/packages; the GLU binary must be the one that was tested
unset PYTHONPATH PYTHONHOME
PYTHON=$HOME/riker_pack_venv/bin/python
"$PYTHON" -c "import numpy; print('numpy', numpy.__version__, numpy.__file__)" || exit 1
(cd $HOME/software/GLU/riker/ready/bin && sha256sum -c GLU.sha256) || { echo "the GLU binary is missing or changed"; exit 1; }

# run folder: copies of exactly what runs (python imports these copies), this sbatch script, links to the two log files
RUNDIR=$SLURM_SUBMIT_DIR/runs/gauge_fix_glu_${ENSEMBLE}_stream${STREAM}_${SLURM_JOB_ID}
mkdir -p "$RUNDIR" || exit 1
cp "$SCRIPT" "$SETUP" "$RUNDIR"/ || exit 1
cp "$0" "$RUNDIR/$SUBMIT" || cp "$SUBMIT" "$RUNDIR/$SUBMIT"      # $0 is the copy of this script that Slurm is running
ln -s "$SLURM_SUBMIT_DIR/logs/gauge_fix_glu_riker_${SLURM_JOB_ID}.out" "$SLURM_SUBMIT_DIR/logs/gauge_fix_glu_riker_${SLURM_JOB_ID}.err" "$RUNDIR"/
cd "$RUNDIR"
date; hostname

# the cfgs of this job, listed once so that every rank uses the same list
"$PYTHON" -B $SCRIPT --ensemble $ENSEMBLE --stream $STREAM --icfg $ICFG_START --n $NCFG --list cfgs.txt || exit 1
[ -s cfgs.txt ] || { echo "nothing to do"; exit 0; }

# 8 ranks per node, each runs one GLU after the other with 16 OpenMP threads; a failed cfg does not stop the other ranks
export OMP_NUM_THREADS=16 OMP_PLACES=cores OMP_PROC_BIND=close OMP_DYNAMIC=FALSE
srun -u --ntasks-per-node=8 -c 16 --cpu-bind=cores --kill-on-bad-exit=0 --wait=0 \
    "$PYTHON" -B $SCRIPT --ensemble $ENSEMBLE --stream $STREAM --cfgs cfgs.txt
STATUS=$?                                       # 0 only if every cfg of the job is fixed
"$PYTHON" -B $SCRIPT --ensemble $ENSEMBLE --stream $STREAM --list
date
exit $STATUS
