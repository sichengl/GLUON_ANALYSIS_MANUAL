#!/bin/bash
#SBATCH -A lgt132
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 02:00:00
#SBATCH -J cut_FF_hyp4-8
#SBATCH -o ./logs/cut_FF_hyp4-8_riker_%j.out
#SBATCH -e ./logs/cut_FF_hyp4-8_riker_%j.out
#Cuts HYP steps 4-8 out of the 20 a09m310 HYP packs (z and x, streams e and d, 5 q) with cut_FF_hyp4-8_riker.py, one file at a time,
#into FF_production/a09m310_FF_hyp4-8/ on Orion (Riker mounts /lustre/orion). The source packs are only read.
#Header and environment as in 2pt_production/riker/a09m310/riker_pack_a09m310_direction_x/pack_a09m310_direction_x_riker.sh.
#Submit on Riker from this folder (Slurm needs logs/ to exist before it starts):    mkdir -p logs; sbatch cut_FF_hyp4-8_riker.sh
#Cost: 0.0078125 x 128 cores = 1 Riker node-hour per hour of this job (lgt132 has 1000).
cd $SLURM_SUBMIT_DIR
PY=/ccs/home/$USER/riker_pack_venv/bin/python                     # made by setup_riker_pack_venv.sh
$PY -c "import numpy, h5py" || { echo "numpy/h5py do not import with $PY: run setup_riker_pack_venv.sh on a Riker login node"; exit 1; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1                                 # no __pycache__ in the code folder
set -o pipefail                                                  # if python fails, the job ends as FAILED
stamp() { while read line; do echo "$(date +%T) $line"; done; }   # clock time in front of every line

date; hostname; $PY --version
$PY -u cut_FF_hyp4-8_riker.py 2>&1 | stamp
STATUS=$?
date
exit $STATUS
