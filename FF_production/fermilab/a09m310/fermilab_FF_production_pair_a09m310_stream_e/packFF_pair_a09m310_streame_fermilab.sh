#!/bin/bash
#SBATCH --account=gluonp0.lq2_gpu
#SBATCH --partition=lq2_gpu
#SBATCH --qos=normal
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --mem=16G
#SBATCH -J packFF_pair_e
#SBATCH -o packFF_pair_%j.out
#SBATCH -e packFF_pair_%j.out
# Packs the gluon operator of the pair q list with packFF_pair_a09m310_streame_fermilab.py. Submit from this folder:
#     sbatch --time=02:00:00 --export=ALL,SMEAR=hyp,BOOST_DIRECTION=z packFF_pair_a09m310_streame_fermilab.sh                     (the five q of the earlier packs)
#     sbatch --time=02:00:00 --export=ALL,SMEAR=hyp,BOOST_DIRECTION=z packFF_pair_a09m310_streame_fermilab.sh --q 0,0,0 2,2,2      (any q of the files)
# The comments of the earlier version of this script are in README.txt.
module purge                                      # environment of the FF job script (installed once by ~/setup_pyquda_env.sh); the packer uses only numpy and h5py
module load gompi/2023a cuda/12.2.1
source ~/miniforge3/etc/profile.d/conda.sh
conda activate pyquda
[ "$BOOST_DIRECTION" = x ] || [ "$BOOST_DIRECTION" = y ] || [ "$BOOST_DIRECTION" = z ] || { echo "set BOOST_DIRECTION (x, y or z) and SMEAR (hyp or flow), e.g. BOOST_DIRECTION=z SMEAR=hyp sbatch $0"; exit 1; }
[ "$SMEAR" = hyp ] || [ "$SMEAR" = flow ] || { echo "set SMEAR (hyp or flow) and BOOST_DIRECTION (x, y or z), e.g. BOOST_DIRECTION=z SMEAR=hyp sbatch $0"; exit 1; }
set -o pipefail                                   # if python fails, the job ends as FAILED (without it the exit code would be the one of stamp)
stamp() { while read line; do echo "$(date +%T) $line"; done; }     # clock time in front of every printed line
time (python3 -u packFF_pair_a09m310_streame_fermilab.py --smear $SMEAR --boost_direction $BOOST_DIRECTION "$@" 2>&1 | stamp)
