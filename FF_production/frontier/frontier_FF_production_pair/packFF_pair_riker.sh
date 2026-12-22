#!/bin/bash
#SBATCH -A lgt132
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 02:00:00
#SBATCH -J packFF_pair
#SBATCH -o ./logs/packFF_pair_riker_%j.out
#SBATCH -e ./logs/packFF_pair_riker_%j.out
# Packs the gluon operator of the pair q list with packFF_pair_frontier.py on a RIKER node (every packer of Orion data runs on Riker, never on a Frontier node;
# Riker mounts /lustre/orion). In a Riker shell (ssh riker.olcf.ornl.gov), from this folder:
#     mkdir -p logs && ENSEMBLE=a09m310 STREAM=e BOOST_DIRECTION=z SMEAR=hyp sbatch --time=02:00:00 packFF_pair_riker.sh      (q_list at the top of the packer)
#     mkdir -p logs && ENSEMBLE=a09m310 STREAM=e BOOST_DIRECTION=z SMEAR=hyp sbatch --time=02:00:00 packFF_pair_riker.sh --q 0,0,0 -2,0,0 2,-1,-2      (these q)
#     mkdir -p logs && ENSEMBLE=a09m310 STREAM=e BOOST_DIRECTION=z SMEAR=hyp sbatch --time=02:00:00 packFF_pair_riker.sh --q all      (every q of the files)
# Smearing levels: level_list at the top of the packer (HYP 4 .. 8; flow 10, 15, .. 40), or --levels 0 4 8, or --levels all.
# Python: the Riker venv /ccs/home/$USER/riker_pack_venv (numpy + h5py), as tools/package_2pt_production_pair_riker.sh. One reader process.
set -o pipefail                    # a python failure fails the job (sacct FAILED)
[[ $(hostname) == riker* ]] || { echo "this node is $(hostname), not Riker: submit this script on riker.olcf.ornl.gov"; exit 1; }
unset PYTHONPATH                   # a PYTHONPATH from a Frontier environment would load the wrong numpy
PY=/ccs/home/$USER/riker_pack_venv/bin/python
$PY -c "import numpy, h5py" || { echo "numpy/h5py do not import with $PY"; exit 1; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
[ "$BOOST_DIRECTION" = x ] || [ "$BOOST_DIRECTION" = y ] || [ "$BOOST_DIRECTION" = z ] || { echo "set BOOST_DIRECTION (x, y or z) and SMEAR (hyp or flow), e.g. ENSEMBLE=a09m310 STREAM=e BOOST_DIRECTION=z SMEAR=hyp sbatch $0"; exit 1; }
[ "$SMEAR" = hyp ] || [ "$SMEAR" = flow ] || { echo "set SMEAR (hyp or flow) and BOOST_DIRECTION (x, y or z), e.g. ENSEMBLE=a09m310 STREAM=e BOOST_DIRECTION=z SMEAR=hyp sbatch $0"; exit 1; }
[ -n "$ENSEMBLE" ] && [ -n "$STREAM" ] || { echo "set ENSEMBLE (a09m310, a06m310 or a04m310) and STREAM, e.g. ENSEMBLE=a09m310 STREAM=e BOOST_DIRECTION=z SMEAR=hyp sbatch $0"; exit 1; }
stamp() { while read line; do echo "$(date +%T) $line"; done; }     # clock time in front of every printed line
date; hostname
time ($PY -u /lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/FF_production/frontier/frontier_FF_production_pair/packFF_pair_frontier.py --ensemble $ENSEMBLE --stream $STREAM --smear $SMEAR --boost_direction $BOOST_DIRECTION "$@" 2>&1 | stamp)
