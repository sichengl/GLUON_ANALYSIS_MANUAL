#!/bin/bash
#SBATCH -A lgt132
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 04:00:00
#SBATCH -J pack_2pt_pair
#SBATCH -o ./logs/package_2pt_production_pair_riker_%j.out
#SBATCH -e ./logs/package_2pt_production_pair_riker_%j.out
# Runs tools/final_production_tools/package_2pt_production_pair.py --cluster frontier (the pair-layout runs) on a RIKER node (every packer of Orion data runs on Riker, never on a Frontier node; Riker
# mounts /lustre/orion), with the arguments written after the script name (see the header of package_2pt_production_pair.py). In a Riker shell
# (ssh riker.olcf.ornl.gov), from the folder that should hold the log:
#     mkdir -p logs
#     sbatch --time=04:00:00 /lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/tools/final_production_tools/package_2pt_production_pair_riker.sh --version mem_opt --lattice a09 --stream streamd --direction y
# Python: the Riker venv /ccs/home/$USER/riker_pack_venv (numpy + h5py), made by 2pt_production/riker/a09m310/riker_pack_a09m310_direction_x/setup_riker_pack_venv.sh.
# Resources as pack_a09m310_direction_x_riker.sh: one whole node (--exclusive, no --mem=0), n_workers = 16 reader processes.
# Cost: 128 cores = 1 Riker node-hour per hour of the job (lgt132 has 1000).
set -o pipefail                    # a python failure fails the job (sacct FAILED)
[[ $(hostname) == riker* ]] || { echo "this node is $(hostname), not Riker: submit this script on riker.olcf.ornl.gov"; exit 1; }      # a Frontier shell would start it on Frontier
unset PYTHONPATH                   # a PYTHONPATH from a Frontier environment would load the wrong numpy (seen 2026-12-07)
PY=/ccs/home/$USER/riker_pack_venv/bin/python
$PY -c "import numpy, h5py" || { echo "numpy/h5py do not import with $PY: run setup_riker_pack_venv.sh on a Riker login node"; exit 1; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1                  # one thread per process
export PYTHONDONTWRITEBYTECODE=1                                 # no __pycache__ in the tools folder
stamp() { while read line; do echo "$(date +%T) $line"; done; }     # clock time in front of every printed line
date; hostname; $PY --version
time ($PY -u /lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/tools/final_production_tools/package_2pt_production_pair.py --cluster frontier "$@" 2>&1 | stamp)
