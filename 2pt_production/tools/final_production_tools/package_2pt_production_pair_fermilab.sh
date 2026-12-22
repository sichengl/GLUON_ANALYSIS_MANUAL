#!/bin/bash
#SBATCH -A gluonp0.lq2_gpu
#SBATCH -p lq2_gpu
#SBATCH --qos=normal
#SBATCH -t 04:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH -J pack_2pt_pair
#SBATCH -o package_2pt_production_pair_fermilab_%j.out
#SBATCH -e package_2pt_production_pair_fermilab_%j.out
# Runs tools/final_production_tools/package_2pt_production_pair.py --cluster fermilab (the pair-layout runs) with the arguments written after the script name (see its header), e.g.
#     sbatch --time=04:00:00 /project/gluonp0/sicheng/gluon_production/2pt_production/tools/final_production_tools/package_2pt_production_pair_fermilab.sh --version pair --lattice a09 --direction x
# n_workers = 16 reader processes on one lq2_gpu node; the GPU is not used, it is requested only because lq2_gpu is a GPU partition. The log
# package_2pt_production_pair_fermilab_<jobid>.out goes to the folder sbatch is run from. Header and environment of
# fermilab/old_production_code/fermilab_directionxyz/fermilab_package_byq_opt.sh.
set -o pipefail                    # a python failure fails the job (sacct FAILED) instead of being hidden by the pipe into stamp

# environment of the 2pt job script (installed once by ~/setup_pyquda_env.sh); the packer uses only numpy and h5py from it
module purge
module load gompi/2023a cuda/12.2.1
source ~/miniforge3/etc/profile.d/conda.sh
conda activate pyquda

stamp() { while read line; do echo "$(date +%T) $line"; done; }     # clock time in front of every printed line
time (python3 -u /project/gluonp0/sicheng/gluon_production/2pt_production/tools/final_production_tools/package_2pt_production_pair.py --cluster fermilab "$@" 2>&1 | stamp)
