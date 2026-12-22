#!/bin/bash
#SBATCH --account=biqz-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH -J pack_2pt_pair
#SBATCH -o package_2pt_production_pair_%j.out
#SBATCH -e package_2pt_production_pair_%j.out
# Runs tools/final_production_tools/package_2pt_production_pair.py --cluster delta (the pair-layout runs) with the arguments written after the script name (see its header), e.g.
#     sbatch --time=04:00:00 /projects/biqz/sliu54/GLUON_ANALYSIS_MANUAL/2pt_production/tools/final_production_tools/package_2pt_production_pair_delta.sh --version mem_opt --lattice a06 --direction x --ncfg 10
# Renamed copy of package_2pt_production_delta.sh; changed: the packer's name, -J and the log name.
# The log package_2pt_production_pair_<jobid>.out goes to the folder sbatch is run from. n_workers = 16 reader processes on one GPU share of a
# gpuA40x4 node; the GPU is not used, it is requested only because the account is a GPU allocation.
set -o pipefail                    # a python failure fails the job (sacct FAILED), as in the production scripts
source ~/env_pyquda.sh
stamp() { while read line; do echo "$(date +%T) $line"; done; }     # clock time in front of every printed line
time (python3 -u /projects/biqz/sliu54/GLUON_ANALYSIS_MANUAL/2pt_production/tools/final_production_tools/package_2pt_production_pair.py --cluster delta "$@" 2>&1 | stamp)
