#!/bin/bash
#SBATCH --account=biqz-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH -J pack_2pt_byq
#SBATCH -o package_2pt_byq_%j.out
#SBATCH -e package_2pt_byq_%j.out
# Runs tools/package_2pt_byq.py --cluster delta with the arguments written after the script name (see the header of package_2pt_byq.py), e.g.
#     sbatch /projects/biqz/sliu54/GLUON_ANALYSIS_MANUAL/2pt_production/tools/package_2pt_byq_delta.sh --lattice a06 --ncfg 10
# The log package_2pt_byq_<jobid>.out goes to the folder sbatch is run from. Same resources as delta_package_byq_opt.sh: n_workers = 16 reader
# processes on one GPU share of a gpuA40x4 node; the GPU is not used, it is requested only because the account is a GPU allocation.
set -o pipefail                    # a python failure fails the job (sacct FAILED), as in the production scripts
source ~/env_pyquda.sh
stamp() { while read line; do echo "$(date +%T) $line"; done; }     # clock time in front of every printed line
time (python3 -u /projects/biqz/sliu54/GLUON_ANALYSIS_MANUAL/2pt_production/tools/package_2pt_byq.py --cluster delta "$@" 2>&1 | stamp)
