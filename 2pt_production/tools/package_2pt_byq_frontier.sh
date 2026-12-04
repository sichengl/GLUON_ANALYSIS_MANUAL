#!/bin/bash
#SBATCH -A lgt132
#SBATCH -p batch
#SBATCH -t 02:00:00
#SBATCH -N 1
#SBATCH -J pack_2pt_byq
#SBATCH -o package_2pt_byq_%j.out
#SBATCH -e package_2pt_byq_%j.out
# Runs tools/package_2pt_byq.py --cluster frontier with the arguments written after the script name (see the header of package_2pt_byq.py), e.g.
#     sbatch /lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/tools/package_2pt_byq_frontier.sh --lattice a09 --stream d
# The log package_2pt_byq_<jobid>.out goes to the folder sbatch is run from. Same resources as frontier_package_byq_opt.sh: one Frontier node,
# n_workers = 16 reader processes; the GPUs are not used.
set -o pipefail                    # a python failure fails the job (sacct FAILED), as in the production scripts
. /ccs/home/syritsyn/build/frontier/pyquda-2025/env.sh
stamp() { while read line; do echo "$(date +%T) $line"; done; }     # clock time in front of every printed line
time (python3 -u /lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/tools/package_2pt_byq.py --cluster frontier "$@" 2>&1 | stamp)
