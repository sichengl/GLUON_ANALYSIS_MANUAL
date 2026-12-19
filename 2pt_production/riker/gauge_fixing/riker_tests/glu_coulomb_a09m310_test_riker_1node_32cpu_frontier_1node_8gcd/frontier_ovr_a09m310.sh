#!/bin/bash
#SBATCH -A lgt132
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --time=00:30:00
#SBATCH -J a09_glu_ovr
#SBATCH -o ./logs/frontier_ovr_a09m310_%j.out
#SBATCH -e ./logs/frontier_ovr_a09m310_%j.err

# Run from the uploaded folder on Frontier after the Riker run has passed.
set -eo pipefail
if [[ $# != 1 || $1 != /* || ! -s "$1/riker.json" || ! -s "$1/fixed.nersc" ]]; then
    echo "Expected one absolute Riker run directory with riker.json and fixed.nersc" >&2
    exit 2
fi
RIKER_RUN=$1
cd "${SLURM_SUBMIT_DIR:?}"
md5sum --quiet -c md5sums.txt
export PYTHONDONTWRITEBYTECODE=1
. /ccs/home/syritsyn/build/frontier/pyquda-2025/env.sh
set -euo pipefail
unset PYTHONOPTIMIZE QUDA_RESOURCE_PATH HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES
ROOT=$(python3 -B -c 'from setup_glu_coulomb_a09m310 import ROOT; print(ROOT)')
[[ "$ROOT" == /* && "$SLURM_JOB_ID" =~ ^[0-9]+$ ]] || exit 2
FRONTIER_RUN="$ROOT/frontier/$SLURM_JOB_ID"
mkdir -p "$ROOT/frontier"
mkdir "$FRONTIER_RUN"
cp frontier_ovr_a09m310.py setup_glu_coulomb_a09m310.py compare_glu_coulomb_a09m310.py md5sums.txt "$FRONTIER_RUN/"
cp "$0" "$FRONTIER_RUN/frontier_ovr_a09m310.sh"
cd "$FRONTIER_RUN"
date -u
hostname
echo "RIKER_RUN=$RIKER_RUN"
echo "FRONTIER_RUN=$FRONTIER_RUN"

# Same PyQUDA and per-rank GPU binding as the Frontier a09 single-node test.
# Avoid the production tuning cache. ROCm IPC must stay disabled on this build.
export PYTHONPATH="$FRONTIER_RUN:${PYTHONPATH:-}:/ccs/home/sicheng/packages"
export QUDA_ENABLE_TUNING=1 QUDA_ENABLE_P2P=0 QUDA_ENABLE_MPS=1 QUDA_ENABLE_DEVICE_MEMORY_POOL=0
export QUDA_PROFILE_OUTPUT_BASE="$FRONTIER_RUN/quda/profile_"
export CUPY_CACHE_DIR="$FRONTIER_RUN/cupy" TMPDIR="$FRONTIER_RUN/tmp"
mkdir quda "$CUPY_CACHE_DIR" "$TMPDIR"
export LD_PRELOAD=/opt/cray/pe/mpich/8.1.31/gtl/lib/libmpi_gtl_hsa.so

# A failing srun terminates the job with its own status before comparison.
srun -u -N 1 -n 8 -c 7 --gpus-per-task=1 --gpu-bind=verbose,closest --cpu-bind=verbose --kill-on-bad-exit=1 \
    python3 -B -u -m mpi4py frontier_ovr_a09m310.py "$RIKER_RUN"
python3 -B compare_glu_coulomb_a09m310.py "$RIKER_RUN" "$FRONTIER_RUN"
date -u
