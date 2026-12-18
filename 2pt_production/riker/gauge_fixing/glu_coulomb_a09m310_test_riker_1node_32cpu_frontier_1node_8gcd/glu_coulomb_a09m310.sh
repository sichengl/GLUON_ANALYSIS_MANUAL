#!/bin/bash
#SBATCH -A lgt132
#SBATCH -p batch
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --time=02:00:00
#SBATCH -J a09_glu_facg
#SBATCH -o ./logs/glu_coulomb_a09m310_%j.out
#SBATCH -e ./logs/glu_coulomb_a09m310_%j.err

# Run on one shared CPU node. Use submit_a09m310.sh to set absolute log paths.
set -euo pipefail
[[ $(hostname -s) == riker* ]] || { echo "Submit on Riker" >&2; exit 2; }
cd "${SLURM_SUBMIT_DIR:?}"
src=$PWD
unset PYTHONPATH PYTHONHOME
export PYTHONDONTWRITEBYTECODE=1
md5sum --quiet -c md5sums.txt
stream=${1:-e}
cfg=${2:-204}
accuracy=${3:-14}
threads=${SLURM_CPUS_PER_TASK:?}
[[ $SLURM_JOB_ID =~ ^[0-9]+$ && $threads == 32 ]] || exit 2
export OMP_NUM_THREADS=$threads OMP_PLACES=cores OMP_PROC_BIND=close OMP_DYNAMIC=FALSE
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
py=
for candidate in "${RIKER_PYTHON:-}" "/ccs/home/$USER/riker_pack_venv/bin/python" "$(command -v python3 || true)"; do
    if [[ -x "$candidate" ]] && "$candidate" -B -c 'import sys,numpy; sys.exit(sys.version_info < (3,9))' 2>/dev/null; then
        py=$candidate
        break
    fi
done
[[ -n $py ]] || { echo "Need Python >=3.9 and NumPy. Set RIKER_PYTHON to an existing interpreter." >&2; exit 2; }
root=$("$py" -B -c 'from setup_glu_coulomb_a09m310 import ROOT; print(ROOT)')
run="$root/riker/$SLURM_JOB_ID"
mkdir -p "$root/riker"
mkdir "$run"
cp glu_coulomb_a09m310.py setup_glu_coulomb_a09m310.py gauge_checks_a09m310.py \
   build_glu_a09m310.sh md5sums.txt "$run/"
cp "$0" "$run/glu_coulomb_a09m310.sh"
cd "$run"
mkdir tmp
export TMPDIR=$run/tmp
echo "RIKER_RUN=$run"
date -u
hostname
"$py" -B - "$stream" "$cfg" "$accuracy" <<'PY'
import sys, numpy
from setup_glu_coulomb_a09m310 import milc_path, DIMS
from math import prod
path = milc_path(sys.argv[1], int(sys.argv[2]))
if sys.argv[3] not in ("12", "14") or path.stat().st_size != 96 + prod(DIMS)*4*18*4:
    raise SystemExit(f"Check ACCURACY and MILC size: {path}")
print(sys.executable, sys.version.split()[0], numpy.__version__, path, flush=True)
PY

# Compilation and all GLU execution happen on the compute node, offline.
if ! srun -N1 -n1 -c "$threads" --cpu-bind=cores bash "$run/build_glu_a09m310.sh" \
        "$src/vendor" "$run" >build.log 2>&1; then
    tail -50 build.log >&2
    exit 1
fi
srun -N1 -n1 -c "$threads" --cpu-bind=cores --kill-on-bad-exit=1 \
    "$py" -B -u glu_coulomb_a09m310.py --stream "$stream" --cfg "$cfg" --accuracy "$accuracy"
echo "After this job finishes, from the uploaded folder on Frontier:"
echo "bash submit_a09m310.sh frontier $SLURM_JOB_ID"
date -u
