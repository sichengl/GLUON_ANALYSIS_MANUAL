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

# submit_a09m310.sh overrides -c, --time and --exclusive for the scaling run.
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
mode=${4:-single}
rounds=${5:-1}
[[ $SLURM_JOB_ID =~ ^[0-9]+$ ]] || exit 2
if [[ $mode == scale ]]; then
    [[ $threads == 128 && $rounds =~ ^(1|3)$ ]] || exit 2
else
    [[ $mode == single && $threads == 32 && $rounds == 1 ]] || exit 2
fi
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
   compare_riker_scaling_a09m310.py compare_glu_coulomb_a09m310.py \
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
from setup_glu_coulomb_a09m310 import milc_path, preflight_milc
path = milc_path(sys.argv[1], int(sys.argv[2]))
if sys.argv[3] not in ("12", "14"):
    raise SystemExit("GLU ACCURACY must be 12 or 14")
try:
    size = preflight_milc(path)
except (OSError, ValueError) as exc:
    raise SystemExit(str(exc))
print(sys.executable, sys.version.split()[0], numpy.__version__, path, size, "bytes", flush=True)
PY

# Compilation and all GLU execution happen on the compute node, offline.
if ! srun -N1 -n1 -c "$threads" --cpu-bind=cores bash "$run/build_glu_a09m310.sh" \
        "$src/vendor" "$run" >build.log 2>&1; then
    tail -50 build.log >&2
    exit 1
fi
args=(--stream "$stream" --cfg "$cfg" --accuracy "$accuracy")
if [[ $mode == single ]]; then
    srun -N1 -n1 -c "$threads" --cpu-bind=cores --kill-on-bad-exit=1 \
        "$py" -B -u glu_coulomb_a09m310.py "${args[@]}"
else
    # One node, one build, no simultaneous timed workloads. Keep the 128-core
    # allocation, but let each step request its own exact cpus-per-task.
    unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK SRUN_CPUS_PER_TASK
    unset GOMP_CPU_AFFINITY KMP_AFFINITY OMP_PLACES OMP_PROC_BIND
    export OMP_NUM_THREADS=1
    echo "$rounds" > rounds.txt
    for ((trial=1; trial<=rounds; trial++)); do
        case $trial in
            1) order=(16 32 64 128) ;;
            2) order=(128 64 32 16) ;;
            3) order=(32 128 16 64) ;;
        esac
        for n in "${order[@]}"; do
            out="$run/cpu$n/trial$trial"
            mkdir -p "$out"
            echo "$(date -u +%FT%TZ) START trial=$trial cores=$n $out"
            if srun --exact -N1 -n1 -c "$n" --distribution=block:block --cpu-bind=verbose,cores \
                --time=00:50:00 --chdir="$out" --kill-on-bad-exit=1 \
                "$py" -B -u "$run/glu_coulomb_a09m310.py" "${args[@]}" --scaling-cores "$n" \
                > "$out/step.log" 2>&1; then
                touch "$out/step.ok"
                tail -1 "$out/step.log"
            else
                rc=$?
                echo "FAILED trial=$trial cores=$n srun=$rc; see $out/step.log" >&2
                echo "$rc" > "$out/step.exit"
                tail -8 "$out/step.log" >&2
            fi
        done
    done
    "$py" -B compare_riker_scaling_a09m310.py "$run"
fi
echo "After this job finishes, from the uploaded folder on Frontier:"
echo "bash submit_a09m310.sh frontier $SLURM_JOB_ID"
date -u
