#!/bin/bash
#SBATCH -A lgt132
#SBATCH -p batch
#SBATCH -J glu_simple
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -n 8
#SBATCH -c 16
#SBATCH --time=02:00:00
set -euo pipefail
umask 077
[[ $(hostname -s) == riker* ]] || { echo "Use Riker" >&2; exit 2; }
mode=${1:-check}
[[ $# != 2 && $# -le 3 && $mode =~ ^(check|submit|run)$ ]] || { echo "Use check or submit [FIRST LAST]"; exit 2; }
if [[ $mode == run ]]; then cd "${SLURM_SUBMIT_DIR:?}"; else cd "$(dirname "$0")"; fi
export GLU_FIRST=${2:-204} GLU_LAST=${3:-498}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONPATH PYTHONHOME
py=$HOME/riker_pack_venv/bin/python
md5sum --quiet -c md5sums.txt
(cd "$HOME/software/GLU/riker/ready/bin" && test -x GLU && sha256sum -c GLU.sha256)
settings=$("$py" -B -c 'import setup_glu_simple as c; print(c.ENSEMBLE, c.STREAM, c.ROOT)')
read -r ensemble GLU_STREAM root <<< "$settings"
export GLU_STREAM
if [[ $mode != run ]]; then
    "$py" -B glu_simple.py check
    [[ $mode == check ]] && exit 0
    mkdir -p "$root/logs"
    echo "Riker | lgt132 | $ensemble stream=$GLU_STREAM $GLU_FIRST..$GLU_LAST step 6 | FACG 1e-14 | 1 node 8x16 CPU | 02:00:00 | $PWD/glu_simple.sh | $(date -u +%FT%TZ)"
    exec sbatch --time=02:00:00 --job-name="glu_simple_$GLU_STREAM" --export=ALL \
        -o "$root/logs/%j.out" -e "$root/logs/%j.err" \
        glu_simple.sh run "$GLU_FIRST" "$GLU_LAST"
fi
run="$root/runs/${SLURM_JOB_ID:?}"
mkdir -p "$root/runs"
mkdir "$run"
cp glu_simple.py setup_glu_simple.py compare_glu_simple.py "$run/"
cd "$run"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OMP_PLACES=cores OMP_PROC_BIND=close OMP_DYNAMIC=FALSE
srun --exact -N1 -n8 -c16 --distribution=block:block --cpu-bind=verbose,cores \
     --kill-on-bad-exit=0 --wait=0 --input=none "$py" -B -u glu_simple.py
echo "BATCH PASS | $ensemble stream=$GLU_STREAM $GLU_FIRST..$GLU_LAST step 6 | $root | $(date -u +%FT%TZ)"
