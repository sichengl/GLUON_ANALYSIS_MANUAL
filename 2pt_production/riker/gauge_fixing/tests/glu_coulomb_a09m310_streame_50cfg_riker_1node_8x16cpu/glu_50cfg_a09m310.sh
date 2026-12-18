#!/bin/bash
#SBATCH -A lgt132
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -n 8
#SBATCH --ntasks-per-node=8
#SBATCH -c 16
#SBATCH --time=02:00:00
#SBATCH -J glu50_a09_e

# Run "bash glu_50cfg_a09m310.sh submit" in the uploaded folder on Riker.
set -euo pipefail
umask 077
mode=${1:-check}
if [[ $mode == _batch ]]; then
    cd "${SLURM_SUBMIT_DIR:?}"
else
    cd "$(dirname "$0")"
fi
script=glu_50cfg_a09m310.sh
setup=setup_glu_50cfg_a09m310.py
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset PYTHONPATH PYTHONHOME OMP_PROC_BIND OMP_PLACES GOMP_CPU_AFFINITY KMP_AFFINITY OMP_THREAD_LIMIT
py=${RIKER_PYTHON:-$HOME/riker_pack_venv/bin/python}
[[ -x "$py" ]] || py=$(command -v python3)
"$py" -B -c 'import sys,numpy; sys.exit(sys.version_info < (3,9))' || {
    echo "Need Python 3.9+ with NumPy. Set RIKER_PYTHON to a working Riker interpreter." >&2
    exit 2
}
md5sum --quiet -c md5sums.txt
root=$("$py" -B "$setup" root)
bin="$HOME/software/GLU/riker/ready/bin"

case "$mode" in
    check|submit|retry)
        [[ $(hostname -s) == riker* ]] || { echo "Log into riker.olcf.ornl.gov first." >&2; exit 2; }
        prev=0
        if [[ $mode == retry ]]; then
            [[ $# == 2 && ${2:-} =~ ^[1-9][0-9]*$ ]] || { echo "retry requires the last batch job ID" >&2; exit 2; }
            prev=$2
        elif (( $# > 1 )); then
            echo "Use check, submit or retry JOB_ID" >&2
            exit 2
        fi
        if [[ $mode == check ]]; then
            "$py" -B "$setup" check
            exit 0
        fi
        [[ -z "${SLURM_JOB_ID:-}" ]] || { echo "Use a Riker login shell to submit." >&2; exit 2; }
        cluster=$(scontrol show config | awk '$1=="ClusterName" {print tolower($3)}')
        [[ $cluster == *riker* ]] || { echo "Wrong Slurm cluster: $cluster" >&2; exit 2; }
        pin=$("$py" -B "$setup" pin --previous "$prev")
        [[ $pin =~ ^[a-f0-9]{64}$ ]] || { echo "Cannot pin the 50 MILC headers and GLU" >&2; exit 1; }
        mkdir -p "$root/logs" "$root/runs"
        echo "Riker | lgt132 | milca09m310_32c96 | stream=e 204..498 step 6 (50 cfg) | FACG 1e-14 max_iters=10000 | 1 exclusive node 8x16 CPU | 02:00:00 | $PWD/$script | $(date -u +%FT%TZ)"
        if [[ $mode == retry ]]; then echo "Retry Of: $prev"; fi
        echo "Plan $pin | GLU $bin/GLU"
        echo "Outputs $root/runs/JOB_ID | logs $root/logs/glu50_%j.out and .err"
        exec sbatch --time=02:00:00 --output="$root/logs/glu50_%j.out" --error="$root/logs/glu50_%j.err" \
            "$script" _batch "$pin" "$prev"
        ;;
    _batch)
        [[ $# == 3 && $2 =~ ^[0-9a-f]{64}$ && $3 =~ ^[0-9]+$ ]] || exit 2
        [[ $(hostname -s) == riker* && "${SLURM_JOB_ID:?}" =~ ^[0-9]+$ &&
           "${SLURM_NTASKS:?}" == 8 && "${SLURM_CPUS_PER_TASK:?}" == 16 &&
           "${SLURM_JOB_NUM_NODES:-${SLURM_NNODES:-0}}" == 1 ]] || {
            echo "Expected one Riker node with 8 tasks x 16 cores." >&2
            exit 2
        }
        ;;
    *) echo "Usage: bash $script check | submit | retry JOB_ID" >&2; exit 2 ;;
esac

pin=$2
run=$root/runs/$SLURM_JOB_ID
mkdir "$run"
echo "RUN=$run"
date -u
hostname
cp ./*.py README.txt GLU_PARAMETERS.txt md5sums.txt "$run/"
cp "$0" "$run/$script"
cp "$bin/GLU" "$bin/glu_config.h" "$bin/GLU.sha256" "$run/"
cd "$run"
md5sum --quiet -c md5sums.txt
sha256sum -c GLU.sha256
mkdir tmp
export TMPDIR=$run/tmp
"$py" -B "$setup" stage --pin "$pin" --previous "$3"
echo "Reusing GLU from Home. No compilation."
start=$SECONDS
rc=0
srun -u --exact -N1 -n8 --ntasks-per-node=8 -c16 --distribution=block:block --cpu-bind=verbose,cores \
     --kill-on-bad-exit=0 --wait=0 --input=none "$py" -B -u glu_50cfg_a09m310.py || rc=$?
echo "Workers completed in $((SECONDS-start)) s | srun status $rc"
"$py" -B compare_glu_50cfg_a09m310.py "$run"
date -u
exit "$rc"
