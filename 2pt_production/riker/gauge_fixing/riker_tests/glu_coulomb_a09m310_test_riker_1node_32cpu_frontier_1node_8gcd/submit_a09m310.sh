#!/bin/bash
# Invoke on the login node of the named cluster, never inside a production job.
set -euo pipefail
cd "$(dirname "$0")"
usage() {
    echo "Usage: bash submit_a09m310.sh riker [e|d] [cfg] [14|12]" >&2
    echo "       bash submit_a09m310.sh riker-scale [e|d] [cfg] [14|12] [1|3]" >&2
    echo "       bash submit_a09m310.sh frontier RIKER_JOB_ID [16|32|64|128] [trial]" >&2
    exit 2
}
stage=${1:-}
scale=no
if [[ $stage == riker-scale ]]; then stage=riker; scale=yes; fi
[[ $stage == riker || $stage == frontier ]] || usage
if [[ $stage == riker ]]; then unset PYTHONPATH PYTHONHOME; fi
host=$(hostname -s)
if [[ $host == riker* && $stage != riker || $host == frontier* && $stage != frontier ]]; then
    echo "Wrong cluster for $stage ($host)" >&2
    exit 2
fi
cluster=$(scontrol show config | awk '$1=="ClusterName"{print tolower($3)}')
if [[ $cluster != *"$stage"* ]]; then
    echo "Slurm cluster '$cluster' does not match '$stage'. Log in on $stage.olcf.ornl.gov." >&2
    exit 2
fi
md5sum --quiet -c md5sums.txt
root=$(python3 -B -c 'from setup_glu_coulomb_a09m310 import ROOT; print(ROOT)')
mkdir -p "$root/logs"
if [[ $stage == riker ]]; then
    [[ $# -le 4 || ( $scale == yes && $# == 5 ) ]] || usage
    stream=${2:-e}
    cfg=${3:-204}
    accuracy=${4:-14}
    [[ $cfg =~ ^[1-9][0-9]*$ && $accuracy =~ ^(12|14)$ ]] || usage
    milc=$(python3 -B - "$stream" "$cfg" <<'PY'
import sys
from setup_glu_coulomb_a09m310 import milc_path, preflight_milc
try:
    path = milc_path(sys.argv[1], int(sys.argv[2]))
    size = preflight_milc(path)
except (OSError, ValueError) as exc:
    raise SystemExit(str(exc))
print(f"{path} ({size} bytes)")
PY
)
    script=glu_coulomb_a09m310.sh
    if [[ $scale == yes ]]; then
        rounds=${5:-1}
        [[ $rounds == 1 || $rounds == 3 ]] || usage
        echo "Riker | lgt132 | milca09m310_32c96 | stream=$stream cfg=$cfg | FACG 1e-$accuracy max_iters=10000 | 1 exclusive node 16/32/64/128 cores x $rounds | $PWD/$script | $(date -u +%FT%TZ)"
        echo "Input $milc | logs $root/logs/riker_%j | results $root/riker/JOB_ID/scaling.txt"
        opts=(--exclusive -N1 -n1 -c128 --job-name=a09_glu_scale
              --output="$root/logs/riker_%j.out" --error="$root/logs/riker_%j.err"
              "$script" "$stream" "$cfg" "$accuracy" scale "$rounds")
        if [[ $rounds == 1 ]]; then
            echo "walltime=04:00:00"
            exec sbatch --time=04:00:00 "${opts[@]}"
        else
            echo "walltime=11:00:00"
            exec sbatch --time=11:00:00 "${opts[@]}"
        fi
    fi
    echo "Riker | lgt132 | milca09m310_32c96 | stream=$stream cfg=$cfg | GLU FACG 1e-$accuracy max_iters=10000 | 1 node 32 cores | 02:00:00 | $PWD/$script | $(date -u +%FT%TZ)"
    echo "Input $milc | logs $root/logs/riker_%j | output $root/riker/JOB_ID"
    sbatch --time=02:00:00 --output="$root/logs/riker_%j.out" --error="$root/logs/riker_%j.err" \
        "$script" "$stream" "$cfg" "$accuracy"
else
    [[ $# -ge 2 && $# -le 4 && ${2:-} =~ ^[1-9][0-9]*$ ]] || usage
    riker=$root/riker/$2
    if [[ -f $riker/scaling.json ]]; then
        cores=${3:-32}
        trial=${4:-1}
        [[ $cores =~ ^(16|32|64|128)$ && $trial =~ ^[123]$ ]] || usage
        riker=$riker/cpu$cores/trial$trial
        [[ -f $riker/step.ok ]] || { echo "No successful Slurm step at $riker" >&2; exit 1; }
    elif [[ $# != 2 ]]; then
        echo "Expected a completed scaling run for a core selection" >&2
        exit 2
    fi
    check=$(python3 -B - "$riker" <<'PY'
import json, sys
from pathlib import Path
from setup_glu_coulomb_a09m310 import milc_path, preflight_milc, GLU_COMMIT, ENSEMBLE, DIMS
run = Path(sys.argv[1])
if not (run / "riker.json").is_file():
    raise SystemExit(f"No Riker PASS result yet in {run}. Check the Riker log.")
r = json.loads((run / "riker.json").read_text())
if run.name.startswith("trial"):
    plan = json.loads((run.parents[1] / "scaling.json").read_text())
    if (plan["status"] != "PASS" or run.parent.name != "cpu" + str(r["threads"]) or
            not 1 <= int(run.name[5:]) <= plan["rounds"]):
        raise SystemExit("Scaling run incomplete or wrong core count. See scaling.txt.")
m = milc_path(r["stream"], r["cfg"])
try:
    size = preflight_milc(m)
except (OSError, ValueError) as exc:
    raise SystemExit(str(exc))
f = run / "fixed.nersc"
if (r["status"] != "PASS" or r["ensemble"] != ENSEMBLE or tuple(r["dims"]) != DIMS or
        r["glu_commit"] != GLU_COMMIT or Path(r["fixed"]) != f or Path(r["milc"]) != m or
        not f.is_file() or f.stat().st_size != r["nbytes"] or size != r["original"]["nbytes"]):
    raise SystemExit("Riker run or source files did not pass preflight")
print("stream={stream} cfg={cfg} GLU=1e-{accuracy} cores={threads}".format(**r))
PY
)
    script=frontier_ovr_a09m310.sh
    echo "Frontier | lgt132 | milca09m310_32c96 | $check Riker=$2 | QUDA OVR 80000 1e-12 | 1 node 8 GCDs | 00:30:00 | $PWD/$script | $(date -u +%FT%TZ)"
    echo "Input $riker | logs $root/logs/frontier_%j | output $root/frontier/JOB_ID"
    sbatch --time=00:30:00 --output="$root/logs/frontier_%j.out" --error="$root/logs/frontier_%j.err" \
        "$script" "$riker"
fi
