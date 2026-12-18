#!/bin/bash
# Invoke on the login node of the named cluster, never inside a production job.
set -euo pipefail
cd "$(dirname "$0")"
usage() {
    echo "Usage: bash submit_a09m310.sh riker [e|d] [cfg] [14|12]" >&2
    echo "       bash submit_a09m310.sh frontier RIKER_JOB_ID" >&2
    exit 2
}
stage=${1:-}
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
    [[ $# -le 4 ]] || usage
    stream=${2:-e}
    cfg=${3:-204}
    accuracy=${4:-14}
    [[ $cfg =~ ^[1-9][0-9]*$ && $accuracy =~ ^(12|14)$ ]] || usage
    milc=$(python3 -B -c 'import sys; from setup_glu_coulomb_a09m310 import milc_path; print(milc_path(sys.argv[1],int(sys.argv[2])))' "$stream" "$cfg")
    [[ -r $milc && $(stat -c '%s' "$milc") == 905969760 ]] || { echo "Missing or incomplete $milc" >&2; exit 1; }
    script=glu_coulomb_a09m310.sh
    echo "Riker | lgt132 | milca09m310_32c96 | stream=$stream cfg=$cfg | GLU FACG 1e-$accuracy max_iters=10000 | 1 node 32 cores | 02:00:00 | $PWD/$script | $(date -u +%FT%TZ)"
    echo "Input $milc | logs $root/logs/riker_%j | output $root/riker/JOB_ID"
    sbatch --time=02:00:00 --output="$root/logs/riker_%j.out" --error="$root/logs/riker_%j.err" \
        "$script" "$stream" "$cfg" "$accuracy"
else
    [[ $# == 2 && ${2:-} =~ ^[1-9][0-9]*$ ]] || usage
    riker=$root/riker/$2
    check=$(python3 -B - "$riker" <<'PY'
import json, sys
from pathlib import Path
from setup_glu_coulomb_a09m310 import milc_path, GLU_COMMIT, ENSEMBLE, DIMS
run = Path(sys.argv[1])
if not (run / "riker.json").is_file():
    raise SystemExit(f"No Riker PASS result yet in {run}. Check the Riker log.")
r = json.loads((run / "riker.json").read_text())
m = milc_path(r["stream"], r["cfg"])
f = run / "fixed.nersc"
if (r["status"] != "PASS" or r["ensemble"] != ENSEMBLE or tuple(r["dims"]) != DIMS or
        r["glu_commit"] != GLU_COMMIT or Path(r["fixed"]) != f or Path(r["milc"]) != m or
        not f.is_file() or f.stat().st_size != r["nbytes"] or not m.is_file() or
        m.stat().st_size != r["original"]["nbytes"]):
    raise SystemExit("Riker run or source files did not pass preflight")
print("stream={stream} cfg={cfg} GLU=1e-{accuracy}".format(**r))
PY
)
    script=frontier_ovr_a09m310.sh
    echo "Frontier | lgt132 | milca09m310_32c96 | $check Riker=$2 | QUDA OVR 80000 1e-12 | 1 node 8 GCDs | 00:30:00 | $PWD/$script | $(date -u +%FT%TZ)"
    echo "Input $riker | logs $root/logs/frontier_%j | output $root/frontier/JOB_ID"
    sbatch --time=00:30:00 --output="$root/logs/frontier_%j.out" --error="$root/logs/frontier_%j.err" \
        "$script" "$riker"
fi
