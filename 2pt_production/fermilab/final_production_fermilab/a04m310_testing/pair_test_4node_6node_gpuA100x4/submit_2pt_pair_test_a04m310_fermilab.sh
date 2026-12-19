#!/bin/bash
# From this folder: bash submit_2pt_pair_test_a04m310_fermilab.sh check    (or 4, 6, both)
# Choose one complete MILC gauge BEFORE requesting GPUs. Both jobs use the same file.
set -eo pipefail
cd "$(dirname "$0")"
SUBMIT=2pt_pair_test_a04m310_fermilab.sh
ENSEMBLE=l64192f211b700m00316m0158m188
export A04_CFG=${A04_CFG:-1002}
export A04_ROOT=${A04_ROOT:-/lustre2/gluonp0/sliu1/2pt_production/pair_test_4node_6node_gpuA100x4}
case "${1:-check}" in
    check) NODES="" ;;
    4|6)   NODES="$1" ;;
    both)  NODES="4 6" ;;
    *) echo "Usage: bash $0 [check|4|6|both]" >&2; exit 2 ;;
esac
[[ $# -le 1 && "$A04_CFG" =~ ^[1-9][0-9]*$ && "$A04_CFG" -ge 1002 && $(((A04_CFG-1002)%6)) -eq 0 ]] ||
    { echo "Use one argument and an A04_CFG on the 1002, 1008, ... grid." >&2; exit 2; }
[[ "$A04_ROOT" == /* && "${BOOST_DIRECTION:-z}" == z ]] ||
    { echo "Use an absolute A04_ROOT and boost direction z." >&2; exit 2; }

# The two Fermilab MILC trees used by the a09 scripts, with or without the ensemble subfolder a04m310.
if [ -n "${GAUGE_DIR:-}" ]; then
    DIRS=("$GAUGE_DIR")
else
    DIRS=()
    for ROOT in /lustre2/gluonp0/sliu1/MILC /lustre2/gluonp0/MILC; do
        DIRS+=("$ROOT/$ENSEMBLE" "$ROOT/a04m310/$ENSEMBLE")
    done
fi
md5sum -c md5sums.txt
BYTES=$((64*64*64*192*4*18*4+96))
GAUGE_DIR=""
for D in "${DIRS[@]}"; do
    F="$D/$ENSEMBLE.$A04_CFG"
    if [ -f "$F" ] && [ -r "$F" ]; then
        # MILC single-precision links, header and order used by PyQUDA's readMILCGauge.
        if python3 -B - "$F" "$BYTES" <<'CHECK'
import os, struct, sys
path, expected = sys.argv[1:]
size = os.path.getsize(path)
if size != int(expected):
    sys.exit(f"Wrong size: {path} ({size} bytes, expected {expected})")
with open(path, "rb") as f:
    header = f.read(96)
if len(header) != 96 or header[84:88] != bytes(4) or not any(
        header[:20] == struct.pack(order + "5i", 20103, 64, 64, 64, 192) for order in ("<", ">")):
    sys.exit(f"Invalid MILC header, lattice or order: {path}")
CHECK
        then
            GAUGE_DIR=$(cd "$D" && pwd -P)
            break
        fi
    else
        echo "Missing or unreadable: $F" >&2
    fi
done
[ -n "$GAUGE_DIR" ] || { echo "No complete gauge. Set GAUGE_DIR to the directory containing $ENSEMBLE.$A04_CFG. No submission." >&2; exit 1; }
export GAUGE_DIR
echo "Gauge $GAUGE_DIR/$ENSEMBLE.$A04_CFG ($BYTES bytes)"
echo "Output root $A04_ROOT"
[ -n "$NODES" ] || exit 0
mkdir -p "$A04_ROOT/logs"
for N in $NODES; do
    NAME="a04_pair_${N}n"
    echo "UTC=$(date -u +%FT%TZ) cluster=fermilab ensemble=milca04m310_64c192 stream=unknownstream cfg=$A04_CFG direction=z sources=32 script=$SUBMIT nodes=$N GPUs=$((N*4)) name=$NAME time=04:00:00"
    sbatch --time=04:00:00 --nodes="$N" --ntasks="$((N*4))" --job-name="$NAME" --export=ALL \
        --output="$A04_ROOT/logs/${NAME}_%j.out" --error="$A04_ROOT/logs/${NAME}_%j.err" "$SUBMIT"
done
