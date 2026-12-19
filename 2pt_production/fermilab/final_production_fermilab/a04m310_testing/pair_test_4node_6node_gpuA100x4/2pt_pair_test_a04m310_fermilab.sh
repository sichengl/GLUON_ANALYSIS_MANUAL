#!/bin/bash
#SBATCH -A gluonp0.lq2_gpu
#SBATCH -p lq2_gpu
#SBATCH --qos=normal
#SBATCH --time=04:00:00
#SBATCH -N 4
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --no-requeue
#SBATCH -J a04_pair_4n
#SBATCH -o ./logs/%x_%j.out
#SBATCH -e ./logs/%x_%j.err

# One a04m310 cfg on 4 or 6 LQ2 nodes. The submit script selects the gauge and sets -N, -n and log paths.
# Submit from this folder: bash submit_2pt_pair_test_a04m310_fermilab.sh both
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
SCRIPT=2pt_pair_test_a04m310_fermilab.py
SETUP=setup_2pt_pair_test_a04m310_fermilab.py
SUBMIT=2pt_pair_test_a04m310_fermilab.sh
SMEAR=coulomb_smearing_boost_direction.py
COMM=pt2_comm_tools_pair.py

export A04_NODES=${SLURM_JOB_NUM_NODES:-${SLURM_NNODES:?}}
export A04_CFG=${A04_CFG:-1002}
export A04_ROOT=${A04_ROOT:-/lustre2/gluonp0/sliu1/2pt_production/pair_test_4node_6node_gpuA100x4}
export GAUGE_DIR=${GAUGE_DIR:-/lustre2/gluonp0/sliu1/MILC/l64192f211b700m00316m0158m188}
case "$A04_NODES" in 4|6) ;; *) echo "Use 4 or 6 nodes." >&2; exit 2 ;; esac
NRANKS=$((4*A04_NODES))
[[ "${SLURM_NTASKS:?}" == "$NRANKS" && "${BOOST_DIRECTION:-z}" == z ]] ||
    { echo "Expected $NRANKS ranks and boost direction z." >&2; exit 2; }
[[ "$A04_ROOT" == /* && "$GAUGE_DIR" == /* ]] || { echo "Use absolute output and gauge directories." >&2; exit 2; }

# Run on copies of the same input files. No data or tuning files are shared between jobs.
RUNDIR="$A04_ROOT/${SLURM_JOB_ID:?}"
mkdir -p "$A04_ROOT"
mkdir "$RUNDIR"
cp "$SCRIPT" "$SETUP" "$SMEAR" "$COMM" "$RUNDIR/"
cp "$0" "$RUNDIR/$SUBMIT" || cp "$SUBMIT" "$RUNDIR/$SUBMIT"
cd "$RUNDIR"
RUNDIR=$(pwd -P)
date -u
hostname
echo "Job $SLURM_JOB_ID, nodes $A04_NODES, ranks $NRANKS, cfg $A04_CFG, z, run folder $RUNDIR"

# Same environment as the Fermilab a09 pair jobs.
module purge
module load gompi/2023a cuda/12.2.1
source ~/miniforge3/etc/profile.d/conda.sh
conda activate pyquda
export QUDA_PATH=/project/gluonp0/sicheng/quda-install
export LD_LIBRARY_PATH=$QUDA_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PYTHONPATH=$RUNDIR${PYTHONPATH:+:$PYTHONPATH}
export PYTHONDONTWRITEBYTECODE=1
export QUDA_ENABLE_TUNING=1
export QUDA_ENABLE_P2P=3
export QUDA_ENABLE_DEVICE_MEMORY_POOL=0
unset QUDA_ENABLE_MPS
export QUDA_RESOURCE_PATH="$RUNDIR/quda_resource"
export CUPY_CACHE_DIR="$RUNDIR/cupy_cache"
export CUDA_CACHE_PATH="$RUNDIR/cuda_cache"
mkdir -p "$QUDA_RESOURCE_PATH" "$CUPY_CACHE_DIR" "$CUDA_CACHE_PATH" output

# Check the actual path read by the setup and record the parameters for the comparison.
python3 -B - <<'PY'
import json, os
from pathlib import Path
from setup_2pt_pair_test_a04m310_fermilab import cfg_list, delta_params, gauge_file_prefix, gauge_file_bytes, quda_resource_path

cfg = int(cfg_list[0])
gauge = Path(f"{gauge_file_prefix}.{cfg}")
if not gauge.is_file() or not os.access(gauge, os.R_OK) or gauge.stat().st_size != gauge_file_bytes:
    raise SystemExit(f"Missing, unreadable or incomplete MILC gauge: {gauge} (expected {gauge_file_bytes} bytes)")
if cfg < delta_params.cfg_first or (cfg - delta_params.cfg_first) % delta_params.cfg_step:
    raise SystemExit(f"Unexpected cfg {cfg}")
if quda_resource_path != os.environ["QUDA_RESOURCE_PATH"]:
    raise SystemExit("The QUDA cache does not match the setup")
meta = dict(job_id=os.environ["SLURM_JOB_ID"], nodes=int(os.environ["A04_NODES"]), cfg=cfg,
            gauge_file=str(gauge), boost_direction="z", grid=delta_params.grid_size,
            multigrid=delta_params.multigrid, mrhs=delta_params.mrhs, nt_chunk=delta_params.nt_chunk)
print(meta)
Path("run.json").write_text(json.dumps(meta, indent=2) + "\n")
PY

# Use Fermilab's mpirun. Each local rank sees all four GPUs. PyQUDA picks device 0, 1, 2 or 3.
# Local rank 0 samples all four GPUs on its node every two seconds.
mpirun -np "$NRANKS" --map-by ppr:4:node:PE=16 --bind-to core --wdir "$RUNDIR" \
    -x QUDA_ENABLE_P2P -x QUDA_ENABLE_TUNING -x QUDA_ENABLE_DEVICE_MEMORY_POOL -x QUDA_PATH -x LD_LIBRARY_PATH \
    -x A04_NODES -x A04_CFG -x GAUGE_DIR -x QUDA_RESOURCE_PATH -x PYTHONPATH -x CUPY_CACHE_DIR -x CUDA_CACHE_PATH \
    bash -c '
        [ "${OMPI_COMM_WORLD_LOCAL_SIZE:?}" = 4 ] || { echo "Expected four ranks per node" >&2; exit 1; }
        if [ "$OMPI_COMM_WORLD_LOCAL_RANK" = 0 ]; then
            echo "GPU monitor on $(hostname), CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all}"
            nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total --format=csv,noheader,nounits \
                -lms 2000 > "gpu_mem_$(hostname).csv" &
            MONITOR=$!
            trap "kill $MONITOR 2>/dev/null || true" EXIT
        fi
        python3 -u -B -m mpi4py "$1" --icfg 0 --n 1 --boost_direction z
    ' rank "$SCRIPT" 2>&1 | tee run.log
# A skipped cfg can return zero upstream. Require the actual merge and completion markers.
grep -Fq "END CFG #${A04_CFG}:" run.log && grep -Fq "SAVING SECTION:" run.log ||
    { echo "No completed cfg $A04_CFG. See $RUNDIR/run.log" >&2; exit 1; }
date -u
