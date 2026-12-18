#!/bin/bash
#SBATCH --account=gluonp0.lq2_gpu
#SBATCH --partition=lq2_gpu
#SBATCH --qos=normal
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --mem=60G
#SBATCH --no-requeue
#SBATCH -J FF_pair_a09_e
#SBATCH --array=0-79
#SBATCH -o ./logs/FF_pair_%A_%a.out
#SBATCH -e ./logs/FF_pair_%A_%a.err

# Gluon operator with the q list of the pair-layout 2pt (173 q): a09m310 streame on fermilab, any boost direction. Runs FF_covshift_pair_a09m310_streame_fermilab.py.
# Submit from this folder:  mkdir -p logs && sbatch --time=06:00:00 --export=ALL,SMEAR=hyp,BOOST_DIRECTION=z FF_covshift_pair_a09m310_streame_fermilab.sh      (first test: --export=ALL,NCFG=1,... --array=0)
# SMEAR hyp or flow and BOOST_DIRECTION x, y or z are both required; the direction is in the output folder and file names.
# README.txt: output size, what is checked, and the comments of the earlier versions of this script (cfgs per task, times, history).

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
SCRIPT=FF_covshift_pair_a09m310_streame_fermilab.py
NCFG=${NCFG:-10}
[ -f "$SCRIPT" ] || { echo "missing $SCRIPT in $SLURM_SUBMIT_DIR"; exit 1; }
if [ -z "$SMEAR" ] || [ -z "$BOOST_DIRECTION" ]; then
    echo "set SMEAR (hyp or flow) and BOOST_DIRECTION (x, y or z):  sbatch --export=ALL,SMEAR=hyp,BOOST_DIRECTION=x FF_covshift_boost_direction_fermilab.sh"
    exit 1
fi
CFG=$((204 + 6 * NCFG * ${SLURM_ARRAY_TASK_ID:-0}))
if [ $CFG -gt 4998 ]; then
    echo "array task $SLURM_ARRAY_TASK_ID: no cfgs for NCFG=$NCFG (first cfg $CFG > 4998)"
    exit 0
fi
N=$(( (4998 - CFG) / 6 + 1 ))
[ $N -le $NCFG ] || N=$NCFG
date; hostname
echo "smear $SMEAR, boost direction $BOOST_DIRECTION, cfgs $CFG .. $((CFG + 6 * (N - 1)))"

# environment (installed once by ~/setup_pyquda_env.sh), as in the Fermilab 2pt job scripts
module purge
module load gompi/2023a cuda/12.2.1
source ~/miniforge3/etc/profile.d/conda.sh
conda activate pyquda
export QUDA_PATH=/project/gluonp0/sicheng/quda-install
export LD_LIBRARY_PATH=$QUDA_PATH/lib:$LD_LIBRARY_PATH
export QUDA_ENABLE_TUNING=1
export QUDA_ENABLE_DEVICE_MEMORY_POOL=0          # QUDA allocates with cudaMalloc and cannot use the blocks cupy keeps cached
nvidia-smi -L

# GPU memory every 10 s, to see the peak (QUDA and cupy together) on the 80 GB A100
nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total --format=csv,noheader -l 10 > "logs/FF_pair_gpu_mem_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.csv" &
MONITOR=$!

# this OpenMPI has no Slurm PMI support: launch with mpirun, not srun. One rank on the one GPU (the python script uses the grid [1,1,1,1])
mpirun -np 1 python3 "$SCRIPT" --config "{\"cfg_n\": $CFG, \"num_cfg\": $N}" --smear $SMEAR --boost_direction $BOOST_DIRECTION
STATUS=$?                                        # exit code of the run, so that sacct shows FAILED instead of COMPLETED when python fails
kill $MONITOR
date
exit $STATUS
