#!/bin/bash
#SBATCH -A lgt132
#SBATCH -p batch
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 02:00:00
#SBATCH -J pack_gluon_helicity
#SBATCH -o ./logs/riker_pack_gluon_helicity_%j.out
#SBATCH -e ./logs/riker_pack_gluon_helicity_%j.out
#The gluon helicity pack (frontier_pack_gluon_helicity.py: the Dirac entries of the forward proton 2pt that the spin trace along the boost needs, stream d,
#directions z and x) on ONE Riker CPU node. The packer is the Frontier file, unchanged, run from its folder on Orion (Riker mounts /lustre/orion), so it
#reads and writes the same Orion folders as on Frontier. It needs numpy and h5py only: the environment of setup_riker_pack_venv.sh
#(riker/a09m310/riker_pack_a09m310_direction_x). The arguments written after the script name go to the packer (see its header).
#If the output folder already has files (finished packs, or .tmp files being written by another run) the pack is not started; FORCE=1 starts it anyway.
#The job ends FAILED if the packer fails. The log, with the clock time in front of every line, is logs/riker_pack_gluon_helicity_<jobid>.out in this folder.
#Submit on Riker from this folder (Slurm needs logs/ to exist before it starts):
#    mkdir -p logs; sbatch riker_pack_gluon_helicity.sh                                        both directions, every finished cfg
#    mkdir -p logs; FORCE=1 sbatch riker_pack_gluon_helicity.sh --direction x --ncfg 5         one direction, the first 5 finished cfgs, also if files are there
#Cost: 0.0078125 x 128 cores = 1 Riker node-hour per hour of this job (lgt132 has 1000).
set -o pipefail                                                   # the exit status of the packer, not of stamp
cd $SLURM_SUBMIT_DIR
PY=/ccs/home/$USER/riker_pack_venv/bin/python                     # made by setup_riker_pack_venv.sh
$PY -c "import numpy, h5py" || { echo "numpy/h5py do not import with $PY: run setup_riker_pack_venv.sh on a Riker login node"; exit 1; }
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1                  # one thread per process (16 reader processes and the main one)
export PYTHONDONTWRITEBYTECODE=1                                 # no __pycache__ in the code folder
ROOT=/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL
PACKER=$ROOT/2pt_production/frontier/final_production_frontier/8gpu/a09m310/frontier_pack_gluon_helicity/frontier_pack_gluon_helicity.py
OUT=$ROOT/2pt_production/packed/a09m310_streamd_gluon_helicity_proton_dirac_entries      # save_dir of the packer
stamp() { while read line; do echo "$(date +%T) $line"; done; }   # clock time in front of every line

date; hostname; $PY --version
n_out=$(ls -A $OUT 2>/dev/null | wc -l)
if [ $n_out -gt 0 ] && [ "${FORCE:-0}" != 1 ]; then
    echo "not started, $n_out files already there (FORCE=1 starts it anyway): $OUT"
    ls -lhA $OUT
    exit 0
fi
$PY -u $PACKER "$@" 2>&1 | stamp
STATUS=$?
echo "$(date +%T) packer exit $STATUS"
echo "$OUT: $(ls $OUT/*.h5 2>/dev/null | wc -l) .h5, $(ls -A $OUT 2>/dev/null | grep -c '\.tmp$') .tmp"
ls -lhA $OUT
date
exit $STATUS
