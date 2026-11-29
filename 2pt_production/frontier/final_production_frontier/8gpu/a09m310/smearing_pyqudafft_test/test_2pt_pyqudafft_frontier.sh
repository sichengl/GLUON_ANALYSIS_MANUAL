#!/bin/bash
#SBATCH -A lgt132
#SBATCH -p batch
#SBATCH -t 02:00:00
#SBATCH -N 1
#SBATCH -J pt2_smeartest
#SBATCH -o ./logs/pt2_smeartest_%j.out
#SBATCH -e ./logs/pt2_smeartest_%j.err

# TEST on Frontier: does the PyQUDA FFT smearing (2pt_production/tools/coulomb_smearing_pyqudafft.py) give the same 2pt as the production smearing?
# Frontier copy of delta/final_decision_for_production_delta/a09m310/smearing_pyqudafft_test/test_2pt_pyqudafft.sh (the same test: 5 cfgs, 24 sources,
# both smearings), with the Frontier production files and the Frontier lines of 8gpu/a09m310/frontier_stream_d_directionxyz/test_2pt_same_as_production.sh.
# Runs the Frontier direction-x production script (../frontier_2pt_production_a09m310_stream_e_direction_x) with --boost_direction x on 5 cfgs,
# cfg_list[413] .. cfg_list[417] = cfgs 2682 .. 2706, with 24 sources per cfg (3 t_src x 2 x 2 x 2) instead of 3072, once with each smearing:
#     SMEARING=production sbatch test_2pt_pyqudafft_frontier.sh       the production smearing (the reference)
#     SMEARING=pyqudafft sbatch test_2pt_pyqudafft_frontier.sh        the PyQUDA FFT smearing
# compare_2pt_pyqudafft_with_production_frontier.py then compares the two outputs. Both run on the production grid [1, 1, 1, 8] with the production
# QUDA tuning cache, so the same kernels run in both: expected IDENTICAL. GRID=2,2,2,1 (x, y and z split, own tuning cache) only works with pyqudafft.
# Only the COPIES in the run folder are changed, never the production files:
#   - pyqudafft: the main script copy imports coulomb_smearing_pyqudafft instead of coulomb_smearing_boost_direction (and gets the name ..._pyqudafft.py);
#   - the setup copy writes to TEST_DIR and has the 24-source grid (t_base, x_base, y_base, z_base); with GRID also another grid_size and tuning cache.
# Time: the 2 h Frontier limit for one node. Production about 18 s per source, so 5 cfgs x 24 sources take about an hour; PyQUDA's FFT goes through
# host memory and MPI, so a source takes longer: a job stopped at the limit continues from the saved t_src when submitted again (same command).
# Slurm opens the -o/-e files before this script starts: run "mkdir -p logs" in the submit directory before the first sbatch.
cd $SLURM_SUBMIT_DIR
mkdir -p logs
PROD=../frontier_2pt_production_a09m310_stream_e_direction_x      # the production folder: its files are only read and copied
SCRIPT=2pt_coulomb_boosted_sepq_3072srcs_frontier_final_8gcd_a09m310_streame.py
SETUP=sepq_2pt_setup_frontier_final_8gcd_a09m310_streame.py
SUBMIT=test_2pt_pyqudafft_frontier.sh             # name of this file, used for its copy in the run folder
COMM=../../../../../tools/pt2_comm_tools.py       # the shared TwoPtParams class, imported by the setup (only copy, in 2pt_production/tools)
SMEARING=${SMEARING:-pyqudafft}                # production or pyqudafft
if [ "$SMEARING" = production ]; then
    SMEAR=$PROD/coulomb_smearing_boost_direction.py                 # the production smearing
    TEST_SCRIPT=$SCRIPT                                             # the main script copy is not changed
elif [ "$SMEARING" = pyqudafft ]; then
    SMEAR=../../../../../tools/coulomb_smearing_pyqudafft.py        # the PyQUDA FFT smearing (2pt_production/tools)
    TEST_SCRIPT=2pt_coulomb_boosted_sepq_3072srcs_frontier_final_8gcd_a09m310_streame_pyqudafft.py      # the changed copy in the run folder gets its own name
else
    echo "SMEARING=$SMEARING refused: production or pyqudafft"; exit 1
fi
ICFG=${ICFG:-413}                              # position in cfg_list of the first cfg (413 = cfg 2682); the job measures 5 cfgs from there
BOOST_DIRECTION=x                              # the x production code
GRID=${GRID:-1,1,1,8}                          # process grid x,y,z,t over the 8 GCDs
IFS=, read GX GY GZ GT <<< "$GRID"
[ $((GX * GY * GZ * GT)) -eq 8 ] || { echo "GRID=$GRID refused: the product must be 8 (one node, 8 GCDs)"; exit 1; }
[ "$SMEARING" = pyqudafft ] || [ "$GRID" = "1,1,1,8" ] || { echo "GRID=$GRID refused: the production smearing needs the grid [1, 1, 1, 8] here"; exit 1; }
TEST_DIR=/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/test_smearing_pyqudafft/grid${GX}${GY}${GZ}${GT}_${SMEARING}      # output of the test

# fail fast if a file the script imports is missing
for f in "$PROD/$SCRIPT" "$PROD/$SETUP" "$SMEAR" "$COMM"; do
    [ -f "$f" ] || { echo "missing $f in $SLURM_SUBMIT_DIR"; exit 1; }
done

# run folder: copies of exactly what runs (python imports these copies), this sbatch script, links to the two log files
RUNDIR=$SLURM_SUBMIT_DIR/runs/test_smearing_grid${GX}${GY}${GZ}${GT}_${SMEARING}_${SLURM_JOB_ID}
mkdir -p "$RUNDIR" || exit 1
cp "$PROD/$SETUP" "$SMEAR" "$COMM" "$RUNDIR"/ || exit 1
cp "$PROD/$SCRIPT" "$RUNDIR/$TEST_SCRIPT" || exit 1
cp "$0" "$RUNDIR/$SUBMIT" || cp "$SUBMIT" "$RUNDIR/$SUBMIT"      # $0 is the copy of this script that Slurm is running
ln -s "$SLURM_SUBMIT_DIR/logs/pt2_smeartest_${SLURM_JOB_ID}.out" "$SLURM_SUBMIT_DIR/logs/pt2_smeartest_${SLURM_JOB_ID}.err" "$RUNDIR"/

# THE CHANGES FROM THE PRODUCTION, in the run-folder copies only
if [ "$SMEARING" = pyqudafft ]; then
    sed -i "s|^from coulomb_smearing_boost_direction import |from coulomb_smearing_pyqudafft import |" "$RUNDIR/$TEST_SCRIPT"
    grep -q "^from coulomb_smearing_pyqudafft import " "$RUNDIR/$TEST_SCRIPT" || { echo "the smearing import was not replaced in $RUNDIR/$TEST_SCRIPT"; exit 1; }
fi
sed -i "s|^current_dir = .*|current_dir = \"$TEST_DIR\"|" "$RUNDIR/$SETUP"
grep -q "^current_dir = \"$TEST_DIR\"" "$RUNDIR/$SETUP" || { echo "current_dir was not replaced in $RUNDIR/$SETUP"; exit 1; }
sed -i "s|^delta_params.t_base = np.arange(0, delta_params.GLt, 4) .*|delta_params.t_base = np.arange(0, delta_params.GLt, 32)     # TEST: 3 t_src|" "$RUNDIR/$SETUP"
sed -i "s|^delta_params.x_base = np.arange(0, delta_params.GLs, 8) .*|delta_params.x_base = np.arange(0, delta_params.GLs, 16)     # TEST: 2 x|" "$RUNDIR/$SETUP"
sed -i "s|^delta_params.y_base = np.arange(0, delta_params.GLs, 8) .*|delta_params.y_base = np.arange(0, delta_params.GLs, 16)     # TEST: 2 y|" "$RUNDIR/$SETUP"
sed -i "s|^delta_params.z_base = np.arange(0, delta_params.GLs, 4) .*|delta_params.z_base = np.arange(0, delta_params.GLs, 16)     # TEST: 2 z: 3 x 2 x 2 x 2 = 24 sources|" "$RUNDIR/$SETUP"
[ $(grep -c "^delta_params.[txyz]_base = .*# TEST: " "$RUNDIR/$SETUP") -eq 4 ] || { echo "the source grid was not replaced in $RUNDIR/$SETUP"; exit 1; }
if [ "$GRID" != "1,1,1,8" ]; then
    sed -i "s|^delta_params.grid_size = \[1, 1, 1, 8\]|delta_params.grid_size = [$GX, $GY, $GZ, $GT]|" "$RUNDIR/$SETUP"
    grep -q "^delta_params.grid_size = \[$GX, $GY, $GZ, $GT\]" "$RUNDIR/$SETUP" || { echo "grid_size was not replaced in $RUNDIR/$SETUP"; exit 1; }
    sed -i "s|^quda_resource_path = .*|quda_resource_path = \"/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/.cache/quda_test_pyqudafft_grid${GX}${GY}${GZ}${GT}\"|" "$RUNDIR/$SETUP"      # another grid tunes other kernels: keep the production cache unchanged
    grep -q "^quda_resource_path = \"/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/.cache/quda_test_pyqudafft_grid" "$RUNDIR/$SETUP" || { echo "quda_resource_path was not replaced in $RUNDIR/$SETUP"; exit 1; }
fi
echo "main script of this test compared with the production one:"; diff "$PROD/$SCRIPT" "$RUNDIR/$TEST_SCRIPT"
echo "setup of this test compared with the production one:"; diff "$PROD/$SETUP" "$RUNDIR/$SETUP"
date; hostname

# environment (Sergey's PyQUDA build)
. /ccs/home/syritsyn/build/frontier/pyquda-2025/env.sh

# QUDA: on grid [1, 1, 1, 8] the tuning cache of the production (quda_resource_path of the setup), so that both smearings run the same tuned kernels
TUNE_DIR=$(cd "$RUNDIR" && python3 -c "from ${SETUP%.py} import quda_resource_path; print(quda_resource_path)")
[ -n "$TUNE_DIR" ] || { echo "could not read quda_resource_path from $SETUP"; exit 1; }
export QUDA_ENABLE_TUNING=1
export QUDA_PROFILE_OUTPUT_BASE=${TUNE_DIR}/profile_
export QUDA_ENABLE_P2P=0                  # must stay 0 on Frontier: ROCm IPC gives silent halo errors
export QUDA_ENABLE_MPS=1                  # one GCD visible per rank: PyQUDA then uses device 0 on every rank
export QUDA_ENABLE_DEVICE_MEMORY_POOL=0
export PYTHONPATH=$RUNDIR:$PYTHONPATH:/ccs/home/sicheng/packages      # the run folder first, so python imports the copies
export CUPY_CACHE_DIR=/lustre/orion/lgt132/scratch/sicheng/cupy_cache/${SLURM_JOB_ID}
export TMPDIR=/lustre/orion/lgt132/scratch/sicheng/tmp/${SLURM_JOB_ID}
mkdir -p $TUNE_DIR $CUPY_CACHE_DIR $TMPDIR
export LD_PRELOAD=/opt/cray/pe/mpich/8.1.31/gtl/lib/libmpi_gtl_hsa.so   # GPU transport layer for Cray MPICH GPU support; harmless with GDR off (GDR hangs intermittently on this build, keep it off)

cd "$RUNDIR" || exit 1
# fail fast if the gauge file is not there (the setup builds the name from gauge_file_prefix and cfg_list)
GAUGE=$(python3 -c "from ${SETUP%.py} import cfg_list, gauge_file_prefix; print(f'{gauge_file_prefix}.{cfg_list[$ICFG]}')")
[ -f "$GAUGE" ] || { echo "missing gauge file $GAUGE"; exit 1; }
echo "test: smearing $SMEARING, first cfg index $ICFG, gauge file $GAUGE, boost direction $BOOST_DIRECTION, grid $GRID, output in $TEST_DIR"
python3 -c "from ${SETUP%.py} import delta_params, quda_resource_path; print('solver tol', delta_params.tol, ' grid', delta_params.grid_size, ' multigrid', delta_params.multigrid, ' QUDA cache', quda_resource_path, ' sources per cfg', len(delta_params.t_base) * len(delta_params.x_base) * len(delta_params.y_base) * len(delta_params.z_base))"
# pyqudafft: fail fast if this PyQUDA has no distributed FFT or no field shift: read the files without importing them (no MPI outside srun)
if [ "$SMEARING" = pyqudafft ]; then
python3 -c "
import importlib.util, pathlib
fft_file = pathlib.Path(importlib.util.find_spec('pyquda_utils').origin).parent / 'fft.py'
field_file = pathlib.Path(importlib.util.find_spec('pyquda_comm').origin).parent / 'field.py'
fft_lines = [l for l in fft_file.read_text().splitlines() if l.startswith(('def fft(', 'def ifft('))] if fft_file.exists() else []
shift_lines = [l.strip() for l in field_file.read_text().splitlines() if l.strip().startswith(('def shift(', 'def location('))] if field_file.exists() else []
print(fft_file, fft_lines); print(field_file, shift_lines)
raise SystemExit(0 if len(fft_lines) == 2 and any('shift' in l for l in shift_lines) and any('location' in l for l in shift_lines) else 'this PyQUDA has no pyquda_utils.fft fft/ifft, no field shift or no field location')
" || exit 1
fi

# GPU memory of the 8 GCDs every 2 s, to see the peak (QUDA and cupy together), as on Delta with nvidia-smi
( while true; do rocm-smi --showmeminfo vram --csv 2>/dev/null | awk -F, '/^card/ {print $1 "," $NF}'; sleep 2; done ) > "$RUNDIR/gpu_mem.csv" &
MONITOR=$!

# one run of 8 ranks: each rank gets 7 cores (one L3 region) and the GCD closest to them (Slurm sets ROCR_VISIBLE_DEVICES per rank).
# verbose: Slurm writes each rank's GCD and cores into the job's .err log. -m mpi4py: an exception on any rank aborts all ranks
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES                          # the GCD of each rank comes from Slurm only (ROCR_VISIBLE_DEVICES)
srun -u -N 1 -n 8 -c 7 --gpus-per-task=1 --gpu-bind=verbose,closest --cpu-bind=verbose --kill-on-bad-exit=1 \
    python3 -m mpi4py "$TEST_SCRIPT" --icfg $ICFG --n 5 --boost_direction $BOOST_DIRECTION
STATUS=$?                                 # exit code of the run, so that sacct shows FAILED instead of COMPLETED when python fails
kill $MONITOR
date
exit $STATUS
