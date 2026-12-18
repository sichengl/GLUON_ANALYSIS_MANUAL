solver_grid2226_test_12node_gpuA100x4: Delta a04m310, cfg 1002, direction z, 48 A100s.

WHAT
    Start from delta/final_decision_for_production_delta/a04m310/delta_2pt_production_a04m310_unknownstream_direction_z.
    Run three separate srun steps on the SAME 12 gpuA100x4 nodes in one Slurm array task.

    t48      [1,1,1,48]   production mapping, t fastest, local 64 x 64 x 64 x 4
    split    [2,2,2,6]    production mapping, t fastest, local 32 x 32 x 32 x 32
    xfast    [2,2,2,6]    x fastest, local 32 x 32 x 32 x 32, x and y neighbours on the same node

    t48 reads the MILC file, fixes Coulomb gauge (up to 80000 steps, theta <= 2e-6) and does one HYP step.
    Before dirac.loadGauge, t48 saves the complex128 links as hyp.npy. It then solves on those links.
    split and xfast each read hyp.npy and verify the same 384 physical tiles by SHA256 before loading them.
    One multigrid setup per step. Each step has its own process group and QUDA tuning directory.
    There is only one gauge fixing and one HYP step for all three runs.

    The production values are unchanged: m = -0.0358, c_SW = 1.03144, mrhs = 1, tol = 1e-8, maxiter = 1000,
    blocks [[4,4,4,2],[2,2,2,1]], no second setup pass, no nu_post change, no cache switch.
    The production t/x/y/z arrays, make_sources, momentum phases and propagator allocations stay in place.
    Select nine positions from those loops, all in the 32-source m_eff test. The origin is the warmup.
    Time the two production INVERT sections: -k and +k together, then zero once. No work between -k and +k.
    Each step checks 324 single-column solves (9 x 36), with 288 in the timing sample.
    This is a solver test. It stops before sink smearing, contractions and writing 2pt HDF5 files.

FILES (md5, first 8 characters)
    38924414  2pt_solver_grid2226_test_a04m310_delta.py        from production main af562300
    3d556a87  setup_2pt_solver_grid2226_test_a04m310_delta.py  from production setup b904ba46
    5af57bc5  2pt_solver_grid2226_test_a04m310_delta.sh        from production job 1b975aa0
    64db0fb5  coulomb_smearing_myownfft.py                     tools copy for spatially split sources
    830382e3  pt2_comm_tools_Equal_energy_perp_q.py             exact production copy, including TwoPtParams
    e2864340  compare_2pt_solver_grid2226_with_t48.py          residual, position, timing and probe checks
              README.txt                                      this file
              md5sums.txt                                     check the seven files above

UPLOAD (Mac, from 2pt_production/production_speedup_test)
    scp -r solver_grid2226_test_12node_gpuA100x4 sliu54@login.delta.ncsa.illinois.edu:/projects/biqz/sliu54/GLUON_ANALYSIS_MANUAL/2pt_production/production_speedup_test/

RUN (from this folder, Delta)
    The job uses ~/env_pyquda.sh and the original MILC gauge
    /work/hdd/biqz/MILC/l64192f211b700m00316m0158m188/l64192f211b700m00316m0158m188.1002
    All test output, Slurm logs, gauge scratch and private caches go under $TESTDIR on /work/hdd.
    The uploaded folder is only used for reading the scripts. Check for at least 30 GiB of available
    quota. The 27 GiB $TESTDIR/runs/<jobid>_0/hyp.npy is removed on exit. A hard kill can leave it behind.
    Submit only once. The three grids run in sequence, with no WITH_XFAST setting required.

    md5sum -c md5sums.txt
    TESTDIR="/work/hdd/biqz/$USER/2pt_production/production_speedup_test/solver_grid2226_test_12node_gpuA100x4"
    mkdir -p "$TESTDIR/logs"
    echo "Delta | milca04m310_64c192 | unknownstream | cfg1002 | z | 9src/grid | t48+split+xfast | 12x4 A100 | 02:00:00 | $PWD/2pt_solver_grid2226_test_a04m310_delta.sh | $(date -u)"
    BOOST_DIRECTION=z sbatch --time=02:00:00 --array=0 --exclude=gpua068,gpua084 2pt_solver_grid2226_test_a04m310_delta.sh

    Budget estimate from earlier jobs: 55-72 GPU h. Maximum: 12 nodes x 4 GPUs x 2 h = 96 GPU h.

READ AFTER THE JOB
    Check $TESTDIR/logs/solver_grid2226_test_a04m310_delta_direction_z_<jobid>_0.out and .err for Slurm status and step order.
    $TESTDIR/runs/<jobid>_0/ contains copies of the code, per-grid logs, caches, timing records, probe arrays and GPU memory samples.
    summary_split.txt is available after split. summary.txt compares both split and xfast with t48.
    To repeat the comparison from this folder, replace <jobid> with the array parent ID:

    source ~/env_pyquda.sh
    TESTDIR="/work/hdd/biqz/$USER/2pt_production/production_speedup_test/solver_grid2226_test_12node_gpuA100x4"
    python -B compare_2pt_solver_grid2226_with_t48.py "$TESTDIR/runs/<jobid>_0"

    Add --split-only if xfast did not finish. Check max_true <= 1e-8 and late_tune_saves.
    Each INVERT spans all ranks, with a barrier before timing and a device sync and MPI maximum at the end.
    RESULT uses the median time per source after warmup. A ratio >1 means faster than t48.
    The probe guard compares all spin/color entries at three sites per propagator with a peak-relative limit of 1e-5.
    Check the per-position spread, iteration count and time per iteration before interpreting a speedup.
    This test does not measure full production throughput or certify the final correlators.

CHECKED WITHOUT A GPU
    Compared the production setup and source/solve blocks. The only delta_params change for split and xfast is grid_size.
    Verified 24 + 12 GCR records per position in the original job 24715815 log for cfg 1002.
    In an isolated copy, a stubbed Slurm/PyQUDA run executed the script and three main programs, one gauge fixing, one HYP
    and three MG setups. The comparison rejected a bad residual, a missing timing, mismatched job, grid or gauge, and a
    broken warmup flag.

NOT CHECKED
    Real Delta performance and memory, parallel gauge I/O and convergence on the new grids.
