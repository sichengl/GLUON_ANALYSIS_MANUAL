pair_test_4node_6node_gpuA100x4
Fermilab LQ2, milca04m310_64c192, z direction, one gauge per job

WHAT
    Does the existing a04 pair calculation fit on 4 and 6 LQ2 nodes? Compare peak GPU memory,
    time per source, GPU-seconds per source and the complex correlators from the two runs.
    Run the same cfg and 32 sources on both grids. Default cfg 1002, stream unknownstream.

    Nodes    A100s    MPI grid        Local lattice    Multigrid blocks              Local t
        4       16    [1,1,1,16]      64^3 x 12        [4,4,4,3] and [2,2,2,2]       12 -> 4 -> 2
        6       24    [1,1,1,24]      64^3 x  8        [4,4,4,2] and [2,2,2,2]        8 -> 4 -> 2

    The reference is the Frontier a04 single-cfg pair test (a04m310_4node_32gcd). It uses
    the z production main with 4 t_src (0, 48, 96, 144 for cfg 1002) x 2 x 2 x 2 spatial
    sites (0, 32). Gauge fixing up to 80000 steps, HYP, mass -0.0358, c_SW 1.03144,
    tol 1e-8, mrhs 1, multigrid self-test off, second setup pass on, nt_chunk 2.
    Both smearings [9, 4.5, 0.8] and [3, 3, 0], three gammas and all 2894 entries in the
    seven cases are unchanged. Full proton Dirac indices, forward and backward, tsep 0..41.
    Both runs retain the GPU propagators, 275 sink phases and full local sink FFT as in the
    reference. No host parking or new memory optimizations. The 16-GPU job may run out of memory.

FILES
    2pt_pair_test_a04m310_fermilab.py          Frontier pair test with the local setup import
    setup_2pt_pair_test_a04m310_fermilab.py    one gauge, paths, rank grid and MG blocks
    2pt_pair_test_a04m310_fermilab.sh          Slurm script for either node count
    submit_2pt_pair_test_a04m310_fermilab.sh   check input, then submit the requested jobs
    compare_2pt_pair_test_a04m310_fermilab.py read one job or compare both
    pt2_comm_tools_pair.py                    original pair helper
    coulomb_smearing_boost_direction.py        original spatial smearing module
    md5sums.txt                               checksums for all source files and this README

UPLOAD (Mac)
    cd /Users/mcp3270/Desktop/GLUON_ANALYSIS_MANUAL/2pt_production/fermilab/final_production_fermilab/a04m310_testing
    scp -r pair_test_4node_6node_gpuA100x4 sliu1@lq.fnal.gov:~/

RUN (Fermilab login node)
    cd ~/pair_test_4node_6node_gpuA100x4
    bash submit_2pt_pair_test_a04m310_fermilab.sh check
    bash submit_2pt_pair_test_a04m310_fermilab.sh both

    "check" only runs preflight. "both" repeats preflight, then submits two independent
    jobs, 4 nodes first and 6 nodes second. Save the two Slurm IDs. To run only one grid,
    replace "both" with 4 or 6. Each job requests 04:00:00, gluonp0.lq2_gpu, lq2_gpu,
    normal QoS, 4 GPUs/node, 4 ranks/node and 16 CPU cores/rank. At the requested limits
    the jobs use up to 64 and 96 GPU-hours respectively. If only the first submission
    succeeds, use 6 for the retry. Do not resubmit the successful job.

    The scripts follow the Fermilab a09 environment (gompi/2023a, cuda/12.2.1, the pyquda
    conda environment, /project/gluonp0/sicheng/quda-install and Open MPI mpirun).
    All ranks see four local GPUs. PyQUDA assigns one device per local rank.

GAUGE
    The default filename is l64192f211b700m00316m0158m188.1002.
    The submit script checks these MILC roots in order, with E = l64192f211b700m00316m0158m188.
        /lustre2/gluonp0/sliu1/MILC/E/
        /lustre2/gluonp0/sliu1/MILC/a04m310/E/
        /lustre2/gluonp0/MILC/E/
        /lustre2/gluonp0/MILC/a04m310/E/
    It selects the first readable match with 14,495,514,720 bytes, MILC magic 20103,
    64 x 64 x 64 x 192 and natural site order. With no valid match, it submits nothing.
    It never falls back to a different cfg. For a nonstandard location, export GAUGE_DIR
    as the absolute directory containing the file before running the same commands.
    A04_CFG selects a different gauge on the 1002, 1008, ... grid if needed. The setup
    keeps the usual source shifts. The batch job rechecks file size and readability.
    PyQUDA verifies the data checksum when the ranks read the gauge.

OUTPUT
    ROOT=/lustre2/gluonp0/sliu1/2pt_production/pair_test_4node_6node_gpuA100x4
    Set A04_ROOT to a different absolute shared path before submitting if needed.
    Under ROOT, each job has its own folder named by the Slurm ID.
        logs/a04_pair_4n_JOBID.out and .err   (6n for the other job)
        JOBID/run.json                        cfg, gauge path, grid, MG and node count
        JOBID/run.log                         MPI stdout and stderr, also in the Slurm .out
        JOBID/gpu_mem_HOST.csv                every GPU on each node, sampled every 2 s
        JOBID/output/*_GEVP_sepq_32src_phyp_fb_tsep42/cfg1002/
        JOBID/quda_resource/, cupy_cache/, cuda_cache/ and copies of the run files
    Expect about 9.52 GB per job in 14 final files, and extra space for the parts during
    the merge. A new submission uses a fresh directory and fresh tuning cache.
    The original gauge and production result directories are read-only inputs.

CHECK (replace JOB4 and JOB6 with the printed job IDs)
    TZ=UTC sacct -X -j JOB4,JOB6 --format=JobID,JobName%18,State,ExitCode,Elapsed,Start,End
    source ~/miniforge3/etc/profile.d/conda.sh
    conda activate pyquda
    python3 -B -u compare_2pt_pair_test_a04m310_fermilab.py JOB4 JOB6

    The comparator accepts one job ID to check just that job and also accepts run
    directories or --root DIR. It reads only. Look for COMPLETED, 0:0 and END CFG #1002.
    The comparator checks 32 source timings, 4 saved time slices, the H5 merge, metadata,
    all 5788 groups and both time directions, finite and nonzero data, equality at tsep 0
    and 42 repeated pairs across cases. Timing excludes source 1 from the mean and median.
    Per-file relative L2 and the worst block max|six-four| / max|four| use the 4-node result
    as reference. Exit 0 means PASS. Exit 1 means invalid or incomplete. Exit 2 means
    REVIEW if the worst block exceeds --rtol (default 1e-6). Different grids can affect
    gauge fixing and solver rounding. Inspect the failing block, theta and the solver logs.
    A sampled memory peak can miss short allocations. Missing samples produce a warning.
    If a job fails, inspect its run.log and Slurm .err and check the other job separately.

CHECKED LOCALLY WITHOUT GPUs
    The main has the same Python syntax tree as the Frontier a04 pair test after renaming
    the setup import. Both helper files are byte-identical. All 48 parameters in delta_params
    agree except grid_size and multigrid. The full cfg 1002 source lists and pairs agree.
    Single-rank CPU mock (8^3 x 4, 2 spatial sites, 1 t_src, 3 separations, synthetic solves
    and smearing) compared all 11576 forward/backward datasets against that same reference
    for each setup branch. Maximum absolute difference 0. Momentum labels alias on this
    small lattice. This only checks the calculation and output path through the mock.
    Bash syntax and mocked scheduler/launcher checks covered both sizes, wrong rank counts,
    gauge size and header errors, skipped cfgs, missing merge markers and nonzero MPI exits.
    Full-shape synthetic H5 tests exercised the comparator, including deliberately changed
    data, NaN, an incorrect momentum list, skipped cfgs and an invalid grid.

NOT CHECKED
    Gauge availability at Fermilab, live module and MPI environment, multi-node GPU binding,
    real QUDA convergence, memory, elapsed time and real 4 vs 6 node correlator differences.
