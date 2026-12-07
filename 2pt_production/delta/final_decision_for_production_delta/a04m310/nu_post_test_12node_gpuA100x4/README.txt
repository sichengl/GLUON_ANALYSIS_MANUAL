a04m310 on 12 Delta gpuA100x4 nodes: nu_post [8, 4, 8] on top of the second multigrid setup pass and the cache switch (written 2026-12-06).
No earlier file is changed.

WHY
On a06 (1 Frontier node, cfg 1002) 4 smoothing sweeps on the middle multigrid level instead of 8 cut the time of a column solve by 12.6 % with
the same 2pt (job 6092745 against 6092744). a04 has never run with it. Its middle level has 16 x 16 x 16 x 2 sites per GPU and blocks of
4 x 4 x 4 x 2 fine sites, a weaker reduction than on a06, so the middle level should carry at least as large a share of the solver time.
All a04 timings are at the test mass m = -0.022; the tuned mass will be lighter and every setting slower, but the comparison between settings
should carry over.

THE REFERENCE (not run again)
The a04 second pass + cache switch test (../second_pass_cache_switch_test_12node_gpuA100x4, job 25015858): the production code with a second
pass of the multigrid setup and the cache switch, cfg 1002, 24 sources, 80000 gauge-fixing steps, m -0.022, c_SW 1.03144. On 2026-12-06 that
job was still waiting in the queue. Both jobs can wait together; the comparison needs both. If 25015858 fails at the second setup pass (QUDA
"Solver appears to have diverged"), this job fails in the same place, about 50 minutes in: cancel it if it has not started.

WHAT RUNS (every changed line is marked NU POST TEST)
    main    the reference's main plus three lines after make_dirac_nocheck (4 smoothing sweeps on the middle level instead of 8; the fine grid
            keeps 8; the lines of the a06 job 6092745) and one log line with the multigrid values. No extra GPU memory.
    setup   the reference's setup with the names, the output folder and the tuning cache changed.
    job     the reference's job script with the names changed and one line that names QUDA's profile files after this job.

COST
12 nodes for about 60 minutes (gauge fixing 80000 steps about 45 minutes on 48 GPUs, setup, 24 sources) = about 50 to 60 charged hours; at most
72 (1:30 limit).

HOW TO RUN (on Delta, from this folder)
    C=/u/sliu54/QUDA_resources/.cache
    mkdir -p $C/quda_a04m310_48gpu_12node_gpuA100x4_nu_post_test
    cp -n $C/quda_a04m310_48gpu_12node_gpuA100x4_second_pass_cache_switch_test/tunecache.tsv $C/quda_a04m310_48gpu_12node_gpuA100x4_nu_post_test/
    mkdir -p logs && BOOST_DIRECTION=x sbatch 2pt_delta_a04m310_nu_post_test_12node.sh
The cp line starts the tuning cache from the one of the reference (the same grid and code).

HOW TO READ IT (from this folder, after both jobs)
    python3 read_nu_post_test_logs.py                                                           the numbers of both logs (the reference first) and a summary
    python3 ../../../../tools/check_solver_convergence.py logs/*.out                            every solve reached the requested residual (bad solves 0)
    ( source ~/env_pyquda.sh; python compare_methods_nu_post_test.py )                          the 2pt against the reference
    python3 read_quda_profile.py /u/sliu54/QUDA_resources/.cache/quda_a04m310_48gpu_12node_gpuA100x4_nu_post_test/profile_nu_post_8_4_8_*_0_async.tsv
1. Correct first: every solve converged; the 2pt agree with the reference (whole arrays about 1e-9 to 1e-7, noise per (momentum, tsep) below
   about 1e-4); the "MULTIGRID PARAMS" line shows nu_post [8, 4, 8, 8, 8]; "CACHE PREFERENCE left by QUDA: 2" is in the log as in the reference.
2. The speed, in the SUMMARY: seconds per column solve against the reference. Down by 5 % or more: it goes into the a04 code. Between about 2 %
   and 5 %: your call. Below 2 %: drop. The seconds of the gauge fixing are the same work in both jobs: a check of the node speed.
3. The profile reader shows the seconds per lattice size (QUDA's estimate): 32x64x64x4 is the fine grid, 8x16x16x2 the middle level, 4x8x8x2
   the coarsest. This is the first a04 profile on Delta.

WHAT WAS CHECKED WITHOUT A GPU (2026-12-06)
    The files are made by a script with asserted replacements (every replaced text found exactly once) from
    a04m310/second_pass_cache_switch_test_12node_gpuA100x4. diff against it shows only the lines marked NU POST TEST, the names and the header
    comments. Mock checks: the setup imports on sparse fake gauge files and equals the reference setup except the names: cfg 1002, 24 sources,
    80000 steps, m -0.022, c_SW 1.03144, mrhs 1, tolerance 1e-8, grid [1, 1, 1, 48], blocks unchanged, middle level 16 x 16 x 16 x 2; the nu_post
    lines on a stand-in object give [8, 4, 8, 8, 8]; the job script with stub commands (srun -N 12 -n 48, --icfg 0 --n 1, run folder with the
    copies, profile name with the job id); the read script on fake logs with planted numbers; the compare script on fake outputs.
NOT CHECKED: anything on a GPU; the reference job 25015858 has not run yet.

BASE FILES (repo, md5 first 8 characters): a04m310/second_pass_cache_switch_test_12node_gpuA100x4: main 7acd303d, setup 6593d478, job 530f93ae,
smearing 86169bf4 (byte copy); read script from frontier a06m310/node_settings_test_1node (10566150), compare script from
a06m310/multigrid_middle_level_test_2node_gpuA100x4 (7e983728), profile reader 4ecc98bd (byte copy).
tools/pt2_comm_tools.py 8d7ff619 (with make_dirac_nocheck) must be on Delta in 2pt_production/tools.

FILES (md5, first 8 characters)
    cdf7bb63  2pt_coulomb_boosted_sepq_delta_a04m310_asis_second_pass_cache_switch_nu_post_8_4_8.py
    3a4e04aa  2pt_delta_a04m310_nu_post_test_12node.sh
    96552118  compare_methods_nu_post_test.py
    86169bf4  coulomb_smearing_boost_direction.py
    6c0ce5d8  read_nu_post_test_logs.py
    4ecc98bd  read_quda_profile.py
    d7494b38  sepq_2pt_setup_delta_a04m310_nu_post_test.py
