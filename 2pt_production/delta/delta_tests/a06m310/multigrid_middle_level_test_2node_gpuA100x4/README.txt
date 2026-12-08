a06m310 multigrid middle level test on 2 Delta gpuA100x4 nodes (written 2026-12-05). No earlier file is changed.

QUESTION
On top of the second multigrid setup pass, does a cheaper middle multigrid level, or zero-copy halo exchange, make the Dirac solves faster with
the same 2pt numbers and no more GPU memory?

WHY (QUDA's own profile of the Delta run of 2026-12-04, second setup pass, 864 column solves)
    middle multigrid level (12 x 12 x 12 x 6 sites per GPU)      about 45 % of the solver time, about 28 operator calls per outer iteration
    fine grid, half-precision smoother                           about 30 %, about 9.5 calls per outer iteration
    fine grid, single and double precision (outer solver)        about 12 %
    coarsest level (6 x 6 x 6 x 2 sites per GPU)                 about 7 %
    dot products of the fine smoother                            about 6 %
One operator call on the middle level costs as much as one on the fine grid (404 against 389 microseconds), because a block of 4 x 4 x 4 x 3
sites with 24 vectors shrinks the problem too little. Most middle-level calls are its own smoother (8 sweeps per middle-level iteration).
The halo exchange adds about 13 % (fine grid) to 20 % (middle level) to the kernel time on Delta.

THE REFERENCE (not run again)
method_2_second_setup_pass of the multigrid setup test (../multigrid_setup_test_2node_gpuA100x4, job 24901487, nodes gpua[048,063]): cfg 1002,
24 sources, gauge fixing 80000 steps, grid [1, 1, 1, 8], mrhs 1, tolerance 1e-8, the second setup pass.
    12.08 outer iterations per column solve, 0.494 s per column solve (QUDA's time), 37.58 s per source, gauge fixing 1143.6 s,
    GPU memory 19.0 GB after the setup, 20.0 GB after the solves, 35.5 GB at the end of a source.

THE THREE METHODS (one job each: everything as in the reference except the one change; every changed line is marked LEVEL TEST)
    method_1_nu_post_8_4_8    4 smoothing sweeps on the middle level instead of 8; the fine grid keeps 8 (three lines after make_dirac_nocheck in
                              the main). Every middle-level iteration costs about half, and removes less error, so the middle level may need more
                              iterations to reach its tolerance 0.25. The test of 2026-12-04 set 6 on ALL levels, which weakened the fine smoother
                              (outer iterations +14 %); here the fine level is untouched. No extra GPU memory.
    method_2_block_6_6_6_3    first multigrid blocks 6 x 6 x 6 x 3 instead of 4 x 4 x 4 x 3 (one line of the setup): the middle level has
                              8 x 8 x 8 x 6 = 3072 sites per GPU instead of 10368, the coarsest 4 x 4 x 4 x 2. Middle-level work per call is 3.4 times
                              less, the coarse links take less GPU memory; the coarse correction is weaker, so the outer iterations will rise.
                              Whether the total wins is what the job shows. New lattice sizes: QUDA tunes their kernels in the first source.
    method_3_zero_copy        the code and values of the reference; only the job script differs: QUDA_ENABLE_ZERO_COPY=1. QUDA may then also use
                              halo methods that write the halo straight into host memory mapped into the GPU. QUDA times every allowed method in the
                              first solves and keeps the fastest, so it should not get slower. The numbers computed do not change.
Every job also writes QUDA's kernel profile under its own name (QUDA_PROFILE_OUTPUT_BASE=profile_<method>_<jobid> in the job script).

COST
Per job: 2 nodes for about 40 minutes (gauge fixing about 19 minutes) = about 5.5 charged hours; three jobs about 16 charged hours. The time limit
is 1 h 15 min (at most 10 charged hours per job).

HOW TO RUN (on Delta, from this folder)
    quota
    mkdir -p /u/sliu54/QUDA_resources/.cache/quda_a06m310_8gpu_2node_gpuA100x4_multigrid_middle_level_test
    cp -n /u/sliu54/QUDA_resources/.cache/quda_a06m310_8gpu_2node_gpuA100x4_multigrid_setup_test/tunecache.tsv /u/sliu54/QUDA_resources/.cache/quda_a06m310_8gpu_2node_gpuA100x4_multigrid_middle_level_test/
    for m in method_1_nu_post_8_4_8 method_2_block_6_6_6_3 method_3_zero_copy; do (cd $m && mkdir -p logs && BOOST_DIRECTION=x sbatch 2pt_delta_a06m310_multigrid_middle_level_test_$m.sh); done
The cp line starts the tuning cache from the one the reference used; the three jobs can run at the same time.

HOW TO READ IT (from this folder, after the jobs)
    python3 read_multigrid_middle_level_test_logs.py                              the numbers of every log (the reference first) and a summary
    python3 ../../../../tools/check_solver_convergence.py method_*/logs/*.out   every solve reached the requested residual (bad solves 0)
    source ~/env_pyquda.sh; python compare_methods_multigrid_middle_level_test.py       the 2pt of every method against the reference
    python3 read_quda_profile.py /u/sliu54/QUDA_resources/.cache/quda_a06m310_8gpu_2node_gpuA100x4_multigrid_middle_level_test/profile_method_*_0_async.tsv
                                                                                  seconds per multigrid level of every job (QUDA's estimate)
1. Correct first:
       every solve converged (read script: "solves above the requested residual 0"; check script: bad solves 0);
       the 2pt agree with the reference: whole arrays about 1e-9 to 1e-7 (the solver tolerance is 1e-8), noise per (momentum, tsep) below about
       1e-4; method 3 may be bit for bit identical or about 1e-11;
       the "MULTIGRID PARAMS" line shows the intended values (method 1: nu_post [8, 4, 8, 8, 8]; method 2: blocks [[6, 6, 6, 3], [2, 2, 2, 3]]);
       the line "QUDA_ENABLE_ZERO_COPY=1 ..." is in the log of method 3 and "=not set" in the others;
       the memory lines are not above the reference's (method 2 should be lower after the setup).
2. The speed, in the SUMMARY of the read script, against the reference:
       seconds per column solve        the number that counts. Down by 5 % or more: the change goes into production. Between about 2 % and 5 %:
                                       your call; a second cfg settles it (ICFG=2 BOOST_DIRECTION=x sbatch <job script>, cfg 1014). Below 2 %: drop.
       iterations per column solve     method 1: about the same as the reference is the good case; method 2: higher is expected.
       seconds of the gauge fixing     the same work in every run: within about 2 % of the reference means the nodes ran at the same speed.
       method 2: the first source includes QUDA's tuning of the new lattice sizes (the medians leave the first source out); look also at
       "LOAD GAUGE AND MULTIGRID SETUP" and "SECOND MULTIGRID SETUP PASS" (once per cfg).
3. The profile reader shows where the time moved: the share of the middle level (6x12x12x6; 4x8x8x6 in method 2) against the fine grid
   (24x48x48x18). The files are written only when a job ends normally.
4. Methods 1 and 3 act on different parts and can be combined; method 2 changes the middle level itself, so a win of method 1 on the old blocks
   says little about the new ones: if both win, one more job with both decides.

WHAT WAS CHECKED WITHOUT A GPU (2026-12-05)
    The files are made by a script with asserted replacements (every replaced text found exactly once) from the validated files named below; the
    read and compare scripts from those of the multigrid parameter test (5fd1e39f, 770281ef). diff against the base files shows only the lines
    marked LEVEL TEST, the names and the header comments.
    QUDA source (develop): nu_post is read per level when the multigrid is built (MGParam, include/multigrid.h), the coarsest level has no smoother;
    QUDA_ENABLE_ZERO_COPY=1 adds six halo methods to the two that are tuned by default (lib/dslash_policy.hpp), each kept under its own key in
    the tuning cache; the profile file name is <tuning cache>/<QUDA_PROFILE_OUTPUT_BASE>_0.tsv and ..._0_async.tsv (lib/tune.cpp).
    Blocks 6 x 6 x 6 x 3 then 2 x 2 x 2 x 3: every block divides the lattice piece of a GPU and every coarse extent is even (48 -> 8 -> 4, 18 -> 6 -> 2).
    Mock checks: the setups import on sparse fake gauge files and equal the base setup except the names (and the blocks in method 2); cfg 1002,
    24 sources, 80000 gauge-fixing steps, mrhs 1, tolerance 1e-8; the job scripts with stub commands (run folder with the copies and log links,
    srun line with --icfg 0 --n 1, the zero-copy variable only in method 3, the profile name per method and job, BOOST_DIRECTION=z refused);
    the nu_post lines on a stand-in object give [8, 4, 8, 8, 8]; the read script on fake logs with planted numbers (also with a progress bar in
    front of a line); the compare script on fake outputs (a planted 1e-3 is found, a missing file is counted, a copy gives 0); the profile
    reader on lines of the real Delta profile.
NOT CHECKED: anything on a GPU; whether the clusters' QUDA builds accept blocks 6 x 6 x 6 x 3 (a refusal would come in the first minutes, at the
multigrid setup after the gauge fixing) and zero copy.

BASE FILES (repo, md5 first 8 characters): multigrid_setup_test_2node_gpuA100x4/method_2_second_setup_pass: main bc6d6981, setup 83386156,
job 1b5f5750, smearing a3b0880b (byte copy). tools/pt2_comm_tools.py 8d7ff619 must be on Delta in 2pt_production/tools (it is).

FILES (md5, first 8 characters)
    7e983728  compare_methods_multigrid_middle_level_test.py
    38a879b4  method_1_nu_post_8_4_8/2pt_coulomb_boosted_sepq_delta_a06m310_streama_hostpark_second_setup_pass_nu_post_8_4_8.py
    91af8dec  method_1_nu_post_8_4_8/2pt_delta_a06m310_multigrid_middle_level_test_method_1_nu_post_8_4_8.sh
    a3b0880b  method_1_nu_post_8_4_8/coulomb_smearing_boost_direction_tchunk.py
    363d0078  method_1_nu_post_8_4_8/sepq_2pt_setup_delta_a06m310_streama_multigrid_middle_level_test.py
    9db7b094  method_2_block_6_6_6_3/2pt_coulomb_boosted_sepq_delta_a06m310_streama_hostpark_second_setup_pass_block_6_6_6_3.py
    55dcdbe5  method_2_block_6_6_6_3/2pt_delta_a06m310_multigrid_middle_level_test_method_2_block_6_6_6_3.sh
    a3b0880b  method_2_block_6_6_6_3/coulomb_smearing_boost_direction_tchunk.py
    f5967ab3  method_2_block_6_6_6_3/sepq_2pt_setup_delta_a06m310_streama_multigrid_middle_level_test.py
    fed1d9d7  method_3_zero_copy/2pt_coulomb_boosted_sepq_delta_a06m310_streama_hostpark_second_setup_pass_zero_copy.py
    aecd1399  method_3_zero_copy/2pt_delta_a06m310_multigrid_middle_level_test_method_3_zero_copy.sh
    a3b0880b  method_3_zero_copy/coulomb_smearing_boost_direction_tchunk.py
    1eee1ed9  method_3_zero_copy/sepq_2pt_setup_delta_a06m310_streama_multigrid_middle_level_test.py
    b1995757  read_multigrid_middle_level_test_logs.py
    4ecc98bd  read_quda_profile.py
