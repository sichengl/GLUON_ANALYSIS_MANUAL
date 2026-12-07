a06m310 on 2 Delta gpuA100x4 nodes: every technique that helps on Delta, together in one job (written 2026-12-06). No earlier file is changed.

QUESTION
Measured or queued so far (cfg 1002, 24 sources, 2 gpuA100x4 nodes = 8 GPUs, seconds per source):
    production code (hostpark)                          40.21     job 24901486
    + second pass of the multigrid setup                37.58     job 24901487   (0.494 s per column solve)
    + cache switch around sink smearing and contraction about 33  job 25015660   (estimate; the job is still waiting in the queue)
    second pass + nu_post [8, 4, 8] (no cache switch)   ?         job 25016410   (waiting; on Frontier nu_post gave -12.6 % per column solve)
    second pass + blocks 6 x 6 x 6 x 3 (no cache switch) ?        job 25016411   (waiting; on Frontier -9.1 % per column solve)
What does one job with all of them take? If nu_post gains on Delta what it gained on Frontier: about 31 s per source.
Two Frontier techniques have no place here: nt_chunk above 1 needs more than the 40 GB of an A100 (the cache switch does that job for the
contraction on Delta), and GPU-aware MPI made the gauge fixing 3 times slower on Delta (job 24982648).

THE TWO METHODS (every changed line is marked TOGETHER TEST)
Both: the code of job 25015660 (hostpark, second setup pass, cache switch) with the three nu_post lines of job 25016410 after
make_dirac_nocheck and one log line of the multigrid values. The same main in both folders. The same cfg 1002, 24 sources, gauge fixing
80000 steps, tolerance 1e-8, mrhs 1, nt_chunk 1.
    method_1_cache_switch_nu_post                 second pass + cache switch + nu_post [8, 4, 8]. The setup has the values of job 25015660.
    method_2_cache_switch_nu_post_block_6_6_6_3   method 1 + first multigrid blocks 6 x 6 x 6 x 3 instead of 4 x 4 x 4 x 3 (one setup line).
                                                  nu_post and these blocks both change the middle level, so their gains need not add. Open result.
References: job 24901487 for the 2pt (second setup pass only; its output is there) and, for the timing, job 25015660 once it has run.

TIME AND COST
Per job: gauge fixing about 19 min, setup about 2 min, 24 sources x about 31 s = 13 min: about 35 min on 2 nodes = about 4.7 charged hours.
2 jobs: about 9.5 charged hours; 20 if both ran to the 1 h 15 min limit.

HOW TO RUN (on Delta, from this folder)
    C=/u/sliu54/QUDA_resources/.cache
    T=quda_a06m310_8gpu_2node_gpuA100x4_techniques_together_test
    for m in method_*; do mkdir -p $C/${T}_$m && cp -n $C/quda_a06m310_8gpu_2node_gpuA100x4_multigrid_setup_test/tunecache.tsv $C/${T}_$m/; done
    for m in method_*; do (cd $m && mkdir -p logs && BOOST_DIRECTION=x sbatch 2pt_delta_a06m310_techniques_together_test_$m.sh); done
Each method has its own tuning cache, started from the one of job 24901487 (the same grid). Method 2 tunes the kernels of its new lattice
sizes in its first source (the medians of the read script leave the first source out).

HOW TO READ IT (from this folder, after the jobs)
    python3 read_techniques_together_test_logs.py                               the numbers of every log (the references first) and a summary
    python3 ../../../../tools/check_solver_convergence.py method_*/logs/*.out   every solve reached the requested residual (bad solves 0)
    ( source ~/env_pyquda.sh; python compare_methods_techniques_together_test.py )      the 2pt against job 24901487
1. Correct first:
       every solve converged (read script: "solves above the requested residual 0"; check script: bad solves 0);
       the 2pt agree with job 24901487: whole arrays about 1e-9 to 1e-7 (both methods change the multigrid and solve to 1e-8), noise per
       (momentum, tsep) below about 1e-4. 1e-4 or larger in the whole-array number, or noise of 1e-3 or more, is a real difference;
       the log has "CACHE PREFERENCE left by QUDA: 2" and the "MULTIGRID PARAMS" line with nu_post [8, 4, 8, 8, 8] (method 2: blocks
       [[6, 6, 6, 3], [2, 2, 2, 3]]);
       the memory lines are those of job 24901487 (20.0 GB after the solves, 35.5 GB at the end of a source; method 2 a little lower).
2. The speed, in the SUMMARY of the read script. The changes are against the first reference log that is there: job 25015660 if it has run,
   else job 24901487 (12.08 iterations, 0.494 s per column solve, 37.58 s per source, gauge fixing 1143.6 s).
       method 1   seconds per source: the number for the production estimate (x 3072 sources / 3600 x 8 GPUs = charged hours per cfg).
                  seconds per column solve against 0.494: down by 5 % or more, nu_post goes into the Delta production; between about 2 %
                  and 5 %: your call; below 2 %: drop it and use the code of job 25015660.
                  seconds per contraction section: about 1.3 instead of 2.5 (the cache switch).
       method 2   seconds per column solve against method 1, by the same rule. More iterations are expected; what counts is the time.
       seconds of the gauge fixing: the same work in every run, a check of the node speed (two node pairs differed by about 4 % before).

IF A JOB STOPS
    A job stopped at the time limit keeps the t_src it has saved (8 sources each); the read script works on a log that is not complete.

WHAT WAS CHECKED WITHOUT A GPU (2026-12-06)
    The files are made by a script with asserted replacements (every replaced text found exactly once) from the files of job 25015660; the
    nu_post lines and the log line are cut out of the main of job 25016410. Against the base: the main differs in the setup import, the
    three nu_post lines and the log line; the setups in the names, the output folder, the tuning cache and, in method 2, the blocks; the job
    scripts in the names, --time, the tools path (one level further up) and one profile line. Mock checks: both setups import on sparse fake
    gauge files (cfg 1002, 24 sources, 80000 steps, mrhs 1, tolerance 1e-8, nt_chunk 1; coarse extents even; the methods share no tag,
    output folder or cache); the nu_post lines give [8, 4, 8, 8, 8] on a stand-in object and stand before the first loadGauge; the cache
    switch lines and both loadGauge calls are still there; the job scripts with stub commands (run folder, srun line, variables); the read
    script on fake logs (with and without the log of job 25015660) and the compare script on fake outputs with planted numbers.
NOT CHECKED: anything on a GPU. The cache switch together with the second pass (job 25015660) has not run yet either; nu_post has not run on
Delta; nu_post together with the 6 x 6 x 6 x 3 blocks has not run anywhere.

BASE FILES (repo, md5 first 8 characters)
    a06m310/second_pass_cache_switch_test_2node_gpuA100x4: main e02653d5, setup 1e4c2d0b, job d9408e29, smearing a3b0880b (byte copy)
    a06m310/multigrid_middle_level_test_2node_gpuA100x4: method_1 main 38a879b4 (the nu_post lines), compare script 7e983728, read_quda_profile.py 4ecc98bd (byte copy)
    frontier/final_production_frontier/8gpu/a06m310/node_settings_test_1node: read script 10566150
tools/pt2_comm_tools.py 8d7ff619 (with make_dirac_nocheck) must be on Delta in 2pt_production/tools.

FILES (md5, first 8 characters)
    1d34dce4  compare_methods_techniques_together_test.py
    37bbfbb7  method_1_cache_switch_nu_post/2pt_coulomb_boosted_sepq_delta_a06m310_streama_hostpark_second_pass_cache_switch_nu_post_8_4_8.py
    939295e4  method_1_cache_switch_nu_post/2pt_delta_a06m310_techniques_together_test_method_1_cache_switch_nu_post.sh
    a3b0880b  method_1_cache_switch_nu_post/coulomb_smearing_boost_direction_tchunk.py
    e7ab1b3c  method_1_cache_switch_nu_post/sepq_2pt_setup_delta_a06m310_streama_techniques_together_test.py
    37bbfbb7  method_2_cache_switch_nu_post_block_6_6_6_3/2pt_coulomb_boosted_sepq_delta_a06m310_streama_hostpark_second_pass_cache_switch_nu_post_8_4_8.py
    f680b1c9  method_2_cache_switch_nu_post_block_6_6_6_3/2pt_delta_a06m310_techniques_together_test_method_2_cache_switch_nu_post_block_6_6_6_3.sh
    a3b0880b  method_2_cache_switch_nu_post_block_6_6_6_3/coulomb_smearing_boost_direction_tchunk.py
    353e45da  method_2_cache_switch_nu_post_block_6_6_6_3/sepq_2pt_setup_delta_a06m310_streama_techniques_together_test.py
    4ecc98bd  read_quda_profile.py
    cf9994f8  read_techniques_together_test_logs.py
