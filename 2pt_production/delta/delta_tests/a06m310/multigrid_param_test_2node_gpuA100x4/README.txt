a06m310 multigrid parameter test on 2 Delta gpuA100x4 nodes (written 2026-12-04). No earlier file is changed.

QUESTION
On top of the second multigrid setup pass (adopted 2026-12-04), does one more change make the Dirac solves faster, with the same GPU memory and
the same 2pt numbers? Three multigrid values are tried one at a time, and one job tries GPU-direct transfers between the two nodes.

THE REFERENCE (not run again)
method_2_second_setup_pass of the multigrid setup test (../multigrid_setup_test_2node_gpuA100x4, job 24901487, 2026-12-04, nodes gpua[048,063]):
cfg 1002, 24 sources, gauge fixing 80000 steps, grid [1, 1, 1, 8], mrhs 1, tolerance 1e-8, the second setup pass.
    12.08 outer iterations per column solve, 0.494 s per column solve (QUDA's time), 37.58 s per source, gauge fixing 1143.6 s,
    GPU memory 19.0 GB after the setup, 20.0 GB after the solves, 35.5 GB at the end of a source.
Its log and its output stay where they are; the read and compare scripts of this folder read them from there.
The gauge fixing is the same work in every run, so its seconds are a check of the node speed: the three runs of the multigrid setup test, on three
different node pairs, took 1135.9 to 1145.0 s (0.8 % apart).

THE FOUR METHODS (one job each: everything as in the reference except the one change; every changed line is marked PARAM TEST)
    method_1_third_setup_pass            the gauge field is loaded a third time: dirac.loadGauge(gauge_hyp) once more after the second pass. QUDA
                                         iterates the null vectors up to 100 more times and rebuilds the coarse operators. The second pass took
                                         14.06 -> 12.08 iterations; a third may give less. Costs about 12 s once per cfg. No new arrays.
    method_2_coarse_tol_0p1_maxiter_24   in every multigrid cycle the coarse levels are solved more accurately: coarse_solver_tol 0.25 -> 0.1,
                                         coarse_solver_maxiter 16 -> 24 (the second value lets the tighter tolerance be reached). Perhaps fewer
                                         outer iterations, but more coarse work per cycle; on 8 GPUs the coarse levels are small (10,368 and 432
                                         sites per GPU) and slowed by waiting between GPUs more than by arithmetic, so it can go either way.
                                         No new arrays.
    method_3_nu_post_6                   6 smoothing sweeps after every coarse correction instead of 8 (nu_post): cheaper cycles, perhaps more outer
                                         iterations. Slightly less GPU memory (the smoother keeps nu_post work vectors).
    method_4_gdr                         the code and values of the reference; only the job script differs: QUDA_ENABLE_GDR=1 (the halo between
                                         the two nodes goes from GPU memory straight to the network instead of through host memory),
                                         MPICH_GPU_SUPPORT_ENABLED=1 (Cray MPICH accepts GPU memory) and QUDA_ENABLE_P2P=7 instead of 3 (inside a
                                         node the same copy engine and load/store transfers as before, without host-staged ones: QUDA's own default
                                         when GDR is on). The numbers computed do not change.
Each main also logs the multigrid values in use ("MULTIGRID PARAMS ...").

COST
Per job: 2 nodes for about 38 minutes (gauge fixing about 19 minutes, setup, 24 sources of about 38 s) = about 5 charged hours. Four jobs:
about 20 charged hours. The time limit is 1 hour (at most 8 charged hours per job, also if a job hangs).

HOW TO RUN (on Delta, from this folder)
    quota                                   (logs and run folders are on /projects)
    mkdir -p /u/sliu54/QUDA_resources/.cache/quda_a06m310_8gpu_2node_gpuA100x4_multigrid_param_test
    cp -n /u/sliu54/QUDA_resources/.cache/quda_a06m310_8gpu_2node_gpuA100x4_multigrid_setup_test/tunecache.tsv /u/sliu54/QUDA_resources/.cache/quda_a06m310_8gpu_2node_gpuA100x4_multigrid_param_test/
    for m in method_1_third_setup_pass method_2_coarse_tol_0p1_maxiter_24 method_3_nu_post_6 method_4_gdr; do (cd $m && mkdir -p logs && BOOST_DIRECTION=x sbatch 2pt_delta_a06m310_multigrid_param_test_$m.sh); done
The cp line starts the tuning cache of this test from the one the reference used, so the jobs run QUDA's kernels with the same settings as the
reference and do not spend time tuning them; the four jobs can run at the same time. Only the kernels that are new for a method are tuned in
its first source (the medians leave the first source out). With GDR on, QUDA tunes its transfer policies under separate keys (",gdr=1"), so the
GDR entries never mix with the others.
The setup stops at once if a gauge file in the Delta gauge folder is still being copied (as in every a06m310 job).

HOW TO READ IT (from this folder, after the jobs)
    python3 read_multigrid_param_test_logs.py                                    the numbers of every log (the reference first) and a summary
    python3 ../../../../tools/check_solver_convergence.py method_*/logs/*.out    every solve reached the requested residual (bad solves 0)
    source ~/env_pyquda.sh; python compare_methods_multigrid_param_test.py       the 2pt of every method against the reference
1. Correct first:
       every solve converged (read script: "solves above the requested residual 0"; check script: bad solves 0);
       the 2pt agree with the reference: whole arrays about 1e-9 to 1e-7 (the solver tolerance is 1e-8), and per (momentum, tsep) the noise
       number below about 1e-4 (the check of 2026-12-04 gave at most 2.6e-6 between the first and the second setup pass). method_4_gdr is
       likely bit for bit identical (only the way the halo travels changes); 1e-9 to 1e-7 is also fine there;
       the memory lines "AFTER MULTIGRID SETUP", "AFTER SECOND SETUP PASS", "AFTER INVERT" and "GPU used ... (end of a source)" show the
       reference's 19.0 / 19.0 / 20.0 / 35.5 GB (method_3 may be about 0.1 GB lower; method_1 also has "AFTER THIRD SETUP PASS", 19.0 GB);
       the "MULTIGRID PARAMS" line shows the intended values (method 2: coarse_solver_tol 0.1 and coarse_solver_maxiter 24; method 3: nu_post 6;
       the others PyQUDA's 0.25, 16, 8).
2. The speed, in the SUMMARY of the read script, against the reference:
       seconds per column solve        the number that counts. Down by 5 % or more: the change goes into production (one or two lines).
                                       Between about 2 % and 5 %: your call; a second cfg settles it (ICFG=2 BOOST_DIRECTION=x sbatch <job script>,
                                       cfg 1014). Below about 2 %: no gain worth a change.
       seconds per source              should move with it (the solves are about 60 % of a source).
       seconds of the gauge fixing     within about 2 % of the reference's 1143.6 s means the nodes ran at the same speed. If a node pair was
                                       clearly slower or faster, its per-column and per-source changes include that.
       method_1: "THIRD MULTIGRID SETUP PASS: ... secs" is the cost once per cfg (the second pass took 11.6 s).
3. method_4_gdr:
       its log must show "Enabling GPU-Direct RDMA access" (the others show "Disabling ..."; the read script prints that line for every log).
       If the job stops within seconds with a Cray MPICH message about GPU support or its GTL library, the GPU-aware MPI is not available to
       this python: GDR cannot be used as the environment is, and the other three methods are not affected.
       If it hangs (no new log lines for many minutes; GDR hung on Frontier in the past), scancel it; the 1 h limit caps it anyway.
4. If more than one change wins, they act on different parts (setup quality, coarse solves, smoothing, transfers) and can be combined: one
   combined cfg checks them together before production.

WHAT WAS CHECKED WITHOUT A GPU (2026-12-04)
    The files are made by a script with asserted replacements from the reference's files (main bc6d6981, setup 83386156, job 1b5f5750,
    smearing a3b0880b), and the read and compare scripts from read_multigrid_setup_test_logs.py (0b280637) and compare_mrhs_test.py (b9aa8d94).
    diff: every main differs from the reference's only in the setup import, the PARAM TEST lines and the header; every setup only in smear_tag,
    current_dir and quda_resource_path; every job script only in --time, -J, the names and (method 4) the three exports.
    QUDA source (develop): nu_post and the coarse solver tolerance and maximum are read when the multigrid is built (MGParam, createCoarseSolver),
    so the lines after make_dirac_nocheck take effect at the first loadGauge; the coarse GCR keeps min(maxiter, 8) vectors (8 with 16 or 24),
    the CA-GCR its 4; the smoother keeps nu_post vectors. With QUDA_ENABLE_GDR=1 QUDA prints "Enabling GPU-Direct RDMA access" and puts
    ",gdr=1" into the keys of its transfer policies; P2P 7 is one of its accepted values. PyQUDA (0.10.54): these values are lists of one
    entry per possible level, set the same way as n_block_ortho in the multigrid setup test (which ran on Delta).
    Mock checks (paths redirected to a scratch folder, sparse fake gauge files of the right size):
      the four setups import; every delta_params value equals the reference setup's, and the only other differences are smear_tag,
      current_dir and quda_resource_path; cfg 1002 first, gauge fixing 80000 steps, mrhs 1, tolerance 1e-8, grid and blocks unchanged;
      longest output file name 216 characters (limit 255);
      the four job scripts with stub commands: run folder with the copies and the log links, srun line with --kill-on-bad-exit=1 --icfg 0 --n 1,
      core file limit 0, QUDA_ENABLE_P2P=3 and no GDR variables in methods 1-3, P2P 7 + QUDA_ENABLE_GDR=1 + MPICH_GPU_SUPPORT_ENABLED=1 in
      method 4, the exit status of python passed on, BOOST_DIRECTION=z refused before the run folder is made;
      the parameter lines of each main on a stand-in object: the MULTIGRID PARAMS line shows 0.1 / 24 (method 2), nu_post 6 (method 3) and
      PyQUDA's values otherwise;
      the read script on fake logs with known numbers (reference first, first source left out, the GPU-direct line, the third pass, the
      gauge-fixing column and the changes against the reference come out as planted);
      the compare script on fake outputs: a 1e-3 change planted at one (momentum, tsep) is found, a missing file is counted, a bit for bit copy
      gives 0.
NOT CHECKED: anything on a GPU; whether Delta's python can use GPU-aware Cray MPICH (method 4).

FILES (md5, first 8 characters)
    method_1_third_setup_pass/2pt_coulomb_boosted_sepq_delta_a06m310_streama_hostpark_third_setup_pass.py                        21d7f90b
    method_2_coarse_tol_0p1_maxiter_24/2pt_coulomb_boosted_sepq_delta_a06m310_streama_hostpark_second_setup_pass_coarse_tol_0p1.py   d77be283
    method_3_nu_post_6/2pt_coulomb_boosted_sepq_delta_a06m310_streama_hostpark_second_setup_pass_nu_post_6.py                     dd7b50bb
    method_4_gdr/2pt_coulomb_boosted_sepq_delta_a06m310_streama_hostpark_second_setup_pass_gdr.py                                 8739ddb5
    setups (sepq_2pt_setup_delta_a06m310_streama_multigrid_param_test.py): method_1 eb01d84a, method_2 0032ce0d, method_3 91cd8749, method_4 5900b081
    job scripts: method_1 06f96e9b, method_2 3e69dd8d, method_3 27cec05b, method_4 1b295913
    coulomb_smearing_boost_direction_tchunk.py a3b0880b in every method folder (byte copy)
    read_multigrid_param_test_logs.py 5fd1e39f, compare_methods_multigrid_param_test.py 770281ef
    tools/pt2_comm_tools.py (8d7ff619, with make_dirac_nocheck) must be on Delta in 2pt_production/tools (it is, since 2026-12-01).
