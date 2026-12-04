a06m310 multigrid setup test on 2 Delta gpuA100x4 nodes (written 2026-12-03). The validated production files are not changed.

QUESTION
Do the Dirac solves get faster, with the same GPU memory and the same 2pt numbers, when QUDA's multigrid setup is given a second pass?
The solves are 57 % of the a06m310 source time on Delta (3 propagators x 7.45 s of 39.0 s per source, job 24807018).

WHY IT SHOULD WORK (measured, Frontier a06m310 node tests of 2026-11-27)
cfg 1002 and cfg 1008 of a06m310 are the same gauge field. Every job built a new multigrid setup on 1002 and then, on 1008, kept the null
vectors of 1002 and only iterated them further (QUDA's "refresh"). On the same field the second cfg needed fewer iterations and less time:
    run (Frontier)               outer iterations per column solve      QUDA's seconds per column solve
    1 node,  8 GCDs along t      14.69 -> 13.00  (-11.5 %)              1.807 -> 1.538  (-14.9 %)       (the grid of this test)
    2 nodes, 12 GCDs             14.36 -> 13.00  ( -9.4 %)              1.231 -> 1.130  ( -8.2 %)
    3 nodes, 24 GCDs             14.66 -> 12.05  (-17.8 %)              0.879 -> 0.757  (-13.9 %)
(864 column solves each; seconds: median after the first source.) A production job holds one cfg, so in production every cfg has the first,
slower kind of setup. Loading the gauge field a second time gives the second kind on the same cfg. If the solves get 8 to 15 % faster on
Delta too, that is 1.8 to 3.4 s of the 39.0 s per source (12 to 23 of the 267 charged hours per cfg).

THE THREE METHODS (one job each: same cfg 1002, same 24 sources, same grid [1, 1, 1, 8], same setup values, one shared QUDA tuning cache)
    method_1_reference                          the validated 2-node hostpark code; only a timer and log lines around the multigrid setup are added
    method_2_second_setup_pass                  + the gauge field is loaded a second time: dirac.loadGauge(gauge_hyp) once more. QUDA then keeps the
                                                null vectors of the first setup, iterates each of them up to 100 more times and rebuilds the coarse
                                                operators from them. No new arrays.
    method_3_second_setup_pass_block_ortho_2    + n_block_ortho = 2: the null vectors are orthonormalized twice inside every block instead of once
                                                (PyQUDA's value is 1, the reference clover command of the QUDA wiki uses 2). No new arrays.
Every file is a renamed copy of a06m310/2node_gpuA100x4/method_3_hostpark (job 24807018); every changed line is marked SOLVER TEST.
Gauge fixing: 80000 steps (the node tests ran 25000), so these runs are compared with each other, not with the node-test output.

COST
Per job: 2 nodes for about 40 to 50 minutes (gauge fixing about 19 minutes, multigrid setup, 24 sources of about 39 s) = about 5.5 to 6.5
charged hours; the time limit asked is 1.5 hours. Three jobs: about 17 to 20 charged hours.
method_1_reference can be left out to save a third of that. Then there is no reference from the same day and no 2pt comparison: methods 2 and 3
would be read against the older logs only (job 24807018: 7.45 s per propagator; cfg 1002 in the tuning test 24844095: at most 15 iterations).

HOW TO RUN (on Delta, from this folder)
    quota                                   (logs and run folders are on /projects)
    mkdir -p /u/sliu54/QUDA_resources/.cache/quda_a06m310_8gpu_2node_gpuA100x4_multigrid_setup_test
    cp -n /u/sliu54/QUDA_resources/.cache/quda_a06m310_8gpu_2node_gpuA100x4_method_3_hostpark/tunecache.tsv /u/sliu54/QUDA_resources/.cache/quda_a06m310_8gpu_2node_gpuA100x4_multigrid_setup_test/
    for m in method_1_reference method_2_second_setup_pass method_3_second_setup_pass_block_ortho_2; do (cd $m && mkdir -p logs && BOOST_DIRECTION=x sbatch 2pt_delta_a06m310_multigrid_setup_test_$m.sh); done
The cp line starts the tuning cache of this test from the one of the validated run on the same lattice and grid, so that no job spends time
tuning QUDA's kernels and the three jobs can run at the same time. If that file is not there, cp says so and the first job tunes by itself
(a few minutes more, still inside the time limit).
The setup stops at once if a gauge file in the Delta gauge folder is still being copied (as in every a06m310 job).

HOW TO READ IT (from this folder, after the jobs)
    python3 read_multigrid_setup_test_logs.py                              the numbers of every log and a summary line per method
    python3 ../../../../tools/check_solver_convergence.py method_*/logs/*.out     every solve reached the requested residual (bad solves 0)
    source ~/env_pyquda.sh; python compare_methods_multigrid_setup_test.py         the 2pt of methods 2 and 3 against method 1
1. Correct first:
       every solve converged (read script: "solves above the requested residual 0" in every log);
       the 2pt agree: "largest max|a - b| / max|a|" about 1e-9 to 1e-7 (the solver tolerance is 1e-8). 1e-4 or larger is a real difference;
       the memory is the same: the lines "AFTER MULTIGRID SETUP", "AFTER SECOND SETUP PASS", "AFTER INVERT" and "GPU used ... (end of a source)"
       show the same GB in the three logs (within about 0.1 GB; job 24807018 had 20.0 GB after the solves and 35.5 GB at the end of a source).
2. method_2 against method_1, in the SUMMARY of the read script:
       iterations per column solve     expected 14 to 15 -> about 13
       seconds per column solve        this is the number that counts. Down by 8 % or more: the second pass goes into the production scripts
                                       (the one added line). Between about 3 % and 8 %: your call. Below about 3 %: no gain worth a change
                                       (this is one cfg; on Frontier the same field gave 8 to 15 %).
       "SECOND MULTIGRID SETUP PASS: ... secs" is what the second pass costs once per cfg (Frontier: 18 to 45 s; a production cfg takes 33 hours).
3. method_3 against method_2: keep n_block_ortho = 2 only if the seconds per column solve are clearly lower again (more than about 3 %).
   Otherwise PyQUDA's value stays.
4. One cfg only. If the result is near a boundary above, a second cfg (ICFG=2, cfg 1014) settles it:
       ICFG=2 BOOST_DIRECTION=x sbatch <job script>      in each method folder

WHAT WAS CHECKED WITHOUT A GPU (2026-12-03)
    PyQUDA source (0.10.54): dirac.loadGauge works on a copy of the gauge field (boundary condition and anisotropy are applied to the copy), so a
    second call with the same field loads the same links; with a multigrid already built it calls updateMultigridQuda, the path every later cfg
    of a job takes. QUDA source (develop): updateMultigridQuda always refreshes (MG::reset(refresh = true)): the existing null vectors are
    iterated up to setup_maxiter_refresh = 100 times, the existing transfer operator is reset, the coarse operators are rebuilt; nothing new is
    allocated. n_block_ortho is read when the transfer operator is created (first loadGauge).
    The three setups import on fake gauge files of the right size: cfg 1002, the 24 sources of the node test, Nsteps 80000, grid, blocks, mrhs 1,
    tolerance 1e-8 unchanged; longest output file name 222 characters (limit 255). The three job scripts run with stub commands (run folder,
    copies, srun line with --n 1, exit status, BOOST_DIRECTION=z refused). The compare script finds and compares fake outputs with these names.
    The read script was run on real log lines (the Frontier a06m310 logs, cfg 1002 against cfg 1008): it gives the table at the top.
NOT CHECKED: anything on a GPU. In particular that the PyQUDA installed on Delta takes "dirac.multigrid.param.n_block_ortho = [2, 2, 2, 2, 2]"
(method 3 would stop with an error in its first seconds, before the gauge fixing, if not), and how long the second pass takes on Delta.

FILES (md5, first 8 characters)
    in each method folder: the main script, the setup, the job script, and coulomb_smearing_boost_direction_tchunk.py (a3b0880b, byte copy)
    tools/pt2_comm_tools.py (8d7ff619, with make_dirac_nocheck) must be on Delta in 2pt_production/tools (it is, since 2026-12-01).
