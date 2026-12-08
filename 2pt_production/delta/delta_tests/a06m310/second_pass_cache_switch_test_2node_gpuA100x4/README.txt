a06m310: the SECOND MULTIGRID SETUP PASS and the CACHE SWITCH together, on 2 Delta gpuA100x4 nodes (written 2026-12-05, "COMBINED TEST").

QUESTION
Both changes were measured on their own: the second setup pass in job 24901487 (37.58 s per source against 40.21, multigrid setup test), the cache
switch in job 24979198 (contraction 2.52 -> 1.33 s per section, 2pt bit for bit equal, on the code without the second pass). Together they are an
estimate, ~33 s per source (32.8-33.8), ~230 charged h per production cfg of 3072 sources. This one job measures it.

WHAT RUNS (every changed line is marked COMBINED TEST or CACHE TEST)
    main     2pt_coulomb_boosted_sepq_delta_a06m310_streama_hostpark_second_pass_cache_switch.py = the main of 24901487
             (../multigrid_setup_test_2node_gpuA100x4/method_2_second_setup_pass, md5 bc6d6981) + the CACHE TEST lines of 24979198's main
             (../cache_switch_test_2node_gpuA100x4, md5 156709b4), copied unchanged: read QUDA's cache preference after QUDA starts, set 0 right
             before the sink smearing of every source smearing, put QUDA's value back right after its last contraction. + the setup import, header.
    setup    = 24901487's setup (md5 83386156) apart from smear_tag, current_dir and quda_resource_path: cfg 1002, the same 24 sources, gauge fixing
             80000 steps, mrhs 1, tolerance 1e-8, grid [1, 1, 1, 8], the same multigrid blocks.
    job      = 24901487's job script (md5 1b5f5750) with --time 01:00:00, -J pass2_cache, the file, log and run-folder names, COMM one level up.
    coulomb_smearing_boost_direction_tchunk.py   byte copy (a3b0880b).
    compare_second_pass_cache_switch_test.py     renamed copy of ../multigrid_param_test_2node_gpuA100x4/compare_methods_multigrid_param_test.py
             (md5 770281ef) comparing this run with 24901487's output.
Output: /work/hdd/biqz/sliu54/2pt_production/a06m310_streama_second_pass_cache_switch_test/2node_gpuA100x4.

COST
2 nodes for ~35-40 minutes (gauge fixing ~19 min, setup ~1.5 min, 24 sources) = ~5 charged h; at most 8 (1 h limit).

RUN (on Delta, from this folder): the tuning cache starts from the multigrid setup test's, so QUDA runs its kernels as in 24901487
    mkdir -p /u/sliu54/QUDA_resources/.cache/quda_a06m310_8gpu_2node_gpuA100x4_second_pass_cache_switch_test
    cp -n /u/sliu54/QUDA_resources/.cache/quda_a06m310_8gpu_2node_gpuA100x4_multigrid_setup_test/tunecache.tsv /u/sliu54/QUDA_resources/.cache/quda_a06m310_8gpu_2node_gpuA100x4_second_pass_cache_switch_test/
    mkdir -p logs && BOOST_DIRECTION=x sbatch 2pt_delta_a06m310_second_pass_cache_switch_test.sh

READ (from this folder, after the job; <job> = its job id; REF = 24901487's log)
    REF=../multigrid_setup_test_2node_gpuA100x4/method_2_second_setup_pass/logs/pt2_a06m310_multigrid_setup_test_method_2_second_setup_pass_24901487.out
    python3 ../cache_switch_test_2node_gpuA100x4/read_cache_switch_test_logs.py $REF logs/pt2_a06m310_second_pass_cache_switch_test_<job>.out
    python3 ../../../../tools/check_solver_convergence.py logs/pt2_a06m310_second_pass_cache_switch_test_<job>.out
    grep -E "CACHE PREFERENCE|COULOMB GAUGE FIXING:|SECOND MULTIGRID SETUP PASS|AFTER SECOND SETUP PASS" logs/pt2_a06m310_second_pass_cache_switch_test_<job>.out
    source ~/env_pyquda.sh && python compare_second_pass_cache_switch_test.py
1. Correct: "CACHE PREFERENCE left by QUDA: 2"; the second setup pass logged (~11.6 s); 864 solves, 0 bad; memory lines as 24901487 (19.0 GB after the
   setup and the second pass, 20.0 GB after the solves, 35.5 GB at the end of a source); compare: every array bit for bit identical to 24901487
   (the cache setting changes no number); SAME at ~1e-15 is also fine; 1e-9 .. 1e-7 means the solves ran differently (tuning cache not copied?);
   1e-6 or more: stop and look.
2. Speed (read script, test / reference): CONTRACT ALL ~0.53 (2.52 -> ~1.33 s); INVERT ~1.0 (the solves are 24901487's; 24979198 showed +3 to +7 %,
   most of it likely its node pair); UNTIL CONTRACTION 37.58 -> ~33 s per source. The gauge-fixing seconds (24901487: 1143.6) tell whether the node
   pair is as fast. Production cost = (3072 x seconds per source + ~1300 s) / 3600 x 8 charged h per cfg.

CHECKED WITHOUT A GPU (2026-12-05)
    The main is built by a script that inserts the CACHE TEST lines verbatim from 24979198's main and asserts that removing them (and the header and
    import) gives 24901487's main exactly. Syntax tree of the new main, as for 24979198's: inside the loop over source smearings both
    invertPropagator calls come before the switch to 0, the switch is right before the loop over sink smearings, QUDA's value is put back right
    after it as the loop's last statements, no continue/break/return in the sink loop; loadGauge twice (first and second setup pass). Both setups
    imported on sparse fake gauge files: every delta_params value equal; only smear_tag, current_dir and quda_resource_path differ. Job script
    with stub srun / python / nvidia-smi: srun -N 2 -n 8 --kill-on-bad-exit=1 ... --icfg 0 --n 1 --boost_direction x; run folder holds the new main,
    setup, smearing, pt2_comm_tools.py, the job script and the log links; BOOST_DIRECTION=z refused. Compare script on fake outputs in the real
    folder layout: a copy gives 4/4 bit for bit identical; a planted 1e-3 change of one number is found.
NOT CHECKED: anything on a GPU.
