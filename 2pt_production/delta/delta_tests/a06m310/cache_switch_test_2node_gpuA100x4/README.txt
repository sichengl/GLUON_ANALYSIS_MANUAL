a06m310 cache-switch test on 2 Delta gpuA100x4 nodes (written 2026-12-04). The validated production files are not changed.

QUESTION
Does the contraction get 1.8 times faster inside a real job when the CUDA cache preference is 0 during the sink smearing and the contraction,
with the same solves, the same GPU memory and the same 2pt numbers?

WHY (measured, contraction_rewrite_timing_test, Delta job 24900427, one A100, 2026-12-03)
When QUDA starts it sets the cache preference of the process's CUDA context to 2 (prefer L1 cache). With 2, the production's contraction lines
take 2.561 s per section at the a06m310 size; with the driver's default 0 they take 1.386 s. The same 2.561 s come back with QUDA's setting
put by hand without QUDA (run 8), and QUDA started with the setting put back to 0 gives 1.384 s (run 10). The production's CONTRACT ALL on
Delta is 2.52 s (job 24807018), so the setting is the whole 1.8 times. The numbers do not change (CHECK lines of the test; the setting only
divides the on-chip memory of each GPU processor between L1 cache and shared memory).

WHAT RUNS
Renamed copies of a06m310/2node_gpuA100x4/method_3_hostpark (job 24807018; main 11a98a3b, setup 5d22a9e3, job 46f4b798). Every changed line
is marked CACHE TEST:
    main      after QUDA starts: read the cache preference QUDA left (the log line "CACHE PREFERENCE left by QUDA: 2" is expected) and stop at
              once if the driver call fails;
              after the solves of every source smearing, right before the loop over sink smearings: set 0;
              right after that loop (its last CONTRACT ALL): put QUDA's value back.
              So the source smearing, the solves, the multigrid setup and the gauge fixing run with QUDA's setting as before; only the sink
              smearing and the contraction run with 0. The calls are those of the timing test (cuCtxGetCacheConfig / cuCtxSetCacheConfig of
              libcuda.so.1, through ctypes).
    setup     the run name in the output names, the output folder and the tuning cache. Everything else is 24807018's: cfg 1002, the same
              24 sources, gauge fixing 25000 steps, smearings, solver values, grid [1, 1, 1, 8], mrhs 1, nt_chunk 1.
    job       --time 1 h, -J, --n 1 (one cfg), names, COMM one level up, and the two SAFETY lines of the newer job scripts (ulimit -c 0,
              --kill-on-bad-exit=1).
The output goes next to the node-test runs (a06m310_streama_node_test/2node_gpuA100x4_cache_switch_test), so compare_node_tests_delta.py
compares it with 24807018's output (a06m310_streama_node_test/2node_gpuA100x4_method_3_hostpark) without any change.

COST
2 nodes for about 25 minutes (gauge fixing about 6 minutes at 25000 steps, multigrid setup, 24 sources of about 35 s, saving) = about 3.5
charged hours; the time limit asked is 1 hour (at most 8 charged hours).

HOW TO RUN (on Delta, from this folder)
    quota                                   (logs and run folders are on /projects)
    mkdir -p /u/sliu54/QUDA_resources/.cache/quda_a06m310_8gpu_2node_gpuA100x4_cache_switch_test
    cp -n /u/sliu54/QUDA_resources/.cache/quda_a06m310_8gpu_2node_gpuA100x4_method_3_hostpark/tunecache.tsv /u/sliu54/QUDA_resources/.cache/quda_a06m310_8gpu_2node_gpuA100x4_cache_switch_test/
    mkdir -p logs && BOOST_DIRECTION=x sbatch 2pt_delta_a06m310_cache_switch_test.sh
The cp line starts the tuning cache from the one of job 24807018 (same lattice, grid and kernels), so QUDA runs the solves with the same kernel
settings as there and does not spend time tuning. If that file is not there, cp says so and QUDA tunes by itself (a few minutes more; the
2pt may then differ from 24807018 at the solver's 1e-9 .. 1e-7 instead of being bit for bit the same).

HOW TO READ IT (after the job)
    python3 read_cache_switch_test_logs.py                                       (from this folder) the median seconds of every step, test against 24807018
    python3 ../../../../tools/check_solver_convergence.py logs/*.out             (from this folder) every solve reached the requested residual
    cd ../.. && source ~/env_pyquda.sh && python compare_node_tests_delta.py --ens a06m310 --ref 2node_gpuA100x4_method_3_hostpark
                                                                                 the 2pt of every node-test run against 24807018; the line of this
                                                                                 test is "2node_gpuA100x4_cache_switch_test"
(The 24807018 .out lost its lines after about 53 minutes, 2026-12-01, /projects over quota; the sources of cfgs 1002 and 1008 are in it,
enough for the medians. Its 2pt files of cfg 1002 are complete.)
1. Correct first:
       "CACHE PREFERENCE left by QUDA: 2" in the log, and no error from the CACHE TEST lines (the job stops at once if a driver call fails);
       every solve converged (bad solves 0);
       the 2pt: IDENTICAL expected (every array bit for bit: same grid, same tuning cache, same code apart from the setting, as the cross-check
       runs of 2026-11-27). SAME at about 1e-15 is also fine. About 1e-9 to 1e-7 means QUDA's solves ran differently (most likely the tuning cache
       was not copied): physics still fine, but then compare the INVERT times with care. DIFFERENT (1e-6 or more): stop and look.
       the memory lines "AFTER INVERT" and "GPU used ... (end of a source)" show the same GB as 24807018 (20.0 GB and 35.5 GB there).
2. The speed, read script against 24807018 (test / reference):
       CONTRACT ALL         expected about 0.55 (2.52 s -> about 1.38 s per section). If it stays near 1.0, the setting was not 0 during the
                            contraction (something set it back), and the change does not work as written.
       SINK SMEAR           1.0 or lower (it is cupy too: FFTs; never measured with the two settings).
       INVERT, SOURCE SMEAR 1.0 within about 2 % (they run with QUDA's setting, as before).
       UNTIL CONTRACTION    the seconds per source: 39.0 s in 24807018, expected about 34.5 s or less (4 sections per source).
   If CONTRACT ALL is about 0.55 and INVERT is unchanged, the same lines can go into the production and tuning scripts (a renamed copy each).

WHAT WAS CHECKED WITHOUT A GPU (2026-12-04)
    The three files differ from the validated ones only in the lines listed above (diff). All python files compile. The loop structure was read
    from the main's syntax tree: inside the loop over source smearings, every invertPropagator call comes before the switch to 0, the switch to 0
    is right before the loop over sink smearings, QUDA's value is put back right after it and is the last statement of the loop, and nothing in
    the sink loop leaves it early (no continue / break / return). The setup imports on fake gauge files and differs from 24807018's only in
    smear_tag, current_dir and quda_resource_path (every delta_params value the same; 25000 steps; longest file name 176 characters, as there).
    The job script ran with stub commands: run folder with the copies and the log links, core file limit 0 inside the job, srun line with
    --kill-on-bad-exit=1 --icfg 0 --n 1 --boost_direction x, exit status of python passed on, BOOST_DIRECTION=z refused and a missing
    pt2_comm_tools.py found before the run folder is made. The read script was run on a real hostpark log (Frontier a06m310 2node_crosscheck,
    6015489) against itself (every ratio 1.000) and against a copy with CONTRACT ALL x 0.55 and SINK SMEAR x 0.9 (it shows 0.550 and 0.900).
NOT CHECKED: anything on a GPU. The driver calls themselves ran on Delta in job 24900427 (runs 8 and 10 returned 0), but not inside a job with
MPI, QUDA's solves and 8 GPUs, and switching 48 times per cfg between the two values was never run.

FILES (md5, first 8 characters)
    2pt_coulomb_boosted_sepq_delta_a06m310_streama_hostpark_cache_switch.py, sepq_2pt_setup_delta_a06m310_streama_cache_switch_test.py,
    2pt_delta_a06m310_cache_switch_test.sh, read_cache_switch_test_logs.py, coulomb_smearing_boost_direction_tchunk.py (a3b0880b, byte copy):
    see the upload check. tools/pt2_comm_tools.py (8d7ff619) must be on Delta in 2pt_production/tools (it is, since 2026-12-01).
