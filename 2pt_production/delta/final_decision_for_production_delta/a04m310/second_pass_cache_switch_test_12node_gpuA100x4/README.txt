a04m310: the PRODUCTION CODE on 12 Delta gpuA100x4 nodes WITH the second multigrid setup pass AND the cache switch (written 2026-12-05, "COMBINED TEST").

QUESTION
Do the two a06 speed-ups work on a04, and how much do they save there? On a06 the second setup pass cut the solves by 12.7 % (24901487) and the
cache switch made the contraction 1.9x faster with bit for bit the same numbers (24979198). On a04 the second setup pass has never run: it uses
QUDA's multigrid refresh, the step that diverged when the pion scan refreshed onto a NEW cfg (24900323-28); here it refreshes on the SAME field.

WHAT RUNS (every changed line is marked COMBINED TEST, SOLVER TEST or CACHE TEST)
    main   2pt_coulomb_boosted_sepq_delta_a04m310_asis_second_pass_cache_switch.py = the a04 production main of 24715815
           (../12node_gpuA100x4/method_1_mrhs1, md5 c5594dd3) + the second-pass lines of a06's 24901487 main (a second dirac.loadGauge(gauge_hyp),
           timed, with the memory lines) + the cache-switch lines of a06's 24979198 main, all copied verbatim; + setup import, header.
    setup  = 24715815's setup (md5 ffb8a1b0) with c_SW 1.029 -> 1.03144 and the names / output folder / tuning cache. Every value is then 24883190's
           (8-node hostpark: cfg 1002, 24 sources, m -0.022, c_SW 1.03144, 80000 steps) apart from the 12-node grid [1,1,1,48] and its multigrid blocks.
    job    = 24715815's job script (md5 e8cff43f) with --time 01:30:00, -J a04_pass2_cache, --n 1, names, COMM one level up, ulimit -c 0 and
           srun --kill-on-bad-exit=1 (from the 8-node test).
    coulomb_smearing_boost_direction.py   byte copy (86169bf4).
Output: /work/hdd/biqz/sliu54/2pt_production/a04m310_node_test/12node_gpuA100x4_second_pass_cache_switch (next to the node tests).

COST
12 nodes for ~60 minutes (gauge fixing 80000 steps ~45 min on 48 GPUs, setup + second pass, 24 sources) = ~50-60 charged h; at most 72 (1:30 limit).
If the second pass diverges, QUDA stops at once after the gauge fixing (~50 min) and --kill-on-bad-exit ends the job.

RUN (on Delta, from this folder): own tuning cache, started from the 12-node one
    mkdir -p /u/sliu54/QUDA_resources/.cache/quda_a04m310_48gpu_12node_gpuA100x4_second_pass_cache_switch_test
    cp -n /u/sliu54/QUDA_resources/.cache/quda_a04m310_48gpu_12node_gpuA100x4/tunecache.tsv /u/sliu54/QUDA_resources/.cache/quda_a04m310_48gpu_12node_gpuA100x4_second_pass_cache_switch_test/
    mkdir -p logs && BOOST_DIRECTION=x sbatch 2pt_delta_a04m310_second_pass_cache_switch_test_12node.sh

READ (from this folder; <job> = its job id)
    L=logs/pt2_a04m310_second_pass_cache_switch_test_12node_<job>.out
    grep -E "CACHE PREFERENCE|COULOMB GAUGE FIXING:|LOAD GAUGE AND MULTIGRID SETUP|SECOND MULTIGRID SETUP PASS|AFTER .*SETUP|diverged|ERROR" $L
    python3 ../../../../tools/check_solver_convergence.py $L
    timing against 24715815 (12-node production code, cfg 1002 only = a new setup, as here; its c_SW was 1.029):
        sed '/READ GAUGE #1008/,$d' ../12node_gpuA100x4/method_1_mrhs1/logs/pt2_a04m310_12node_gpuA100x4_method_1_mrhs1_24715815.out > ~/ref_24715815_cfg1002_only.out
        python3 ../../a06m310/cache_switch_test_2node_gpuA100x4/read_cache_switch_test_logs.py ~/ref_24715815_cfg1002_only.out $L
        for F in ~/ref_24715815_cfg1002_only.out $L; do grep "^GCR: Convergence at" $F | awk '{s += $4; n++} END {printf "%d solves, mean %.2f iterations\n", n, s / n}'; done
    2pt against 24883190 (same physics, 8-node grid): link only the two runs, then compare
        mkdir -p ~/cmp_a04_opt/a04m310_node_test
        ln -sfn /work/hdd/biqz/sliu54/2pt_production/a04m310_node_test/8node_gpuA100x4_method_3_hostpark ~/cmp_a04_opt/a04m310_node_test/
        ln -sfn /work/hdd/biqz/sliu54/2pt_production/a04m310_node_test/12node_gpuA100x4_second_pass_cache_switch ~/cmp_a04_opt/a04m310_node_test/
        cd ../.. && source ~/env_pyquda.sh && python compare_node_tests_delta.py --ens a04m310 --ref 8node_gpuA100x4_method_3_hostpark --base $HOME/cmp_a04_opt
What to expect:
    correct  "CACHE PREFERENCE left by QUDA: 2"; the second pass logged, with no "diverged"; 864 solves, 0 bad; memory after the second pass = after the
             first; compare SAME (about 1e-7: another grid, so other gauge-fixing and solver sums), not IDENTICAL.
    speed    CONTRACT ALL ~1.32 -> ~0.71 s per section (a04-size timing test 24900427); mean iterations below 24715815's (~16 on cfg 1002) if the second
             pass helps as on a06 (-14 %); seconds per source below 24715815's 24.5 (~22 from the cache switch alone). c_SW 1.03144 vs 1.029 moves the
             iterations a little by itself. Production cost = (3072 x seconds per source + ~3200 s) / 3600 x 48 charged h per cfg (24715815: ~1045).

CHECKED WITHOUT A GPU (2026-12-05)
    The main is built by a script that inserts the pieces verbatim from the two a06 mains and asserts that taking them out gives 24715815's main
    exactly. Syntax tree: inside the loop over source smearings both invertPropagator calls come before the switch to 0, the switch is right before
    the loop over sink smearings, QUDA's value goes back right after it as the loop's last statements, no continue/break/return in the sink loop;
    loadGauge twice; the cache preference is read after init_quda. Setup imported on sparse fake gauge files: against 24883190's setup only
    grid_size and multigrid differ, against 24715815's only c_SW (+ names, output folder, cache). Job script with stub srun / python / nvidia-smi:
    srun -N 12 -n 48 --kill-on-bad-exit=1 ... --icfg 0 --n 1 --boost_direction x, ulimit -c 0, run folder with the right files, z refused.
    compare_node_tests_delta.py with only the two runs linked, on fake outputs with these folder and file names: the run is found and compared.
NOT CHECKED: anything on a GPU.
