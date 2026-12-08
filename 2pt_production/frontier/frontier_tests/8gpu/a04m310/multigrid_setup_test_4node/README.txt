a04m310 multigrid setup test on 4 Frontier node(s) (written 2026-12-05, "FRONTIER MG TEST"). The node-test folders are not changed.

QUESTION
Does a second multigrid setup pass make the Frontier solves faster, as on Delta? On Delta (a06m310, job 24901487 against 24901486) it cut the
iterations per column solve by 14 % and QUDA's seconds per column solve by 12.7 %, at the same GPU memory, with the 2pt within 7e-8. On Frontier the
solves are about 3/4 of the time per source (1-node a06 node test: 36 column solves x 1.81 s of 83.8 s), so the gain should show more there.
The other Delta change, the cache switch, does nothing on Frontier: QUDA's HIP build does not set a cache preference (its call is commented out) and
AMD GPUs have no configurable L1/shared split.

THE TWO METHODS (one job each, same cfg 1002, same 24 sources, same tuning cache; every changed line is marked FRONTIER MG TEST or SOLVER TEST)
    method_1_reference          the Frontier production code of ../4node/method_1_mrhs1 + a timer and a memory line around the multigrid setup
                                (the lines of Delta's method_1_reference, 24901486). Nothing that is computed changes.
    method_2_second_setup_pass  as method_1 + a second dirac.loadGauge(gauge_hyp): QUDA iterates the null vectors of the first pass further
                                (at most 100 iterations) and rebuilds the coarse operators (the lines of Delta's method_2, 24901487).
Setup: the node test's (../4node/method_1_mrhs1), gauge fixing 80000 steps, tolerance 1e-8, mrhs 1, grid and multigrid blocks unchanged, c_SW 1.029 -> 1.03144 (measured);
only smear_tag, current_dir and ONE shared tuning cache (quda_a04m310_32gpu_4node_multigrid_setup_test, started from quda_a04m310_32gpu_4node_method_1_mrhs1) are new.
Job scripts: the node test's with -J, --n 1 and the names changed. Output: /lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/a04m310_multigrid_setup_test/4node_<method>.

COST
Each job ~1.2 h on 4 node(s); both: ~10 node-h.

READ (from this folder, after both jobs)
    python3 read_multigrid_setup_test_logs.py                                   iterations, seconds per column solve, seconds per source, setup lines
    python3 ../../../../../tools/check_solver_convergence.py method_*/logs/*.out     every solve reached 1e-8
    . /ccs/home/syritsyn/build/frontier/pyquda-2025/env.sh && python3 compare_methods_multigrid_setup_test.py     2pt of method_2 against method_1
Expected: method_2 fewer iterations and fewer seconds per column solve (Delta -14 % / -13 %); "SECOND MULTIGRID SETUP PASS" logged, with the memory
line after it equal to the one after the first setup; 2pt within ~1e-7 of method_1. Node test reference for the speed: 62.9 s per source, about
16.0 iterations per solve on cfg 1002. A gain of 5 % or more per column solve: put the one line into the Frontier production code.
If the second pass diverges (QUDA "Solver appears to have diverged", as the refresh onto a NEW cfg did in the Delta a04 pion scan), method_2 stops
with an error and --kill-on-bad-exit ends the job.

CHECKED WITHOUT A GPU (2026-12-05)
    The mains are built by a script that inserts the Delta lines verbatim and asserts that removing them gives the Frontier production main exactly.
    Both setups imported on sparse fake gauge files: method_1 and method_2 differ only in smear_tag and current_dir; against the node test every
    delta_params value is equal apart from c_SW. Job scripts with stub srun / python3 / rocm-smi: srun -N 4 -n 32 ... --icfg 0 --n 1, run folder
    with the right files. Read script (byte copy of Delta's) and compare script on fake logs and outputs in this layout: as expected.
NOT CHECKED: anything on a GPU.
