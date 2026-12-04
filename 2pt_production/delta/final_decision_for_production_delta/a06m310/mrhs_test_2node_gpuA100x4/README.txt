a06m310 mrhs test on 2 Delta gpuA100x4 nodes (written 2026-12-03). The validated production files are not changed.

QUESTION
Do the Dirac solves get faster when QUDA solves 2 or 3 spin-color columns together (mrhs 2, mrhs 3) instead of one at a time (mrhs 1), with the
same 2pt numbers, and does it still fit the 40 GB A100s?
The solves are 57 % of the a06m310 source time on Delta (3 propagators x 7.45 s of 39.0 s per source, job 24807018, mrhs 1).

WHY IT MIGHT HELP
With mrhs N, PyQUDA's invertPropagator hands N columns to QUDA in one call (invertMultiSrcQuda) and QUDA runs the solver on the N columns
together: the links and the coarse-level operators are read once for N columns, and the small coarse-level work is done for N columns at once.
Measured so far (a06m310 node tests, 2026-11-27):
    Delta, 3 gpuA100x8 nodes (24 GPUs):   mrhs 12 5.79 s per propagator, mrhs 1 15.23 s   (2.6x)
    Frontier:                             mrhs 12 only 1.09x faster than mrhs 1
On 24 GPUs every GPU has 663,552 sites; here every GPU has 1,990,656 (48^3 x 18), where one column already keeps the GPU busier, so the gain
should be smaller than 2.6x. mrhs 12 does not fit 2 x4 nodes (3 x4 hostpark with mrhs 12, job 24807021, ran out of GPU memory at the first
solve even on 12 GPUs); 2 and 3 are the values that may fit.
If the solves take 10 % less time, that is 2.2 s of the 39.0 s per source (about 15 of the 267 charged hours per cfg); 30 % less: 6.7 s (about 46 h per cfg).

THE TWO RUNS (one job each) AND THE REFERENCE
    mrhs_2        mrhs = 2: 6 QUDA solves of 2 columns per propagator
    mrhs_3        mrhs = 3: 4 QUDA solves of 3 columns per propagator
    reference     ../multigrid_setup_test_2node_gpuA100x4/method_1_reference (mrhs 1, job 24901486, submitted 2026-12-03): not run again here
Same cfg 1002, the same 24 sources, gauge fixing 80000 steps, grid [1, 1, 1, 8], multigrid blocks, tolerance 1e-8 and code as the reference.
Every file is a renamed copy of the reference's file; every changed line is marked MRHS TEST:
    main      only the setup import (mrhs is a setup value, used only in the two invertPropagator calls)
    setup     delta_params.mrhs 1 -> 2 or 3; the name tag, the output folder and the tuning cache
    job       -J and the file, log and run-folder names
So the 2pt of both runs must equal the reference's to the solver tolerance.

GPU MEMORY (the risk of this test)
The reference layout (job 24807018, mrhs 1): 20.0 GB after the solves, 35.5 GB at the end of a source (cupy pool 15.8), of about 42.3 GB per
A100 as the log counts it (40 GiB). The job scripts set QUDA_ENABLE_DEVICE_MEMORY_POOL=0, so QUDA frees its solver work space after every solve,
and the main frees the cupy cache before every solve: the extra columns cost memory during the solves, not in the sink smearing and contraction.
During a solve the GPU holds, on top of the 20 GB: the source and the solution (4.6 GB each) and, per column, PyQUDA's two copies (0.76 GB),
QUDA's two copies (0.76 GB) and QUDA's solver work space (GCR with 8 Krylov vectors + the multigrid cycle, roughly 1.5 to 2.5 GB): about
3 to 4 GB per column. Not measured on Delta, so only an estimate:
    mrhs 1 about 32 to 33 GB during a solve (not logged; the reference runs fine)
    mrhs 2 about 35 to 37 GB          should fit
    mrhs 3 about 38 to 41 GB          near the limit: may not fit
Frontier kept about 1 GB per extra column after the solves (mrhs 12, 3 nodes); if Delta does too, the end-of-source line goes from 35.5 to about
36.5 (mrhs 2) or 37.5 GB (mrhs 3), which still fits.
If a run does not fit, QUDA stops at the first "SOLVING DIRAC EQ" with "Failed to allocate device memory" (as job 24807021), about 22 minutes
after the start (after the gauge fixing), and the job ends as FAILED (srun --kill-on-bad-exit=1): about 3 charged hours lost.

COST
Per job: 2 nodes for about 40 to 45 minutes (gauge fixing about 19 minutes, read + HYP + multigrid setup about 2 minutes, 24 sources of about
30 to 39 s; the first source takes longer while QUDA tunes the new multi-column kernels) = about 6 charged hours; the time limit asked is 1.5 hours.
Both jobs: about 12 charged hours.

HOW TO RUN (on Delta, from this folder)
    quota                                   (logs and run folders are on /projects)
    mkdir -p /u/sliu54/QUDA_resources/.cache/quda_a06m310_8gpu_2node_gpuA100x4_mrhs_test
    cp -n /u/sliu54/QUDA_resources/.cache/quda_a06m310_8gpu_2node_gpuA100x4_method_3_hostpark/tunecache.tsv /u/sliu54/QUDA_resources/.cache/quda_a06m310_8gpu_2node_gpuA100x4_mrhs_test/
    for m in mrhs_2 mrhs_3; do (cd $m && mkdir -p logs && BOOST_DIRECTION=x sbatch 2pt_delta_a06m310_mrhs_test_$m.sh); done
The cp line starts the tuning cache of this test from the one of the validated run on the same lattice and grid: the gauge fixing, HYP,
multigrid setup and single-column kernels are tuned already; the multi-column kernels are tuned in the first source of each job. The two jobs can
run at the same time. If the reference job 24901486 has not run yet, these jobs do not wait for it: only the reading below needs it.
The setup stops at once if a gauge file in the Delta gauge folder is still being copied (as in every a06m310 job).

HOW TO READ IT (from this folder, after the two jobs and the reference job 24901486)
    python3 read_mrhs_test_logs.py                                                 the numbers of every log (the reference's too) and a summary line per log
    python3 ../../../../tools/check_solver_convergence.py mrhs_*/logs/*.out        every solve reached the requested residual (bad solves 0)
    source ~/env_pyquda.sh; python compare_mrhs_test.py                            the 2pt of mrhs 2 and 3 against the reference
1. Correct first:
       every solve converged: "solves above the requested residual 0" (read script) and bad solves 0 (check script), 36 convergence lines per source;
       the 2pt agree: "largest max|a - b| / max|a|" about 1e-9 to 1e-7 (the solver tolerance is 1e-8). 1e-4 or larger is a real difference.
2. Memory: "nvidia-smi peak" and "QUDA peak" (read script) against the reference. A peak above about 40 GB is too close to the 42.3 GB of the
   card for production; the production files are the same code with more sources, which does not change the memory.
3. Speed, in the SUMMARY of the read script, against the reference:
       "wall seconds of the solves per source" (the 3 propagators of a source, with the copies) is the number that counts; "seconds per source"
       shows what it means for the whole source. Down by 8 % or more: mrhs goes into the production setup (one value). Between about
       3 % and 8 %: your call. Below about 3 %: mrhs stays 1.
       mrhs 3 instead of mrhs 2 only if it is clearly faster again (more than about 3 %) and its peak leaves room.
4. One cfg only, as in the multigrid setup test. If mrhs and the second multigrid setup pass both win, they are independent (one changes how many
   columns go into a solve, the other how the multigrid setup is built), and one combined cfg confirms them together before production.

WHAT WAS CHECKED WITHOUT A GPU (2026-12-03)
    PyQUDA source (0.10.54): invertPropagator(dirac, source, mrhs) solves the 12 columns in chunks of mrhs (12/2 = 6 and 12/3 = 4 chunks, no
    remainder), one invertMultiSrcQuda call per chunk, and PyQUDA logs one "Time = ... secs" line per call (the read script divides it by mrhs).
    The two setups import on fake gauge files of the right size: the only TwoPtParams value that differs from the reference is mrhs; same cfg
    list, cfg 1002 with the same 24 sources; besides that only smear_tag, current_dir and quda_resource_path differ. Longest output file name
    177 characters (limit 255).
    The main, setup and job script differ from the reference's only in the lines listed above (diff).
    The two job scripts run with stub commands: run folder with the copies and the log links, srun line with --n 1, BOOST_DIRECTION=z refused.
    The read script on fake logs with known numbers (first source left out, time divided by mrhs, the solve wall time per source, convergence
    lines with and without ", n = <column>,", the nvidia-smi peak), and the compare script on fake outputs with these names (3e-9 and 2e-8 found).
NOT CHECKED: anything on a GPU: the memory peaks, the speed. The multi-column path itself ran on Delta with the same PyQUDA and QUDA (mrhs 12 in the
6 x4 asis test, job 24807022, and on 3 gpuA100x8 nodes).

FILES (md5, first 8 characters)
    mrhs_2/2pt_coulomb_boosted_sepq_delta_a06m310_streama_hostpark_setup_timed_mrhs_test.py     1f9f7ecb   (the same file in mrhs_3)
    mrhs_2/sepq_2pt_setup_delta_a06m310_streama_mrhs_test.py                                    f1b6dddc
    mrhs_2/2pt_delta_a06m310_mrhs_test_mrhs_2.sh                                                9f14d899
    mrhs_3/sepq_2pt_setup_delta_a06m310_streama_mrhs_test.py                                    69a76560
    mrhs_3/2pt_delta_a06m310_mrhs_test_mrhs_3.sh                                                9cd076e9
    mrhs_2/ and mrhs_3/coulomb_smearing_boost_direction_tchunk.py                               a3b0880b   (byte copy)
    read_mrhs_test_logs.py 4e1112a7, compare_mrhs_test.py b9aa8d94
    tools/pt2_comm_tools.py (8d7ff619, with make_dirac_nocheck) must be on Delta in 2pt_production/tools (it is, since 2026-12-01).
