Contraction line timing test (written 2026-12-01). Delta, one A100, a few minutes. No production file is read or changed.

WHY
One contraction section ("CONTRACT ALL": one source smearing x one sink smearing, 3 sink gammas x 3 source gammas, pion + proton, 99 momenta)
takes 1.06 s on a09m310 (4 A100) and 2.52 s on a06m310 (8 A100); four sections per source are 26 % of the a06m310 source time on 2 gpuA100x4 nodes.
By operation count 60 % of a section is the proton sum over sites with the 99 phases (line 299), but nobody has timed the lines one by one.
The test answers: (1) which line takes the time, (2) how much faster the same numbers come out when the einsums are reordered.

WHAT RUNS
contraction_line_timing_test.py, on random propagators of the production shape of one GPU (einsum does the same arithmetic for any numbers):
    ordering A   the five production lines, copied from a09m310/delta_2pt_production_a09m310_stream_e_direction_x/
                 2pt_coulomb_boosted_sepq_3072srcs_delta_final_a09m310_streame.py (md5 93906d35), lines 289, 293, 297, 298, 299, a timer around each
    ordering B   CHANGE 1: second Wick term = first term with two spin indices exchanged (no second contraction)
                 CHANGE 2: source gamma contracted at the site, before the sum over sites with the phases
                 CHANGE 3: that sum timed twice: with the 99-phase array as now, and one direction at a time (three small tables)
It prints the seconds of every line for each timed pass (the first pass is a warm-up and is not shown), the totals, A / B, and the largest
difference between the orderings.

HOW TO RUN (on Delta, from this folder)
    mkdir -p logs
    sbatch contraction_line_timing_test.sh
Result: the tables in logs/contraction_line_timing_test_<jobid>.out (four runs: a09m310 size, a06m310 size, and both again with
CUPY_ACCELERATORS=cutensor). 1 GPU for at most 20 minutes: at most 0.33 charged hours.

HOW TO READ IT
1. CHECK lines: all four must be ~1e-15. If not, ordering B is wrong and its times mean nothing.
2. TOTAL of A against the production: 1.06 s (run 1, a09m310) and 2.52 s (run 2, a06m310). It should be close and a little below (the test
   has the source gamma of the plain case only). If it is far off, the test does not represent the production: stop here.
3. The shares of the lines of A. Operation counts (opt_einsum, per site and sink gamma, 84,672 in all) for comparison:
       diquark 16.7 %, pion 6.5 %, first Wick term 8.5 %, second Wick term 8.5 %, proton phase sum 59.9 %
4. A / B. By operation count: 2.4 with the 99 phases, 3.3 with the sums one direction at a time.
       A / B close to these (2 or more)  -> the time follows the operation count; reordering the einsums in the production is worth it
                                           (next step: the exact lines to change, printed for you to apply and test against the production output).
       A / B below about 1.5             -> the time is in the lines that do not change (diquark, first Wick term); reordering gains little and
                                           only a different kind of contraction code (a compiled per-site kernel) would.
5. Runs 3 and 4 against runs 1 and 2: whether cuTENSOR changes anything ("cuTENSOR Version" in the configuration block printed at the top
   of each run says whether this cupy has it).

CHECKED ON THE MAC (numpy, results only, never timing): orderings A and B agree to 5e-16 .. 2e-15 on 4^3 x 4, 6^3 x 3 (last step shorter than
nt_chunk) and 8^3 x 2; two deliberately wrong copies (sign of the second Wick term; momentum order of the one-direction sum) are caught by the
CHECK lines (differences 0.8 and 1.3). The reordering was also compared with the text of the production script in PyQUDA's real even / odd
layout (2026-12-01, agreement 7e-14 of the largest entry).
NOT CHECKED: anything on a GPU (cupy, the job script on Delta, the memory at the a06m310 size: estimated about 20 GB of 40).
