Contraction line timing test (written 2026-12-01). Delta, one A100, a few minutes. No production file is read or changed.

WHY
One contraction section ("CONTRACT ALL": one source smearing x one sink smearing, 3 sink gammas x 3 source gammas, pion + proton, 99 momenta)
takes 1.06 s on a09m310 (4 A100) and 2.52 s on a06m310 (8 A100). A source has N x N sections for N smearings: 4 in the production (26 % of the
a06m310 source time on 2 gpuA100x4 nodes), 64 in the eight-smearing tuning run.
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
    quota                                   (the run folder and the logs are on /projects: submit only if /projects/biqz is below its limit)
    mkdir -p logs
    sbatch contraction_line_timing_test.sh
Result: the tables in logs/contraction_line_timing_test_<jobid>.out (four runs: a09m310 size, a06m310 size, and both again with
CUPY_ACCELERATORS=cub,cutensor). 1 GPU for at most 20 minutes: at most 0.33 charged hours (expected: a few minutes).

HOW TO READ IT
1. CHECK lines: all four must be rounding: a few 1e-14 or smaller at these sizes (numpy on the Mac, one step of the real size: 0.7e-14 ..
   2.6e-14; ~1e-15 only on tiny lattices). A wrong ordering gives about 1. If a line is above 1e-10, ordering B is wrong and its times
   mean nothing.
2. TOTAL of A against the production: 1.06 s (run 1, a09m310) and 2.52 s (run 2, a06m310). Within about 10 % is a good match. The test
   leaves out the source gamma of the five other kinematic cases (90 of the production's 108 short einsum calls per section; their arithmetic
   is 0.03 % of the five lines, their cost is per call), which pulls the total down; the wait after every timed line pushes it up a little.
   Yardstick for the left-out part: 5 x the line "source gamma, plain case only". If the total is far off, the test does not represent
   the production: stop here.
3. The shares of the lines of A. Operation counts (opt_einsum, per site and sink gamma, 84,672 in all) for comparison:
       diquark 16.7 %, pion 6.5 %, first Wick term 8.5 %, second Wick term 8.5 %, proton phase sum 59.9 %
4. A / B. By operation count: 2.4 with the 99 phases, 3.3 with the sums one direction at a time. Decide with the first one: CHANGE 1 and 2
   work on the production arrays as they are. The second one also needs the smeared propagators kept in the order t, z, y, x after the
   sink smearing (see the note on w in the header of the python file): its row shows what more that would give.
       A / B of 2 or more        -> the time follows the operation count; reordering the einsums in the production is worth it
                                    (next step: the exact lines to change, printed for you to apply and test against the production output).
       A / B between 1.5 and 2   -> a section goes from T to about T x B / A: decide with the saved seconds per source.
       A / B below about 1.5     -> reordering gains little. Look at the lines of B: if "diquark" + "proton first Wick term" are most of
                                    the total of B, the time is in the lines that do not change and only a different kind of contraction
                                    code (a compiled per-site kernel) would gain; if the new lines of B are the slow ones, it is the way
                                    they are written that needs another look, not the idea of reordering.
5. Runs 3 and 4 against runs 1 and 2: whether cuTENSOR changes anything. Look at "cuTENSOR Version" in the configuration block printed at
   the top of each run: if it is None, this cupy has no cuTENSOR library and runs 3 and 4 are plain repeats of runs 1 and 2.

CHECKED ON THE MAC (numpy, results only, never timing): orderings A and B agree to 5e-16 .. 2e-15 on 4^3 x 4, 6^3 x 3 (last step shorter than
nt_chunk) and 8^3 x 2, and to 0.7e-14 .. 2.6e-14 on one step of the real sizes (32^3, 48^3); two deliberately wrong copies (sign of the second
Wick term; momentum order of the one-direction sum) are caught by the CHECK lines (differences 0.8 and 1.3). Three independent reviews
(2026-12-01): the five lines of ordering A are character-identical to the production's; ordering A agrees with the text of the production
lines run in PyQUDA's real even / odd layout with its MomentumPhase formula (4e-15 .. 1.8e-14, seven lattices); orderings A and B agree with
an independently written reference; the gamma matrices are bit-identical to PyQUDA's; the job script was run with stub commands (exit codes,
run folder, links); the cupy calls were read against the cupy 13 source.
NOT CHECKED: anything on a GPU (cupy itself, the job script on Delta, the GPU memory: estimated about 15 GB in use at the a06m310 size, of 40).
