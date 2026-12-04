Contraction rewrite timing test (written 2026-12-02). Delta, one A100, a few minutes. No production file is read or changed.
A new version of ../contraction_line_timing_test (which stays as it is, with its result below).

WHAT THE FIRST TEST FOUND (Delta job 24848938, 2026-12-01, one A100, random propagators, no QUDA)
    total of the five production lines:  0.587 s (a09m310 size)   1.384 s (a06m310 size)
    the production's CONTRACT ALL:       1.06 s                   2.52 s                    -> the test is only 55 % of the production at both sizes
    shares of the lines: diquark 29-32 %, pion 19-21 %, first Wick term 16-18 %, second Wick term 20-22 %, proton phase sum 10-13 %
    reordered lines (second Wick term from the first, source gamma before the phase sum): 1.24-1.25 times faster only
    with CUPY_ACCELERATORS=cub,cutensor: slower (0.786 s and 1.635 s). Leave that variable unset.
Reading: the time follows the bytes copied, not the operations. For every step that keeps the site indices cupy copies both propagator-sized
arrays (rearranged) and then does one tiny matrix product per site; the copies are repeated for each sink gamma. And inside the production
(QUDA and MPI in the process) the same lines take 1.8 times longer per site, for a reason that reading the code did not show: on Delta the
a06m310 section is 0.140 s per local time slice at 18, 12 and 6 slices, so nothing fixed per section is hiding there.

WHAT THIS TEST ASKS
1. How fast are the same numbers with fewer copies? ORDERING C in contraction_rewrite_timing_test.py:
       pion     the color sum once at each site as a matrix product, then the 3 x 3 gamma pairs as one more matrix product
       proton   the sink gammas through one call (--gamma_group 3) or one at a time with the same lines (--gamma_group 1, less memory);
                the second Wick term from the first; the source gamma at the site, before the sum over sites with the 99 phases
   Predicted from the bytes (a model, never run on a GPU): the a06m310 section 1.38 s -> about 0.65 to 0.8 s with the sink gammas in one call.
2. Why 1.8 times longer inside the production? The same test with QUDA's start-up state in the process (--state):
       plain              nothing else (runs 1 to 7)
       prefer_l1          the one device setting QUDA makes when it starts (cudaDeviceSetCacheConfig(cudaFuncCachePreferL1)), set by hand
       quda               PyQUDA + QUDA initialized on this GPU with core.init, as the production does
       quda_prefer_none   as quda, then that setting put back to the driver's default

HOW TO RUN (on Delta, from this folder)
    quota                                   (the run folder and the logs are on /projects: submit only if /projects/biqz is below its limit)
    mkdir -p logs
    sbatch contraction_rewrite_timing_test.sh
Eleven runs in logs/contraction_rewrite_timing_test_<jobid>.out (listed at the top of the job script): a06m310, a04m310 and a09m310 sizes of one
GPU, the a06m310 piece of 6 time slices with nt_chunk 1 and 4, then the states. 1 GPU for at most 30 minutes: at most 0.5 charged hours (expected: a few minutes).

HOW TO READ IT
1. CHECK lines of every run: rounding, a few 1e-14 or smaller (numpy on the Mac, tiny lattices: 6e-16 .. 5e-15). A wrong line gives about 1.
   Above 1e-10: ordering C is wrong and its times mean nothing.
2. Runs 1, 3, 5, TOTAL of A: should repeat the first test (1.384 s for run 1, 0.587 s for run 5) within a few per cent. Run 3 is new: the
   a04m310 size of one GPU of 48 (the production's CONTRACT ALL is 1.32 s; 55 % of it would be about 0.73 s). With nt_chunk 1 the time goes
   with the number of local time slices: on 32 GPUs (6 local slices) the a04m310 section is 1.5 times run 3's.
   Runs 6 and 7 are the one lattice piece the production ran with both nt_chunk 1 (0.84 s) and nt_chunk 4 (0.91 s): if the TOTAL of A is the
   same fraction of the production in both (and in runs 1, 3, 5), the extra time of the production goes with the sites, not with the number
   of contraction steps.
3. A / C in runs 1 to 7: what the rewrite gains on one GPU, line by line. The line "pion with einsum instead" is the pion of ordering C written
   with two einsum calls instead of the matrix products: if it is as fast, it is the simpler one to put into the production.
4. GPU MEMORY line: what ordering C needs on top of the propagators and phases, against ordering A, with the sink gammas in one call (runs 1, 3, 5)
   and one at a time (runs 2, 4, 6, 7). The number is what cupy holds (arrays in use + freed blocks it keeps), about 1.3 to 1.6 times the bytes
   alive at the worst moment. Expected from the list of arrays, bytes alive per site of one contraction step: ordering A 25 kB, ordering C one
   at a time 25 kB (the same), ordering C in one call 49 kB. The production has to fit this next to QUDA's memory (a06m310 on 8 A100: about 20 GB are taken after the solves;
   a04m310 on 48 A100: 18 to 30 GB depending on the method). If "in one call" does not fit, runs 2 and 4 show what "one at a time" still gains.
5. Runs 8 to 11 against run 1 (and run 11 against run 3), TOTAL of A:
       run 9 (quda) close to 2.52 s, run 1 close to 1.38 s    -> starting QUDA in the process is what slows the lines down. Then:
            run 8 (prefer_l1) also slow                                   -> it is that one setting. If run 10 (quda_prefer_none) is fast,
                                                                             one line after core.init puts it back
                                                                             (to be tried in a short production run before anything is changed:
                                                                             QUDA's own kernels may rely on it)
                                                                             If run 10 is still slow, value 0 ("no preference") does not undo it
                                                                             (NVIDIA: with 0 a launch prefers not to change the configuration)
                                                                             and another value has to be tried.
            run 8 fast                                                     -> something else in QUDA's start (compare the lists
                                                                             "CUDA libraries loaded in this process" of runs 1 and 9)
       run 9 close to run 1                                   -> QUDA's start is not the cause; what is left is the state after real solves
                                                                 (20 to 30 GB of QUDA memory on the GPU, so that cupy may have to free and
                                                                 allocate again in every step; all GPUs of the node busy). The next step is
                                                                 then the five timers inside a short production run.
   The lines "cache preference of the CUDA context" show the setting itself: 0 in runs 1 to 7, 2 in run 8, and in run 9 whatever QUDA left.
   The same factor on all lines of A points to the GPU as a whole; a factor on some lines only points to the routine those lines use.
6. Ordering C in runs 9 and 11: whether the rewrite keeps its gain in the production's state.

CHECKED ON THE MAC (numpy, results only, never timing): orderings A and C and the einsum version of the pion agree to 6e-16 .. 5e-15 on
4^3 x 4 (nt_chunk 4), 6^3 x 3 (nt_chunk 2, last step shorter, sink gammas one at a time), 8^3 x 2 (nt_chunk 1) and 16^3 x 1.
Reviewed 2026-12-03 against the cupy 14.2.0 source, NVIDIA's driver documentation and the PyQUDA source: every statement of ordering C runs in
cupy as in numpy; the driver calls and the values 0 to 3 are right; core.init runs on one GPU without a lattice; all eleven runs fit a 40 GB
A100 (most bytes alive: run 3, 19 GB).
NOT CHECKED: anything on a GPU (the times, the real memory, whether the cache preference changes the speed at all: NVIDIA calls it "only a
preference").
