#Checks, in the Slurm .out logs of the 2pt jobs, that every QUDA solve converged. Written 2026-11-29 for the runs without QUDA's multigrid
#self-test (make_dirac_nocheck in pt2_comm_tools.py): with the self-test off, a bad multigrid setup would only show as solves that do not
#reach the requested residual, so a cfg with any such solve is not used.
#QUDA prints one line per solve at the end of every solve, also when it stops at maxiter (PrintSummary in QUDA's lib/solver.cpp):
#    GCR: Convergence at 15 iterations, L2 relative residual: iterated = 2.953569e-09, true = 2.953569e-09 (requested = 1.000000e-08)
#with ", n = <rhs>," after "iterations" when mrhs > 1, and the line "WARNING: Exceeded maximum iterations <maxiter>" when a solve hits
#maxiter (lib/inv_gcr_quda.cpp). Only lines that start with these words are counted: the solves inside the multigrid (coarse levels)
#would carry a "MG level ..." prefix. The cfg of a solve is the last "READ GAUGE #<cfg>" line above it.
#Run anywhere with Python 3 (no packages), e.g. in the logs folder of a job:
#    python3 check_solver_convergence.py *.out
#Give it the logs of one ensemble and stream at a time: the cfg numbers repeat across ensembles (a06 and a04 both start at 1002).
#Prints one line per log and cfg: solves, largest number of iterations, worst true / requested residual, bad solves, maxiter hits, and
#whether the cfg finished in that log. Then the cfgs to drop: a cfg is dropped if any of its solves in any log has a true residual above
#the requested one or not a number, or hit maxiter (a rerun keeps the t_src saved by the earlier job, so every log counts).
import math
import re
import sys

summary = re.compile(r"GCR: Convergence at (\d+) iterations,(?: n = \d+,)? L2 relative residual: iterated = (\S+), true = (\S+) \(requested = (\S+)\)")
drop = set()
for log in sys.argv[1:]:
    cfg = None
    stats = {}                                   # cfg -> [solves, largest iterations, worst true/requested, bad solves, maxiter hits, finished]
    for line in open(log, errors="replace"):
        m = re.search(r"READ GAUGE #(\d+)", line)
        if m:
            cfg = m.group(1)
            stats.setdefault(cfg, [0, 0, 0.0, 0, 0, False])
            continue
        if cfg is None:
            continue
        s = stats[cfg]
        if f"END CFG #{cfg}" in line:
            s[5] = True
        if line.startswith("WARNING: Exceeded maximum iterations"):
            s[4] += 1
        m = summary.match(line)
        if m:
            iterations, true, requested = int(m.group(1)), float(m.group(3)), float(m.group(4))
            s[0] += 1
            s[1] = max(s[1], iterations)
            if math.isfinite(true):
                s[2] = max(s[2], true / requested)
            if not math.isfinite(true) or true > requested:
                s[3] += 1
        elif line.startswith("GCR: Convergence"):         # a summary line that cannot be read counts as a bad solve
            s[0] += 1
            s[3] += 1
    for c, (n, it_max, worst, bad, maxiter_hits, finished) in stats.items():
        print(f"{log}  cfg {c}: {n} solves, max {it_max} iterations, worst true/requested {worst:.3f}, bad solves {bad}, "
              f"maxiter hits {maxiter_hits}, {'finished' if finished else 'not finished'}")
        if bad or maxiter_hits:
            drop.add(c)
print(f"\ncfgs to drop (a solve above the requested residual or not a number, or at maxiter): {' '.join(sorted(drop, key=int)) if drop else 'none'}")
