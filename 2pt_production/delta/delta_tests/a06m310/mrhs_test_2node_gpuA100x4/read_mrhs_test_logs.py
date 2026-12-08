#Reads the Slurm .out logs of the mrhs test (mrhs_2, mrhs_3) and of its reference (method_1_reference of the multigrid setup test, mrhs 1)
#and prints, for every log, the numbers the test is about:
#    the multigrid setup lines (seconds of the setup, GPU memory after it),
#    the outer iterations of every column (QUDA's "GCR: Convergence at N iterations" lines, one per column; with mrhs > 1 QUDA adds
#    ", n = <column>," after "iterations", as in tools/check_solver_convergence.py; how many lines per source is printed: 36 expected),
#    QUDA's own seconds per column ("Time = ... secs", printed by PyQUDA after every solve of mrhs columns, divided by mrhs),
#    the wall seconds of the solves per source (the two "INVERT 2 propagagors" lines of a source added: 3 propagators, with the copies),
#    the seconds per source ("UNTIL CONTRACTION"),
#    the GPU memory lines after the solves and at the end of a source, QUDA's own peak ("Device memory used") and the peak of the
#    nvidia-smi file of the run folder (4 GPUs of the first node every 2 s; on Delta only).
#The medians of the seconds leave out the first source of the log (its solves may include QUDA's kernel tuning).
#At the end: one line per log, with the change against the first method_1_reference log.
#MRHS TEST (2026-12-03): renamed copy of ../multigrid_setup_test_2node_gpuA100x4/read_multigrid_setup_test_logs.py (md5 0b280637); changed: the
#logs read (with their mrhs), seconds per column = QUDA's time / mrhs, the wall seconds of the solves, QUDA's peak, the nvidia-smi peak.
#Run from this folder, on Delta or anywhere with Python 3 (no packages), after the jobs:   python3 read_mrhs_test_logs.py
import collections
import glob
import re
import statistics

gcr_line = re.compile(r"GCR: Convergence at (\d+) iterations,(?: n = \d+,)? L2 relative residual: iterated = (\S+), true = (\S+) \(requested = (\S+)\)")      # MRHS TEST: ", n = <column>," when mrhs > 1
setup_lines = ("MULTIGRID n_block_ortho", "COULOMB GAUGE FIXING:", "LOAD GAUGE AND MULTIGRID SETUP:", "AFTER MULTIGRID SETUP:")
columns_per_source = 36                    # 3 propagators x 12 spin-color columns

#(log, mrhs): the reference first
logs = ([(log, 1) for log in sorted(glob.glob("../multigrid_setup_test_2node_gpuA100x4/method_1_reference/logs/*.out"))]
        + [(log, 2) for log in sorted(glob.glob("mrhs_2/logs/*.out"))]
        + [(log, 3) for log in sorted(glob.glob("mrhs_3/logs/*.out"))])

rows = []                                  # (log, mean iterations, seconds per column, wall seconds of the solves per source, seconds per source)
for log, mrhs in logs:
    iterations, residual_ratio, solve_seconds, source_seconds, invert_seconds = [], [], [], [], []
    memory_after_invert, memory_end_of_source = collections.Counter(), collections.Counter()
    largest_after_invert = 0.0
    print(f"== {log}  (mrhs {mrhs})")
    for line in open(log, errors="replace"):
        m = gcr_line.match(line)
        if m:
            iterations.append(int(m.group(1)))
            residual_ratio.append(float(m.group(3)) / float(m.group(4)))      # true residual / requested residual
        if "Device memory used" in line:
            print(f"    QUDA peak: {line.strip()}")
        if not line.startswith("PyQUDA INFO: "):
            continue
        text = line[len("PyQUDA INFO: "):].strip()
        if text.startswith(setup_lines):
            print(f"    {text}")
        m = re.match(r"Time = (\S+) secs, Performance", text)
        if m:
            solve_seconds.append(float(m.group(1)) / mrhs)      # one line per solve of mrhs columns: seconds per column
        m = re.match(r"UNTIL CONTRACTION: (\S+) secs", text)
        if m:
            source_seconds.append(float(m.group(1)))
        m = re.match(r"INVERT 2 propagagors: (\S+) secs", text)
        if m:
            invert_seconds.append(float(m.group(1)))
        if text.startswith("AFTER INVERT:"):
            memory_after_invert[text] += 1
            largest_after_invert = max(largest_after_invert, float(re.search(r"GPU used (\S+) GB", text).group(1)))
        if text.startswith("GPU used"):
            memory_end_of_source[text] += 1

    if not solve_seconds:
        print("    no solve in this log\n")
        continue
    if not iterations:
        iterations = [float("nan")]
        print("    no line matches \"GCR: Convergence at ...\": look at how QUDA wrote them with  grep -m 5 Convergence <log>")
    else:
        histogram = dict(sorted(collections.Counter(iterations).items()))
        print(f"    convergence lines {len(iterations)} ({len(iterations) / max(len(source_seconds), 1):.1f} per source): iterations mean {statistics.mean(iterations):.2f}, min {min(iterations)}, max {max(iterations)}, "
              f"how many solves at each count {histogram}; worst true / requested residual {max(residual_ratio):.4f}, "
              f"solves above the requested residual {sum(ratio > 1 for ratio in residual_ratio)} (must be 0)")
    later_solves = solve_seconds[columns_per_source // mrhs:]
    seconds_per_solve = statistics.median(later_solves) if later_solves else float("nan")
    print(f"    seconds per column, QUDA's own time / mrhs, median after the first source ({len(later_solves)} solves of {mrhs} columns): {seconds_per_solve:.3f}"
          f"   = {12 * seconds_per_solve:.2f} s per propagator")
    invert_per_source = [invert_seconds[i] + invert_seconds[i + 1] for i in range(0, len(invert_seconds) - 1, 2)]      # boosted (2 propagators) + unboosted (1)
    wall_solves = statistics.median(invert_per_source[1:]) if len(invert_per_source) > 1 else float("nan")
    print(f"    wall seconds of the solves per source (3 propagators, with the copies), median after the first source: {wall_solves:.2f}")
    seconds_per_source = statistics.median(source_seconds[1:]) if len(source_seconds) > 1 else float("nan")
    print(f"    seconds per source (UNTIL CONTRACTION), median after the first source ({max(len(source_seconds) - 1, 0)} sources): {seconds_per_source:.2f}")
    for counter in (memory_after_invert, memory_end_of_source):
        if counter:
            text, count = counter.most_common(1)[0]
            print(f"    most frequent memory line ({count} of {sum(counter.values())}): {text}")
    print(f"    largest GPU used after the solves (AFTER INVERT): {largest_after_invert:.1f} GB")
    job_id = log.rsplit("_", 1)[-1].split(".")[0]      # logs/pt2_..._<job id>.out
    for csv in glob.glob(f"/projects/biqz/*/2pt_production/testruns/*_{job_id}/gpu_mem_{job_id}.csv"):
        rows_csv = [line.split(", ") for line in open(csv) if line.count(", ") == 3]      # timestamp, GPU index, used MiB, total MiB
        peak = max(int(row[2].split()[0]) for row in rows_csv)
        print(f"    nvidia-smi peak over {len(rows_csv) // 4} samples (4 GPUs of the first node): {peak} MiB = {peak * 2**20 / 1e9:.1f} GB"
              f" of {rows_csv[0][3].strip()} ({csv})")
    print()
    rows.append((log, statistics.mean(iterations), seconds_per_solve, wall_solves, seconds_per_source))

reference = [row for row in rows if "method_1_reference" in row[0]]
print("SUMMARY: iterations, seconds per column (QUDA), wall seconds of the solves per source, seconds per source"
      + (" (and the change against the first method_1_reference log)" if reference else ""))
for log, mean_iterations, seconds_per_solve, wall_solves, seconds_per_source in rows:
    change = ""
    if reference:
        change = (f"   ({100 * (mean_iterations / reference[0][1] - 1):+.1f} %, {100 * (seconds_per_solve / reference[0][2] - 1):+.1f} %, "
                  f"{100 * (wall_solves / reference[0][3] - 1):+.1f} %, {100 * (seconds_per_source / reference[0][4] - 1):+.1f} %)")
    name = "method_1_reference (mrhs 1)" if "method_1_reference" in log else log.split("/")[0]
    print(f"    {name:28s} {mean_iterations:6.2f} {seconds_per_solve:8.3f} {wall_solves:8.2f} {seconds_per_source:8.2f}{change}")
