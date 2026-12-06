#Reads the Slurm .out logs of the multigrid middle level test and of its reference and prints, for every log, the numbers the test is about.
#The reference: on Frontier method_0_reference of this folder; on Delta (no such folder) the multigrid setup test's method_2_second_setup_pass,
#job 24901487.
#    the multigrid values in use, the zero-copy line of the job script, the seconds of the gauge fixing (the same work in every run: a check of the node speed),
#    the multigrid setup lines (seconds of the first setup and of the second and third pass, GPU memory after each),
#    the outer iterations of every column solve (QUDA's "GCR: Convergence at N iterations" lines; 36 column solves per source),
#    QUDA's own seconds per column solve ("Time = ... secs", printed by PyQUDA after every solve),
#    the seconds per source ("UNTIL CONTRACTION"),
#    the GPU memory lines after the solves and at the end of a source.
#The medians of the seconds leave out the first source of the log (its solves may include QUDA's kernel tuning).
#At the end: one line per log, with the change against the reference log.
#PARAM TEST (2026-12-04): renamed copy of ../multigrid_setup_test_2node_gpuA100x4/read_multigrid_setup_test_logs.py (md5 0b280637): the reference
#log is read first, three more setup lines, the GPU-direct line and the gauge-fixing seconds (marked PARAM TEST).
#LEVEL TEST (2026-12-05): renamed copy of ../multigrid_param_test_2node_gpuA100x4/read_multigrid_param_test_logs.py (md5 5fd1e39f): where the
#reference log is, the zero-copy line instead of the GPU-direct line, and log lines are also found when other text stands in front of them
#(marked LEVEL TEST). The same file is in the Delta and the Frontier folder.
#Run from this folder, on the cluster or anywhere with Python 3 (no packages), after the jobs:   python3 read_multigrid_middle_level_test_logs.py
import collections
import glob
import re
import statistics

gcr_line = re.compile(r"GCR: Convergence at (\d+) iterations, L2 relative residual: iterated = (\S+), true = (\S+) \(requested = (\S+)\)")
setup_lines = ("MULTIGRID n_block_ortho", "COULOMB GAUGE FIXING:", "LOAD GAUGE AND MULTIGRID SETUP:", "AFTER MULTIGRID SETUP:",
               "SECOND MULTIGRID SETUP PASS:", "AFTER SECOND SETUP PASS:",
               "MULTIGRID PARAMS", "THIRD MULTIGRID SETUP PASS:", "AFTER THIRD SETUP PASS:")      # PARAM TEST: the last three
reference_logs = (sorted(glob.glob("method_0_reference/logs/*.out"))      # LEVEL TEST: Frontier, the reference job of this folder
                  or sorted(glob.glob("../multigrid_setup_test_2node_gpuA100x4/method_2_second_setup_pass/logs/*.out")))      # Delta: job 24901487
columns_per_source = 36                    # 3 propagators x 12 spin-color columns, mrhs 1

rows = []                                  # (log, mean iterations, seconds per column solve, seconds per source, seconds of the gauge fixing)
for log in reference_logs + sorted(log for log in glob.glob("method_*/logs/*.out") if log not in reference_logs):      # the reference first
    iterations, residual_ratio, solve_seconds, source_seconds = [], [], [], []
    gauge_fix_seconds = float("nan")                     # PARAM TEST
    memory_after_invert, memory_end_of_source = collections.Counter(), collections.Counter()
    print(f"== {log}")
    for line in open(log, errors="replace"):
        m = gcr_line.search(line)                        # LEVEL TEST: search, not match
        if m:
            iterations.append(int(m.group(1)))
            residual_ratio.append(float(m.group(3)) / float(m.group(4)))      # true residual / requested residual
        if line.startswith("QUDA_ENABLE_ZERO_COPY="):   # LEVEL TEST: the line the job script writes ("QUDA_ENABLE_ZERO_COPY=1 ..." or "=not set ...")
            print(f"    {line.strip()}")
        if "PyQUDA INFO: " not in line:                  # LEVEL TEST: the text may follow a progress bar on the same line
            continue
        text = line.split("PyQUDA INFO: ", 1)[1].strip()
        if text.startswith(setup_lines):
            print(f"    {text}")
        m = re.match(r"Time = (\S+) secs, Performance", text)
        if m:
            solve_seconds.append(float(m.group(1)))
        m = re.match(r"COULOMB GAUGE FIXING: (\S+) secs", text)      # PARAM TEST
        if m:
            gauge_fix_seconds = float(m.group(1))
        m = re.match(r"UNTIL CONTRACTION: (\S+) secs", text)
        if m:
            source_seconds.append(float(m.group(1)))
        if text.startswith("AFTER INVERT:"):
            memory_after_invert[text] += 1
        if text.startswith("GPU used"):
            memory_end_of_source[text] += 1

    if not iterations:
        print("    no solve in this log\n")
        continue
    histogram = dict(sorted(collections.Counter(iterations).items()))
    print(f"    column solves {len(iterations)}: iterations mean {statistics.mean(iterations):.2f}, min {min(iterations)}, max {max(iterations)}, "
          f"how many solves at each count {histogram}; worst true / requested residual {max(residual_ratio):.4f}, "
          f"solves above the requested residual {sum(ratio > 1 for ratio in residual_ratio)} (must be 0)")
    later_solves = solve_seconds[columns_per_source:]
    seconds_per_solve = statistics.median(later_solves) if later_solves else float("nan")
    print(f"    seconds per column solve, QUDA's own time, median after the first source ({len(later_solves)} solves): {seconds_per_solve:.3f}"
          f"   = {12 * seconds_per_solve:.2f} s per propagator")
    seconds_per_source = statistics.median(source_seconds[1:]) if len(source_seconds) > 1 else float("nan")
    print(f"    seconds per source (UNTIL CONTRACTION), median after the first source ({max(len(source_seconds) - 1, 0)} sources): {seconds_per_source:.2f}")
    for counter in (memory_after_invert, memory_end_of_source):
        if counter:
            text, count = counter.most_common(1)[0]
            print(f"    most frequent memory line ({count} of {sum(counter.values())}): {text}")
    print()
    rows.append((log, statistics.mean(iterations), seconds_per_solve, seconds_per_source, gauge_fix_seconds))

reference = [row for row in rows if row[0] in reference_logs]      # PARAM TEST
print("SUMMARY: iterations per column solve, seconds per column solve, seconds per source, seconds of the gauge fixing"
      + (" (and the change against the reference log)" if reference else ""))
for log, mean_iterations, seconds_per_solve, seconds_per_source, gauge_fix_seconds in rows:
    change = ""
    if reference:
        change = (f"   ({100 * (mean_iterations / reference[0][1] - 1):+.1f} %, {100 * (seconds_per_solve / reference[0][2] - 1):+.1f} %, "
                  f"{100 * (seconds_per_source / reference[0][3] - 1):+.1f} %, {100 * (gauge_fix_seconds / reference[0][4] - 1):+.1f} %)")
    name = "reference: " + log.split("/logs/")[0].split("/")[-1] if log in reference_logs else log.split('/')[0]      # LEVEL TEST
    print(f"    {name:42s} {mean_iterations:6.2f} {seconds_per_solve:8.3f} {seconds_per_source:8.2f} {gauge_fix_seconds:8.1f}{change}")
