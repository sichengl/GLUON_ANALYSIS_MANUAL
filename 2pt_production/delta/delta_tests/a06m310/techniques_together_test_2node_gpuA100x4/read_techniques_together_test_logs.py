#Reads the Slurm .out logs of the a06 techniques together test on Delta and of its references and prints, for every log, the numbers the test is about.
#The references, the same cfg and sources: first the second pass + cache switch test (../second_pass_cache_switch_test_2node_gpuA100x4, job 25015660),
#then the second setup pass alone (../multigrid_setup_test_2node_gpuA100x4/method_2_second_setup_pass, job 24901487). The changes in the summary
#are against the first reference log that is there: 25015660 if it has run, else 24901487.
#    the multigrid values in use, the GPU-aware MPI line of the job script and QUDA's own line, the seconds of the gauge fixing,
#    the multigrid setup lines (seconds of the first setup and of the second and third pass, GPU memory after each),
#    the outer iterations of every column solve (QUDA's "GCR: Convergence at N iterations" lines; 36 column solves per source),
#    QUDA's own seconds per column solve ("Time = ... secs", printed by PyQUDA after every solve),
#    the seconds per source ("UNTIL CONTRACTION"),
#    the seconds of the four parts of a source: source smearing, the solves of one source smearing, sink smearing, contraction section,
#    the GPU memory lines after the solves and at the end of a source.
#The medians of the seconds leave out the first source of the log (its solves may include QUDA's kernel tuning).
#At the end: one line per log, with the change against the reference log.
#PARAM TEST (2026-12-04): renamed copy of ../multigrid_setup_test_2node_gpuA100x4/read_multigrid_setup_test_logs.py (md5 0b280637): the reference
#log is read first, three more setup lines, the GPU-direct line and the gauge-fixing seconds (marked PARAM TEST).
#LEVEL TEST (2026-12-05): renamed copy of ../multigrid_param_test_2node_gpuA100x4/read_multigrid_param_test_logs.py (md5 5fd1e39f): where the
#reference log is, the zero-copy line instead of the GPU-direct line, and log lines are also found when other text stands in front of them
#(marked LEVEL TEST). The same file is in the Delta and the Frontier folder.
#SETTINGS TEST (2026-12-06): renamed copy of ../multigrid_middle_level_test_1node/read_multigrid_middle_level_test_logs.py (md5 b1995757): where the
#reference log is, the GPU-aware MPI lines, and the seconds of the four parts of a source with the contraction section in the summary
#(marked SETTINGS TEST).
#TOGETHER TEST (2026-12-06): renamed copy of frontier/final_production_frontier/8gpu/a06m310/node_settings_test_1node/read_node_settings_test_logs.py
#(md5 10566150): only where the reference logs are (marked TOGETHER TEST).
#Run from this folder, on Delta or anywhere with Python 3 (no packages), after the jobs:   python3 read_techniques_together_test_logs.py
import collections
import glob
import re
import statistics

gcr_line = re.compile(r"GCR: Convergence at (\d+) iterations, L2 relative residual: iterated = (\S+), true = (\S+) \(requested = (\S+)\)")
setup_lines = ("MULTIGRID n_block_ortho", "COULOMB GAUGE FIXING:", "LOAD GAUGE AND MULTIGRID SETUP:", "AFTER MULTIGRID SETUP:",
               "SECOND MULTIGRID SETUP PASS:", "AFTER SECOND SETUP PASS:",
               "MULTIGRID PARAMS", "THIRD MULTIGRID SETUP PASS:", "AFTER THIRD SETUP PASS:")      # PARAM TEST: the last three
reference_logs = (sorted(glob.glob("../second_pass_cache_switch_test_2node_gpuA100x4/logs/*.out"))      # TOGETHER TEST: job 25015660 (second pass + cache switch)
                  + sorted(glob.glob("../multigrid_setup_test_2node_gpuA100x4/method_2_second_setup_pass/logs/*.out")))      # TOGETHER TEST: job 24901487 (second pass)
part_lines = {"SOURCE SMEAR:": "source smearing (2 per source)", "INVERT 2 propagagors:": "solves of one source smearing (2 per source)",
              "SINK SMEAR:": "sink smearing of 2 propagators (4 per source)", "CONTRACT ALL:": "contraction section (4 per source)"}      # SETTINGS TEST: timer text of the main: what it is
columns_per_source = 36                    # 3 propagators x 12 spin-color columns, mrhs 1

rows = []                                  # (log, mean iterations, seconds per column solve, seconds per source, seconds of the gauge fixing, seconds per contraction section)
for log in reference_logs + sorted(log for log in glob.glob("method_*/logs/*.out") if log not in reference_logs):      # the reference first
    iterations, residual_ratio, solve_seconds, source_seconds = [], [], [], []
    gauge_fix_seconds = float("nan")                     # PARAM TEST
    part_seconds = {key: [] for key in part_lines}       # SETTINGS TEST
    memory_after_invert, memory_end_of_source = collections.Counter(), collections.Counter()
    print(f"== {log}")
    for line in open(log, errors="replace"):
        m = gcr_line.search(line)                        # LEVEL TEST: search, not match
        if m:
            iterations.append(int(m.group(1)))
            residual_ratio.append(float(m.group(3)) / float(m.group(4)))      # true residual / requested residual
        if line.startswith(("QUDA_ENABLE_ZERO_COPY=", "QUDA_ENABLE_GDR=")) or "GPU-Direct RDMA" in line:      # SETTINGS TEST: the lines the job script writes, and
            print(f"    {line.strip()}")                                                                       # QUDA's "Enabling GPU-Direct RDMA access" or "Disabling ..."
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
        for key in part_lines:                           # SETTINGS TEST
            if text.startswith(key):
                part_seconds[key].append(float(text[len(key):].split()[0]))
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
    part_median = {}                                     # SETTINGS TEST: the four parts of a source, medians after the first source
    for key, label in part_lines.items():
        per_source = 4 if "4 per source" in label else 2
        later = part_seconds[key][per_source:]
        part_median[key] = statistics.median(later) if later else float("nan")
        print(f"    seconds, {label}, median after the first source ({len(later)}): {part_median[key]:.2f}")
    for counter in (memory_after_invert, memory_end_of_source):
        if counter:
            text, count = counter.most_common(1)[0]
            print(f"    most frequent memory line ({count} of {sum(counter.values())}): {text}")
    print()
    rows.append((log, statistics.mean(iterations), seconds_per_solve, seconds_per_source, gauge_fix_seconds, part_median["CONTRACT ALL:"]))      # SETTINGS TEST

reference = [row for row in rows if row[0] in reference_logs]      # PARAM TEST
print("SUMMARY: iterations per column solve, seconds per column solve, seconds per source, seconds of the gauge fixing, seconds per contraction section"
      + (" (and the change against the reference log)" if reference else ""))
for log, mean_iterations, seconds_per_solve, seconds_per_source, gauge_fix_seconds, contraction_seconds in rows:      # SETTINGS TEST
    change = ""
    if reference:
        change = (f"   ({100 * (mean_iterations / reference[0][1] - 1):+.1f} %, {100 * (seconds_per_solve / reference[0][2] - 1):+.1f} %, "
                  f"{100 * (seconds_per_source / reference[0][3] - 1):+.1f} %, {100 * (gauge_fix_seconds / reference[0][4] - 1):+.1f} %, "
                  f"{100 * (contraction_seconds / reference[0][5] - 1):+.1f} %)")      # SETTINGS TEST
    name = "reference: " + log.split("/logs/")[0].split("/")[-1] if log in reference_logs else log.split('/')[0]      # LEVEL TEST
    print(f"    {name:42s} {mean_iterations:6.2f} {seconds_per_solve:8.3f} {seconds_per_source:8.2f} {gauge_fix_seconds:8.1f} {contraction_seconds:7.2f}{change}")      # SETTINGS TEST
