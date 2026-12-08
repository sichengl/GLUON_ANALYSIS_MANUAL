#Reads the Slurm .out logs of the cache-switch test and of the validated run it is compared with (job 24807018), and prints the median seconds of
#every timed step of a source, per source smearing (SOURCE SMEAR, INVERT) or sink smearing (SINK SMEAR, CONTRACT ALL), the seconds per source
#(UNTIL CONTRACTION), the cache preference line and the most frequent GPU memory lines. The medians leave out the first source of each log
#(its kernels may still be tuned). At the end: one line per step, the test against the reference.
#Run from this folder, on Delta or anywhere with Python 3 (no packages), after the job:
#    python3 read_cache_switch_test_logs.py                          the test log(s) in logs/ against the 24807018 log of the validated run
#    python3 read_cache_switch_test_logs.py <reference log> <test log>      any two logs
import collections
import glob
import re
import statistics
import sys

if len(sys.argv) == 3:
    reference_log, test_logs = sys.argv[1], [sys.argv[2]]
else:
    reference_log = "../2node_gpuA100x4/method_3_hostpark/logs/pt2_a06m310_2node_gpuA100x4_method_3_hostpark_24807018.out"
    test_logs = sorted(glob.glob("logs/pt2_a06m310_cache_switch_test_*.out"))
    assert test_logs, "no test log in logs/ yet"

def read_log(log):
    seconds = collections.defaultdict(list)          # step label -> seconds of every source after the first
    memory = collections.Counter()                   # memory line -> how often
    cache_lines = []
    sources_done, src_name, snk_name = 0, None, None
    for line in open(log, errors="replace"):
        if not line.startswith("PyQUDA INFO: "):
            continue
        text = line[len("PyQUDA INFO: "):].strip()
        if text.startswith("CACHE PREFERENCE"):
            cache_lines.append(text)
        m = re.match(r"SRC SMEARING: (\S+)", text)
        if m:
            src_name = m.group(1)
        m = re.match(r"SINK SMEARING: (\S+)", text)
        if m:
            snk_name = m.group(1)
        m = re.match(r"(SOURCE SMEAR|INVERT 2 propagagors|SINK SMEAR|CONTRACT ALL|UNTIL CONTRACTION): (\S+) secs", text)
        if m:
            step, value = m.group(1), float(m.group(2))
            label = {"SOURCE SMEAR": f"SOURCE SMEAR  source {src_name}", "INVERT 2 propagagors": f"INVERT        source {src_name}",
                     "SINK SMEAR": f"SINK SMEAR    sink {snk_name}", "CONTRACT ALL": f"CONTRACT ALL  source {src_name} sink {snk_name}",
                     "UNTIL CONTRACTION": "UNTIL CONTRACTION (seconds per source)"}[step]
            if sources_done >= 1:
                seconds[label].append(value)
            if step == "UNTIL CONTRACTION":
                sources_done += 1
        if text.startswith(("AFTER INVERT:", "GPU used")):
            memory[text] += 1
    return seconds, memory, cache_lines, sources_done

reference = read_log(reference_log)
for test_log in test_logs:
    test = read_log(test_log)
    for name, (seconds, memory, cache_lines, sources_done) in [(reference_log, reference), (test_log, test)]:
        print(f"== {name}: {sources_done} sources")
        for text in cache_lines or ["no CACHE PREFERENCE line (the validated code has none)"]:
            print(f"    {text}")
        for text, count in memory.most_common(2):
            print(f"    memory line, {count} of {sum(memory.values())}: {text}")
    print(f"\nMEDIAN SECONDS (sources after the first)                reference     test   test / reference")
    for label in sorted(set(reference[0]) | set(test[0])):
        ref_values, test_values = reference[0].get(label, []), test[0].get(label, [])
        ref_median = statistics.median(ref_values) if ref_values else float("nan")
        test_median = statistics.median(test_values) if test_values else float("nan")
        print(f"    {label:56s} {ref_median:8.3f} {test_median:8.3f}   {test_median / ref_median:6.3f}   ({len(ref_values)} / {len(test_values)} values)")
    print()
