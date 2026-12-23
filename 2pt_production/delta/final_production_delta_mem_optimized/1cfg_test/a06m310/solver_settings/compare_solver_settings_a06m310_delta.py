#Table of all settings of one solver settings test job: seconds and iterations per solve, setup time, GPU memory, and the solutions against S1.
#usage: python compare_solver_settings_a06m310_delta.py <job output folder>
import json, os, re, sys
import numpy as np

out_dir = sys.argv[1]
SETTINGS = {"S1": "production: time-only grid, memory pool off", "S2": "S1 + memory pool on", "S3": "grid 1 1 2 4, grid_map minimize, other blocks",
            "S4": "grid 1 1 2 4, grid_map default, other blocks", "S5": "time-only grid, other blocks", "S6": "S3 + memory pool on"}
SOLVER_TOLERANCE, LIMIT = 1e-8, 1e-6                  # a09m310's solver tolerance; largest relative difference of the solutions per time slice
table, start, end, code = {}, {}, {}, {}
for line in open(f"{out_dir}/setting_times.txt"):
    word = line.split()                              # SETTING <name> START <unix s>  or  SETTING <name> END <unix s> EXIT <code>
    if word[2] == "START":
        start[word[1]] = int(word[3])
    else:
        end[word[1]], code[word[1]] = int(word[3]), int(word[5])
reference = np.load(f"{out_dir}/S1/solutions.npz") if os.path.exists(f"{out_dir}/S1/solutions.npz") else None
for name in SETTINGS:
    if name not in start:
        continue
    log = open(f"{out_dir}/{name}.log", errors="replace").read()
    twelve = [float(v) for v in re.findall(r"TWELVE SOLVES .*?: ([0-9.eE+-]+) secs", log)][2:]                       # without the first position
    gcr = [(int(a), float(b), float(c)) for a, b, c in re.findall(r"GCR: Convergence at (\d+) iterations,(?: n = \d+,)? L2 relative residual: iterated = \S+, true = (\S+) \(requested = (\S+)\)", log)]
    inside = [float(v) for v in re.findall(r"Time = ([0-9.]+) secs, Performance", log)][24:]                         # QUDA's own time of one solve
    r = {"exit": code.get(name), "wall_s": end[name] - start[name] if name in end else None, "s_per_solve": float(np.median(twelve)) / 12 if twelve else None,
         "s_per_solve_QUDA": float(np.median(inside)) if inside else None, "iterations": float(np.mean([g[0] for g in gcr])) if gcr else None,
         "bad_solves": sum(not g[1] <= 1.5 * g[2] for g in gcr) if gcr else None, "solver_tolerance": max(g[2] for g in gcr) if gcr else None,
         "setup_s": sum(float(v) for v in re.findall(r"(?:MULTIGRID SETUP|SETUP PASS): ([0-9.eE+-]+) secs", log)),
         "memory_GB": max([float(v) for v in re.findall(r"GPU used ([0-9.]+) GB", log)], default=None), "largest_difference": None}
    if reference is not None and os.path.exists(f"{out_dir}/{name}/solutions.npz"):
        own = np.load(f"{out_dir}/{name}/solutions.npz")
        norm = np.abs(own["norm"] / reference["norm"] - 1).max()                                                      # (position and sign, t)
        a, b = reference["trace"], own["trace"]                                                                       # (position and sign, t, 4, 4, 3, 3)
        r["largest_difference"] = float(max(norm, (np.abs(a - b).max(axis=(2, 3, 4, 5)) / np.abs(a).max(axis=(2, 3, 4, 5))).max()))
    table[name] = r
peak = {name: 0.0 for name in table}
for line in open(f"{out_dir}/gpu_mem.csv", errors="replace"):
    try:
        t, gpu, used = line.split(",")
        t, used = int(t), float(used)
    except ValueError:
        continue
    for name in table:
        if start[name] <= t <= end.get(name, t):
            peak[name] = max(peak[name], used / 1e9)
print(f"job output folder {out_dir}\n")
for name in table:
    table[name]["peak_memory_GB"] = peak[name]
    print(f"  {name}  {SETTINGS[name]}")
print(f"\n  {'':22s}" + "".join(f"{name:>10s}" for name in table))
for key, fmt in [("exit", "{:d}"), ("wall_s", "{:d}"), ("s_per_solve", "{:.3f}"), ("s_per_solve_QUDA", "{:.3f}"), ("iterations", "{:.2f}"), ("bad_solves", "{:d}"), ("solver_tolerance", "{:.0e}"),
                 ("setup_s", "{:.1f}"), ("memory_GB", "{:.1f}"), ("peak_memory_GB", "{:.1f}"), ("largest_difference", "{:.1e}")]:
    print(f"  {key:22s}" + "".join(f"{'-' if table[name][key] is None else fmt.format(table[name][key]):>10s}" for name in table))
base = table.get("S1", {}).get("s_per_solve")
if base:
    print(f"  {'time against S1':22s}" + "".join(f"{'-' if table[name]['s_per_solve'] is None else '%+.0f %%' % (100 * (table[name]['s_per_solve'] / base - 1)):>10s}" for name in table))
good = {name: r["exit"] == 0 and r["bad_solves"] == 0 and r["solver_tolerance"] == SOLVER_TOLERANCE and r["largest_difference"] is not None and r["largest_difference"] <= LIMIT for name, r in table.items()}
print(f"\nRESULT {'PASS' if len(table) == len(SETTINGS) and all(good.values()) else 'REVIEW'}" + "".join(f"  {name} not usable" for name in good if not good[name]) + "".join(f"  {name} did not run" for name in SETTINGS if name not in table))
json.dump(table, open(f"{out_dir}/compare_result.json", "w"), indent=1)
