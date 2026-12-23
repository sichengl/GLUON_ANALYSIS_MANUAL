#Read one speed test job: every arm ran on the same cfg and the same source positions, one arm after the other on the same nodes.
#  1. SPEED: seconds per source position and boost direction, the solves in it, seconds and iterations per solve, setup times, GPU memory
#  2. OUTPUT: direction z of every arm against arm A, for every pair and tsep: max |A - X| / max |A| over the smearings, gammas and spins
#  3. x and y of arm B against its z at the same lattice momenta (the unboosted smearing does not know the boost direction)
#usage: python compare_<test>.py <job output folder>       (the job script runs it at the end)
import glob, json, os, re, sys
import h5py
import numpy as np

out_dir = sys.argv[1]
ARMS = {"A": ("present code, z", "z"),                       # arm -> (what it is, boost directions it measures)
        "B": ("new code, x + y + z in one run", "xyz"),
        "C": ("new code, z, multigrid in single instead of half precision", "z"),
        "D": ("new code, z, third multigrid setup pass", "z"),
        "E": ("new code, z, 4 columns solved together", "z"),
        "F": ("new code, z, QUDA memory pool on", "z")}
COST_FACTOR, COST_UNIT = 4, "node-hours, 4 nodes"
SOLVER_TOLERANCE = 1e-8                  # the a09m310 production value; every solve of every arm must ask for it
TOLERANCE = 1e-6                         # largest relative difference between two arms, per pair and tsep


#======== 1. speed ========
start, end, code = {}, {}, {}
for line in open(f"{out_dir}/arm_times.txt"):
    word = line.split()                  # ARM <arm> START <unix s>  or  ARM <arm> END <unix s> EXIT <code>
    if word[2] == "START":
        start[word[1]] = int(word[3])
    else:
        end[word[1]], code[word[1]] = int(word[3]), int(word[5])

def seconds(pattern, log):
    return [float(v) for v in re.findall(pattern + r"\s*([0-9.eE+-]+) secs", log)]

def per_position(values, n):             # n log lines per source position -> (position,): their sum
    return [sum(values[i:i + n]) for i in range(0, len(values) - len(values) % n, n)]

table = {}
for arm, (label, directions) in ARMS.items():
    if not os.path.exists(f"{out_dir}/arm_{arm}.log"):
        continue
    log = open(f"{out_dir}/arm_{arm}.log", errors="replace").read()
    n_dir = len(directions)
    n_lines = 2 if arm == "A" else n_dir + 1                    # lines "INVERT 2 propagagors" per position: arm A one per source smearing, else one per direction + the unboosted source
    n_solves = 36 if arm == "A" else 24 * n_dir + 12            # solves per position
    whole = per_position(seconds("UNTIL CONTRACTION:", log), 1)[1:]                  # without the first position (it tunes and compiles)
    solves = per_position(seconds("INVERT 2 propagagors:", log), n_lines)[1:]
    gcr = [(int(m[0]), float(m[1]), float(m[2])) for m in re.findall(r"GCR: Convergence at (\d+) iterations,(?: n = \d+,)? L2 relative residual: iterated = \S+, true = (\S+) \(requested = (\S+)\)", log)]
    memory = [float(v) for v in re.findall(r"GPU used ([0-9.]+) GB", log)]
    r = {"label": label, "exit": code.get(arm), "wall_s": end[arm] - start[arm] if arm in end else None, "positions": len(whole)}
    if whole and solves:
        r["s_per_position_direction"] = float(np.median(whole)) / n_dir
        r["solves_s"] = float(np.median(solves)) / n_dir
        r["s_per_solve"] = float(np.median(solves)) / n_solves
    if gcr:
        r["iterations"] = float(np.mean([g[0] for g in gcr]))
        r["solver_tolerance"] = max(g[2] for g in gcr)
        r["bad_solves"] = sum(not g[1] <= 1.5 * g[2] for g in gcr)                  # true residual above the requested one (nan counts as bad)
    r["HYP_s"], r["setup_s"] = sum(seconds("HYP SMEAR:", log)), sum(seconds("(?:LOAD GAUGE AND MULTIGRID SETUP|SECOND MULTIGRID SETUP PASS|THIRD MULTIGRID SETUP PASS):", log))
    r["checkpoint_s"] = max(seconds(r"CHECKPOINT after \d+ positions:", log), default=None)
    r["log_memory_GB"] = max(memory, default=None)
    r["out_of_memory"] = bool(re.search(r"out of memory|OutOfMemory|Failed to allocate|MemoryAllocation", log))
    table[arm] = r
peak = {arm: 0.0 for arm in table}
if os.path.exists(f"{out_dir}/gpu_mem.csv"):                    # lines: unix s, GPU, bytes (all GPUs of the first node)
    for line in open(f"{out_dir}/gpu_mem.csv", errors="replace"):
        try:
            t, gpu, used = line.split(",")
            t, used = int(t), float(used)
        except ValueError:
            continue
        for arm in table:
            if arm in start and start[arm] <= t <= end.get(arm, t):
                peak[arm] = max(peak[arm], used / 1e9)
for arm in table:
    table[arm]["peak_memory_GB"] = peak[arm]

def show(name, fmt="{:.2f}"):
    print(f"  {name:28s}" + "".join(f"{'-' if table[arm].get(name) is None else fmt.format(table[arm][name]):>11s}" for arm in table))
print(f"job output folder {out_dir}\n\nARMS")
for arm in table:
    print(f"  {arm}  {table[arm]['label']}")
print(f"\nSPEED (medians without the first position)\n  {'':28s}" + "".join(f"{arm:>11s}" for arm in table))
for name, fmt in [("exit", "{:d}"), ("wall_s", "{:d}"), ("positions", "{:d}"), ("s_per_position_direction", "{:.2f}"), ("solves_s", "{:.2f}"), ("s_per_solve", "{:.3f}"), ("iterations", "{:.2f}"),
                  ("solver_tolerance", "{:.0e}"), ("bad_solves", "{:d}"), ("HYP_s", "{:.1f}"), ("setup_s", "{:.1f}"), ("checkpoint_s", "{:.1f}"), ("log_memory_GB", "{:.1f}"), ("peak_memory_GB", "{:.1f}")]:
    show(name, fmt)
for arm in table:
    if table[arm]["out_of_memory"]:
        print(f"  arm {arm}: OUT OF MEMORY in the log")
base = table.get("A", {}).get("s_per_position_direction")
print(f"\nCOST of 1000 sources in one direction ({COST_UNIT})")
for arm in table:
    t = table[arm].get("s_per_position_direction")
    if t is not None:
        table[arm]["cost_1000_sources"] = 1000 * t / 3600 * COST_FACTOR
        print(f"  {arm}  {table[arm]['cost_1000_sources']:7.1f}" + (f"   {100 * (t / base - 1):+.0f} % against A" if base else ""))


#======== 2. output, direction z ========
def z_files(arm):
    top = f"{out_dir}/arm_{arm}" + ("" if arm == "A" else "/z")
    return {os.path.basename(p): p for p in glob.glob(f"{top}/**/*.h5", recursive=True)}
print("\nOUTPUT of direction z against arm A, every pair and tsep (within %.0e)" % TOLERANCE)
reference, verdict = z_files("A"), {}
for arm in [a for a in table if a != "A"]:
    files = z_files(arm)
    if len(reference) != 14 or sorted(files) != sorted(reference):
        verdict[arm] = "NO COMPARISON"
        print(f"  {arm}  NO COMPARISON: {len(reference)} files of arm A, {len(files)} of arm {arm}")
        continue
    rel, problems = [], 0                                       # rel: one row (tsep,) per pair and forward / backward
    for name in reference:
        with h5py.File(reference[name], "r") as a, h5py.File(files[name], "r") as b:
            for key in a:
                if not isinstance(a[key], h5py.Group):
                    problems += not np.array_equal(a[key][:], b[key][:])
                    continue
                for pt2 in a[key]:
                    x, y = a[key][pt2][:], b[key][pt2][:]       # (..., t_src, tsep)
                    x, y = x.reshape(-1, x.shape[-1]), y.reshape(-1, y.shape[-1])
                    problems += not np.all(np.isfinite(y)) or np.all(y == 0)
                    rel.append(np.abs(x - y).max(axis=0) / np.abs(x).max(axis=0))
    rel = np.array(rel)                                         # (pair and forward / backward, tsep)
    last = rel.shape[1] - 1
    ok = problems == 0 and len(rel) == 4 * 2570 and rel.max() <= TOLERANCE
    verdict[arm] = "PASS" if ok else "REVIEW"
    table[arm]["largest_relative_difference"] = float(rel.max())
    print(f"  {arm}  {verdict[arm]:9s} {len(rel)} correlators, largest {rel.max():.1e}; largest at tsep 0, {last // 2}, {last}: {rel[:, 0].max():.1e} {rel[:, last // 2].max():.1e} {rel[:, last].max():.1e}; problems {problems}")


#======== 3. x and y against z in arm B ========
print("\nx AND y AGAINST z in arm B, same lattice momenta, unboosted smearing")
cases = ["forward", "sym_0xi", "sym_non0xi", "asy_0xi", "asy_non0xi", "Equal_energy_perp_q", "plain"]
to_lattice = {"z": lambda p: (p[0], p[1], p[2]), "x": lambda p: (p[2], p[0], p[1]), "y": lambda p: (p[1], p[2], p[0])}      # label (a, b, c), c along the boost
files, where, xyz_ok = {}, {}, True
for d in "xyz":
    where[d] = {}                                               # (lattice p_f, lattice p_i) -> (case, group)
    for case in cases:
        for particle in ["pion", "proton"]:
            found = glob.glob(f"{out_dir}/arm_B/{d}/**/{particle}_*_GEVP_sepq_pair_{case}_phyp_*.h5", recursive=True)
            if len(found) == 1:
                files[d, case, particle] = h5py.File(found[0], "r")
if len(files) == 42:
    for d in "xyz":
        for case in cases:
            f = files[d, case, "pion"]
            for pf, pi in zip(f["pf_list"][:].tolist(), f["pi_list"][:].tolist()):
                where[d].setdefault((to_lattice[d](pf), to_lattice[d](pi)), (case, f"pf_{pf[0]}_{pf[1]}_{pf[2]}_pi_{pi[0]}_{pi[1]}_{pi[2]}"))
    def unboosted(d, pair, particle, pt2):
        case, group = where[d][pair]
        return files[d, case, particle][f"{group}/{pt2}"][1, 1, :2, :2]      # (gamma_sink, gamma_source, [dirac_sink, dirac_source,] t_src, tsep)
    for d in "xy":
        common = sorted(set(where["z"]) & set(where[d]))
        for particle in ["pion", "proton"]:
            largest = 0.0
            for pf, pi in common:
                for pt2 in ["pt2_forward", "pt2_backward"]:
                    a, b = unboosted("z", (pf, pi), particle, pt2), unboosted(d, (pf, pi), particle, pt2)
                    scale = np.abs(unboosted("z", (pf, pf), particle, pt2))
                    scale = scale.reshape(-1, scale.shape[-1]).max(axis=0)   # (tsep,): the plain 2pt at the same p_f
                    largest = max(largest, float((np.abs(a - b).reshape(-1, a.shape[-1]).max(axis=0) / scale).max()))
            ok = len(common) > 0 and largest <= TOLERANCE
            xyz_ok = xyz_ok and ok
            print(f"  {'PASS  ' if ok else 'REVIEW'} {d} against z, {particle}: {len(common)} pairs, largest {largest:.1e}")
else:
    xyz_ok = False
    print(f"  NO COMPARISON: {len(files)} of 42 files")

good = xyz_ok and len(table) == len(ARMS) and all(r["exit"] == 0 and r.get("bad_solves") == 0 and r.get("solver_tolerance") == SOLVER_TOLERANCE for r in table.values()) and all(v == "PASS" for v in verdict.values())
print(f"\nRESULT {'PASS' if good else 'REVIEW'}")
json.dump({"arms": table, "verdict": verdict, "xyz_ok": xyz_ok}, open(f"{out_dir}/compare_result.json", "w"), indent=1)
