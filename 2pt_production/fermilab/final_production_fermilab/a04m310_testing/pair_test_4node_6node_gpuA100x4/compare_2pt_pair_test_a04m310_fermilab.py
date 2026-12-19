# Fermilab a04m310 pair test. Read one run or compare 4 nodes against 6 nodes.
# python3 -B -u compare_2pt_pair_test_a04m310_fermilab.py JOB4 [JOB6]
# Each argument is a job ID under --root or a run directory with run.json and run.log.
# With two jobs the 4-node data are the reference. Compare one pair and one time direction
# at a time, keeping only the 21 shared pairs per particle for the within-run cross-check.
import argparse
import csv
import json
import os
import re
import sys
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import h5py
import numpy as np

from setup_2pt_pair_test_a04m310_fermilab import delta_params as P

ROOT = Path(os.environ.get("A04_ROOT", "/lustre2/gluonp0/sliu1/2pt_production/pair_test_4node_6node_gpuA100x4"))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def gpu_peak(run, nodes):
    # nvidia-smi reports MiB. Telemetry is sampled and may omit a short-lived peak.
    peaks = {}
    for path in sorted(run.glob("gpu_mem_*.csv")):
        try:
            with path.open(errors="replace") as f:
                for row in csv.reader(f):
                    if len(row) != 4:
                        continue
                    try:
                        gpu, used, total = (int(s.strip().split()[0]) for s in row[1:])
                    except (IndexError, ValueError):
                        continue
                    if 0 <= used <= total and total > 0:
                        key = (path.name, gpu)
                        peaks[key] = max(peaks.get(key, (0, 0)), (used, total))
        except OSError as exc:
            print(f"WARNING: {exc}")
    if peaks:
        key = max(peaks, key=peaks.get)
        used, total = peaks[key]
        print(f"Sampled GPU peak: {used/1024:.2f} / {total/1024:.2f} GiB ({key[0]}, GPU {key[1]})")
    if len(peaks) != 4 * nodes:
        print(f"WARNING: GPU samples cover {len(peaks)} of {4*nodes} devices")


def read_run(run):
    print(f"\nRun: {run}", flush=True)
    meta = json.loads((run / "run.json").read_text())
    cfg, nodes = int(meta["cfg"]), int(meta["nodes"])
    check(nodes in (4, 6) and meta["grid"] == [1, 1, 1, 4*nodes], "unexpected grid or node count")
    check(meta["boost_direction"] == "z", "expected boost direction z")
    print(f'Job {meta["job_id"]}, {nodes} nodes, cfg {cfg}, grid {meta["grid"]}')
    gpu_peak(run, nodes)
    log = (run / "run.log").read_text(errors="replace")
    times = [float(t) for t in re.findall(r"UNTIL CONTRACTION:\s*(\S+) secs", log)]
    print(f"Sources: {len(times)}/32")
    for line in log.splitlines():
        if any(k in line for k in ("COULOMB GAUGE FIXING:", "MULTIGRID SETUP", "SAVE T_SRC ", "SAVING SECTION:", "END CFG #")):
            print(line)
    error = re.search(r"^.*(?:SKIP CFG|SKIP T_SRC|Traceback|MPI_ABORT|out of memory|segmentation fault|gauge fixing stopped).*$", log, re.I | re.M)
    check(not error, error.group(0)[:300] if error else "")
    check(f"END CFG #{cfg}:" in log, f"missing END CFG #{cfg} in run.log")
    check(len(times) == 32 and np.isfinite(times).all() and min(times) > 0, "missing or invalid source timings")
    ts = P.make_sources([cfg])[0][0]
    check([int(v) for v in re.findall(r"SAVE T_SRC (\d+):", log)] == list(ts), "missing or unexpected SAVE T_SRC")
    check("SAVING SECTION:" in log, "missing merge timing")
    mean = np.mean(times[1:])
    print(f"First source {times[0]:.2f} s excluded. Mean {mean:.3f} s/source, median {np.median(times[1:]):.3f} s/source,"
          f" {mean*4*nodes:.2f} GPU-s/source (compute only)")
    dirs = list((run / "output").glob(f"*_GEVP_sepq_32src_phyp_fb_tsep42/cfg{cfg}"))
    check(len(dirs) == 1, f"expected one cfg{cfg} output folder, found {len(dirs)}")
    folder = dirs[0]
    check(not (folder / "parts").exists() and not any(folder.glob("*.tmp")), f"incomplete merge in {folder}")
    files = list(folder.glob("*.h5"))
    check(len(files) == 14, f"found {len(files)}/14 HDF5 files in {folder}")
    return meta, folder, mean


def pair_name(pf, pi):
    return f"pf_{pf[0]}_{pf[1]}_{pf[2]}_pi_{pi[0]}_{pi[1]}_{pi[2]}"


def open_case(stack, run, particle, case, names):
    meta, folder, _ = run
    cfg = int(meta["cfg"])
    paths = list(folder.glob(f"{particle}_*_GEVP_sepq_pair_{case}_phyp_fb_tsep42_cfg{cfg}.h5"))
    check(len(paths) == 1, f"expected one {particle} {case} file in {folder}")
    f = stack.enter_context(h5py.File(paths[0], "r"))
    attrs = dict(kinematic_case=case, measurements=[cfg], boost_direction="z", src_phase_sign=-1,
                 gamma_list=["G5", "G5G4", "G3G5"], gauge_file=meta["gauge_file"])
    for axis, positions in zip("txyz", P.make_sources([cfg])):
        attrs[axis + "_src_list"] = positions[0]
    for side, order in P.fb_index.items():
        attrs["dim_time_" + side] = order
    for k, v in attrs.items():
        check(np.array_equal(f.attrs[k], v), f"{paths[0]}: unexpected {k}")
    pf, pi = zip(*P.pairs[case])
    tables = dict(pf_list=pf, pi_list=pi, pz_list=P.pz_list, smear_list=P.smear_list, k_list=P.k_list)
    for k, v in tables.items():
        check(np.array_equal(f[k][()], v), f"{paths[0]}: unexpected {k} values or order")
    extra = set()
    if particle == "proton":
        extra = {"parity_p", "parity_m"}
        for k in extra:
            a = f[k][()]
            check(a.shape == (4, 4) and np.isfinite(a).all(), f"{paths[0]}: invalid {k}")
    check(set(f) == set(names) | set(tables) | extra, f"{paths[0]}: unexpected or missing pairs or datasets")
    return f


def read_pair(f, name, shape):
    group = f[name]
    check(isinstance(group, h5py.Group) and set(group) == set(P.fb_index), f"{f.filename}: invalid group {name}")
    values = []
    for side in P.fb_index:
        ds = group[side]
        check(ds.shape == shape and ds.dtype == np.dtype("<c16"), f"{f.filename}: unexpected shape or dtype in {ds.name}")
        a = ds[()]
        check(np.isfinite(a).all() and np.all(np.any(a.reshape(-1, 4, 42), axis=(0, 2))),
              f"{f.filename}: non-finite or all-zero time slice in {ds.name}")
        values.append(a)
    check(np.array_equal(values[0][..., 0], values[1][..., 0]), f"{f.filename}: unequal tsep=0 in {name}")
    return values


def compare(runs, rtol):
    runs.sort(key=lambda r: r[0]["nodes"])
    if len(runs) == 2:
        ref, test = (r[0] for r in runs)
        check([ref["nodes"], test["nodes"]] == [4, 6], "provide one 4-node run and one 6-node run")
        check(ref["cfg"] == test["cfg"] and ref["gauge_file"] == test["gauge_file"], "different cfg or gauge file")
        print(f"\n6 vs 4 nodes: speedup {runs[0][2]/runs[1][2]:.3f}x, GPU-s ratio {6*runs[1][2]/(4*runs[0][2]):.3f}")
        print("max_scaled = max over pairs and directions of max|6-4| / max|4|. Relative L2 uses both directions per file.")
    counts = Counter(pair_name(*p) for pairs in P.pairs.values() for p in pairs)
    total = shared = 0
    worst = 0.0
    for particle in ("pion", "proton"):
        cache = {}
        shape = (2, 2, 3, 3) + ((4, 4) if particle == "proton" else ()) + (4, 42)
        for case, pairs in P.pairs.items():
            names = [pair_name(*pair) for pair in pairs]
            with ExitStack() as stack:
                files = [open_case(stack, run, particle, case, names) for run in runs]
                if len(files) == 2:
                    for k in ("dim_spec", "gauge_fixing", "smearing", "spatial_sources", "momentum_convention"):
                        check(np.array_equal(files[0].attrs[k], files[1].attrs[k]), f"{case}: different {k}")
                    if particle == "proton":
                        for k in ("parity_p", "parity_m"):
                            check(np.array_equal(files[0][k][()], files[1][k][()]), f"{case}: different {k}")
                num = den = peak = 0.0
                where = ""
                for name in names:
                    total += 1
                    blocks = [read_pair(f, name, shape) for f in files]
                    if counts[name] > 1:
                        if name in cache:
                            shared += 1
                            previous = cache.pop(name)
                            for run, old, new in zip(runs, previous, blocks):
                                for a, b in zip(old, new):
                                    check(np.abs(a-b).max() <= 1e-10*np.abs(a).max(),
                                          f"{run[1]}: inconsistent {particle} {name} across cases")
                        else:
                            cache[name] = blocks
                    if len(files) == 2:
                        for side, a, b in zip(P.fb_index, *blocks):
                            delta, scale = np.abs(b-a), np.abs(a)
                            num += np.sum(delta**2)
                            den += np.sum(scale**2)
                            rel = delta.max()/scale.max()
                            if rel > peak:
                                peak, where = rel, name + "/" + side
                print(f"{particle:6} {case:20} {len(names):4} pairs", end="")
                if len(files) == 2:
                    check(np.isfinite(num) and np.isfinite(den) and den > 0, "invalid norm")
                    print(f"  rel_L2={np.sqrt(num/den):.4e}  max_scaled={peak:.4e}", end="")
                    if peak > rtol:
                        print(f"  REVIEW {where}", end="")
                    worst = max(worst, peak)
                print(flush=True)
    check((total, shared) == (5788, 42), f"unexpected group count {total} or repeated pairs {shared}")
    print("Per run: 14 files, 5788 pair groups, 42 repeated pairs checked in both directions.")
    if len(runs) == 2:
        print(f"Worst max_scaled {worst:.4e}, review threshold {rtol:g}")
        if worst > rtol:
            print("REVIEW: inspect the reported blocks and solver logs. The difference alone does not establish a physics error.")
            return 2
    print("PASS")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check one a04 pair run or compare 4 vs 6 nodes.")
    parser.add_argument("jobs", nargs="+", help="job IDs or run directories")
    parser.add_argument("--root", type=Path, default=ROOT, help="directory containing job ID subdirectories")
    parser.add_argument("--rtol", type=float, default=1e-6, help="max_scaled review threshold")
    args = parser.parse_args()
    if len(args.jobs) > 2 or not np.isfinite(args.rtol) or args.rtol < 0:
        parser.error("use one or two jobs and a finite nonnegative --rtol")
    try:
        runs = [read_run(args.root / job if job.isdigit() else Path(job)) for job in args.jobs]
        sys.exit(compare(runs, args.rtol))
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, IndexError) as exc:
        sys.exit(f"INVALID OR INCOMPLETE: {exc}")
