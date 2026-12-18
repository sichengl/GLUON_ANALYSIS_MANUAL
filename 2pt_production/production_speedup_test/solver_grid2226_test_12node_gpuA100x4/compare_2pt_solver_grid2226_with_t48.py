# SOLVER GRID TEST: compare the two [2,2,2,6] runs with the [1,1,1,48] reference in one allocation.
# Read the two INVERT intervals (boosted pair and unboosted) and all 36 GCR columns per position.
# Check the first position too, but omit it from the timing comparison.

import argparse
import json
import math
import re
from pathlib import Path
import sys

import numpy as np

from setup_2pt_solver_grid2226_test_a04m310_delta import cfg_list, delta_params, solver_source_indices


# Same source indices and ordering as the production t, x, y, z loops.
CFG = int(cfg_list[0])
t_src, x_src, y_src, z_src = delta_params.make_sources(cfg_list[:1])
POSITIONS = [(int(x_src[0, x]), int(y_src[0, y]), int(z_src[0, z]), int(t_src[0, t]))
             for t, x, y, z in solver_source_indices]
GRIDS = {"t48": [1, 1, 1, 48], "split": [2, 2, 2, 6], "xfast": [2, 2, 2, 6]}


#======== rank-zero QUDA convergence and timing lines ========
GCR = re.compile(
    r"GCR: Convergence at (\d+) iterations,(?: n = 0,)? L2 relative residual: "
    r"iterated = (\S+), true = (\S+) \(requested = (\S+)\)"
)
TIME = re.compile(r"PyQUDA INFO: Time = (\S+) secs, Performance = (\S+) GFLOPS")
TUNE = re.compile(r"Saving \d+ sets of cached parameters to .*tunecache\.tsv\b")
FAILURE = re.compile(
    r"Exceeded maximum iterations|failed to converge|solver appears to have diverged|"
    r"Traceback \(most recent|MPI_ABORT|CANCELLED|TIME LIMIT|\bERROR:|out of memory",
    re.IGNORECASE,
)


def read_gcr(path, nsrc):
    """Validate 36 columns per position. Returned lists include one warmup position."""
    if type(nsrc) is not int or nsrc < 1:
        raise ValueError("nsrc must be the positive count of timed positions")
    expected = 36 * (1 + nsrc)
    iterations, residuals, seconds = [], [], []
    late_tunes = 0
    with Path(path).open(errors="replace") as log:
        for line_no, raw in enumerate(log, 1):
            line = raw.strip()
            if FAILURE.search(line):
                raise ValueError(f"{path}:{line_no} solver/job failure: {line}")
            if "GCR: Convergence" in line:
                match = GCR.fullmatch(line)
                if not match or len(iterations) != len(seconds):
                    raise ValueError(f"{path}:{line_no} malformed or unpaired GCR summary")
                count = int(match[1])
                estimate, true, tol = map(float, match.groups()[1:])
                if not (0 < count < 1000 and math.isfinite(estimate) and estimate >= 0
                        and 0 <= true <= tol == 1e-8):
                    raise ValueError(f"{path}:{line_no} invalid convergence: {line}")
                iterations.append(count)
                residuals.append(true)
            elif "PyQUDA INFO: Time =" in line:
                match = TIME.fullmatch(line)
                if not match or len(iterations) != len(seconds) + 1:
                    raise ValueError(f"{path}:{line_no} malformed or unpaired PyQUDA timing")
                elapsed, rate = map(float, match.groups())
                if not (0 < elapsed < math.inf and 0 <= rate < math.inf):
                    raise ValueError(f"{path}:{line_no} invalid timing: {line}")
                seconds.append(elapsed)
            elif 36 <= len(seconds) < expected and TUNE.search(line):
                # Count retunes from column 37 through the last timing, not shutdown writes.
                late_tunes += 1
    if len(iterations) != expected or len(seconds) != expected:
        raise ValueError(f"{path}: expected {expected} columns, got {len(iterations)} GCR and "
                         f"{len(seconds)} Time summaries")
    return dict(iterations=iterations, residuals=residuals, seconds=seconds, late_tunes=late_tunes)


#======== check the grids, sources and sampled propagators ========
def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def read_stage(folder, arm, prep):
    meta = json.loads((folder / (arm + ".json")).read_text())
    p = delta_params
    expected = dict(stage=arm, cfg=CFG, grid=GRIDS[arm], digest=prep["digest"], job=prep["job"],
                    mapping="x_fastest" if arm == "xfast" else "default",
                    mass=p.mass, csw=p.clover_coeff_t, tol=p.tol, mrhs=1,
                    blocks=p.multigrid, direction="z", boundary=-1)
    for key, value in expected.items():
        require(meta[key] == value, f"{arm}: mismatched {key}")
    rows = meta["positions"]
    require([r["pos"] for r in rows] == list(map(list, POSITIONS)), f"{arm}: wrong source positions")
    require([r["warmup"] for r in rows] == [True]+[False]*(len(rows)-1), "warmup mismatch")
    require(all(set(r["times"]) == {"boosted", "zero"} for r in rows), "expected two INVERT groups per position")
    times = np.array([[r["times"]["boosted"], r["times"]["zero"]] for r in rows], dtype=float)
    require(np.isfinite(times).all() and (times > 0).all(), "invalid timings")
    log = folder / (arm + ".out")
    lines = log.read_text(errors="replace").splitlines()
    require(lines.count("A04_FINISHED " + arm) == 1, f"{arm}: missing completion")
    require([json.loads(line.split(" ", 1)[1]) for line in lines if line.startswith("A04_POSITION ")] == rows,
            f"{arm}: log and measurement records differ")
    require(not FAILURE.search((folder / (arm + ".err")).read_text(errors="replace")), f"{arm}: check stderr")
    # A correct total alone could hide missing RHS in one family and extra RHS in another.
    counts, n = [], 0
    for line in lines:
        if GCR.fullmatch(line.strip()):
            n += 1
        if "INVERT 2 propagagors:" in line:
            counts.append(n)
            n = 0
    require(counts == [24, 12] * len(rows) and n == 0, f"{arm}: wrong GCR count per source smearing")
    gcr = read_gcr(log, len(rows)-1)
    it = np.array(gcr["iterations"][36:])
    seconds = np.array(gcr["seconds"][36:])
    samples = np.load(folder / (arm + "_probes.npy"), allow_pickle=False)
    require(samples.dtype == np.complex128 and samples.shape == (3*len(rows), 3, 4, 4, 3, 3)
            and np.isfinite(samples).all(), "invalid propagator samples")
    require(len(meta["placement"]) == 48, "not 48 ranks")
    hosts = [(h, gpu) for h, gpu, _ in meta["placement"]]
    require(len(set(hosts)) == 48 and len({h for h, _ in hosts}) == 12, "bad GPU placement")
    order = "F" if arm == "xfast" else "C"
    for rank, (_, _, coord) in enumerate(meta["placement"]):
        require(tuple(coord) == np.unravel_index(rank, GRIDS[arm], order=order), f"{arm}: wrong rank order")
    totals = times[1:].sum(axis=1)
    print(f"{arm}  grid={meta['grid']}  map={meta['mapping']}  setup={meta['setup_s']:.2f}s"
          f"  warmup={times[0].sum():.2f}s  checked={len(gcr['iterations'])} RHS"
          f"  max_true={max(gcr['residuals']):.6g}")
    print(f"  median boosted pair={np.median(times[1:, 0]):.4f}s  unboosted={np.median(times[1:, 1]):.4f}s")
    print(f"  warm solver median={np.median(totals):.4f}s/source  mean={totals.mean():.4f}s/source"
          f"  QUDA mean={seconds.mean():.5f}s/RHS  iters/RHS={it.mean():.3f}"
          f"  QUDA ms/iter={1000*seconds.sum()/it.sum():.3f}  late_tune_saves={gcr['late_tunes']}")
    return dict(job=meta["job"], hosts=hosts, samples=samples, totals=totals,
                seconds=seconds.sum(), late=gcr["late_tunes"])


def compare(folder, split_only=False):
    prep = json.loads((folder / "prepare.json").read_text())
    require(prep["cfg"] == CFG and 0 <= prep["theta"] <= 2e-6 and len(prep["digest"]) == 64,
            "invalid gauge metadata")
    print(f"cfg={CFG}  shared gauge prep={prep['seconds']:.1f}s  theta={prep['theta']:.4g}"
          f"  warmup=1  timed={len(POSITIONS)-1}  36 RHS/source")
    ref = read_stage(folder, "t48", prep)
    arms = ["split"] if split_only else ["split", "xfast"]
    for arm in arms:
        test = read_stage(folder, arm, prep)
        require((test["job"], test["hosts"]) == (ref["job"], ref["hosts"]), "job or rank placement changed")
        axes = (1, 2, 3, 4, 5)
        scale = np.abs(ref["samples"]).max(axis=axes)
        require((scale > 0).all(), "zero reference probes")
        delta = (np.abs(ref["samples"]-test["samples"]).max(axis=axes)/scale).max()
        print(f"  max probe difference / propagator probe peak={delta:.3e}")
        # A smoke check across grids, not a substitute for all-column true residuals.
        require(delta <= 1e-5, "probe mismatch >1e-5; investigate before using timings")
        a, b = ref["totals"], test["totals"]
        for i, (x, y) in enumerate(zip(a, b), 1):
            print(f"  {POSITIONS[i]}  t48={x:.4f}s  {arm}={y:.4f}s  ratio={x/y:.3f}x")
        ratio = np.median(a)/np.median(b)
        print(f"RESULT {arm} vs t48: speedup={ratio:.4f}x  median_time_saved={1-1/ratio:.2%}"
              f"  faster_positions={(b<a).sum()}/{len(b)}  total_inversion_ratio={a.sum()/b.sum():.4f}x"
              f"  QUDA_time_ratio={ref['seconds']/test['seconds']:.4f}x")
        if ref["late"] or test["late"]:
            print("CAUTION: tuning continued after warmup. Do not promote on this timing alone.")
    print("Solver only. Excludes source construction, setup, sink, contractions and disk I/O.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare the 48-GPU Delta a04 solver layouts.")
    parser.add_argument("run", type=Path, help="runs/JOB_ID")
    parser.add_argument("--split-only", action="store_true", help="check t48 and split before xfast finishes")
    args = parser.parse_args()
    try:
        compare(args.run, args.split_only)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
        sys.exit(f"FAIL: {error}")
