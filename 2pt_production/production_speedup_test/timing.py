"""Check paired production logs. Use matching allocations and compare HDF5 separately."""

import argparse
import math
import re
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from statistics import median


GCR = re.compile(r"GCR: Convergence at (\d+) iterations,(?: n = (\d+),)? "
                 r"L2 relative residual: iterated = (\S+), true = (\S+) \(requested = (\S+)\)")
FAILURE = re.compile(r"SKIP (?:CFG|T_SRC)|Exceeded maximum iterations|Traceback \(most recent|"
                     r"MPI_ABORT|CANCELLED|TIME LIMIT|(?:^|\s)ERROR:")


@dataclass
class Run:
    cfg: int = None
    params: dict = field(default_factory=dict)
    positions: list = field(default_factory=list)
    seconds: list = field(default_factory=list)
    worst: float = 0.0
    wall: float = None


def read_log(path, axis=None):
    run = Run()
    solves = 84 if axis == "xyz" else 36
    finished = False
    rhs = []
    lineno = 0

    def check(ok, problem):
        if not ok:
            raise ValueError(f"{path}:{lineno} {problem}")

    with path.open(errors="replace") as log:
        for lineno, raw in enumerate(log, 1):
            line = raw.strip()
            check(not FAILURE.search(line), "skipped work or failed run")
            allocation = re.match(r"PT2_AB \w+ (\d+) nodes\b", line)
            if allocation:
                run.params["nodes"] = allocation[1]
            if "'GLs'" in line or "'boost_direction'" in line:
                run.params.update(re.findall(r"'(GLs|GLt|tsep_max|boost_direction)': '?(\w+)", line))
            if "READ GAUGE" in line:
                m = re.search(r"READ GAUGE #(\d+)\b", line)
                check(m and run.cfg is None, "expected exactly one gauge read")
                run.cfg = int(m[1])
            elif "SOURCE POSITION" in line:
                check(run.cfg is not None and not finished and run.wall is None
                      and len(run.positions) == len(run.seconds),
                      "unexpected source or previous timing missing")
                line = re.sub(r"np\.int(?:32|64)\((\d+)\)", r"\1", line)
                m = re.search(r"SOURCE POSITION = \[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]$", line)
                check(m, "malformed source position")
                run.positions.append(tuple(map(int, m.groups())))
            elif line.startswith("GCR: Convergence"):
                m = GCR.fullmatch(line)
                check(m and len(run.positions) > len(run.seconds), "malformed or misplaced GCR summary")
                it, true, tol = map(float, m.groups()[2:])
                check(0 < int(m[1]) < 1000 and math.isfinite(it) and it >= 0 and 0 <= true <= tol == 1e-8,
                      "invalid GCR iterations, residual or tolerance")
                run.worst = max(run.worst, true)
                rhs.append(None if m[2] is None else int(m[2]))
            elif "UNTIL CONTRACTION" in line or "BENCHMARK WALL" in line:
                m = re.search(r"(UNTIL CONTRACTION|BENCHMARK WALL):\s*(\S+) secs$", line)
                check(m, "malformed timing")
                value = float(m[2])
                check(math.isfinite(value) and value > 0, "invalid time")
                if m[1] == "BENCHMARK WALL":
                    check(run.wall is None and run.seconds and len(run.positions) == len(run.seconds),
                          "duplicate or misplaced wall time")
                    run.wall = value
                else:
                    check(len(rhs) == solves, f"expected {solves} GCR summaries per source, got {len(rhs)}")
                    if rhs != [None] * solves:
                        batches = (1,) if axis else (1, 2, 3, 4, 6, 12)
                        check(any(rhs == list(range(n)) * (solves // n) for n in batches),
                              "inconsistent multi-RHS indices")
                    rhs.clear()
                    run.seconds.append(value)
            elif "END CFG" in line:
                m = re.search(r"END CFG #(\d+)\b", line)
                check(m and int(m[1]) == run.cfg and not finished, "unexpected END CFG")
                finished = True
    check(finished and run.seconds and len(run.seconds) == len(run.positions), "incomplete cfg or source")
    check(len(set(run.positions)) == len(run.positions), "duplicate source")
    check(run.wall is None or run.wall >= sum(run.seconds), "wall shorter than source loops")
    if axis:
        check(run.params.pop("boost_direction", None) == axis, f"expected boost_direction {axis}")
        check(run.params.get("GLs") == "48" and run.params.get("GLt") == "144", "expected a06 lattice")
        check(run.wall is not None, "missing BENCHMARK WALL for --xyz")
    return run


def xyz_runs(paths):
    runs = [read_log(path, axis) for path, axis in zip(paths, ("x", "y", "z", "xyz"))]
    joint = runs.pop()
    for run in runs:
        if (run.cfg, run.params, run.positions) != (joint.cfg, joint.params, joint.positions):
            raise ValueError("inconsistent cfg, nodes, tsep or ordered positions across --xyz logs")
    # Sum at each corresponding position before dropping the warmup or taking a median.
    serial = replace(runs[0], seconds=list(map(sum, zip(*(r.seconds for r in runs)))),
                     wall=sum(r.wall for r in runs), worst=max(r.worst for r in runs))
    return serial, joint


def report(a, b, nodes=None, gpus_per_node=None, xyz=False):
    if (a.cfg, a.params, a.positions) != (b.cfg, b.params, b.positions):
        raise ValueError("cfg, lattice, direction, nodes, tsep or ordered source positions differ")
    if nodes and int(a.params.get("nodes", nodes)) != nodes:
        raise ValueError("--nodes differs from logged allocation")
    n = len(a.seconds)
    counts = ("REF=serial(x+y+z) B=joint solves/position=108->84" if xyz else f"solves/run={36*n}")
    print(f"cfg={a.cfg} sources={n} {counts} worst_true_REF={a.worst:.6g} worst_true_B={b.worst:.6g}")

    def metric(label, x, y):
        print(f"{label} REF={x:.6g} B={y:.6g} speedup={x/y:.4f}x savings={1-y/x:.2%}")

    metric("source_mean_s_all", sum(a.seconds)/n, sum(b.seconds)/n)
    if n > 1:
        metric("source_median_s_excl_first", median(a.seconds[1:]), median(b.seconds[1:]))
    if a.wall is None or b.wall is None:
        print("Missing BENCHMARK WALL. Only source-loop timings available.")
        return
    metric("benchmark_wall_s", a.wall, b.wall)
    if nodes:
        for label, run in (("REF", a), ("B", b)):
            hours = run.wall * nodes / 3600
            gpu = f" GPU_h={hours*gpus_per_node:.6g}" if gpus_per_node else ""
            print(f"{label} benchmark node_h={hours:.6g}{gpu}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, nargs="?")
    parser.add_argument("candidate", type=Path, nargs="?")
    parser.add_argument("--xyz", type=Path, nargs=4, metavar=("XLOG", "YLOG", "ZLOG", "JOINTLOG"),
                        help="compare three serial a06 benchmarks with one joint run")
    parser.add_argument("--nodes", type=int)
    parser.add_argument("--gpus-per-node", type=int)
    args = parser.parse_args(argv)
    try:
        if (args.nodes is not None and args.nodes <= 0) or (
                args.gpus_per_node is not None and (not args.nodes or args.gpus_per_node <= 0)):
            raise ValueError("use positive counts and provide --nodes with --gpus-per-node")
        if args.xyz:
            if args.reference is not None:
                raise ValueError("use --xyz instead of positional logs")
            a, b = xyz_runs(args.xyz)
        else:
            if args.candidate is None or args.reference.samefile(args.candidate):
                raise ValueError("expected two distinct logs")
            a, b = read_log(args.reference), read_log(args.candidate)
        report(a, b, args.nodes, args.gpus_per_node, xyz=bool(args.xyz))
        return 0
    except (OSError, ValueError) as exc:
        print(f"FAIL {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
