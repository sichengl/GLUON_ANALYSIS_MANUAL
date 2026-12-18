"""Run one GLU FACG job on Riker. Publish riker.json last, on success only."""
import argparse
import csv
import hashlib
import math
import os
from pathlib import Path
import re
import resource
import socket
import subprocess
import sys
from time import perf_counter

from setup_glu_coulomb_a09m310 import (
    ALPHA, DIMS, ENSEMBLE, GLU_COMMIT, MAX_ITERS, PLAQ_TOL, PRODUCTION_CUT,
    TARGET, make_input, milc_path, write_json,
)


def parse_log(text, nt, threads, accuracy):
    """GLU's exit status alone does not establish that each slice converged."""
    for marker in ("[GF] Using the Fourier accelerated non-linear conjugate gradient (FACG)",
                   f"[GF] Coulomb gauge accuracy of 1e-{accuracy}",
                   f"[INIT] using {threads} thread(s)", "[IO] Configuration written to",
                   "[IO] Writing 4D_SU3_GAUGE_3x3", "[IO] Using the faster/memory expensive code"):
        if marker not in text:
            raise RuntimeError(f"Missing GLU log marker {marker!r}. Inspect glu.log")
    matches = re.findall(
        r"\[GF\] Slice :: (\d+) \{Stopped by convergence\}\s*"
        r"\[GF\] Accuracy :: (\S+)\s+\|\| Iterations :: (\d+)\s*"
        r"\[GF\] Failures :: (\d+)", text)
    if text.count("[GF] Slice ::") != nt or [int(m[0]) for m in matches] != list(range(nt)):
        raise RuntimeError(f"Expected {nt} distinct converged slices, saw {len(matches)}. Inspect glu.log")
    rows = [(int(t), float(value), int(n), int(restarts)) for t, value, n, restarts in matches]
    if any(not 0 <= value <= 10.0 ** (-accuracy) or n <= 0 for _, value, n, _ in rows):
        raise RuntimeError("An invalid iteration count or GLU accuracy was reported")
    # Upstream prints the GF timer after the final link averages and plaquette.
    timer = re.search(r"\[GF\] Final Tlink [^\n]*\s*\[GF\] Plaquette :: \S+\s*"
                      r"\[TIMER\] elapsed :: (\S+) s", text)
    if timer is None or not 0 < float(timer[1]) < math.inf:
        raise RuntimeError("Missing or invalid GLU fixing time")
    return rows, float(timer[1])


def check_su3(obs, limit):
    if max(obs["unitarity_max"], obs["det_max"]) > limit:
        raise ValueError(f"SU(3) check failed on {obs['kind']} (limit {limit:g})")


def cpu_binding(requested, cpu_root=Path("/sys/devices/system/cpu")):
    """Inspect the Slurm step before importing NumPy or starting OpenMP."""
    ids = sorted(os.sched_getaffinity(0))
    numa = {}
    physical = set()
    for cpu in ids:
        base = cpu_root / f"cpu{cpu}"
        sibling_set = (base / "topology/thread_siblings_list").read_text().strip()
        if sibling_set in physical:
            continue
        physical.add(sibling_set)
        node = next(base.glob("node[0-9]*"), None)
        name = node.name if node else "unknown"
        numa[name] = numa.get(name, 0) + 1
    if len(physical) != requested:
        raise RuntimeError(f"CPU affinity mismatch: requested={requested}, physical={len(physical)}, mask={ids}")
    print(f"CPU binding: host={socket.gethostname()} physical={len(physical)} numa={numa} mask={ids}", flush=True)
    return dict(host=socket.gethostname(), logical_ids=ids, physical_cores=len(physical), numa=numa)


def run(binary, source, run_dir, stream, cfg, accuracy, threads, dims=DIMS, *, binding=None):
    """The Slurm entry point fixes the dimensions and source. Tests supply a small fixture."""
    from gauge_checks_a09m310 import measure

    start = perf_counter()
    binary, source, run_dir = [p.absolute() for p in (binary, source, run_dir)]
    fixed = run_dir / "fixed.nersc"
    partial = run_dir / "fixed.partial.nersc"
    if any(p.exists() for p in (fixed, partial, run_dir / "riker.json", run_dir / "glu.log")):
        raise FileExistsError("Use a fresh job directory")
    if threads < 1:
        raise ValueError("Invalid OpenMP thread count")
    before = source.stat()
    original = measure(source, "milc", dims)
    check_su3(original, 1e-5)
    print(f"Original {source} plaq={original['plaq']} checksum={original['checksum']}", flush=True)
    inp = run_dir / "coulomb.in"
    inp.write_text(make_input(binary, stream, cfg, accuracy, dims))
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), OMP_DYNAMIC="FALSE", OMP_MAX_ACTIVE_LEVELS="1")
    if binding is not None:
        env.update(OMP_PLACES="cores", OMP_PROC_BIND="close", OMP_THREAD_LIMIT=str(threads),
                   OMP_DISPLAY_AFFINITY="TRUE")
    log = run_dir / "glu.log"
    print(f"Running GLU FACG on {threads} threads. See {log}", flush=True)
    t0 = perf_counter()
    with log.open("x") as output:
        subprocess.run([str(binary), "-i", inp.name, "-c", str(source), "-o", partial.name],
                       check=True, cwd=run_dir, env=env, stdout=output, stderr=subprocess.STDOUT)
    elapsed = perf_counter() - t0
    after = source.stat()
    if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
        raise RuntimeError("Input gauge changed during the run")
    rows, fixing = parse_log(log.read_text(errors="replace"), dims[-1], threads, accuracy)
    obs = measure(partial, "nersc", dims)
    check_su3(obs, 1e-10)
    plaq_delta = max(abs(a-b) for a, b in zip(obs["plaq"], original["plaq"]))
    if plaq_delta > PLAQ_TOL:
        raise RuntimeError(f"Plaquette drift {plaq_delta:.3e} > {PLAQ_TOL:.3e}")
    if obs["spatial_link"] < original["spatial_link"] - PLAQ_TOL:
        raise RuntimeError("Spatial link functional decreased")
    if obs["theta_mean"] > PRODUCTION_CUT or obs["theta_mean"] >= original["theta_mean"]:
        raise RuntimeError(f"Failed independent raw theta check: {obs['theta_mean']:.8e}")
    with (run_dir / "slices.csv").open("x", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["t", "glu_accuracy", "iterations", "restarts", "original_theta", "fixed_theta"])
        for row in rows:
            writer.writerow([*row, original["theta_t"][row[0]], obs["theta_t"][row[0]]])
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    if sys.platform == "darwin":
        peak //= 1024  # macOS reports bytes, Linux reports KiB
    report = dict(obs, status="PASS", ensemble=ENSEMBLE, stream=stream, cfg=cfg,
                  milc=str(source), fixed=str(fixed), original=original,
                  glu_commit=GLU_COMMIT, accuracy=accuracy, max_iters=MAX_ITERS, alpha=ALPHA,
                  seed=cfg, threads=threads, iterations=sum(row[2] for row in rows),
                  restarts=sum(row[3] for row in rows), plaq_delta_max=plaq_delta,
                  target_met=obs["theta_mean"] <= TARGET, fixing_s=fixing, elapsed_s=elapsed,
                  glu_peak_rss_kib=peak, with_checks_s=perf_counter()-start)
    if binding is not None:
        report.update(binding=binding, binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                      input_sha256=hashlib.sha256(inp.read_bytes()).hexdigest())
    partial.rename(fixed)
    write_json(run_dir / "riker.json", report)
    print(f"RIKER PASS | {stream} cfg={cfg} FACG_s={fixing:.3f} GLU_with_IO_s={elapsed:.3f} "
          f"theta_mean={obs['theta_mean']:.6e} theta_max={obs['theta_max']:.6e} "
          f"target_1e-12={report['target_met']} plaq_delta={plaq_delta:.3e} restarts={report['restarts']}",
          flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream", choices=("d", "e"), default="e")
    parser.add_argument("--cfg", type=int, default=204)
    parser.add_argument("--accuracy", type=int, choices=(12, 14), default=14)
    parser.add_argument("--scaling-cores", type=int, choices=(16, 32, 64, 128))
    args = parser.parse_args()
    binding = cpu_binding(args.scaling_cores) if args.scaling_cores else None
    run(Path(__file__).resolve().with_name("GLU"), milc_path(args.stream, args.cfg), Path.cwd(),
        args.stream, args.cfg, args.accuracy, args.scaling_cores or int(os.environ["OMP_NUM_THREADS"]),
        binding=binding)
