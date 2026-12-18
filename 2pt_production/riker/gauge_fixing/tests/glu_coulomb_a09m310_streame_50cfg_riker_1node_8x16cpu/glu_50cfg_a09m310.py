"""Run separate double-precision GLU FACG processes on disjoint Riker cores."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import socket
import subprocess
import sys
from time import perf_counter

from setup_glu_50cfg_a09m310 import (
    ALPHA, DIMS, ENSEMBLE, GLU_COMMIT, MAX_ITERS, PLAQ_TOL, ROOT, STREAM,
    TARGET, THREADS, WORKERS, TIMEOUT, ACCURACY, file_sha, read_plan, make_input,
    milc_path, write_json,
)


def parse_log(text, nt, threads, accuracy):
    """GLU's exit status alone does not establish that each slice converged."""
    for marker in ("[GF] Using the Fourier accelerated non-linear conjugate gradient (FACG)",
                   f"[GF] Coulomb gauge accuracy of 1e-{accuracy}",
                   f"[GF] Tuning parameter alpha :: {ALPHA:.6f}",
                   f"[GF] Performing AT MOST {MAX_ITERS} iterations",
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
    total = re.search(r"\[GF\] Tuning :: \S+ \|\| Iterations :: (\d+)", text)
    if not total or int(total[1]) != sum(r[2] for r in rows):
        raise RuntimeError("GLU total and sum of slice iteration counts differ")
    # Upstream prints the GF timer after the final link averages and plaquette.
    timer = re.search(r"\[GF\] Final Tlink [^\n]*\s*\[GF\] Plaquette :: \S+\s*"
                      r"\[TIMER\] elapsed :: (\S+) s", text)
    if timer is None or not 0 < float(timer[1]) < math.inf:
        raise RuntimeError("Missing or invalid GLU fixing time")
    return rows, float(timer[1])


def check_su3(obs, limit):
    if not all(0 <= obs[k] <= limit for k in ("unitarity_max", "det_max")):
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


def run(binary, source, run_dir, cfg, entry, binding, *, dims=DIMS, threads=THREADS):
    """Publish the fixed file after full validation. The worker writes step.ok last."""
    from gauge_checks_a09m310 import measure

    stream, accuracy = STREAM, ACCURACY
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
    if (original["checksum"] != entry["checksum"] or original["nbytes"] != entry["nbytes"]
            or str(source.resolve(strict=True)) != entry["resolved"]):
        raise ValueError("MILC differs from the submitted input manifest")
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
    obs = measure(partial, "nersc", dims, expected_cfg=cfg)
    check_su3(obs, 1e-10)
    plaq_delta = max(abs(a-b) for a, b in zip(obs["plaq"], original["plaq"]))
    if plaq_delta > PLAQ_TOL:
        raise RuntimeError(f"Plaquette drift {plaq_delta:.3e} > {PLAQ_TOL:.3e}")
    if obs["spatial_link"] < original["spatial_link"] - PLAQ_TOL:
        raise RuntimeError("Spatial link functional decreased")
    if obs["theta_mean"] > TARGET or obs["theta_mean"] >= original["theta_mean"]:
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
                  target_met=True, fixing_s=fixing, elapsed_s=elapsed,
                  worst_t=obs["theta_t"].index(obs["theta_max"]),
                  above_target=sum(value > TARGET for value in obs["theta_t"]),
                  job=os.environ.get("SLURM_JOB_ID"), reused_from=None,
                  glu_peak_rss_kib=peak, with_checks_s=perf_counter()-start)
    report.update(binding=binding, binary_sha256=file_sha(binary), input_sha256=file_sha(inp))
    partial.rename(fixed)
    write_json(run_dir / "riker.json", report)
    print(f"RIKER PASS | {stream} cfg={cfg} FACG_s={fixing:.3f} GLU_with_IO_s={elapsed:.3f} "
          f"theta_mean={obs['theta_mean']:.6e} theta_max={obs['theta_max']:.6e} "
          f"target_1e-12={report['target_met']} plaq_delta={plaq_delta:.3e} restarts={report['restarts']}",
          flush=True)
    return report


def verify_saved(folder, entry, binary_hash, *, deep=False, dims=DIMS, threads=THREADS):
    """Only worker-complete outputs with a matching configuration can enter a manifest."""
    from gauge_checks_a09m310 import quick_nersc
    n = entry["cfg"]
    fixed = folder / "fixed.nersc"
    if not (folder / "step.ok").is_file():
        raise ValueError("missing step.ok")
    rec = json.loads((folder/"riker.json").read_text())
    hdr = quick_nersc(fixed, n, dims)
    src = rec["original"]
    if (rec["status"] != "PASS" or not rec["target_met"] or rec["cfg"] != n
            or rec["stream"] != STREAM or rec["ensemble"] != ENSEMBLE or tuple(rec["dims"]) != dims
            or rec["milc"] != entry["milc"] or src["checksum"] != entry["checksum"]
            or src["nbytes"] != entry["nbytes"] or rec["fixed"] != str(fixed)
            or rec["checksum"] != hdr["checksum"] or rec["nbytes"] != hdr["nbytes"]
            or rec["binary_sha256"] != binary_hash or rec["input_sha256"] != file_sha(folder/"coulomb.in")
            or rec["glu_commit"] != GLU_COMMIT or rec["threads"] != threads
            or rec["seed"] != n or rec["alpha"] != ALPHA or rec["max_iters"] != MAX_ITERS
            or rec["accuracy"] != ACCURACY or rec["precision_bits"] != 64):
        raise ValueError("inconsistent input, output, build or solver metadata")
    theta = rec["theta_t"]
    if (len(theta) != dims[-1] or any(not 0 <= x < math.inf for x in theta)
            or not math.isclose(math.fsum(theta)/len(theta), rec["theta_mean"], rel_tol=1e-12)
            or rec["theta_max"] != max(theta) or rec["theta_mean"] > TARGET
            or not 0 <= rec["plaq_delta_max"] <= PLAQ_TOL
            or not math.isclose(hdr["plaq"],rec["plaq"][0],abs_tol=1e-12)
            or rec["worst_t"] != theta.index(max(theta)) or rec["above_target"] != sum(t > TARGET for t in theta)
            or not 0 < rec["fixing_s"] < math.inf):
        raise ValueError("inconsistent physics checks")
    check_su3(src, 1e-5)
    check_su3(rec, 1e-10)
    if deep:
        if file_sha(fixed) != rec["sha256"] or file_sha(Path(entry["milc"])) != src["sha256"]:
            raise ValueError("full-file SHA256 mismatch")
        slices, _ = parse_log((folder/"glu.log").read_text(errors="replace"), dims[-1], threads, ACCURACY)
        if sum(item[2] for item in slices) != rec["iterations"]:
            raise ValueError("Log differs from saved iteration counts")
    return rec


def reuse(old, new, entry, binary_hash):
    """Validate old content, then hard-link immutable data. Never edit the previous job."""
    rec = verify_saved(old, entry, binary_hash, deep=True)
    for name in ("glu.log", "coulomb.in", "slices.csv"):
        shutil.copyfile(old/name, new/name)
    fixed = new/"fixed.nersc"
    os.link(old/"fixed.nersc", fixed)
    rec.update(fixed=str(fixed), reused_from=rec["job"], job=os.environ["SLURM_JOB_ID"])
    write_json(new/"riker.json", rec)
    print(f"Verified and reused {old}", flush=True)


def one(root, plan, rank, n):
    snap = plan["snapshot"]
    entry = next(e for e in snap["inputs"] if e["cfg"] == n)
    folder = root/f"cfg{n}"
    source = milc_path(STREAM, n)
    binary = root/"GLU"
    expected = snap["program"]["GLU"]
    if str(source) != entry["milc"] or file_sha(binary) != expected:
        raise ValueError("Unexpected gauge or executable")
    binding = cpu_binding(THREADS)
    binding["worker"] = rank
    if plan["previous"]:
        old = ROOT/"runs"/str(plan["previous"])/folder.name
        try:
            reuse(old, folder, entry, expected)
            return
        except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
            if (folder/"fixed.nersc").exists():
                raise
            print(f"Cannot reuse {old}: {exc}. Running GLU in a new directory.", flush=True)
            # Preserve any copied metadata if the filesystem declined a hard link.
            for name in ("glu.log", "coulomb.in", "slices.csv"):
                if (folder/name).exists():
                    (folder/name).rename(folder/(name+".previous"))
    run(binary, source, folder, n, entry, binding)


def run_child(command, log, timeout_s):
    # A hung GLU must not block the remaining configurations assigned to this worker.
    with subprocess.Popen(command, start_new_session=True, stdin=subprocess.DEVNULL,
                          stdout=log, stderr=subprocess.STDOUT) as p:
        try:
            return p.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
            return 124


def worker(root, plan, rank):
    if int(os.environ["SLURM_NTASKS"]) != WORKERS or not 0 <= rank < WORKERS:
        raise ValueError("Expected 8 Slurm workers")
    binding = cpu_binding(THREADS)
    write_json(root/f"binding_{rank}.json", binding)
    bad = []
    for entry in plan["snapshot"]["inputs"][rank::WORKERS]:
        n = entry["cfg"]
        folder = root/f"cfg{n}"
        folder.mkdir()
        start = perf_counter()
        print(f"START worker={rank} cfg={n}", flush=True)
        try:
            with (folder/"step.log").open("x") as log:
                rc = run_child([sys.executable, "-B", "-u", str(Path(__file__).resolve()),
                                "--one", str(n)], log, TIMEOUT)
            if rc:
                raise RuntimeError(f"timeout after {TIMEOUT}s" if rc == 124 else f"child exit {rc}")
            rec = json.loads((folder/"riker.json").read_text())
            if rec["status"] != "PASS" or not (folder/"fixed.nersc").is_file():
                raise ValueError("No validated output")
            elapsed = perf_counter()-start
            write_json(folder/"step.ok", dict(seconds=elapsed, worker=rank, cfg=n))
            print(f"PASS worker={rank} cfg={n} elapsed={elapsed:.2f}s theta={rec['theta_mean']:.4e} "
                  f"max={rec['theta_max']:.4e} reused_from={rec['reused_from']}", flush=True)
        except Exception as exc:
            bad.append(n)
            write_json(folder/"failed.json", dict(worker=rank, cfg=n, reason=str(exc)))
            print(f"FAIL worker={rank} cfg={n} {exc} | {folder}/step.log", flush=True)
    return int(bool(bad))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--one", type=int)
    args = parser.parse_args()
    root = Path.cwd()
    plan = read_plan(root)
    rank = int(os.environ["SLURM_PROCID"])
    if plan["job"] != os.environ["SLURM_JOB_ID"]:
        sys.exit("Wrong allocation for this plan")
    if args.one is None:
        sys.exit(worker(root, plan, rank))
    one(root, plan, rank, args.one)


