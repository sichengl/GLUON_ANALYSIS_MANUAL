"""Check batch completeness and publish an ordered, machine-readable NERSC manifest."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
import sys

from setup_glu_50cfg_a09m310 import CFGS, ENSEMBLE, STREAM, TARGET, THREADS, WORKERS, read_plan, write_json
from glu_50cfg_a09m310 import verify_saved


def progress(root):
    done, failed, active, absent = [], [], [], []
    for n in CFGS:
        path = root / f"cfg{n}"
        if (path/"step.ok").is_file():
            done.append(n)
        elif (path/"failed.json").is_file():
            failed.append(n)
        elif path.exists():
            active.append(n)
        else:
            absent.append(n)
    print(f"Worker markers: {len(done)}/{len(CFGS)} OK | failed {failed} | "
          f"started without final marker {active} | not started {len(absent)}")
    if (root/"summary.txt").is_file():
        print((root/"summary.txt").read_text(), end="")


def check_bindings(root):
    host = None
    ids = set()
    for rank in range(WORKERS):
        b = json.loads((root/f"binding_{rank}.json").read_text())
        host = host or b["host"]
        cpus = set(b["logical_ids"])
        if (b["host"] != host or b["physical_cores"] != THREADS
                or len(cpus) < THREADS or ids.intersection(cpus)):
            raise ValueError(f"Check CPU binding for worker {rank}")
        ids.update(cpus)
    return host


def summarize(root):
    root = root.absolute()
    plan = read_plan(root)
    snap = plan["snapshot"]
    if root.name != plan["job"]:
        raise ValueError("Plan and run directory do not match")
    records = []
    failures = {}
    binding_error = ""
    try:
        host = check_bindings(root)
    except (OSError, KeyError, ValueError, TypeError) as exc:
        host = "unknown"
        binding_error = str(exc)

    for index, entry in enumerate(snap["inputs"]):
        n = entry["cfg"]
        folder = root/f"cfg{n}"
        try:
            if (folder/"failed.json").exists():
                raise ValueError(json.loads((folder/"failed.json").read_text())["reason"])
            rec = verify_saved(folder, entry, snap["program"]["GLU"])
            step = json.loads((folder/"step.ok").read_text())
            if rec["job"] != plan["job"] or step["cfg"] != n or step["worker"] != index % WORKERS:
                raise ValueError("Incorrect job, worker or gauge number")
            records.append(dict(cfg=n, stream=STREAM, status="REUSED" if rec["reused_from"] else "NEW",
                                source=rec["milc"], fixed=rec["fixed"], worker=step["worker"],
                                milc_sha256=rec["original"]["sha256"], nersc_sha256=rec["sha256"],
                                nersc_checksum=rec["checksum"][0], bytes=rec["nbytes"],
                                theta_mean=rec["theta_mean"], theta_max=rec["theta_max"],
                                worst_t=rec["worst_t"], above_target=rec["above_target"],
                                plaq=rec["plaq"][0], plaq_delta_max=rec["plaq_delta_max"],
                                link=rec["spatial_link"], unitarity=rec["unitarity_max"],
                                det_error=rec["det_max"], iterations=rec["iterations"], restarts=rec["restarts"],
                                facg_s=rec["fixing_s"], glu_io_s=rec["elapsed_s"], step_s=step["seconds"],
                                reused_from=rec["reused_from"]))
        except (OSError, KeyError, ValueError, IndexError, TypeError) as exc:
            failures[n] = str(exc)
    ok = (not binding_error and not failures and [r["cfg"] for r in records] == list(CFGS))
    lines = [f"BATCH {'PASS' if ok else 'INCOMPLETE'} | {len(records)}/{len(CFGS)} validated | "
             f"{ENSEMBLE} stream {STREAM} | job {plan['job']} on {host}"]
    if binding_error:
        lines.append(f"Binding check: {binding_error}")
    if records:
        fresh = [r for r in records if r["status"] == "NEW"]
        worst = max(records, key=lambda r:r["theta_max"])
        lines += [f"New {len(fresh)}, reused {len(records)-len(fresh)}, total NERSC {sum(r['bytes'] for r in records)/2**30:.3f} GiB",
                  f"max mean theta {max(r['theta_mean'] for r in records):.6e}, worst slice {worst['theta_max']:.6e} "
                  f"at cfg {worst['cfg']} t={worst['worst_t']}, slices above {TARGET:g}: {sum(r['above_target'] for r in records)}",
                  f"max plaquette change {max(r['plaq_delta_max'] for r in records):.6e}, "
                  f"total restarts {sum(r['restarts'] for r in records)}"]
        if fresh:
            lines.append(f"Median seconds per new field: FACG {median(r['facg_s'] for r in fresh):.3f}, "
                         f"GLU with I/O {median(r['glu_io_s'] for r in fresh):.3f}, "
                         f"full step {median(r['step_s'] for r in fresh):.3f}")
        seen = {}
        for r in records:
            other = seen.setdefault(r["milc_sha256"], r["cfg"])
            if other != r["cfg"]:
                lines.append(f"REVIEW identical input bytes: cfg {other} and {r['cfg']}")
        with (root/"manifest.csv.tmp").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        (root/"manifest.csv.tmp").replace(root/"manifest.csv")
    lines += [f"cfg {n}: {msg}" for n,msg in failures.items()]
    (root/"failed_cfgs.txt").write_text("".join(f"{n}\n" for n in failures))
    report = "\n".join(lines)+"\n"
    (root/"summary.txt").write_text(report)
    print(report, end="")
    write_json(root/"summary.json",dict(status="PASS" if ok else "INCOMPLETE", job=plan["job"],
               valid=len(records), failures=failures, binding_error=binding_error))
    return ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--progress", action="store_true", help="Read markers, without changing files")
    args = parser.parse_args()
    if not args.run.is_dir():
        sys.exit(f"No such run yet: {args.run}")
    if args.progress:
        progress(args.run)
    else:
        sys.exit(0 if summarize(args.run) else 1)
