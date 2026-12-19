"""Validate all Riker steps and compare identical GLU runs on one node."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

from compare_glu_coulomb_a09m310 import check_observables
from setup_glu_coulomb_a09m310 import (
    ALPHA, DIMS, ENSEMBLE, GLU_COMMIT, MAX_ITERS, PLAQ_TOL, PRODUCTION_CUT, TARGET,
    milc_path, write_json,
)

CORES = (16, 32, 64, 128)


def load_trial(folder, n):
    if not (folder / "step.ok").is_file():
        raise ValueError("step incomplete or failed, see step.log")
    r = json.loads((folder / "riker.json").read_text())
    b = r["binding"]
    if (r["status"] != "PASS" or r["threads"] != n or b["physical_cores"] != n
            or sum(b["numa"].values()) != n or len(set(b["logical_ids"])) < n):
        raise ValueError("failed run or wrong core count")
    if (tuple(r["dims"]) != DIMS or r["ensemble"] != ENSEMBLE or r["glu_commit"] != GLU_COMMIT
            or r["seed"] != r["cfg"] or r["alpha"] != ALPHA or r["max_iters"] != MAX_ITERS
            or Path(r["milc"]) != milc_path(r["stream"], r["cfg"])
            or Path(r["fixed"]) != folder / "fixed.nersc"
            or (folder / "fixed.nersc").stat().st_size != r["nbytes"]):
        raise ValueError("inconsistent gauge or solver metadata")
    check_observables("GLU", r)
    if (not 0 <= r["plaq_delta_max"] <= PLAQ_TOL or r["theta_mean"] > PRODUCTION_CUT
            or r["iterations"] <= 0 or r["restarts"] < 0
            or not all(0 < r[k] < math.inf for k in ("fixing_s", "elapsed_s", "with_checks_s"))):
        raise ValueError("invalid timing or validation data")
    return r


def summarize(root):
    root = root.absolute()
    rounds = int((root / "rounds.txt").read_text())
    if rounds not in (1, 3):
        raise ValueError("expected one or three rounds")
    groups = {n: [] for n in CORES}
    problems, rows = [], []
    reference = None
    for trial in range(1, rounds + 1):
        for n in CORES:
            folder = root / f"cpu{n}" / f"trial{trial}"
            try:
                r = load_trial(folder, n)
                signature = (r["stream"], r["cfg"], r["accuracy"], r["original"]["checksum"],
                             r["binding"]["host"], r["binary_sha256"], r["input_sha256"])
                if reference is None:
                    reference = signature
                if signature != reference:
                    raise ValueError("different host, gauge, binary or input card")
                groups[n].append(r)
                rows.append([n, trial, r["fixing_s"], r["elapsed_s"], r["with_checks_s"],
                             r["iterations"], r["restarts"], 1000*r["fixing_s"]/r["iterations"],
                             r["theta_mean"], r["theta_max"], r["plaq_delta_max"], r["spatial_link"],
                             r["glu_peak_rss_kib"], json.dumps(r["binding"]["numa"], sort_keys=True)])
            except (OSError, KeyError, TypeError, ValueError) as exc:
                problems.append(f"{folder.relative_to(root)}: {exc}")
    with (root / "scaling_trials.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["cores", "trial", "facg_s", "glu_with_io_s", "with_checks_s", "iterations",
                         "restarts", "ms_per_logged_iter", "theta_mean", "theta_max", "max_plaq_delta",
                         "spatial_link", "peak_rss_kib", "numa_cores"])
        writer.writerows(rows)
    lines = [f"SCALING {'INCOMPLETE' if problems else 'PASS'} | {len(rows)}/{4*rounds} valid runs"]
    if reference:
        stream, cfg, acc, checksum, host, _, _ = reference
        lines.append(f"{ENSEMBLE} stream={stream} cfg={cfg} ACCURACY={acc} MILC={checksum} host={host}")
    lines += [
        "Times in seconds. Median per core count. Speedup = T16/Tn, efficiency = speedup*16/n.",
        "cores  runs   FACG_s      min      max   speedup    eff%   core_h  GLU_IO_s   iters  retries  worst_mean  worst_slice",
    ]
    stats = {}
    baseline = median(r["fixing_s"] for r in groups[16]) if len(groups[16]) == rounds else None
    work = set()
    for n, group in groups.items():
        if len(group) != rounds:
            lines.append(f"{n:5}  {len(group)}/{rounds}   INCOMPLETE")
            continue
        times = [r["fixing_s"] for r in group]
        fix = median(times)
        io = median(r["elapsed_s"] for r in group)
        core_h = n*fix/3600
        speed = baseline/fix if baseline else None
        eff = 100*speed*16/n if speed else None
        ratios = f"{speed:8.3f}x {eff:7.2f}" if speed else "       --      --"
        iters = median(r["iterations"] for r in group)
        retries = sum(r["restarts"] for r in group)
        mean = max(r["theta_mean"] for r in group)
        worst = max(r["theta_max"] for r in group)
        work.update((r["iterations"], r["restarts"]) for r in group)
        stats[n] = dict(facg_s=fix, min_s=min(times), max_s=max(times), speedup=speed, eff_pct=eff,
                        core_h=core_h, glu_with_io_s=io, iterations=iters, restarts_total=retries,
                        worst_mean=mean, worst_slice=worst)
        lines.append(f"{n:5}  {rounds}/{rounds}  {fix:8.3f} {min(times):8.3f} {max(times):8.3f} {ratios} "
                     f"{core_h:8.4f} {io:9.3f} {iters:7} {retries:8}  {mean:.4e}   {worst:.4e}")
    if problems:
        lines.extend(problems)
        lines.append("No winner reported. Inspect step.log and glu.log for each failed step.")
    else:
        fastest = min(stats, key=lambda n: stats[n]["facg_s"])
        cheapest = min(stats, key=lambda n: stats[n]["core_h"])
        lines += [f"Fastest FACG: {fastest} cores. Lowest FACG core-hours: {cheapest} cores.",
                  "Core-hours describe the timed region. Slurm bills the whole exclusive job.",
                  f"All trial means <= {TARGET:g}: {all(s['worst_mean'] <= TARGET for s in stats.values())}"]
        if rounds == 1:
            lines.append("Single observation per core count. Repeat for a median and spread.")
        if len(work) > 1 or any(r for _, r in work):
            lines.append("Work varied or restarted. Compare logged iterations and restarts in scaling_trials.csv.")
        lines.append("Frontier default input: cpu32/trial1. Select a different validated trial explicitly if desired.")
    text = "\n".join(lines) + "\n"
    (root / "scaling.txt").write_text(text)
    print(text, end="")
    write_json(root / "scaling.json", dict(status="INCOMPLETE" if problems else "PASS",
                                         rounds=rounds, results=stats, errors=problems))
    return not problems


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("riker_run", type=Path)
    raise SystemExit(0 if summarize(parser.parse_args().riker_run) else 1)
