"""Compare the same unsmeared gauge across GLU/NumPy and PyQUDA/QUDA."""
import argparse
import csv
import json
import math
from pathlib import Path

from setup_glu_coulomb_a09m310 import (
    DIMS, ENSEMBLE, GLU_COMMIT, PLAQ_TOL, PRODUCTION_CUT, TARGET, milc_path,
)


def check_observables(label, obs):
    theta = obs["theta_t"]
    if len(theta) != DIMS[3] or len(obs["plaq"]) != 3:
        raise ValueError(f"{label}: incomplete time slices or plaquette")
    if (not all(math.isfinite(t) and t >= 0 for t in theta)
            or not all(abs(x) <= 1+PLAQ_TOL for x in obs["plaq"] + [obs["spatial_link"]])
            or not math.isclose(obs["theta_mean"], math.fsum(theta) / len(theta), rel_tol=1e-12)
            or obs["theta_max"] != max(theta)):
        raise ValueError(f"{label}: invalid or inconsistent observables")


def max_delta(a, b):
    return max(abs(x-y) for x, y in zip(a, b))


def compare(riker, frontier):
    riker, frontier = riker.absolute(), frontier.absolute()
    r = json.loads((riker / "riker.json").read_text())
    f = json.loads((frontier / "frontier.json").read_text())
    if (r["status"] != "PASS" or r["ensemble"] != ENSEMBLE or r["glu_commit"] != GLU_COMMIT
            or tuple(r["dims"]) != DIMS or Path(f["riker_run"]) != riker
            or Path(r["fixed"]) != riker / "fixed.nersc"
            or Path(r["milc"]) != milc_path(r["stream"], r["cfg"])
            or (r["stream"], r["cfg"]) != (f["stream"], f["cfg"])):
        raise ValueError("Mismatched Riker and Frontier runs")
    raw, glu, ovr = f["original"], f["glu"], f["ovr"]
    fields = {"Riker raw": r["original"], "Riker fixed": r,
              "Frontier raw": raw, "Frontier GLU": glu, "Frontier OVR": ovr}
    for label, obs in fields.items():
        check_observables(label, obs)
    if not all(0 < t < math.inf for t in (r["fixing_s"], r["elapsed_s"], raw["elapsed_s"],
                                          glu["elapsed_s"], ovr["elapsed_s"])):
        raise ValueError("Invalid timer")
    # Compare the same fixed field on both machines, then test gauge invariance
    # against the raw MILC input. Distinct gauge copies can have different links.
    checks = {
        "GLU reread plaquette": (max_delta(r["plaq"], glu["plaq"]), 1e-10),
        "GLU reread spatial link": (abs(r["spatial_link"]-glu["spatial_link"]), 1e-10),
        "GLU reread theta(t)": (max_delta(r["theta_t"], glu["theta_t"]), max(1e-20, r["theta_max"]*1e-7)),
        "MILC reread plaquette": (max_delta(r["original"]["plaq"], raw["plaq"]), PLAQ_TOL),
        "GLU vs MILC plaquette": (max_delta(glu["plaq"], raw["plaq"]), PLAQ_TOL),
        "OVR vs MILC plaquette": (max_delta(ovr["plaq"], raw["plaq"]), PLAQ_TOL),
        "GLU production mean theta": (glu["theta_mean"], PRODUCTION_CUT),
        "OVR production mean theta": (ovr["theta_mean"], PRODUCTION_CUT),
    }
    failed = [key for key, (value, limit) in checks.items() if value > limit]
    for name, obs in (("GLU", glu), ("OVR", ovr)):
        if obs["theta_mean"] >= raw["theta_mean"] or obs["spatial_link"]+PLAQ_TOL < raw["spatial_link"]:
            failed.append(f"{name} failed to improve gauge")
    lines = [
        f"RESULT {'FAIL' if failed else 'PASS'} | {ENSEMBLE} stream {r['stream']} cfg {r['cfg']}",
        f"Riker {riker} | Frontier {frontier}",
        "Gate: checks below, plus improved gauge. Target 1e-12 reported separately.",
        "field            theta_mean    theta_max  worst_t   spatial_link    plaq_total   plaq_space    plaq_time",
    ]
    for label, obs in fields.items():
        lines.append(f"{label:15s} {obs['theta_mean']:.6e} {obs['theta_max']:.6e}"
                     f" {obs['theta_t'].index(obs['theta_max']):7d} {obs['spatial_link']:14.10f} "
                     + " ".join(f"{x:.10f}" for x in obs["plaq"]))
    for name, obs in (("GLU", glu), ("OVR", ovr)):
        lines.append(f"{name} mean <= {TARGET:g}: {obs['theta_mean'] <= TARGET}, "
                     f"slices above {TARGET:g}: {sum(x > TARGET for x in obs['theta_t'])}/{DIMS[3]}")
    lines.extend(f"{key}: {value:.6e} <= {limit:.6e}  {'OK' if value <= limit else 'FAIL'}"
                 for key, (value, limit) in checks.items())
    lines.extend([
        f"Riker: {r['threads']} cores, FACG {r['fixing_s']:.3f} s, GLU with I/O {r['elapsed_s']:.3f} s, "
        f"with NumPy checks {r['with_checks_s']:.3f} s (build excluded), restarts {r['restarts']}",
        f"Frontier: MILC read {raw['elapsed_s']:.3f} s, OVR {ovr['elapsed_s']:.3f} s, "
        f"NERSC read {glu['elapsed_s']:.3f} s (separate checks excluded)",
        f"Frontier seconds avoided per reuse, MILC read + OVR - NERSC read: "
        f"{raw['elapsed_s']+ovr['elapsed_s']-glu['elapsed_s']:.3f}",
        "Includes any first-use QUDA tuning. One configuration cannot establish physics equivalence.",
    ])
    if failed:
        lines.append("Failed checks: " + ", ".join(failed))
    with (frontier / "theta_comparison.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["t", *fields])
        for t in range(DIMS[3]):
            writer.writerow([t, *(obs["theta_t"][t] for obs in fields.values())])
    report = "\n".join(lines) + "\n"
    (frontier / "summary.txt").write_text(report)
    print(report, end="")
    return not failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("riker", type=Path)
    parser.add_argument("frontier", type=Path)
    args = parser.parse_args()
    raise SystemExit(0 if compare(args.riker, args.frontier) else 1)
