"""Make an offline comparison from the small run outputs, without importing QUDA."""
import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np

import setup_wall_2pt_a09m310 as cfg
from plot_wall_2pt import render

GCR = re.compile(r"(?m)^[ \t]*GCR:\s+Convergence at (\d+) iterations,\s*(?:n\s*=\s*(\d+),\s*)?"
                 r"L2 relative residual: iterated = \S+,\s*true = (\S+) \(requested = ([^)]+)\)")


def residuals(folder, obs):
    """Isolate the two inversions from setup and multigrid diagnostics."""
    text = (folder/"step.log").read_text(errors="replace")
    out = []
    for kind in ("wall", "point"):
        block = text.partition(f"BEGIN_INVERT {kind}")[2].partition(f"END_INVERT {kind}")[0]
        if re.search(r"(?m)^[ \t]*WARNING: Exceeded maximum iterations", block):
            raise ValueError(f"{folder}: {kind} hit the iteration limit")
        rows = GCR.findall(block)
        if any(int(n) >= cfg.MAXITER or not np.isclose(float(t),cfg.TOL,rtol=1e-6,atol=0)
               or not 0 <= float(val) <= cfg.TOL for n,i,val,t in rows):
            raise ValueError(f"{folder}: {kind} solve limit, residual or tolerance mismatch")
        if len(rows) == 12:
            if any(r[1] for r in rows):
                ids = [int(r[1]) for r in rows if r[1]]
                if sorted(ids) == list(range(12)):
                    rows.sort(key=lambda r: int(r[1]))
                elif not any(ids == list(range(k)) * (12//k) for k in (1, 2, 3, 4, 6)):
                    raise ValueError(f"{folder}: inconsistent RHS IDs")
            res = np.array([float(r[2]) for r in rows])
        else:
            res = np.asarray(obs.get(kind+"_true_res", []), dtype=float)
            if res.shape != (12,) or not (res > 0).all():
                raise ValueError(f"{folder}: cannot verify 12 {kind} solves, inspect step.log")
        if not np.isfinite(res).all() or res.max() > cfg.TOL:
            raise ValueError(f"{folder}: {kind} true residuals failed, max={res.max()}")
        out.append(res)
    return np.stack(out)


def load_case(root, case):
    folder = root/case
    if not (folder/"step.ok").is_file():
        raise ValueError(f"{folder}: missing successful srun marker")
    obs = json.loads((folder/"result.json").read_text())
    if obs["params"] != cfg.PARAMS or obs["case"] != case:
        raise ValueError(f"{folder}: wrong run settings")
    with np.load(folder/"correlators.npz", allow_pickle=False) as data:
        for k in cfg.CHANNELS:
            obs[k] = data[k]
    obs["theta_t"] = np.asarray(obs["theta_t"], dtype=float)
    for k in ("theta_t", *cfg.CHANNELS):
        x = obs[k]
        if x.shape != (96,) or not np.isfinite(x).all() or not np.any(x):
            raise ValueError(f"{case}.{k}: 96 finite nontrivial samples required")
        if k != "proton_wl" and (np.iscomplexobj(x) or x.min() < 0):
            raise ValueError(f"{case}.{k}: expected a nonnegative real series")
    if not (np.isclose(obs["theta_mean"], obs["theta_t"].mean(), atol=1e-23, rtol=1e-10)
            and obs["theta_max"] == obs["theta_t"].max()):
        raise ValueError(f"{case}: inconsistent theta")
    for key in ("plaq","plaq_hyp"):
        if np.shape(obs[key]) != (3,) or not np.isfinite(obs[key]).all():
            raise ValueError(f"{case}: invalid plaquette")
    obs["res"] = residuals(folder, obs)
    return obs


def eff_mass(x):
    """Unfolded pion effective mass in lattice units. Leave undefined values blank."""
    mass = np.full(x.shape, np.nan)
    y = np.divide(x[2:]+x[:-2], 2*x[1:-1], out=np.full(len(x)-2, np.nan), where=x[1:-1] > 0)
    ok = np.isfinite(y) & (y >= 1)
    mass[np.flatnonzero(ok)+1] = np.arccosh(y[ok])
    return mass


def l2_relative(x, y):
    denom = np.linalg.norm(y)
    return np.linalg.norm(x-y)/denom if denom else np.nan


def compare(root, mode):
    cases = cfg.CASES if mode == "all" else cfg.CASES[:2]
    results = {case: load_case(root, case) for case in cases}
    if len({tuple(r["nersc_checksum"]) for r in results.values()}) != 1:
        raise ValueError("Different fixed gauge samples")
    out = root/mode
    out.mkdir(exist_ok=True)
    lines = [f"{cfg.ENSEMBLE} e cfg204 | t_src=0 p=0 | GLU=239951 cpu64/trial1 | {mode}",
             "Unnormalized, forward time order. Gauge observables before HYP unless stated.",
             "case   theta_mean   theta_max worst_t theta(t0)      F_spatial      max_unit     true_wall    true_point"]
    for name, r in results.items():
        lines.append(f"{name:4} {r['theta_mean']:12.5e} {r['theta_max']:12.5e} "
                     f"{np.argmax(r['theta_t']):5d} {r['theta_t'][0]:12.5e} {r['spatial_link']:15.11f} "
                     f"{r['unitarity_max']:12.5e} {r['res'][0].max():12.5e} {r['res'][1].max():12.5e}")
    lines += ["", "case  plaquette (total, spatial, temporal) and timings in seconds"]
    issues = []
    for name,r in results.items():
        lines.append(f"{name:4} thin {r['plaq']}   HYP {r['plaq_hyp']}")
        lines.append(f"     read {r['read_s']:.3f}  hyp {r['hyp_s']:.3f}  MG {r['mg_setup_s']:.3f}"
                     f"  wall solve {r['wall_solve_s']:.3f}  point solve {r['point_solve_s']:.3f}"
                     f"  wall contraction {r['wall_contract_s']:.3f}  point contraction {r['point_contract_s']:.3f}")
        if name == "glu":
            lines.append(f"     Riker offline FACG {r['riker_fix_s']:.3f} (with IO {r['riker_glu_io_s']:.3f})")
        if name == "ovr":
            lines.append(f"     Frontier OVR {r['ovr_s']:.3f}    mean <= 1e-12: {r['theta_mean'] <= 1e-12}")
        if name != "raw":
            for k in ("plaq", "plaq_hyp"):
                diff = np.max(np.abs(np.subtract(r[k], results["raw"][k])))
                lines.append(f"     max abs {k} difference vs raw {diff:.6e}")
                if diff > 1e-7:
                    issues.append(f"{name}: {k} difference > 1e-7")
    lines += ["", "Relative L2 = norm(A - B) / norm(B)    proton complex, dt=0..47; pion dt=0..95",
              "A/B           pion WL      pion WW   proton WL  pion point"]
    pairs = [("glu","raw")]
    if mode == "all":
        pairs += [("ovr","raw"),("glu","ovr")]
    columns = {"dt":np.arange(96)}
    for name, r in results.items():
        columns[name+"_theta_pre_hyp"] = r["theta_t"]
        for k in cfg.CHANNELS:
            columns[name+"_"+k] = r[k].real
            if k == "proton_wl":
                columns[name+"_"+k+"_imag"] = r[k].imag
            else:
                columns[name+"_"+k+"_ameff"] = eff_mass(r[k])
    for a,b in pairs:
        diff = []
        for k in cfg.CHANNELS:
            x, y = results[a][k], results[b][k]
            t = 48 if k == "proton_wl" else 96
            diff.append(l2_relative(x[:t], y[:t]))
            key = f"{a}_minus_{b}_{k}"
            columns[key] = (x-y).real
            if k == "proton_wl":
                columns[key+"_imag"] = (x-y).imag
            else:
                columns[f"{a}_over_{b}_{k}"] = np.divide(x,y,out=np.full(96,np.nan),where=y!=0)
        lines.append(f"{a+'/'+b:10}" + "".join(f" {v:11.4e}" for v in diff))
        if not np.isfinite(diff).all() or diff[-1] > 1e-5:
            issues.append(f"{a}/{b}: review point control (>1e-5) or undefined comparison")
    lines += ["", "Pion wall source / local sink", "dt " + " ".join(f"{c:>15}" for c in cases)]
    for t in [0,1,2,4,6,8,10,12,16,20,24,32,40,48]:
        lines.append(f"{t:2} " + " ".join(f"{results[c]['pion_wl'][t]:15.7e}" for c in cases))
    lines += ["", "CONTROL REVIEW: " + " | ".join(issues) if issues else "NUMERICAL CHECKS PASS",
              "Point-local pion is the invariant control. The 1e-5 relative L2 threshold is a diagnostic.",
              "No pass/fail cut is applied to wall-source differences. One cfg and t_src cannot establish statistical agreement."]
    with (out/"comparison.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns.keys())
        for values in zip(*columns.values()):
            writer.writerow([v if np.isfinite(v) else "" for v in values])
    with (out/"residuals.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case","source","column","true_residual"])
        for name,r in results.items():
            for source,res in zip(("wall","point"),r["res"]):
                for j,v in enumerate(res):
                    writer.writerow([name,source,j,v])
    summary = "\n".join(lines)+"\n"
    (out/"summary.txt").write_text(summary)
    print(summary, flush=True)
    render(out, results)
    print(f"Report: {out}/report.html", flush=True)
    return not issues


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("mode",choices=("pair","all"))
    args = parser.parse_args()
    raise SystemExit(0 if compare(args.run,args.mode) else 3)
