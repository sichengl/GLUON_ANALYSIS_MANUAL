"""One isolated eight-rank PyQUDA run for raw, GLU or QUDA OVR."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter
import traceback

import cupy as cp
from mpi4py import MPI
import numpy as np
import pyquda
from pyquda_utils import core, gamma, io

import setup_wall_2pt_a09m310 as cfg
from wall_contractions import wall_channels, point_channel

COMM = MPI.COMM_WORLD


def log(msg):
    if COMM.rank == 0:
        print(msg, flush=True)


def timed(func, *args, **kwargs):
    cp.cuda.runtime.deviceSynchronize()
    COMM.Barrier()
    start = perf_counter()
    out = func(*args, **kwargs)
    cp.cuda.runtime.deviceSynchronize()
    seconds = COMM.allreduce(perf_counter()-start, op=MPI.MAX)
    return out, seconds


def all_t(info, local):
    """Concatenate complete spatial slices in physical time order, not MPI rank order."""
    parts = info.mpi_comm.allgather((int(info.gt), cp.asnumpy(local)))
    parts.sort(key=lambda entry: entry[0])
    if [p[0] for p in parts] != list(range(cfg.GRID[3])):
        raise ValueError("Incorrect time decomposition")
    a = np.concatenate([p[1] for p in parts])
    if a.shape != (cfg.DIMS[3],) or not np.isfinite(a).all():
        raise ValueError("Invalid or missing time samples")
    return a


def check_links(gauge):
    """QUDA-style raw theta on the unsmeared links, plus the Coulomb functional."""
    info = gauge.latt_info
    if (tuple(info.grid_size) != cfg.GRID or tuple(info.global_size) != cfg.DIMS
            or gauge.data.dtype != np.complex128):
        raise ValueError("Need 32^3 x 96, complex128 and complete spatial slices per rank")
    d = 0
    trace = 0.0
    defect = 0.0
    eye = cp.eye(3, dtype=cp.complex128)
    for i in range(4):
        u = info.lexico(gauge.data[i], False, backend="cupy")
        if i < 3:
            d = d + cp.roll(u, 1, axis=3-i) - u
            trace += float(cp.trace(u, axis1=-2, axis2=-1).real.sum().item())
        # One 32^3 slab per strided batched GEMM, also on HIP.
        err = float(cp.stack([cp.max(cp.abs(s @ s.conj().swapaxes(-1, -2) - eye))
                              for s in u]).max().item())
        if not np.isfinite(err):
            raise ValueError("Nonfinite gauge link")
        defect = max(defect, err)
    delta = d - d.conj().swapaxes(-1,-2)
    delta -= cp.trace(delta, axis1=-2, axis2=-1)[..., None, None] * (eye/3)
    theta = all_t(info, (abs(delta)**2).sum(axis=(1,2,3,4,5)) / (3*info.Lx*info.Ly*info.Lz))
    return dict(theta_t=theta.tolist(), theta_mean=float(theta.mean()), theta_max=float(theta.max()),
                spatial_link=COMM.allreduce(trace, op=MPI.SUM)/(9*info.global_volume),
                unitarity_max=COMM.allreduce(defect, op=MPI.MAX))


def plaquette(gauge):
    a = np.array(gauge.plaquette(), dtype=float)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError(f"Unexpected plaquette {a!r}")
    return a.tolist()


def prepare(case, record):
    if case == "glu":
        # QUDA computes all three plaquettes below instead of a duplicate MPI CPU halo check.
        field, read_s = timed(io.readNERSCGauge, str(cfg.FIXED), checksum=True,
                              link_trace=True, plaquette=False)
    else:
        field, read_s = timed(io.readMILCGauge, str(cfg.MILC), checksum=True, reunitarize_sigma=1e-6)
    log(f"{case}: gauge read in {read_s:.3f} seconds")
    ovr_s = None
    if case == "ovr":
        log("Starting production OVR on a fresh copy of the raw MILC field")
        _, ovr_s = timed(field.fixingOVR, **cfg.OVR)
    obs = check_links(field)
    obs.update(plaq=plaquette(field), read_s=read_s, ovr_s=ovr_s)
    log(f"{case} pre-HYP: theta mean {obs['theta_mean']:.7e}, max {obs['theta_max']:.7e}, "
        f"F={obs['spatial_link']:.12f}, plaquette={obs['plaq']}, unit={obs['unitarity_max']:.3e}")
    if obs["unitarity_max"] > 1e-7:
        raise ValueError("Link unitarity check failed")
    if case != "raw" and obs["theta_mean"] > 2e-6:
        raise ValueError("Fixed gauge exceeds the production theta cut")
    if np.max(np.abs(np.asarray(obs["plaq"]) - record["original"]["plaq"])) > 1e-7:
        raise ValueError("Pre-HYP plaquette differs from the reference raw field")
    if case == "glu":
        obs["riker_fix_s"] = record["fixing_s"]
        obs["riker_glu_io_s"] = record["elapsed_s"]
        for key, atol, rtol in (("plaq", 1e-10, 0), ("spatial_link", 1e-10, 0),
                                ("theta_t", 1e-20, 1e-7)):
            if not np.allclose(obs[key], record[key], rtol=rtol, atol=atol):
                raise ValueError(f"Riker vs Frontier readback mismatch in {key}")
    # Every branch has the same valence action. No new gauge fixing after HYP.
    _, obs["hyp_s"] = timed(field.hypSmear, *cfg.HYP)
    obs["plaq_hyp"] = plaquette(field)
    log(f"{case} after 1 HYP: {obs['plaq_hyp']}")
    return field, obs


def solve(dirac, kind, where, timings):
    log(f"BEGIN_INVERT {kind}")
    prop, seconds = timed(core.invert, dirac, kind, where, mrhs=cfg.MRHS)
    timings[kind + "_solve_s"] = seconds
    # Keep the QUDA log as a second record. Some versions expose a scalar for one RHS only.
    values = np.asarray(getattr(dirac.invert_param, "true_res", []), dtype=float).reshape(-1)[:12]
    if len(values) == 12 and np.isfinite(values).all() and np.all(values > 0):
        timings[kind+"_true_res"] = values.tolist()
    log(f"END_INVERT {kind} {seconds:.6f} s")
    if prop.data.dtype != np.complex128 or not bool(cp.isfinite(prop.data).all().item()):
        raise ValueError(f"Invalid {kind} propagator")
    return prop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=cfg.CASES)
    case = parser.parse_args().case
    if not __debug__ or COMM.size != 8 or cfg.TSRC != 0:
        raise RuntimeError("Use 8 ranks with Python assertions enabled and t_src=0")
    run = Path.cwd()
    folder = run / case
    record = COMM.bcast(cfg.check_inputs() if COMM.rank == 0 else None, root=0)
    core.init(list(cfg.GRID), resource_path=str(run/"quda"))
    log(f"case={case} PyQUDA={getattr(pyquda, '__version__', 'unknown')} "
        f"CuPy={cp.__version__} core={core.__file__} io={io.__file__}")
    log(f"source={cfg.MILC} fixed={cfg.FIXED} parameters={cfg.PARAMS}")
    info = core.LatticeInfo(list(cfg.DIMS), -1, 1.0)
    gauge, obs = prepare(case, record)
    obs.update(case=case, params=cfg.PARAMS, riker_file=str(cfg.FIXED),
               milc_file=str(cfg.MILC), nersc_checksum=record["checksum"])
    if COMM.rank == 0:
        (folder/"gauge.json").write_text(json.dumps(obs, indent=2, allow_nan=False)+"\n")
    # All gauge observables precede loadGauge; PyQUDA gauge methods can replace resident links.
    dirac = core.getDirac(info, cfg.MASS, cfg.TOL, cfg.MAXITER, 1.0, cfg.CSW, cfg.CSW,
                          [block[:] for block in cfg.BLOCKS])
    dirac.invert_param.compute_true_res = 1
    _, obs["mg_setup_s"] = timed(dirac.loadGauge, gauge)
    log(f"{case}: MG setup {obs['mg_setup_s']:.3f} s")
    try:
        # PyQUDA fills all 12 spin-colour columns with source.wall on the t=0 slice.
        wall = solve(dirac, "wall", cfg.TSRC, obs)
        g4 = cp.asarray(gamma.gamma(8))
        cg5 = cp.asarray(gamma.gamma(2)) @ g4 @ cp.asarray(gamma.gamma(15))
        local, obs["wall_contract_s"] = timed(wall_channels, wall.data, cp, g4, cg5)
        del wall
        curves = {name: all_t(info, a) for name, a in local.items()}
        del local
        if COMM.rank == 0:
            np.savez(folder/"wall.npz", **curves)
        # This is the colour-singlet gauge-invariant control, using the same Dirac operator.
        point = solve(dirac, "point", [0, 0, 0, cfg.TSRC], obs)
        local_point, obs["point_contract_s"] = timed(point_channel, point.data, cp)
        curves["pion_point"] = all_t(info, local_point)
        del point
    finally:
        dirac.freeGauge()
    if COMM.rank == 0:
        np.savez(folder/"correlators.npz", **curves)
        (folder/"result.json").write_text(json.dumps(obs, indent=2, allow_nan=False)+"\n")
        log(f"MEASURED {case} Cpi_WL(4)={curves['pion_wl'][4]:.8e} "
            f"Cpi_point(4)={curves['pion_point'][4]:.8e} | {folder}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        COMM.Abort(1)
        raise
