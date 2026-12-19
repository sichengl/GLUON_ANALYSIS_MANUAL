"""Frontier check of GLU output against the a09m310 production OVR baseline."""
import json
import sys
import traceback
from pathlib import Path
from time import perf_counter

import cupy as cp
import numpy as np
from mpi4py import MPI
from pyquda_utils import core, io

from setup_glu_coulomb_a09m310 import DIMS, TARGET, milc_path, write_json


GRID = [1, 1, 1, 8]
OVR = dict(gauge_dir=3, Nsteps=80000, verbose_interval=500, relax_boost=1.7,
           tolerance=TARGET, reunit_interval=10, stopWtheta=1)


def inputs(riker_run):
    """Choose both input files from the same completed Riker run."""
    if not riker_run.is_absolute():
        raise ValueError("Expected an absolute Riker run directory")
    record = json.loads((riker_run / "riker.json").read_text())
    if record["status"] != "PASS":
        raise ValueError("Riker checks did not pass")
    stream, cfg = record["stream"], record["cfg"]
    milc = milc_path(stream, cfg)
    fixed = riker_run / "fixed.nersc"
    for key, path in (("milc", milc), ("fixed", fixed)):
        if Path(record[key]) != path or not path.is_file():
            raise ValueError(f"Missing or mismatched {key} file, expected {path}")
    return stream, cfg, str(milc), str(fixed)


def timed(comm, operation, *args, **kwargs):
    """Synchronized start and slowest rank, excluding subsequent diagnostics."""
    cp.cuda.runtime.deviceSynchronize()
    comm.Barrier()
    start = perf_counter()
    result = operation(*args, **kwargs)
    cp.cuda.runtime.deviceSynchronize()
    elapsed = comm.allreduce(perf_counter() - start, op=MPI.MAX)
    return result, elapsed


def measure(gauge, label, elapsed):
    info = gauge.latt_info
    if tuple(info.global_size) != DIMS or list(info.grid_size) != GRID:
        raise ValueError(f"Unexpected lattice or grid {info.global_size}, {info.grid_size}")
    if gauge.data.dtype != np.complex128:
        raise ValueError(f"Expected complex128 gauge, got {gauge.data.dtype}")
    comm = info.mpi_comm

    # Production Coulomb residual on unsmeared links. Each rank has complete
    # spatial volumes in [t,z,y,x,color,color] order, so the rolls are local.
    divergence = 0
    trace_sum = 0
    for i in range(3):
        u = info.lexico(gauge.data[i], False, backend="cupy")
        divergence = divergence + cp.roll(u, 1, axis=3 - i) - u
        trace_sum += cp.trace(u, axis1=-2, axis2=-1).real.sum()
    delta = divergence - divergence.conj().swapaxes(-1, -2)
    delta -= cp.trace(delta, axis1=-2, axis2=-1)[..., None, None] * (cp.eye(3) / 3)
    local = cp.asnumpy((abs(delta) ** 2).sum(axis=(1, 2, 3, 4, 5))) / (3 * info.Lx * info.Ly * info.Lz)

    # Order by physical time even if the MPI rank mapping has changed.
    blocks = comm.allgather((int(info.gt), local))
    blocks.sort(key=lambda pair: pair[0])
    if [gt for gt, _ in blocks] != list(range(GRID[-1])):
        raise ValueError("Missing or duplicate time blocks")
    theta = np.concatenate([block for _, block in blocks])
    spatial = comm.allreduce(float(trace_sum.item()), op=MPI.SUM) / (3 * 3 * info.global_volume)
    plaq = np.asarray(gauge.plaquette(), dtype=np.float64)  # total, spatial, temporal
    if theta.shape != (DIMS[-1],) or plaq.shape != (3,):
        raise ValueError(f"{label} unexpected shapes {theta.shape}, {plaq.shape}")
    if not np.isfinite([*theta, *plaq, spatial, elapsed]).all() or elapsed <= 0:
        raise ValueError(f"{label} invalid observable or timer")
    if (theta < 0).any() or np.max(np.abs(plaq)) > 1 + 1e-7 or abs(spatial) > 1 + 1e-7:
        raise ValueError(f"{label} observable outside physical bounds")

    if info.mpi_rank == 0:
        print(f"{label} elapsed_s={elapsed:.6f} theta_mean={theta.mean():.8e} "
              f"theta_max={theta.max():.8e} at t={theta.argmax()} "
              f"spatial_link={spatial:.15g} plaq={plaq.tolist()}", flush=True)
    return dict(theta_t=theta.tolist(), theta_mean=float(theta.mean()), theta_max=float(theta.max()),
                spatial_link=spatial, plaq=plaq.tolist(), elapsed_s=elapsed)


def main():
    comm = MPI.COMM_WORLD
    if len(sys.argv) != 2 or comm.size != GRID[-1]:
        raise ValueError("Expected eight MPI ranks and one Riker run directory")
    if not __debug__:
        raise RuntimeError("PyQUDA reader assertions must be enabled")
    riker_run = Path(sys.argv[1])
    stream, cfg, milc, fixed = comm.bcast(inputs(riker_run) if comm.rank == 0 else None, root=0)
    if comm.rank == 0:
        if Path("frontier.json").exists():
            raise FileExistsError("Refusing to overwrite frontier.json")
        print(f"a09m310 stream={stream} cfg={cfg} grid={GRID} OVR={OVR}\nMILC={milc}\nGLU={fixed}", flush=True)
    core.init(GRID, resource_path=str(Path.cwd() / "quda"))

    # The two read times include the PyQUDA input checks. Only the original
    # MILC field is passed to QUDA fixingOVR, once, with production settings.
    original, milc_s = timed(comm, io.readMILCGauge, milc, checksum=True, reunitarize_sigma=1e-6)
    # Use QUDA's distributed plaquette in measure() and compare all three
    # components to Riker's independent check. Avoid a second CPU halo
    # exchange via mpi4py Sendrecv_replace inside the NERSC reader.
    glu, nersc_s = timed(comm, io.readNERSCGauge, fixed, checksum=True,
                         link_trace=True, plaquette=False)
    result = dict(riker_run=str(riker_run), stream=stream, cfg=cfg)
    result["original"] = measure(original, "MILC read", milc_s)
    result["glu"] = measure(glu, "GLU NERSC read", nersc_s)
    del glu
    _, ovr_s = timed(comm, original.fixingOVR, **OVR)
    result["ovr"] = measure(original, "QUDA OVR", ovr_s)
    if comm.rank == 0:
        write_json(Path("frontier.json"), result)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        # Abort before QUDA finalization can block waiting for a failed rank.
        traceback.print_exc()
        sys.stderr.flush()
        MPI.COMM_WORLD.Abort(1)
        raise
