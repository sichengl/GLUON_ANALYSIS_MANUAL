"""Independent NumPy checks for natural-order MILC and GLU full-matrix NERSC.

Read one time slice at a time. Accumulate in double precision on the stored
links, without reunitarizing, gauge fixing, Fourier preconditioning or HYP.
"""

import hashlib
from io import BytesIO
import math
import os
from pathlib import Path

import numpy as np

from setup_glu_50cfg_a09m310 import read_milc_header


def _nersc_header(f, expected_cfg, digest=None):
    def readline(limit):
        raw = f.readline(limit)
        if digest is not None:
            digest.update(raw)
        return raw

    if readline(128) != b"BEGIN_HEADER\n":
        raise ValueError("missing NERSC BEGIN_HEADER")
    header = {}
    while True:
        line = readline(4096)
        if not line.endswith(b"\n") or f.tell() > 65536:
            raise ValueError("unbounded or truncated NERSC header")
        if line == b"END_HEADER\n":
            break
        key, val = (s.strip() for s in line.decode("ascii").split("="))
        if not key or key in header:
            raise ValueError(f"invalid or duplicate NERSC key {key!r}")
        header[key] = val
    if header.get("DATATYPE") != "4D_SU3_GAUGE_3x3":
        raise ValueError("expected full 3x3 NERSC matrices")
    if any(header.get(f"BOUNDARY_{i}", "PERIODIC") != "PERIODIC" for i in range(1, 5)):
        raise ValueError("expected periodic gauge links")
    if expected_cfg is not None:
        cfg = int(expected_cfg)
        if header.get("ENSEMBLE_LABEL") != f"milca09m310_32c96_e_{cfg}":
            raise ValueError(f"NERSC ENSEMBLE_LABEL mismatch for cfg {cfg}")
        try:
            sequence = int(header["SEQUENCE_NUMBER"])
        except (KeyError, ValueError) as exc:
            raise ValueError("missing or invalid NERSC SEQUENCE_NUMBER") from exc
        if sequence != cfg:
            raise ValueError(f"NERSC SEQUENCE_NUMBER {sequence} does not match cfg {cfg}")
    try:
        dims = tuple(int(header[f"DIMENSION_{i}"]) for i in range(1, 5))
        order = {"IEEE64BIG": ">", "IEEE64LITTLE": "<"}[header["FLOATING_POINT"]]
        checksum = int(header["CHECKSUM"], 16)
        observables = {k: float(header[k]) for k in ("PLAQUETTE", "LINK_TRACE")}
    except (KeyError, ValueError) as exc:
        raise ValueError(f"invalid full double precision NERSC header ({exc})") from exc
    if not 0 <= checksum <= 0xffffffff:
        raise ValueError("NERSC CHECKSUM must be a 32-bit unsigned value")
    if not all(map(math.isfinite, observables.values())):
        raise ValueError("non-finite NERSC header observables")
    return dims, order, (checksum,), observables


def _check_size(f, shape, dims, complex_bytes):
    if shape != tuple(dims) or min(shape) <= 0:
        raise ValueError(f"gauge dimensions {shape} do not match {dims}")
    nbytes = f.tell() + math.prod(shape) * 4 * 9 * complex_bytes
    if os.fstat(f.fileno()).st_size != nbytes:
        raise ValueError(f"gauge file size mismatch, expected {nbytes} bytes")
    return nbytes


def quick_nersc(path, expected_cfg, dims=(32, 32, 32, 96)):
    """Validate header identity and length only. Checksum and plaquette are declarations."""
    with Path(path).open("rb") as f:
        shape, _, checksums, obs = _nersc_header(f, expected_cfg)
        nbytes = _check_size(f, shape, dims, 16)
    return dict(checksum=[f"{s:08x}" for s in checksums], nbytes=nbytes, plaq=obs["PLAQUETTE"])


def _milc_xor(words, start, period):
    # XOR words with the same rotation first. start counts all prior 32-bit words.
    end = len(words) - len(words) % period
    groups = np.bitwise_xor.reduce(words[:end].reshape(-1, period), axis=0, dtype=np.uint32)
    groups[:len(words) - end] ^= words[end:]
    shifts = (np.arange(period, dtype=np.uint32) + start % period) % period
    rotated = (groups << shifts) | (groups >> ((32 - shifts) % 32))
    return int(np.bitwise_xor.reduce(rotated))


def _theta(u):
    # u[mu,z,y,x,row,col]. Only spatial links contribute to the divergence.
    d = np.zeros_like(u[0])
    for mu in range(3):
        d = d + np.roll(u[mu], 1, axis=2 - mu) - u[mu]
    delta = d - d.conj().swapaxes(-1, -2)
    delta -= np.trace(delta, axis1=-2, axis2=-1)[..., None, None] * (np.eye(3) / 3)
    return float(np.sum(np.abs(delta) ** 2) / (3 * math.prod(d.shape[:3])))


def _plaquettes(u, following):
    # ReTr of the product of two paths from x to x+mu+nu, one reversed.
    # Each sum includes three planes, normalized after all time slices.
    sums = [0.0, 0.0]
    for mu in range(3):
        for nu in range(mu + 1, 4):
            a = u[mu] @ np.roll(u[nu], -1, axis=2 - mu)
            next_mu = following[mu] if nu == 3 else np.roll(u[mu], -1, axis=2 - nu)
            b = u[nu] @ next_mu
            sums[int(nu == 3)] += float(np.sum((a * b.conj()).real))
    return sums


def measure(path, kind, dims=(32, 32, 32, 96), *, expected_cfg=None):
    """Return JSON-ready diagnostics. dims is (x,y,z,t), plaq is total/spatial/temporal.

    unitarity_max is the maximum absolute entry of UU†−I over all links.
    det_max is the maximum absolute deviation of det(U) from 1.
    sha256 covers the complete original byte stream including the header.
    """
    if kind not in ("milc", "nersc"):
        raise ValueError(f"unknown gauge format {kind!r}")
    milc = kind == "milc"
    theta_t = []
    loops = np.zeros(2)
    traces = np.zeros(4)
    unit_max = det_max = 0.0
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        if milc:
            header = f.read(96)
            digest.update(header)
            shape, order, expected, observables = read_milc_header(BytesIO(header))
        else:
            shape, order, expected, observables = _nersc_header(f, expected_cfg, digest)
        x, y, z, nt = shape
        count = x * y * z * 4 * 9
        dtype = np.dtype(order + ("c8" if milc else "c16"))
        nbytes = _check_size(f, shape, dims, dtype.itemsize)
        sums = [0] * len(expected)

        def read_slice(t):
            raw = np.fromfile(f, dtype=dtype, count=count)
            if raw.size != count or not np.isfinite(raw).all():
                raise ValueError(f"short read or non-finite links at t={t}")
            digest.update(raw)  # Hash the on-disk representation before changing precision or endian.
            words = raw.view(order + "u4")
            if milc:
                for i, period in enumerate((29, 31)):
                    sums[i] ^= _milc_xor(words, t * words.size, period)
            else:
                sums[0] = (sums[0] + int(words.sum(dtype=np.uint64))) & 0xffffffff
            field = raw.astype(np.complex128, copy=False).reshape(z, y, x, 4, 3, 3)
            return np.moveaxis(field, 3, 0)

        # Keep the first slice for the periodic temporal plaquettes.
        first = u = read_slice(0)
        for t in range(nt):
            following = read_slice(t + 1) if t + 1 < nt else first
            theta_t.append(_theta(u))
            loops += _plaquettes(u, following)
            for mu, link in enumerate(u):
                traces[mu] += np.trace(link, axis1=-2, axis2=-1).real.sum()
                diff = link @ link.conj().swapaxes(-1, -2) - np.eye(3)
                unit_max = max(unit_max, float(np.abs(diff).max()))
                det_max = max(det_max, float(np.abs(np.linalg.det(link) - 1).max()))
            u = following
    if tuple(sums) != expected:
        raise ValueError(f"{kind} checksum mismatch, computed {sums}, expected {expected}")

    volume = math.prod(shape)
    spatial, temporal = (loops / (9 * volume)).tolist()
    plaq = [(spatial + temporal) / 2, spatial, temporal]
    traces /= 3 * volume
    link_trace = float(traces.mean())
    if not np.isfinite(theta_t + plaq + traces.tolist() + [unit_max, det_max]).all():
        raise ValueError("non-finite gauge diagnostics")
    for key, value in (("PLAQUETTE", plaq[0]), ("LINK_TRACE", link_trace)):
        if not milc and not math.isclose(observables[key], value, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(f"NERSC {key} mismatch, computed {value}, header {observables[key]}")
    return dict(
        kind=kind, dims=list(shape), nbytes=nbytes, precision_bits=32 if milc else 64,
        sha256=digest.hexdigest(),
        endian="little" if order == "<" else "big", checksum=[f"{s:08x}" for s in sums],
        theta_mean=math.fsum(theta_t) / nt, theta_max=max(theta_t), theta_t=theta_t,
        plaq=plaq, spatial_link=float(traces[:3].mean()), link_trace=link_trace,
        unitarity_max=unit_max, det_max=det_max,
    )
