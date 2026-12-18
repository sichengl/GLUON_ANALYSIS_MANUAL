"""MILC and NERSC checksums plus independent checks of the unsmeared links."""
import struct
from itertools import combinations
import numpy as np
from setup_glu_simple import DIMS, THETA_TOL, PLAQ_TOL

def require(ok, message):
    if not ok:
        raise ValueError(message)

def milc_header(path):
    with path.open("rb") as f:
        raw = f.read(96)
    for order in ("<", ">"):
        magic, x, y, z, t, layout, a, b = struct.unpack(order+"5I64x3I", raw)
        if magic == 20103 and layout == 0 and (x,y,z,t) == DIMS:
            require(path.stat().st_size == 96 + 288*np.prod(DIMS), f"Wrong MILC size: {path}")
            return order, (a,b)
    raise ValueError(f"Invalid MILC header: {path}")

def milc_sum(words, period):
    # XOR words with the same rotation, then rotate once per group.
    end = words.size - words.size % period
    group = np.bitwise_xor.reduce(words[:end].reshape(-1,period), axis=0, dtype=np.uint32)
    group[:words.size-end] ^= words[end:]
    k = np.arange(period, dtype=np.uint32)
    return int(np.bitwise_xor.reduce((group << k) | (group >> ((32-k) % 32))))

def links(path, cfg=None):
    shape = (*DIMS[::-1], 4, 3, 3)  # t,z,y,x,mu,row,col
    if cfg is None:
        order, expected = milc_header(path)
        data = np.memmap(path, order+"c8", "r", offset=96, shape=shape)
        words = data.view(order+"u4").ravel()
        require(tuple(milc_sum(words,k) for k in (29,31)) == expected, "MILC checksum")
        return data, expected
    with path.open("rb") as f:
        require(f.readline(128) == b"BEGIN_HEADER\n", "NERSC header")
        h = {}
        while (line := f.readline(2048)) != b"END_HEADER\n":
            require(line and f.tell() < 65536, "Truncated NERSC header")
            key, val = line.decode("ascii").split("=", 1)
            h[key.strip()] = val.strip()
        offset = f.tell()
    require(h["DATATYPE"] == "4D_SU3_GAUGE_3x3" and int(h["SEQUENCE_NUMBER"]) == cfg
            and h["ENSEMBLE_LABEL"] == f"milca09m310_32c96_e_{cfg}", "Wrong NERSC field")
    require(tuple(int(h[f"DIMENSION_{i}"]) for i in range(1,5)) == DIMS
            and path.stat().st_size == offset + 576*np.prod(DIMS), "Wrong NERSC size")
    order = {"IEEE64BIG":">", "IEEE64LITTLE":"<"}[h["FLOATING_POINT"]]
    data = np.memmap(path, order+"c16", "r", offset=offset, shape=shape)
    require(int(data.view(order+"u4").sum(dtype=np.uint64)) % 2**32 == int(h["CHECKSUM"],16), "NERSC checksum")
    return data, h

def measure(data, tol):
    loops = np.zeros(2)  # spatial and temporal planes
    theta, unit, eye = [], 0., np.eye(3)
    for t, slab in enumerate(data):
        u = np.moveaxis(np.asarray(slab, dtype=np.complex128), 3, 0)
        require(np.isfinite(u).all(), f"Nonfinite links at t={t}")
        unit = max(unit, abs(u @ u.conj().swapaxes(-1,-2) - eye).max(), abs(np.linalg.det(u)-1).max())
        require(unit <= tol, f"SU(3) defect {unit} at t={t}")
        d = sum(np.roll(u[i],1,axis=2-i) - u[i] for i in range(3))
        a = d - d.conj().swapaxes(-1,-2)
        a -= np.trace(a,axis1=-2,axis2=-1)[...,None,None] * (eye/3)
        theta.append(float((abs(a)**2).sum() / (3*np.prod(DIMS[:3]))))
        for i,j in combinations(range(4), 2):
            forward = u[i] @ np.roll(u[j],-1,axis=2-i)
            shifted = data[(t+1)%len(data),...,i,:,:] if j == 3 else np.roll(u[i],-1,axis=2-j)
            loops[int(j == 3)] += np.vdot(forward, u[j] @ shifted).real
    return loops/(9*np.prod(DIMS)), theta, float(unit)

def compare(raw_plaq, path, cfg):
    data, h = links(path, cfg)
    plaq, theta, unit = measure(data, 1e-10)
    change = float(max(abs(plaq-raw_plaq)))
    require(change <= PLAQ_TOL and abs(plaq.mean()-float(h["PLAQUETTE"])) < 1e-10, "Plaquette mismatch")
    require(np.mean(theta) <= THETA_TOL, f"Mean theta {np.mean(theta):.3e}")
    return dict(theta_mean=float(np.mean(theta)), theta_max=max(theta), theta_t=theta,
                plaquette=plaq.tolist(), plaq_delta=change, su3_max=unit, checksum=h["CHECKSUM"])
