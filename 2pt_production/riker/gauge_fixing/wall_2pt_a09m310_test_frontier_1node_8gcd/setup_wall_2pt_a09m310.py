"""Header-only preflight for a09m310 e.204 and the validated Riker 64-core output."""
import json
import os
from pathlib import Path
import struct
import sys

NAME = "wall_2pt_a09m310_test_frontier_1node_8gcd"
SCRATCH = Path("/lustre/orion/lgt132/scratch") / os.environ["USER"]
ROOT = SCRATCH / "gauge_fixing" / NAME
RROOT = (SCRATCH / "gauge_fixing" / "glu_coulomb_a09m310_test_riker_1node_32cpu_frontier_1node_8gcd"
         / "riker" / "239951")
RIKER = RROOT / "cpu64" / "trial1"
MILC = Path("/lustre/orion/lgt132/world-shared/DATA/MILC/a09m310/gauge/l3296f211b630m0074m037m440e.204")
FIXED = RIKER / "fixed.nersc"
SEED = SCRATCH / "GLUON_ANALYSIS_MANUAL" / "2pt_production/.cache/quda_final_8gcd/tunecache.tsv"
DIMS = (32, 32, 32, 96)
GRID = (1, 1, 1, 8)
ENSEMBLE = "milca09m310_32c96"
SUMS = ["fb82ed17", "e4dc8b96"]
TSRC = 0
MASS, CSW, TOL, MAXITER = -0.05138, 1.04243, 1e-8, 1000
MRHS = 12
BLOCKS = [[4, 4, 4, 4], [2, 2, 2, 2]]
HYP = (1, 0.75, 0.6, 0.3, -1, True, True)
OVR = dict(gauge_dir=3, Nsteps=80000, verbose_interval=500, relax_boost=1.7,
           tolerance=1e-12, reunit_interval=10, stopWtheta=1)
CASES = ("raw", "glu", "ovr")
CHANNELS = ("pion_wl", "pion_ww", "proton_wl", "pion_point")
PARAMS = dict(ensemble=ENSEMBLE, stream="e", cfg=204, lattice=list(DIMS), grid=list(GRID),
              t_src=TSRC, point=[0, 0, 0, TSRC], p=[0, 0, 0], t_boundary=-1, mass=MASS, csw=CSW,
              tol=TOL, maxiter=MAXITER, mrhs=MRHS, blocks=BLOCKS, hyp=list(HYP), ovr=OVR,
              riker_job="239951", riker_trial="cpu64/trial1", milc_checksum=SUMS)


def check_inputs():
    """Do not read gigabytes on a login node. The MPI readers check the full payloads."""
    r = json.loads((RIKER/"riker.json").read_text())
    plan = json.loads((RROOT/"scaling.json").read_text())
    if (plan["status"] != "PASS" or r["status"] != "PASS" or not (RIKER/"step.ok").is_file()
            or r["ensemble"] != ENSEMBLE or r["stream"] != "e" or r["cfg"] != 204
            or tuple(r["dims"]) != DIMS or r["threads"] != 64 or r["accuracy"] != 14
            or r["original"]["checksum"] != SUMS or Path(r["milc"]) != MILC
            or Path(r["fixed"]) != FIXED or not r["target_met"]):
        raise ValueError("Unexpected Riker job, gauge identity, or validation status")
    with MILC.open("rb") as src:
        header = src.read(96)
        if len(header) != 96 or os.fstat(src.fileno()).st_size != 96 + 32**3*96*4*18*4:
            raise ValueError(f"Unexpected MILC length: {MILC}")
        for endian in ("<", ">"):
            magic, x, y, z, t, layout, a, b = struct.unpack(endian+"5I64x3I", header)
            if magic == 20103 and layout == 0 and (x, y, z, t) == DIMS and [f"{a:08x}", f"{b:08x}"] == SUMS:
                break
        else:
            raise ValueError("MILC dimensions, ordering or checksum header differs from Riker")
    with FIXED.open("rb") as src:
        if src.readline(128) != b"BEGIN_HEADER\n":
            raise ValueError("Unexpected NERSC header")
        h = {}
        for _ in range(100):
            line = src.readline(2048)
            if line == b"END_HEADER\n":
                break
            key, val = line.decode("ascii").split("=", 1)
            h[key.strip()] = val.strip()
        else:
            raise ValueError("Missing END_HEADER")
        if (tuple(int(h[f"DIMENSION_{i}"]) for i in range(1,5)) != DIMS
                or h["DATATYPE"] != "4D_SU3_GAUGE_3x3"
                or h["FLOATING_POINT"] not in ("IEEE64BIG", "IEEE64LITTLE")
                or [f"{int(h['CHECKSUM'],16):08x}"] != r["checksum"]
                or not (os.fstat(src.fileno()).st_size == r["nbytes"] == src.tell()+32**3*96*4*18*8)):
            raise ValueError("NERSC dimensions, format, size or checksum header differs from Riker")
    return r


if __name__ == "__main__":
    if sys.argv[1:] == ["--root"]:
        print(ROOT)
    elif sys.argv[1:] == ["--seed"]:
        print(SEED)
    else:
        record = check_inputs()
        print(f"INPUT HEADERS OK | {ENSEMBLE} stream e cfg 204 | Riker 239951 cpu64/trial1")
        print(f"MILC {MILC}\nNERSC {FIXED}\nOutput root {ROOT}")
        print("Private tuning cache will be seeded" if SEED.is_file() else "No seed found. Allow for QUDA tuning.")
