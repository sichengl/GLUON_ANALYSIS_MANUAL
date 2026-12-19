"""Riker a09m310, streams d and e. The last configuration number is inclusive."""
import os
from pathlib import Path

GLU = Path.home() / "software/GLU/riker/ready/bin/GLU"
GAUGES = Path("/lustre/orion/lgt132/world-shared/DATA/MILC/a09m310/gauge")
ENSEMBLE = "milca09m310_32c96"
STREAM = os.getenv("GLU_STREAM", "e")
if STREAM not in ("d", "e"):
    raise ValueError("GLU_STREAM must be d or e")
ROOT = Path("/lustre/orion/lgt132/scratch") / os.environ["USER"] / "gauge_fixing_production" / ENSEMBLE / f"stream_{STREAM}"
DIMS = (32, 32, 32, 96)
THREADS = 16
FIRST, LAST = int(os.getenv("GLU_FIRST", "204")), int(os.getenv("GLU_LAST", "498"))
if not (204 <= FIRST <= LAST <= 4998 and FIRST % 6 == LAST % 6 == 0):
    raise ValueError(f"Use actual stream {STREAM} gauge numbers 204, 210, ..., 4998")
CFGS = range(FIRST, LAST + 1, 6)
ACCURACY, MAX_ITERS, GF_TUNE = 14, 10000, 0.08
THETA_TOL, PLAQ_TOL = 1e-12, 1e-7

def original(n):
    return GAUGES / f"l3296f211b630m0074m037m440{STREAM}.{n}"

def label(n):
    return f"{ENSEMBLE}_{STREAM}_{n}"

def card(template, n):
    fields = dict(MODE="GAUGE_FIXING", HEADER="MILC", CONFNO=n, SEED=n, RANDOM_TRANSFORM="NO",
                  GFTYPE="COULOMB", ACCURACY=ACCURACY, MAX_ITERS=MAX_ITERS, GF_TUNE=GF_TUNE,
                  CONFIG_INFO=label(n), STORAGE="NERSC_NCxNC")
    fields.update({f"DIM_{i}": size for i, size in enumerate(DIMS)})
    return "".join(f"{k} = {fields.get(k, v)}\n" for k, v in template.items())
