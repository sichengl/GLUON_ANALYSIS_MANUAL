"""Shared a09 inputs. No GLU, NumPy, MPI or GPU imports at submission time."""
import json
import os
from pathlib import Path
import re
import subprocess

NAME = "glu_coulomb_a09m310_test_riker_1node_32cpu_frontier_1node_8gcd"
ROOT = Path("/lustre/orion/lgt132/scratch") / os.environ["USER"] / "gauge_fixing" / NAME
GAUGES = Path("/lustre/orion/lgt132/world-shared/DATA/MILC/a09m310/gauge")
ENSEMBLE = "milca09m310_32c96"
DIMS = (32, 32, 32, 96)
GLU_COMMIT = "c159bbfd92f1d7f42e0c70b3c283b98ace43d12d"
MAX_ITERS = 10000
ALPHA = 0.08
PRODUCTION_CUT = 2e-6
TARGET = 1e-12
PLAQ_TOL = 1e-7


def milc_path(stream, cfg):
    if stream not in ("d", "e") or type(cfg) is not int or cfg not in range(204, 4999, 6):
        raise ValueError("Expected stream d/e and a gauge number 204, 210, ..., 4998 (not an array index)")
    return GAUGES / f"l3296f211b630m0074m037m440{stream}.{cfg}"


def make_input(binary, stream, cfg, accuracy, dims=DIMS):
    """Keep every tag required by the upstream parser, including unused sections."""
    milc_path(stream, cfg)
    if accuracy not in (12, 14):
        raise ValueError("GLU ACCURACY must be 12 or 14 (an exponent)")
    data = subprocess.check_output([str(binary), "--autoin=COULOMB"], text=True)
    replacements = dict(MODE="GAUGE_FIXING", HEADER="MILC", CONFNO=cfg,
                        RANDOM_TRANSFORM="NO", SEED=cfg, GFTYPE="COULOMB",
                        GF_TUNE=ALPHA, ACCURACY=accuracy, MAX_ITERS=MAX_ITERS,
                        CONFIG_INFO=f"{ENSEMBLE}_{stream}_{cfg}", STORAGE="NERSC_NCxNC")
    replacements.update({f"DIM_{axis}": n for axis, n in enumerate(dims)})
    for name, value in replacements.items():
        data, count = re.subn(rf"(?m)^[ \t]*{name}[ \t]*=[^\n]*$", f"{name} = {value}", data)
        if count != 1:
            raise ValueError(f"GLU template has {count} entries for {name}")
    return data


def write_json(path, record):
    temp = path.with_suffix(path.suffix + ".partial")
    temp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temp.replace(path)
