"""Shared a09 inputs. No GLU, NumPy, MPI or GPU imports at submission time."""
import json
import os
from pathlib import Path
import re
import stat
import struct
import subprocess

NAME = "glu_coulomb_a09m310_streame_50cfg_riker_1node_8x16cpu"
ROOT = Path("/lustre/orion/lgt132/scratch") / os.environ["USER"] / "gauge_fixing" / NAME
GAUGES = Path("/lustre/orion/lgt132/world-shared/DATA/MILC/a09m310/gauge")
ENSEMBLE = "milca09m310_32c96"
DIMS = (32, 32, 32, 96)
GLU_COMMIT = "c159bbfd92f1d7f42e0c70b3c283b98ace43d12d"
MAX_ITERS = 10000
ALPHA = 0.08
STREAM = "e"
CFGS = tuple(range(204, 499, 6))
THREADS = 16
WORKERS = 8
ACCURACY = 14
TIMEOUT = 600
TARGET = 1e-12
PLAQ_TOL = 1e-7


def milc_path(stream, cfg):
    if stream not in ("d", "e") or type(cfg) is not int or cfg not in range(204, 4999, 6):
        raise ValueError("Expected stream d/e and a gauge number 204, 210, ..., 4998 (not an array index)")
    return GAUGES / f"l3296f211b630m0074m037m440{stream}.{cfg}"


def read_milc_header(f):
    """Parse the 96-byte header in the login preflight and the full CPU check."""
    raw = f.read(96)
    if len(raw) != 96:
        raise ValueError(f"truncated MILC header ({len(raw)} of 96 bytes)")
    for order in ("<", ">"):
        magic, x, y, z, t, layout, sum29, sum31 = struct.unpack(order + "5I64x3I", raw)
        if magic == 20103:
            if layout != 0:
                raise ValueError(f"MILC data must use natural site order, got {layout}")
            return (x, y, z, t), order, (sum29, sum31), {}
    raise ValueError(f"expected single precision MILC magic 20103, got header {raw[:4].hex()}")


def preflight_milc(path, dims=DIMS):
    """Follow Orion gauge links and check the actual file without reading the payload."""
    path = Path(path)
    try:
        if not stat.S_ISREG(path.stat().st_mode):
            raise ValueError(f"Not a regular MILC file: {path}")
        with path.open("rb") as f:
            size = os.fstat(f.fileno()).st_size
            try:
                shape, _, _, _ = read_milc_header(f)
            except ValueError as exc:
                raise ValueError(f"{path}: {exc}") from exc
    except FileNotFoundError as exc:
        if path.is_symlink():
            raise ValueError(f"Broken MILC symlink: {path} -> {os.readlink(path)}") from exc
        raise ValueError(f"Missing MILC file: {path}") from exc
    except PermissionError as exc:
        raise ValueError(f"Permission denied reading MILC file: {path}") from exc
    if shape != tuple(dims):
        raise ValueError(f"MILC dimensions {shape}, expected {tuple(dims)}: {path}")
    x, y, z, t = shape
    expected = 96 + x*y*z*t*4*18*4
    if size != expected:
        raise ValueError(f"MILC size mismatch: {size} bytes, expected {expected}: {path}")
    return size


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
