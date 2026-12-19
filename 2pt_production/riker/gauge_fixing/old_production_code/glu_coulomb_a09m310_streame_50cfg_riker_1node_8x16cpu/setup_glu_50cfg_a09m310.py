"""Pin the 50 requested input headers and the Riker Home executable before submission."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import struct
import subprocess
import sys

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
BIN = Path.home() / "software/GLU/riker/ready/bin"
FIRST_SUMS = ["fb82ed17", "e4dc8b96"]  # stream e, cfg 204, verified in Riker job 239951


def milc_path(stream, cfg):
    if stream != STREAM or type(cfg) is not int or cfg not in CFGS:
        raise ValueError("Expected stream e and an actual gauge number 204, 210, ..., 498")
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
                shape, _, checks, _ = read_milc_header(f)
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
    return size, [f"{x:08x}" for x in checks]


def make_input(binary, stream, cfg, accuracy, dims=DIMS):
    """Keep every tag required by the upstream parser, including unused sections."""
    milc_path(stream, cfg)
    if accuracy != ACCURACY:
        raise ValueError("This run requires GLU ACCURACY = 14")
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


def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4*1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_glu(directory):
    """Read only the two previously installed files named by the known Home manifest."""
    digest = {}
    for line in (directory/"GLU.sha256").read_text().splitlines():
        checksum, key = line.split()
        if key not in ("GLU", "glu_config.h") or key in digest or file_sha(directory/key) != checksum:
            raise ValueError(f"Invalid Home SHA256 entry for {key}")
        digest[key] = checksum
    if len(digest) != 2 or not os.access(directory/"GLU", os.X_OK):
        raise ValueError(f"Missing or non-executable GLU under {directory}")
    config = (directory/"glu_config.h").read_text()
    defines = set(re.findall(r"^#define\s+(\w+)", config, re.M))
    if not {"HAVE_FFTW3_H", "HAVE_OMP_H"} <= defines or (
            {"SINGLE_PREC", "GLU_GFIX_SD", "OVERRELAXED_GF", "OUT_SINGLE"} & defines):
        raise ValueError("Expected the installed double precision OpenMP/FFTW FACG build")
    return digest


def collect_inputs():
    entries, errors = [], []
    seen = {}
    for n in CFGS:
        p = milc_path(STREAM, n)
        try:
            size, sums = preflight_milc(p, DIMS)
            resolved = str(p.resolve(strict=True))
            if resolved in seen:
                raise ValueError(f"same physical path as cfg {seen[resolved]}")
            if n == 204 and sums != FIRST_SUMS:
                raise ValueError(f"e.204 header checksum {sums} differs from Riker 239951")
            entries.append(dict(cfg=n, milc=str(p), resolved=resolved, nbytes=size, checksum=sums))
            seen[resolved] = n
        except (OSError, ValueError, RuntimeError) as exc:
            errors.append(f"e.{n}: {exc}")
    if errors:
        raise ValueError("Input preflight failed:\n" + "\n".join(errors))
    return entries


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def snapshot():
    data = dict(ensemble=ENSEMBLE, stream=STREAM, dims=list(DIMS), threads=THREADS,
                workers=WORKERS, accuracy=ACCURACY, max_iters=MAX_ITERS, alpha=ALPHA,
                program=verify_glu(BIN), inputs=collect_inputs())
    return dict(data, fingerprint=fingerprint(data))


def read_plan(run):
    plan = json.loads((run/"plan.json").read_text())
    data = plan["snapshot"]
    body = {k:v for k,v in data.items() if k != "fingerprint"}
    if (data["fingerprint"] != fingerprint(body) or [x["cfg"] for x in data["inputs"]] != list(CFGS)
            or data["ensemble"] != ENSEMBLE or data["stream"] != STREAM or data["dims"] != list(DIMS)
            or (data["workers"], data["threads"], data["accuracy"], data["alpha"], data["max_iters"])
            != (WORKERS, THREADS, ACCURACY, ALPHA, MAX_ITERS)):
        raise ValueError(f"Inconsistent plan at {run}")
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "pin", "stage", "root", "card"))
    parser.add_argument("--cfg", type=int, default=204, help="print the GLU input for this gauge with card")
    parser.add_argument("--previous", type=int)
    parser.add_argument("--pin")
    args = parser.parse_args()
    if args.action == "root":
        print(ROOT)
        return
    if args.action == "card":
        verify_glu(BIN)
        print(make_input(BIN/"GLU", STREAM, args.cfg, ACCURACY), end="")
        return
    snap = snapshot()
    pin = snap["fingerprint"]
    if args.previous:
        prior = ROOT / "runs" / str(args.previous)
        if read_plan(prior)["snapshot"]["fingerprint"] != pin:
            raise ValueError("Prior run used different inputs, binary or parameters")
    if args.action == "pin":
        print(pin)
        return
    if args.action == "stage":
        if pin != args.pin or verify_glu(Path.cwd()) != snap["program"]:
            raise ValueError("Inputs or GLU changed between submission and launch")
        write_json(Path("plan.json"), dict(snapshot=snap, job=os.environ["SLURM_JOB_ID"], previous=args.previous or None))
    print(f"HEADERS OK | {ENSEMBLE} e | {len(CFGS)} cfgs, {CFGS[0]}..{CFGS[-1]} step 6")
    print(f"GLU {BIN}/GLU | SHA256 {snap['program']['GLU']}")
    print(f"Plan {pin} | root {ROOT}")
    print("50 full NERSC fields need 84.375 GiB plus headers. Check Orion quota before submission.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(str(exc))
