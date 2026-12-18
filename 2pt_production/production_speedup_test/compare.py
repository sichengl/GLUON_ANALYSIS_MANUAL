"""Compare two independently written cfg directories from the same production setup.

By default compare the bytes of the numerical values, including signed zero.
--rtol R permits max|B-A| <= R * max|A| separately for each pt2 dataset.
Even then, reject a change as large as the reference peak of an entire tsep
trace (all other indices fixed), so erasing or reversing a weak trace fails.
Metadata are always exact. HDF5 storage layout is immaterial.
"""
import argparse
import math
import re
import sys
from pathlib import Path

import h5py
import numpy as np


NQ = dict(forward=1, sym_0xi=8, sym_non0xi=18, asy_0xi=8, asy_non0xi=36,
          plain=1, Equal_energy_perp_q=4)
TIMES = ("pt2_forward", "pt2_backward")
AXES = ["smear_sink", "smear_source", "gamma_sink", "gamma_source"]
ATTRS = set("""kinematic_case frame dim_spec gamma_list smear_names smear_list smear_list_note
               spatial_sources smearing gauge_fixing momentum_convention momentum_transfer
               src_phase_sign boost_direction boost_direction_note gauge_file measurements
               x_src_list y_src_list z_src_list t_src_list time_index dim_time propagator""".split())
NAME = re.compile(r"(pion|proton)_(a0[469]m310_.+_direction_([xyz]))_GEVP_sepq_"
                  r"(\w+)_phyp_fb_tsep(\d+)_cfg(\d+)\.h5")
LEGACY = ("a09m310_streame_delta_", "a09m310_streamd_frontier_", "a09m310_streame_frontier_")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def inventory(folder):
    files = {}
    run = None
    require(folder.is_dir(), f"missing directory {folder}")
    require(not any(folder.glob("*.h5.tmp")), f"unfinished HDF5 in {folder}")
    for path in folder.glob("*.h5"):
        m = NAME.fullmatch(path.name)
        require(m and path.is_file(), f"unexpected file {path}")
        particle, tag, direction, case, nt, cfg = m.groups()
        spec = tag, direction, int(nt), int(cfg)
        require(run is None or run == spec, f"mixed runs in {folder}")
        require((particle, case) not in files, f"duplicate file for {particle} {case}")
        run = spec
        files[particle, case] = path
    require(files, f"no production files in {folder}")
    cases = set(NQ)
    if direction == "x" and tag.startswith(LEGACY):
        cases.remove("Equal_energy_perp_q")
    expected = {(p, c) for p in ("pion", "proton") for c in cases}
    require(files.keys() == expected, f"{folder} missing or extra {files.keys() ^ expected}")
    return run, files


def exact(a, b, label):
    x, y = np.asarray(a), np.asarray(b)
    require(x.shape == y.shape and x.dtype == y.dtype, f"{label} shape/dtype mismatch")
    if x.dtype.kind in "fc":
        require(np.isfinite(x).all() and np.isfinite(y).all(), f"{label} nonfinite")
    same = np.array_equal(x, y) if x.dtype.hasobject else x.tobytes() == y.tobytes()
    require(same, f"{label} differs")


def attributes(a, b):
    require(set(a.attrs) == set(b.attrs), f"{a.name} attribute keys differ")
    for k in a.attrs:
        label = f"{a.name}@{k}"
        x, y = a.attrs.get_id(k), b.attrs.get_id(k)
        require(x.get_type() == y.get_type(), f"{label} attribute types differ")
        exact(a.attrs[k], b.attrs[k], label)


def check_axes(ds, particle, case, run):
    tag, direction, nt, cfg = run
    attr = ds.attrs
    proton = particle == "proton"
    required = ATTRS | ({"diquark", "how_to_project"} if proton else {"time_reflection"})
    require(required <= set(attr), f"{ds.name} missing attributes {required - set(attr)}")
    axes = AXES + (["dirac_sink", "dirac_source"] if proton else [])
    axes += ["t_src_list", "q_list", "momentum_list" if case == "plain" else "pz", "tsep"]
    lt = {"a04m310": 192, "a06m310": 144, "a09m310": 96}[tag.split("_")[0]]
    require(0 < nt <= lt, f"{ds.name} invalid tsep")
    for axis in "xyzt":
        sources = np.asarray(attr[f"{axis}_src_list"])
        require(sources.ndim == 1 and sources.size and sources.dtype.kind in "iu",
                f"{ds.name} invalid {axis}_src_list")
    sign = 1 if ds.name == "/pt2_forward" else -1
    for k, expected in {
        "kinematic_case": case, "boost_direction": direction, "measurements": [cfg],
        "src_phase_sign": -1, "dim_spec": axes, "dim_time": sign * np.arange(nt) % lt,
        "gamma_list": ["G5", "G5G4", f"G{'xyz'.index(direction)+1}G5"],
        "smear_list": ds.file["smear_list"][...],
    }.items():
        require(np.array_equal(attr[k], expected), f"{ds.name} invalid {k}")
    shape = (2, 2, 3, 3) + ((4, 4) if proton else ())
    shape += (len(attr["t_src_list"]), NQ[case], 99 if case == "plain" else 7, nt)
    require(ds.shape == shape and ds.size and ds.dtype == "<c16", f"{ds.name} invalid shape/dtype")


def compare_values(a, b, rtol):
    # Read contiguous blocks of at most 8 MiB per side, always including whole time traces.
    n = 0
    while math.prod(a.shape[n:]) > 524288:
        n += 1
    peak = error = 0.0
    identical = True
    lost = 0
    for index in np.ndindex(a.shape[:n]):
        x, y = a[index], b[index]
        require(np.isfinite(x).all() and np.isfinite(y).all(), f"{a.name} nonfinite near {index}")
        identical &= np.array_equal(x.view(np.uint8), y.view(np.uint8))
        scale = np.abs(x).max(axis=-1)
        delta = np.abs(y - x).max(axis=-1)
        peak = max(peak, scale.max())
        error = max(error, delta.max())
        lost += np.count_nonzero((delta > 0) & (delta >= scale))
    require(0 < peak < np.inf, f"{a.name} zero or invalid reference peak")
    ok = identical if rtol is None else error <= rtol * peak and not lost
    print(f"{a.name} max_abs={error:.6g} rel_peak={error/peak:.6g} "
          f"bitwise={identical} traces_at_or_above_peak={lost} {'PASS' if ok else 'FAIL'}")
    return ok


def compare(ref, test, rtol=None):
    require(rtol is None or 0 <= rtol < 1, "--rtol must be finite and in [0,1)")
    run, left = inventory(ref)
    other, right = inventory(test)
    require(run == other, "run tag, direction, tsep or cfg differs")
    passed = True
    for (particle, case), path in sorted(left.items()):
        candidate = right[particle, case]
        require(path.name == candidate.name and not path.samefile(candidate),
                f"expected distinct files with the same name for {path.name}")
        print(path.name)
        with h5py.File(path, "r") as a, h5py.File(candidate, "r") as b:
            shapes = dict(q_list=(NQ[case], 3), pz_list=(7,), smear_list=(2, 3), k_list=(2, 3),
                          momentum_list=(99, 3) if case == "plain" else (NQ[case], 7, 3))
            if particle == "proton":
                shapes.update(parity_p=(4, 4), parity_m=(4, 4))
            require(set(a) == set(b) == set(shapes) | set(TIMES), "dataset keys differ or incomplete")
            attributes(a, b)
            for key in a:
                x, y = a[key], b[key]
                require(isinstance(x, h5py.Dataset) and isinstance(y, h5py.Dataset)
                        and x.shape == y.shape and x.dtype == y.dtype, f"{key} shape/dtype mismatch")
                attributes(x, y)
                if key in TIMES:
                    check_axes(x, particle, case, run)
                    passed &= compare_values(x, y, rtol)
                else:
                    require(x.shape == shapes[key], f"{key} invalid shape")
                    exact(x[...], y[...], key)
    print(f"{'PASS' if passed else 'FAIL'} {len(left)} file pairs, {2*len(left)} correlator pairs")
    return passed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--rtol", type=float, help="explicit peak-relative limit, default bitwise")
    args = parser.parse_args(argv)
    try:
        return 0 if compare(args.reference, args.candidate, args.rtol) else 1
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as e:
        print(f"FAIL {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
