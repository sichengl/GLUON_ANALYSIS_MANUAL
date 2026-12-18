"""Small real HDF5 fixtures for compare.py. No GPU or PyQUDA required."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import shutil
import tempfile
import unittest

import h5py
import numpy as np

import compare


def fixture(folder, legacy=False):
    direction, lt = ("x", 96) if legacy else ("y", 144)
    tag = "a09m310_streame_delta_test" if legacy else "a06m310_streama_delta_test"
    folder.mkdir()
    for case, nq in compare.NQ.items():
        if legacy and case == "Equal_energy_perp_q":
            continue
        plain = case == "plain"
        for particle in ("pion", "proton"):
            name = f"{particle}_{tag}_direction_{direction}_GEVP_sepq_{case}_phyp_fb_tsep3_cfg1002.h5"
            with h5py.File(folder / name, "w") as f:
                f.attrs["label"] = "fixture"
                f["q_list"] = np.zeros((nq, 3), dtype=int)
                f["pz_list"] = np.arange(7)
                f["momentum_list"] = np.zeros((99, 3) if plain else (nq, 7, 3), dtype=int)
                f["smear_list"] = np.array([[6.75, 3.375, .8], [2.25, 2.25, 0.]])
                f["k_list"] = np.zeros((2, 3))
                axes = ["smear_sink", "smear_source", "gamma_sink", "gamma_source"]
                shape = (2, 2, 3, 3)
                if particle == "proton":
                    f["parity_p"] = f["parity_m"] = np.eye(4, dtype=complex)
                    shape += (4, 4)
                    axes += ["dirac_sink", "dirac_source"]
                axes += ["t_src_list", "q_list", "momentum_list" if plain else "pz", "tsep"]
                shape += (1, nq, 99 if plain else 7, 3)
                for name, sign in (("pt2_forward", 1), ("pt2_backward", -1)):
                    d = f.create_dataset(name, shape, dtype="<c16", fillvalue=1+0j)
                    attrs = dict.fromkeys(compare.ATTRS, "fixture")
                    attrs.update(kinematic_case=case, dim_spec=axes, src_phase_sign=-1,
                                 boost_direction=direction, measurements=[1002], t_src_list=[4],
                                 x_src_list=[0], y_src_list=[3], z_src_list=[6],
                                 dim_time=sign*np.arange(3) % lt, smear_list=f["smear_list"][...],
                                 gamma_list=["G5", "G5G4", "G1G5" if legacy else "G2G5"])
                    if particle == "proton":
                        attrs.update(diquark="C", how_to_project="test")
                    else:
                        attrs.update(time_reflection="test")
                    d.attrs.update(attrs)


class CompareTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.a, self.b = Path(temp.name)/"ref", Path(temp.name)/"candidate"

    def pair(self, legacy=False):
        fixture(self.a, legacy)
        shutil.copytree(self.a, self.b)
        return next(self.b.glob("pion_*_sepq_forward_*"))

    def check(self, code, *args):
        out = StringIO()
        with redirect_stdout(out), redirect_stderr(out):
            actual = compare.main([str(self.a), str(self.b), *args])
        self.assertEqual(actual, code, out.getvalue())
        return out.getvalue()

    def test_legacy_and_signed_zero(self):
        path = self.pair(legacy=True)
        self.assertIn("24 correlator pairs", self.check(0))
        with h5py.File(path, "r+") as f:
            f["pt2_backward"][(0,)*8] = complex(1, -0.)
        self.assertIn("bitwise=False", self.check(1))

    def test_dataset_tolerance_and_lost_weak_trace(self):
        path = self.pair()
        self.assertIn("28 correlator pairs", self.check(0))
        with h5py.File(path, "r+") as f:
            f["pt2_forward"][(0,)*8] = 1 + 1.e-10j
        self.check(1)
        self.check(0, "--rtol", "2e-10")
        self.check(1, "--rtol", "5e-11")
        with h5py.File(self.a/path.name, "r+") as f, h5py.File(path, "r+") as g:
            f["pt2_forward"][(0,)*7] = 1.e-20 + 0j
            g["pt2_forward"][(0,)*7] = 0j
        self.assertIn("traces_at_or_above_peak=1", self.check(1, "--rtol", "1e-6"))

    def test_missing_even_on_both_sides_and_self_comparison(self):
        self.check(1)
        self.pair()
        self.assertEqual(compare.inventory(self.a)[0], compare.inventory(self.b)[0])
        with self.assertRaisesRegex(ValueError, "distinct files"):
            compare.compare(self.a, self.a)
        for folder in (self.a, self.b):
            for path in folder.glob("*Equal_energy_perp_q*.h5"):
                path.unlink()
        self.assertIn("missing", self.check(1))

    def test_metadata_and_finite(self):
        path = self.pair()
        with h5py.File(path, "r+") as f:
            f["pt2_forward"].attrs["src_phase_sign"] = 1
        self.assertIn("src_phase_sign", self.check(1, "--rtol", "1e-5"))
        with h5py.File(path, "r+") as f:
            f["pt2_forward"].attrs["src_phase_sign"] = -1
            f["pt2_forward"][(0,)*8] = np.nan + 0j
        self.assertIn("nonfinite", self.check(1))
        with h5py.File(path, "r+") as f:
            del f["pt2_forward"]
        self.assertIn("keys", self.check(1))
        self.assertIn("finite", self.check(1, "--rtol", "nan"))

    def test_wrong_type_and_shape(self):
        path = self.pair()
        for dtype, shape in (("<c8", (2, 2, 3, 3, 1, 1, 7, 3)), ("<c16", (0,))):
            with h5py.File(path, "r+") as f:
                del f["pt2_forward"]
                f.create_dataset("pt2_forward", shape, dtype=dtype)
            self.assertIn("shape/dtype", self.check(1))

    def test_multiblock_and_empty_reference(self):
        with h5py.File(self.a, "w") as f, redirect_stdout(StringIO()):
            # More than one read per side. The largest signal and the changed
            # value are in different blocks, so the scale must span both.
            a, b = [f.create_dataset(k, (3, 2048, 128), dtype="<c16", fillvalue=1+0j)
                    for k in ("a", "b")]
            a[0, 0, 0] = b[0, 0, 0] = 100+0j
            b[-1, -1, -1] = 1.01+0j
            self.assertTrue(compare.compare_values(a, b, 1e-3))
            self.assertFalse(compare.compare_values(a, b, 1e-5))
            zero = f.create_dataset("zero", (1, 1), dtype="<c16")
            with self.assertRaisesRegex(ValueError, "zero"):
                compare.compare_values(zero, zero, None)


if __name__ == "__main__":
    unittest.main()
