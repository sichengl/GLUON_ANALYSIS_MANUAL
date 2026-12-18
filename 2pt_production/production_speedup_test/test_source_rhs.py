"""CPU comparison against the production source and bundled PyQUDA routines."""

import __future__
import ast
import math
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from source_rhs import solve_source


PRODUCTION = Path(__file__).resolve().parents[1]
PYQUDA = PRODUCTION.parent / "pyquda_source" / "PyQUDA-master"
SMEARING = (
    PRODUCTION / "delta/final_decision_for_production_delta/a06m310"
    / "delta_2pt_production_a06m310_stream_a_direction_z/coulomb_smearing_boost_direction_tchunk.py",
    PRODUCTION / "frontier/final_production_frontier/8gpu/a06m310"
    / "frontier_2pt_production_a06m310_stream_a_direction_z/coulomb_smearing_boost_direction.py",
)


def reference_function(path, name, **namespace):
    # Execute only the specified pure function. Importing the full PyQUDA
    # package would require MPI and QUDA even for these small NumPy inputs.
    fn = next(n for n in ast.parse(path.read_text()).body
              if isinstance(n, ast.FunctionDef) and n.name == name)
    code = compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec",
                   flags=__future__.annotations.compiler_flag)
    exec(code, namespace)
    return namespace[name]


evenodd = reference_function(PYQUDA / "pyquda_core/pyquda/field.py", "evenodd",
                             numpy=np, prod=math.prod)


class Info:
    grid_size = (1, 1, 1, 3)
    size = (6, 4, 2, 4)
    field_shape = (2, 4, 2, 4, 3)

    def __init__(self, gt):
        self.gt = gt
        self.Lt = self.size[-1]

    def evenodd(self, data, multi, backend):
        assert not multi and backend == "cupy"
        assert data.shape == self.size[::-1]  # only the scalar source field
        return evenodd(data, [0, 1, 2, 3])


class Batch:
    def __init__(self, info, n):
        self.L5 = n
        self.data = np.zeros((n,) + info.field_shape + (4, 3), "<c16")

    def __getitem__(self, i):
        return SimpleNamespace(data=self.data[i])


class Propagator:
    def __init__(self, info):
        self.data = np.empty(info.field_shape + (4, 4, 3, 3), "<c16")

    def setFermion(self, x, s, c):
        self.data[..., :, s, :, c] = x.data


class MockDirac:
    def __init__(self, info):
        self.latt_info = info
        self.calls = []

    def invertMultiSrcRestart(self, b, restart):
        assert restart == 0
        return self.invertMultiSrc(b)

    def invertMultiSrc(self, b):
        self.calls.append(b.data.copy())
        x = Batch(self.latt_info, b.L5)
        # Label the output columns even when the source time is on another rank.
        labels = len(self.calls) + 1j * np.arange(b.L5)
        x.data[:] = b.data + labels.reshape((b.L5,) + (1,) * (b.data.ndim - 1))
        return x


fields = SimpleNamespace(LatticePropagator=Propagator, MultiLatticeFermion=Batch)
invert = reference_function(PYQUDA / "pyquda_utils/core.py", "invertPropagator",
                            Ns=4, Nc=3, **vars(fields))


class TestSource(unittest.TestCase):
    def compare(self, smear, axis, k, gt, t0, mrhs, legacy=False):
        info = Info(gt)
        pos = [5, 2, 1, t0]
        widths = (6.75, 3.375) if k else (2.25, 2.25)
        params = (np.eye(3)["xyz".index(axis)] * k, pos, *widths, axis)
        dense = smear["source_lexico"](np, info.size, gt * info.Lt, *params)
        ref_dirac, trial = MockDirac(info), MockDirac(info)
        ref = invert(ref_dirac, SimpleNamespace(data=evenodd(dense, [0, 1, 2, 3])), mrhs)
        if legacy:
            trial.invertMultiSrcRestart = None
        with patch.dict(sys.modules, {"cupy": np, "pyquda_utils.core": None if legacy else fields,
                                     "pyquda.field": fields}):
            result = solve_source(trial, *params, mrhs, smear["boosted_gaussian_kernel"])
        self.assertIsInstance(result, Propagator)
        self.assertEqual(len(trial.calls), len(ref_dirac.calls))
        for got, expected in zip(trial.calls, ref_dirac.calls):
            np.testing.assert_array_equal(got.view("uint64"), expected.view("uint64"))
        np.testing.assert_array_equal(result.data, ref.data)

    def test_production_columns(self):
        for path in SMEARING:
            smear = runpy.run_path(str(path))
            for axis in "xyz":
                for k in (-4.8, 0.0, 4.8):
                    for gt, t0 in ((0, 0), (1, 5), (2, 10), (0, 5), (2, 5)):
                        for mrhs in (1, 12):
                            with self.subTest(path=path.name, axis=axis, k=k, gt=gt, t0=t0, mrhs=mrhs):
                                self.compare(smear, axis, k, gt, t0, mrhs)

    def test_partial_batch_and_alternate_bindings(self):
        self.compare(runpy.run_path(str(SMEARING[0])), "x", 4.8, 1, 7, 5, legacy=True)


if __name__ == "__main__":
    unittest.main()
