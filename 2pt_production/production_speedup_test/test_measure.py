"""Check the resident sink against the original a06m310 CPU-equivalent paths."""

import __future__
import ast
from contextlib import nullcontext
import math
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np
from opt_einsum import contract

from measure import Sink

try:
    from threadpoolctl import threadpool_limits
except ImportError:
    threadpool_limits = None


ROOT = Path(__file__).resolve().parents[1]
PYQUDA = ROOT.parent / "pyquda_source/PyQUDA-master"
FRONTIER = (ROOT / "frontier/final_production_frontier/8gpu/a06m310"
            / "frontier_2pt_production_a06m310_stream_a_direction_z")
DELTA = (ROOT / "delta/final_decision_for_production_delta/a06m310"
         / "delta_2pt_production_a06m310_stream_a_direction_z")
MAIN = FRONTIER / "2pt_production_a06m310_streama_frontier.py"
SETUP = FRONTIER / "setup_2pt_production_a06m310_streama_frontier.py"
COMMON = runpy.run_path(str(ROOT / "tools/pt2_comm_tools_Equal_energy_perp_q.py"))


def selection(path, nodes):
    """Execute only the chosen definitions, without HPC imports or gauge I/O."""
    return compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec",
                   flags=__future__.annotations.compiler_flag)


def definitions(path, *names):
    nodes = [n for n in ast.parse(path.read_text()).body if getattr(n, "name", None) in names]
    scope = dict(numpy=np, prod=math.prod, pi=np.pi, getArrayBackend=lambda: "numpy",
                 arrayAsArray=lambda a, _: np.asarray(a), arrayExp=lambda a, _: np.exp(a),
                 arrayZeros=lambda shape, dtype, _: np.zeros(shape, dtype))
    exec(selection(path, nodes), scope)
    return SimpleNamespace(**scope)


field = definitions(PYQUDA / "pyquda_core/pyquda/field.py", "lexico", "evenodd")
gamma = definitions(PYQUDA / "pyquda_core/pyquda/gamma.py", "_GammaMatrix", "DeGrandRossiMatrix")
matrix = gamma.DeGrandRossiMatrix.matrix
phase = definitions(PYQUDA / "pyquda_utils/phase.py", "MomentumPhase")

# Reuse the original momentum tables, phase weights and both Wick terms
# verbatim. In particular, do not derive the reference from Sink._contract.
setup_nodes = ast.parse(SETUP.read_text()).body
TABLES = selection(SETUP, [
    n for n in setup_nodes if isinstance(n, ast.Assign)
    and ast.unparse(n.targets[0]).startswith(("delta_params.q_", "delta_params.pf_",
                                              "delta_params.pz_", "P_list", "pf_"))
])
main = ast.parse(MAIN.read_text())
PHASES = selection(MAIN, sorted([
    n for n in ast.walk(main)
    if (isinstance(n, ast.If) and isinstance(n.body[0], ast.Assign)
        and ast.unparse(n.body[0].targets[0]) == "x_vec")
    or (isinstance(n, ast.Assign) and ast.unparse(n.targets[0]).startswith("src_phase_"))
], key=lambda n: n.lineno))
CONTRACTIONS = selection(MAIN, [
    n for n in ast.walk(main) if isinstance(n, ast.For)
    and ast.unparse(n.target) == "(i_gamma_sink, gamma_sink)"
])


class Info:
    grid_size = (1, 1, 1, 3)
    size = (4, 4, 4, 4)
    global_size = (4, 4, 4, 12)
    Lt = size[-1]

    def __init__(self, gt):
        self.gt = gt
        self.grid_coord = (0, 0, 0, gt)

    def lexico(self, data, multi, backend):
        return field.lexico(data, [0, 1, 2, 3, 4])

    def evenodd(self, data, multi, backend):
        return field.evenodd(data, [0, 1, 2, 3])


def fixture(info, axis, chunk, smear):
    p = COMMON["TwoPtParams"]()
    p.GLs, p.GLt = info.size[0], info.global_size[3]
    p.nt_chunk = chunk
    p.fb_index = {"pt2_forward": np.arange(3), "pt2_backward": (-np.arange(3)) % p.GLt}
    p.smear_list = [[6.75, 3.375, 0.8], [2.25, 2.25, 0.0]]
    p.mom_min, p.mom_max = 0, 6
    p.k_list = [np.eye(3)["xyz".index(axis)] * frac * p.mom_max for _, _, frac in p.smear_list]
    p.gamma_ids = [15, 7, {"x": 14, "y": 13, "z": 11}[axis]]
    gammas = [matrix(i) for i in p.gamma_ids]
    if axis == "y":
        gammas[2] = -gammas[2]
    names = ["G5", "G5G4", {"x": "G1G5", "y": "G2G5", "z": "G3G5"}[axis]]
    env = dict(np=np, cp=np, contract=contract, latt_info=info, delta_params=p,
               gamma_list=gammas, gamma_names=names, G4=matrix(8), G5=matrix(15),
               charge=matrix(10), boost_direction=axis)
    exec(TABLES, env)
    with patch.dict(sys.modules, {"cupy": np}):
        eps = COMMON["make_eps"]()
        ref = p.make_containers_one_tsrc(info)
        got = p.make_containers_one_tsrc(info)
    env.update(eps_color=eps, **ref)
    cases = []
    for key in ref:
        if key.startswith("pion_"):
            label = key[len("pion_"):]
            idx = None if label == "plain" else np.array(env[f"pf_{label}_index_list"])
            env[f"pf_{label}_index"] = idx
            cases.append((label, np.array(getattr(p, f"q_{label}_list")), idx))
    momenta = [np.roll(mom, "zxy".index(axis)).tolist() for mom in p.pf_plain_list]
    sink = Sink(np, info, p, axis, gammas, names, matrix(8), matrix(15), matrix(10), eps,
                momenta, smear["boosted_gaussian_kernel"], cases)
    return sink, env, ref, got


class TestMeasurement(unittest.TestCase):
    def compare(self, axis, t0, gt, chunk, path):
        info = Info(gt)
        smear = runpy.run_path(str(path))
        sink, env, ref, got = fixture(info, axis, chunk, smear)
        p = sink.params
        rng = np.random.default_rng(901 + gt)
        shape = (2, info.Lt, 4, 4, 2, 4, 4, 3, 3)

        def prop():
            return rng.normal(size=shape) + 1j * rng.normal(size=shape)

        pos_list = [[1, 2, 3, t0], [3, 1, 0, t0]]
        mom_phase = phase.MomentumPhase(info)
        local = np.arange(info.Lt) + gt * info.Lt
        keep = np.isin(local, [(t0 + dt) % p.GLt for dt in range(-2, 3)])
        for pos in pos_list:
            phases = []
            weights = sink.weights(pos, -1, len(pos_list))
            if not keep.any():
                # This rank must bypass the sink for both source smearings.
                for i_src in range(2):
                    sink.accumulate(got, i_src, None, None, pos, phases, weights)
                self.assertFalse(phases)
                self.assertFalse(any(a.any() for a in got.values()))
                return
            env.update(x0=pos[0], y0=pos[1], z0=pos[2], n_spatial_src=len(pos_list),
                       src_phase_sign=-1, pf_phases_plain=mom_phase.getPhases(sink.momenta, pos).conj())
            exec(PHASES, env)
            for i_src, k in enumerate(p.k_list):
                minus = prop()
                plus = prop() if np.any(k) else minus
                for j, (rt, rz, _) in enumerate(p.smear_list):
                    options = {"nt_chunk": 1, "in_place": True} if path.parent == DELTA else {}
                    for name, sign, data in (("prop1", -1, minus), ("prop2", 1, plus)):
                        result = smear["sink_smear_evenodd"](
                            info, data.copy(), sign * p.k_list[j], rt, rz, axis, **options)
                        env[name] = SimpleNamespace(data=result)
                    env.update(i_src=i_src, i_snk=j)
                    exec(CONTRACTIONS, env)
                sink.accumulate(got, i_src, minus, plus, pos, phases, weights)
            self.assertEqual(len(phases), 1)
        self.assertEqual(len(ref), 14)
        for key, expected in ref.items():
            self.assertEqual(got[key].dtype, np.complex128)
            self.assertGreater(np.abs(expected).max(), 0)
            np.testing.assert_allclose(got[key][..., keep], expected[..., keep],
                                       rtol=2e-12, atol=2e-13, err_msg=key)

    def test_saved_slices(self):
        # The reference makes many small matrix products.
        threads = threadpool_limits(limits=1, user_api="blas") if threadpool_limits else nullcontext()
        with threads:
            self.run_cases()

    def run_cases(self):
        for axis, t0, chunk in (("x", 0, 3), ("y", 11, 1), ("z", 2, 4)):
            path = (DELTA / "coulomb_smearing_boost_direction_tchunk.py" if chunk == 1 else
                    FRONTIER / "coulomb_smearing_boost_direction.py")
            for gt in range(3):
                with self.subTest(axis=axis, t0=t0, gt=gt, chunk=chunk):
                    self.compare(axis, t0, gt, chunk, path)


if __name__ == "__main__":
    unittest.main()
