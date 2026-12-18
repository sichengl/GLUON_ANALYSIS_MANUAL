"""Validate generated copies without running Slurm or loading a gauge field."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from measure import measure_axes
from prepare import FINAL, prepare, setting


class TestPrepare(TestCase):
    def test_all_final_folders(self):
        with TemporaryDirectory() as tmp:
            for cluster in FINAL:
                for ens, stream in [("a06m310", None), ("a04m310", None),
                                    ("a09m310", "d"), ("a09m310", "e")]:
                    for axis in "xyz":
                        for mode in ("reuse", "resident"):
                            root = Path(tmp) / f"{cluster}-{ens}-{stream}-{axis}-{mode}"
                            prepare(cluster, ens, axis, root, stream=stream, variant=mode)
                            for d in root.iterdir():
                                sh = d / "bench.sh"
                                subprocess.run(["bash", "-n", sh], check=True)
                                shell = sh.read_text()
                                main = (d / setting(shell, "SCRIPT")).read_text()
                                setup = (d / setting(shell, "SETUP")).read_text()
                                self.assertIn('os.environ["PT2_AB_ROOT"]', setup)
                                self.assertIn('delta_params.t_base[:1]', setup)
                                self.assertIn('delta_params.tol = 1e-8', setup)
                                self.assertTrue((d / setting(shell, "COMM")).is_file())
                                self.assertIn("--n 1 --boost_direction", shell)
                                self.assertNotIn("--array=0-798", shell)
                                self.assertIn("BENCHMARK WALL", main)
                                self.assertEqual(main.count("dirac.loadGauge(gauge_hyp)"),
                                                 1 + int(ens == "a06m310" or
                                                         (ens == "a04m310" and cluster == "frontier")))
                                if d.name == "resident":
                                    self.assertNotIn("core.invertPropagator(", main)
                                    self.assertIn("measure(dirac, _sink", main)
                                else:
                                    self.assertEqual(main.count("core.invertPropagator("), 2)
                                    self.assertEqual("not np.any(k_sink)" in main, d.name == "reuse")

    def test_full_xyz(self):
        with TemporaryDirectory() as tmp:
            for cluster in FINAL:
                root = Path(tmp) / cluster
                prepare(cluster, "a06m310", "xyz", root, full=True)
                self.assertEqual({d.name for d in root.iterdir()},
                                 {"reference_x", "reference_y", "reference_z", "xyz"})
                for d in root.iterdir():
                    sh = d / "bench.sh"
                    subprocess.run(["bash", "-n", sh], check=True)
                    setup = (d / setting(sh.read_text(), "SETUP")).read_text()
                    self.assertNotIn("t_base[:1]", setup)
                self.assertIn("BOOST_DIRECTION=xyz", (root / "xyz" / "bench.sh").read_text())
                with self.assertRaises(FileExistsError):
                    prepare(cluster, "a06m310", "x", root)
            with self.assertRaises(ValueError):
                prepare("delta", "a04m310", "xyz", Path(tmp) / "bad")

    def test_joint_only_shares_the_isotropic_zero_source(self):
        for isotropic in (False, True):
            targets = []
            for axis, vector in zip("xyz", np.eye(3)):
                params = SimpleNamespace(mrhs=1, k_list=[vector * 4.8, np.zeros(3)],
                                         smear_list=[(6.75, 3.375, 0.8), (2.25, 2.25 if isotropic else 1, 0)])
                targets.append((Mock(params=params, direction=axis), {}))
            with patch("measure.solve_source", side_effect=lambda *args: Mock()) as solve:
                measure_axes(Mock(), targets, [1, 2, 3, 4], -1, 27, False, Mock(), Mock())
            self.assertEqual(solve.call_count, 7 if isotropic else 9)
            ids = []
            for sink, _ in targets:
                boosted, zero = sink.accumulate.call_args_list
                self.assertIsNot(boosted.args[2], boosted.args[3])
                self.assertIs(zero.args[2], zero.args[3])
                ids.append(id(zero.args[2]))
            self.assertEqual(len(set(ids)), 1 if isotropic else 3)
