"""Test physical CPU counting, timing comparison and incomplete-run behavior."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from compare_riker_scaling_a09m310 import CORES, summarize
from glu_coulomb_a09m310 import cpu_binding
from setup_glu_coulomb_a09m310 import (
    ALPHA, DIMS, ENSEMBLE, GLU_COMMIT, MAX_ITERS, milc_path, write_json,
)


class ScalingTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        output = redirect_stdout(StringIO())
        output.__enter__()
        self.addCleanup(output.__exit__, None, None, None)

    def test_physical_core_count(self):
        for i in (0, 1, 128, 129):
            folder = self.root / f"cpu{i}"
            (folder / "topology").mkdir(parents=True)
            (folder / f"node{i%2}").mkdir()
            (folder / "topology/thread_siblings_list").write_text(f"{i%2},{128+i%2}")
        with patch("os.sched_getaffinity", create=True, return_value={0, 1, 128, 129}):
            self.assertEqual(cpu_binding(2, self.root)["numa"], {"node0": 1, "node1": 1})
            with self.assertRaises(RuntimeError):
                cpu_binding(4, self.root)

    def fixture(self, rounds):
        (self.root / "rounds.txt").write_text(str(rounds))
        for n in CORES:
            for trial in range(1, rounds+1):
                path = self.root / f"cpu{n}" / f"trial{trial}"
                path.mkdir(parents=True)
                fixed = path / "fixed.nersc"
                fixed.write_bytes(b"test")
                (path / "step.ok").touch()
                t = (8, 80, 10)[trial-1] * 16/n + 1
                obs = dict(status="PASS", ensemble=ENSEMBLE, dims=DIMS, glu_commit=GLU_COMMIT,
                           stream="e", cfg=204, seed=204, accuracy=14, alpha=ALPHA, max_iters=MAX_ITERS,
                           original={"checksum": ["abcd", "0123"]}, milc=str(milc_path("e", 204)),
                           fixed=str(fixed), nbytes=4, binary_sha256="abc", input_sha256="def", threads=n,
                           binding=dict(host="test", logical_ids=list(range(n)), physical_cores=n, numa={"node0": n}),
                           theta_mean=1e-15, theta_t=[1e-15]*96, theta_max=1e-15, plaq=[.61, .6, .62],
                           spatial_link=.88, plaq_delta_max=1e-10, glu_peak_rss_kib=100, iterations=500,
                           restarts=0, fixing_s=t, elapsed_s=t+5, with_checks_s=t+10)
                write_json(path / "riker.json", obs)

    def test_medians_efficiency_and_cost(self):
        self.fixture(3)
        self.assertTrue(summarize(self.root))
        result = json.loads((self.root / "scaling.json").read_text())["results"]
        self.assertEqual(result["16"]["facg_s"], 11)
        self.assertEqual(result["32"]["speedup"], 11/6)
        self.assertAlmostEqual(result["32"]["eff_pct"], 100*11/12)
        self.assertAlmostEqual(result["128"]["core_h"], 2.25*128/3600)
        self.assertIn("Fastest FACG: 128 cores. Lowest FACG core-hours: 16 cores.",
                      (self.root / "scaling.txt").read_text())
        self.assertEqual(len((self.root / "scaling_trials.csv").read_text().splitlines()), 13)

    def test_refuse_invalid_or_incomplete(self):
        self.fixture(1)
        path = self.root / "cpu64/trial1/riker.json"
        obs = json.loads(path.read_text())
        for bad in ({"threads": 32}, {"original": {"checksum": ["other"]}},
                    {"binary_sha256": "different"}, {"status": "FAIL"}, {"fixing_s": 0}):
            write_json(path, dict(obs, **bad))
            self.assertFalse(summarize(self.root))
            self.assertNotIn("Fastest FACG:", (self.root / "scaling.txt").read_text())
        write_json(path, obs)
        (path.parent / "step.ok").rename(path.parent / "step.failed")
        self.assertFalse(summarize(self.root))
        self.assertIn("3/4 valid runs", (self.root / "scaling.txt").read_text())


if __name__ == "__main__":
    unittest.main()
