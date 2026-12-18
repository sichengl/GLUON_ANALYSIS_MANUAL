"""Local checks of the run gates and comparison. Optional native GLU smoke test."""
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np

from compare_glu_coulomb_a09m310 import compare
from glu_coulomb_a09m310 import parse_log, run
from setup_glu_coulomb_a09m310 import DIMS, ENSEMBLE, GLU_COMMIT, milc_path, write_json
from test_gauge_checks_a09m310 import encode


class PipelineTest(unittest.TestCase):
    def test_source(self):
        for stream in "de":
            self.assertEqual(milc_path(stream, 204).name, f"l3296f211b630m0074m037m440{stream}.204")
        for invalid in (("x", 204), ("e", 0), ("d", 205), ("e", 5004)):
            with self.assertRaises(ValueError):
                milc_path(*invalid)

    def test_bad_log(self):
        log = """[GF] Using the Fourier accelerated non-linear conjugate gradient (FACG) routines
[GF] Coulomb gauge accuracy of 1e-14
[INIT] using 32 thread(s)
[GF] Slice :: 0 {Stopped by convergence}
[GF] Accuracy :: 9.0e-15 || Iterations :: 17
[GF] Failures :: 0
[GF] Final Tlink :: 0.2
[GF] Plaquette :: 0.6
[TIMER] elapsed :: 1.2 s
[IO] Writing 4D_SU3_GAUGE_3x3 binary data
[IO] Using the faster/memory expensive code
[IO] Configuration written to test.nersc
"""
        self.assertEqual(parse_log(log, 1, 32, 14)[1], 1.2)
        for mutated in ("", log*2, log.replace("convergence", "iterations too high"),
                        log.replace("9.0e-15", "nan"), log.replace("FACG", "CG")):
            with self.assertRaises(RuntimeError):
                parse_log(mutated, 1, 32, 14)

    def test_compare(self):
        def obs(value, link):
            return dict(theta_t=[value]*96, theta_mean=value, theta_max=value,
                        spatial_link=link, plaq=[0.6, 0.61, 0.59], elapsed_s=1.2)

        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            r, f = Path(tmp)/"r", Path(tmp)/"f"
            r.mkdir()
            f.mkdir()
            record = dict(obs(1e-15, 0.89), status="PASS", dims=DIMS, stream="e", cfg=204,
                          ensemble=ENSEMBLE, glu_commit=GLU_COMMIT, fixed=str(r/"fixed.nersc"),
                          milc=str(milc_path("e", 204)), original=obs(12, 0.01), fixing_s=0.8,
                          threads=32, with_checks_s=2.1, restarts=0)
            write_json(r/"riker.json", record)
            data = dict(stream="e", cfg=204, riker_run=str(r), original=obs(12, 0.01),
                        glu=obs(1e-15, 0.89), ovr=obs(5e-9, 0.889))
            write_json(f/"frontier.json", data)
            self.assertTrue(compare(r, f))
            self.assertIn("OVR mean <= 1e-12: False", (f/"summary.txt").read_text())
            self.assertEqual(len((f/"theta_comparison.csv").read_text().splitlines()), 97)
            for key, altered in (("ovr", obs(3e-6, 0.89)), ("glu", obs(1e-14, 0.89)),
                                 ("glu", dict(obs(1e-15, 0.89), plaq=[0.61, 0.61, 0.61]))):
                write_json(f/"frontier.json", dict(data, **{key: altered}))
                self.assertFalse(compare(r, f))
            write_json(f/"frontier.json", dict(data, cfg=210))
            with self.assertRaises(ValueError):
                compare(r, f)

    @unittest.skipUnless(os.getenv("GLU_BIN"), "point GLU_BIN at an existing GLU executable")
    def test_native_glu(self):
        # A nonconstant SU(3) field with small but nonzero plaquette defects.
        rng = np.random.default_rng(204)
        dims = (4, 4, 4, 8)
        size = dims[::-1] + (4, 3, 3)
        a = np.eye(3) + 0.15*(rng.standard_normal(size) + 1j*rng.standard_normal(size))
        u, _, v = np.linalg.svd(a)
        links = u @ v
        links[..., 2] *= np.linalg.det(links).conj()[..., None]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            src = folder/"sample.milc"
            src.write_bytes(encode(links, "milc", "<"))
            data = run(Path(os.environ["GLU_BIN"]), src, folder, "e", 204, 14, 2, dims)
            self.assertLess(data["theta_mean"], 1e-12)
            self.assertEqual(json.loads((folder/"riker.json").read_text())["status"], "PASS")


if __name__ == "__main__":
    unittest.main()
