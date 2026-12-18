"""Small offline tests for input selection, residual parsing and result comparison."""
import contextlib
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import setup_wall_2pt_a09m310 as cfg
from compare_wall_2pt_a09m310 import compare, eff_mass, residuals


def log_block(kind, n=12):
    rows = [f"BEGIN_INVERT {kind}"]
    for i in range(12):
        rows.append(f"GCR: Convergence at 15 iterations, n = {i%n}, L2 relative residual: "
                    "iterated = 1.0e-09, true = 3.0e-09 (requested = 1.000000e-08)")
    return "\n".join(rows+[f"END_INVERT {kind} 5.962 s", ""])


class CompareTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_header_checks_only(self):
        root = self.root
        folder = root/"cpu64/trial1"
        folder.mkdir(parents=True)
        (folder/"step.ok").touch()
        (root/"scaling.json").write_text('{"status":"PASS"}')
        orig = root/"source"
        link = root/"milc"
        link.symlink_to(orig.name)
        with orig.open("wb") as f:
            f.write(struct.pack("<5I64x3I",20103,*cfg.DIMS,0,*[int(x,16) for x in cfg.SUMS]))
            f.truncate(905969760)
        fixed = folder/"fixed.nersc"
        with fixed.open("wb") as f:
            f.write(b"BEGIN_HEADER\nDATATYPE = 4D_SU3_GAUGE_3x3\nFLOATING_POINT = IEEE64BIG\n")
            for i, size in enumerate(cfg.DIMS,1):
                f.write(f"DIMENSION_{i} = {size}\n".encode())
            f.write(b"CHECKSUM = 1234\nEND_HEADER\n")
            f.truncate(f.tell() + 1811939328)
        record = dict(status="PASS", target_met=True, dims=cfg.DIMS, ensemble=cfg.ENSEMBLE,
                      stream="e", cfg=204, accuracy=14, threads=64, original={"checksum":cfg.SUMS},
                      milc=str(link), fixed=str(fixed), nbytes=fixed.stat().st_size, checksum=["00001234"])
        meta = folder/"riker.json"
        with patch.multiple(cfg, RROOT=root, RIKER=folder, MILC=link, FIXED=fixed):
            meta.write_text(json.dumps(record))
            self.assertEqual(cfg.check_inputs()["cfg"], 204)
            for change in (dict(cfg=210),dict(stream="d"),dict(threads=16),dict(checksum=["aabbccdd"])):
                meta.write_text(json.dumps(dict(record, **change)))
                with self.assertRaises(ValueError):
                    cfg.check_inputs()

    def test_solve_validation(self):
        log = self.root/"step.log"
        rows = log_block("wall",3)+log_block("point")
        log.write_text("MG level 1 GCR: bad\nWARNING: Exceeded maximum iterations (setup)\n"+rows)
        np.testing.assert_allclose(residuals(self.root, {}), np.full((2,12),3e-9))
        for bad in (rows.replace("true = 3.0e-09","true = nan",1),
                    rows.replace("true = 3.0e-09","true = 3.0e-07",1),
                    rows.replace("GCR:","missing:",1),rows.replace("n = 11,","n = 2,",1)):
            log.write_text(bad)
            with self.assertRaises(ValueError):
                residuals(self.root, {})

    def test_pair_and_full(self):
        dt = np.arange(96)
        pion = np.cosh(0.18*(dt-48))
        np.testing.assert_allclose(eff_mass(pion)[1:-1],0.18,rtol=1e-11)
        self.assertTrue(np.isnan(eff_mass(pion)[0]))
        for i,name in enumerate(cfg.CASES):
            sub = self.root/name
            sub.mkdir()
            (sub/"step.ok").touch()
            (sub/"step.log").write_text(log_block("wall")+log_block("point"))
            th = [10.,1e-15,1e-9][i]
            record = dict(params=cfg.PARAMS,case=name,nersc_checksum=["aa"],theta_t=[th]*96,
                          theta_mean=th,theta_max=th,plaq=[.6,.59,.61],plaq_hyp=[.9,.89,.91],
                          spatial_link=.1+i*.1,unitarity_max=2e-15,read_s=.2,hyp_s=.1,mg_setup_s=2.,
                          wall_solve_s=3.,point_solve_s=2.,wall_contract_s=.7,point_contract_s=.1,
                          ovr_s=200.,riker_fix_s=41.9,riker_glu_io_s=46.8)
            (sub/"result.json").write_text(json.dumps(record))
            arrays = dict(pion_wl=pion*(1+i),pion_ww=pion**2,proton_wl=(1+1j)*pion,pion_point=pion)
            np.savez(sub/"correlators.npz",**arrays)
        with contextlib.redirect_stdout(io.StringIO()):
            for mode in ("pair","all"):
                self.assertTrue(compare(self.root,mode))
                folder = self.root/mode
                self.assertEqual(len((folder/"comparison.csv").read_text().splitlines()),97)
                self.assertIn("<svg", (folder/"report.html").read_text())
            np.savez(sub/"correlators.npz", **dict(arrays,pion_point=1.02*pion))
            self.assertFalse(compare(self.root,"all"))


if __name__ == "__main__":
    unittest.main()
