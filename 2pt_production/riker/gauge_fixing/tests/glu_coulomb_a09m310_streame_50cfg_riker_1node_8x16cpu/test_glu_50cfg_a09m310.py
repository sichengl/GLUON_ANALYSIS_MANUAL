"""Serial tests with temporary fixtures. No Slurm commands or production paths."""
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import setup_glu_50cfg_a09m310 as cfg
import glu_50cfg_a09m310 as job
from test_gauge_checks_a09m310 import encode


class BatchTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.t = Path(tmp.name)
        self.dims = (4,4,4,8)

    def test_assignment(self):
        self.assertEqual(cfg.CFGS, tuple(204+6*i for i in range(50)))
        jobs = [cfg.CFGS[r::cfg.WORKERS] for r in range(cfg.WORKERS)]
        self.assertEqual([len(x) for x in jobs], [7,7,6,6,6,6,6,6])
        self.assertEqual(sorted(n for group in jobs for n in group),list(cfg.CFGS))
        self.assertEqual(cfg.THREADS * cfg.WORKERS, 128)
        for stream,n in [("d",204), ("e",205), ("e",504)]:
            with self.assertRaises(ValueError):
                cfg.milc_path(stream,n)

    def test_inputs(self):
        with patch.multiple(cfg, GAUGES=self.t, DIMS=self.dims):
            for n in cfg.CFGS:
                p = cfg.milc_path("e", n)
                target = self.t/f"g{n}"
                p.symlink_to(target.name)
                sums = [int(x,16) for x in cfg.FIRST_SUMS] if n == 204 else [n,n+1]
                with target.open("wb") as f:
                    f.write(struct.pack("<5I64x3I", 20103,*self.dims,0,*sums))
                    f.truncate(96 + 4**3*8*4*18*4)
            original = cfg.collect_inputs()
            self.assertEqual(len(original), 50)
            self.assertEqual(original[0]["checksum"],cfg.FIRST_SUMS)
            with (self.t/"g210").open("r+b") as f:
                f.seek(88)
                f.write(struct.pack("<I",999))
            self.assertNotEqual(cfg.fingerprint(original),cfg.fingerprint(cfg.collect_inputs()))
            cfg.milc_path("e",216).rename(self.t/"unused")
            cfg.milc_path("e",216).symlink_to("g210")
            (self.t/"g222").write_bytes(b"bad header")
            (self.t/"g228").rename(self.t/"unreachable")
            with self.assertRaises(ValueError) as exc:
                cfg.collect_inputs()
            for n in [216,222,228]:
                self.assertIn(f"e.{n}",str(exc.exception))

    def test_home(self):
        (self.t/"GLU").write_bytes(b"test")
        (self.t/"GLU").chmod(0o700)
        (self.t/"glu_config.h").write_text("#define HAVE_FFTW3_H /**/\n#define HAVE_OMP_H 1\n")
        names = ("GLU","glu_config.h")
        (self.t/"GLU.sha256").write_text("".join(f"{cfg.file_sha(self.t/name)}  {name}\n" for name in names))
        self.assertEqual(cfg.verify_glu(self.t)["GLU"],cfg.file_sha(self.t/"GLU"))
        (self.t/"GLU").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            cfg.verify_glu(self.t)

    def test_timeout_and_nonzero_child(self):
        with (self.t/"log").open("w") as log:
            self.assertEqual(job.run_child([sys.executable,"-B","-c","raise SystemExit(17)"],log,5),17)
            self.assertEqual(job.run_child([sys.executable,"-B","-c","import time; time.sleep(5)"],log,.1),124)

    @unittest.skipUnless(os.getenv("GLU_BIN"), "set GLU_BIN on a compute node for the native test")
    def test_native(self):
        # Small nontrivial SU(3) field, independent of the cluster data.
        rng = np.random.default_rng(204)
        shape = self.dims[::-1]+(4,3,3)
        a = np.eye(3)+.15*(rng.standard_normal(shape)+1j*rng.standard_normal(shape))
        u,_,v = np.linalg.svd(a)
        field = u@v
        field[...,2] *= np.linalg.det(field).conj()[...,None]
        source = self.t/"milc"
        source.write_bytes(encode(field,"milc","<"))
        size,sums = cfg.preflight_milc(source,self.dims)
        entry = dict(milc=str(source), cfg=204, nbytes=size, checksum=sums, resolved=str(source.resolve()))
        binary = Path(os.environ["GLU_BIN"])
        folder = self.t/"cfg204"
        folder.mkdir()
        r = job.run(binary,source,folder,204,entry,dict(host="test"),dims=self.dims,threads=2)
        self.assertLess(r["theta_mean"],cfg.TARGET)
        self.assertEqual(r["sha256"],cfg.file_sha(folder/"fixed.nersc"))
        def verify():
            return job.verify_saved(folder,entry,cfg.file_sha(binary),dims=self.dims,threads=2,deep=True)
        with self.assertRaises(ValueError):
            verify()
        (folder/"step.ok").touch()
        self.assertEqual(verify()["cfg"],204)
        self.assertEqual(json.loads((folder/"riker.json").read_text())["original"]["sha256"],cfg.file_sha(source))
        log=(folder/"glu.log").read_text()
        for malformed in [log.replace("Stopped by convergence","incomplete",1),
                          log.replace("FACG","FASD"),log+log]:
            with self.assertRaises(RuntimeError):
                job.parse_log(malformed,8,2,14)
        with (folder/"fixed.nersc").open("r+b") as f:
            f.seek(-1,2)
            byte = f.read(1)
            f.seek(-1,2)
            f.write(bytes([byte[0]^1]))
        with self.assertRaisesRegex(ValueError,"SHA256"):
            verify()


if __name__ == "__main__":
    unittest.main()
