"""CPU tests of the raw production log reader."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from timing import main


def log(times=(90, 12, 18), mrhs=1, wall=1800, axis="x"):
    lines = ["PT2_AB reference 2 nodes, root /scratch", str(dict(GLs=48, GLt=144, boost_direction=axis)),
             "PyQUDA INFO: READ GAUGE #1002: 10 secs"]
    for i, elapsed in enumerate(times):
        lines.append(f"PyQUDA INFO: SOURCE POSITION = [np.int64({i}), 0, 0, 0]")
        for j in range(84 if axis == "xyz" else 36):
            rhs = f" n = {j % mrhs}," if mrhs > 1 else ""
            lines.append(f"GCR: Convergence at 12 iterations,{rhs} L2 relative residual: "
                         "iterated = 1e-9, true = 1e-9 (requested = 1e-8)")
        lines.append(f"PyQUDA INFO: UNTIL CONTRACTION: {elapsed} secs")
    if wall:
        lines.append(f"PyQUDA INFO: BENCHMARK WALL: {wall} secs")
    lines.append("PyQUDA INFO: END CFG #1002: GPU used 35.5 GB")
    return "\n".join(lines)


class TimingTests(unittest.TestCase):
    def compare(self, candidate, expected=1, xyz=False):
        with TemporaryDirectory() as folder:
            args = ["--xyz"] if xyz else []
            for i, text in enumerate(candidate if xyz else [log(), candidate]):
                path = Path(folder) / f"{i}.out"
                path.write_text(text)
                args.append(str(path))
            output = StringIO()
            with redirect_stdout(output), redirect_stderr(output):
                code = main(args + ["--nodes", "2", "--gpus-per-node", "4"])
            self.assertEqual(code, expected, output.getvalue())
            return output.getvalue()

    def test_wall_and_warmup(self):
        result = self.compare(log((90, 8, 12), 12, 900), 0)
        self.assertIn("source_median_s_excl_first REF=15 B=10 speedup=1.5000x savings=33.33%", result)
        self.assertIn("benchmark_wall_s REF=1800 B=900 speedup=2.0000x", result)
        self.assertIn("B benchmark node_h=0.5 GPU_h=2", result)
        self.assertNotIn("node_h", self.compare(log(mrhs=2, wall=None), 0))

    def test_xyz(self):
        refs = [log([90, 10, 10, 40]), log([90, 10, 40, 10], axis="y"), log([90, 40, 10, 10], axis="z")]
        joint = log([180, 30, 45, 40], axis="xyz", wall=3600)
        result = self.compare([*refs, joint], 0, xyz=True)
        self.assertIn("solves/position=108->84", result)
        self.assertIn("source_median_s_excl_first REF=60 B=40 speedup=1.5000x", result)
        self.assertIn("benchmark_wall_s REF=5400 B=3600", result)
        self.assertIn("REF benchmark node_h=3 GPU_h=12", result)
        for i, before, after in ((0, "GCR:", "missing"), (1, "1002", "1003"), (2, "'z'", "'x'"),
                                 (3, "GCR:", "missing"), (3, "BENCHMARK WALL", "omitted"),
                                 (3, "true = 1e-9", "true = 1e-7"), (3, "int64(3)", "int64(4)")):
            with self.subTest(i=i, marker=before):
                logs = [*refs, joint]
                logs[i] = logs[i].replace(before, after, 1 if before == "GCR:" else -1)
                self.compare(logs, xyz=True)

    def test_bad_or_mismatched_logs(self):
        raw = log()
        for before, after in (
            ("1002", "1003"), ("int64(1)", "int64(3)"), ("'x'", "'z'"), ("END CFG", "incomplete"),
            ("2 nodes", "4 nodes"),
            ("GCR:", "missing"), ("true = 1e-9", "true = 2e-8"), ("true = 1e-9", "true = nan"),
            ("12 iterations", "1000 iterations"), ("requested = 1e-8", "requested = 1e-7"),
            ("90 secs", "nan secs"), ("1800 secs", "1 secs"), ("SOURCE POSITION", "SKIP T_SRC"),
        ):
            with self.subTest(before=before, after=after):
                self.compare(raw.replace(before, after, 1))
        self.compare(log(mrhs=12).replace("n = 1,", "n = 0,", 1))
        self.compare(raw.replace("1002", "1003"))
        self.compare(raw + "\n" + raw)
        self.compare(raw + "\nWARNING: Exceeded maximum iterations 1000")


if __name__ == "__main__":
    unittest.main()
