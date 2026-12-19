"""Run from glu_simple.sh. Each rank has its own subset of the configurations."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from time import monotonic
import setup_glu_simple as cfg
from compare_glu_simple import compare, links, measure, milc_header, require

def fix(n, template):
    src = cfg.original(n)
    original = src.stat()
    raw, sums = links(src)
    before, _, _ = measure(raw, 1e-5)
    text = cfg.card(template, n)
    final = cfg.ROOT / f"cfg{n}"
    new = not final.exists()
    folder = Path.cwd() / f"cfg{n}" if new else final
    inp, log, out = folder/"coulomb.in", folder/"glu.log", folder/"fixed.nersc"
    if new:
        folder.mkdir()
        inp.write_text(text)
        with log.open("x") as f:
            subprocess.run([cfg.GLU, "-i", inp, "-c", src, "-o", out], cwd=folder, check=True,
                           stdout=f, stderr=subprocess.STDOUT, timeout=600)
    else:
        saved = json.loads((final/"checks.json").read_text())
        require((saved["ensemble"], saved["stream"], saved["cfg"]) == (cfg.ENSEMBLE, cfg.STREAM, n),
                "Existing configuration belongs to another ensemble, stream or cfg")
        require(inp.read_text() == text and saved["milc"] == list(sums), "Existing input differs")
    current = src.stat()
    require((original.st_ino, original.st_mtime_ns) == (current.st_ino, current.st_mtime_ns), "MILC changed")
    report = log.read_text(errors="replace")
    rows = re.findall(r"Slice :: (\d+) \{Stopped by convergence\}\s*\[GF\] Accuracy :: (\S+)", report)
    require("(FACG) routines" in report and f"using {cfg.THREADS} thread(s)" in report, "Wrong GLU mode")
    require(report.count("[GF] Slice ::") == cfg.DIMS[-1] and [int(t) for t,_ in rows] == list(range(cfg.DIMS[-1]))
            and all(0 <= float(v) <= 10**(-cfg.ACCURACY) for _,v in rows), "Slice convergence failed")
    result = compare(before, out, n)
    if new:
        result.update(ensemble=cfg.ENSEMBLE, stream=cfg.STREAM, cfg=n, milc=sums,
                      original_plaq=before.tolist(), job=os.environ["SLURM_JOB_ID"])
        (folder/"checks.json").write_text(json.dumps(result, allow_nan=False)+"\n")
        folder.rename(final)  # Publish the entire validated directory at once.
    else:
        require(saved["checksum"] == result["checksum"], "Existing output differs")
    return "PASS" if new else "SKIP", result

def main():
    if sys.argv[1:] == ["check"]:
        for n in cfg.CFGS:
            milc_header(cfg.original(n))
        print(f"{cfg.ENSEMBLE} stream {cfg.STREAM}: {len(cfg.CFGS)} headers OK, {cfg.FIRST}..{cfg.LAST} step 6")
        print(f"First output: {cfg.ROOT}/cfg{cfg.FIRST}/fixed.nersc")
        return 0
    rank, workers = int(os.environ["SLURM_PROCID"]), int(os.environ["SLURM_NTASKS"])
    require(workers == 8 and int(os.environ["SLURM_CPUS_PER_TASK"]) == cfg.THREADS, "Need 8 x 16 cores")
    data = subprocess.check_output([cfg.GLU, "--autoin=COULOMB"], text=True)
    template = dict(line.replace("=", " ").split() for line in data.splitlines() if line.strip())
    failed = False
    for n in cfg.CFGS[rank::workers]:
        start = monotonic()
        try:
            status, r = fix(n, template)
            print(f"{status} cfg={n} rank={rank} theta={r['theta_mean']:.4e} max={r['theta_max']:.4e} "
                  f"plaq_delta={r['plaq_delta']:.3e} elapsed={monotonic()-start:.2f}s", flush=True)
        except Exception as exc:
            failed = True
            print(f"FAIL cfg={n} rank={rank} {exc}", file=sys.stderr, flush=True)
    return int(failed)

if __name__ == "__main__":
    sys.exit(main())
