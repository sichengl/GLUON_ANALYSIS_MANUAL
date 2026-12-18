"""Build an isolated pair of one-cfg jobs from the selected final 2pt folder.

No jobs are submitted. The copy keeps the original gauge, solver, checkpoint,
HDF5 and launch paths through the code, including old six-case a09 scripts.
"""
import argparse
import re
from ast import Assign, Name, dump, parse
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from textwrap import indent

from joint import joint_main

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FINAL = {"delta": ROOT / "delta/final_decision_for_production_delta",
         "frontier": ROOT / "frontier/final_production_frontier/8gpu"}


def once(s, old, new):
    if s.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old!r}, got {s.count(old)}")
    return s.replace(old, new)


def sub(s, pattern, replacement):
    s, n = re.subn(pattern, replacement, s, flags=re.M)
    if n != 1:
        raise ValueError(f"Unexpected production layout for {pattern!r}: {n} matches")
    return s


def setup_copy(src, ensemble, cfg, full):
    if not full:
        # Take one complete t_src on a06. The other two have 128 positions
        # per t_src, so take a 2x2x6 subset before the direction rotation.
        cut = "delta_params.t_base = delta_params.t_base[:1]\n"
        if ensemble != "a06m310":
            for axis, count in zip("xyz", (2, 2, 6)):
                cut += f"delta_params.{axis}_base = delta_params.{axis}_base[:{count}]\n"
        src = once(src, "n_spatial_src = ", cut + "n_spatial_src = ")
    # Paths are mandatory and private even if someone runs Python directly.
    return src + f'''

# Isolated paired run. Fail closed on missing gauges or a missing run root.
import os
cfg_list = cfg_list[cfg_list == {cfg}]
if len(cfg_list) != 1:
    raise RuntimeError("Requested cfg {cfg} unavailable")
_ab_root = os.environ["PT2_AB_ROOT"]
current_dir = os.path.join(_ab_root, "results")
seed_cache = quda_resource_path
quda_resource_path = os.path.join(_ab_root, "quda")
'''


def resident_main(src, smear, delta):
    # Keep original direction setup, momentum indices, gauge/MG and file writers.
    # Only replace the work between the position log and end-of-source timers.
    src = once(src, "mom_phase = phase.MomentumPhase(latt_info)",
               f"from {smear} import boosted_gaussian_kernel\nfrom measure import Sink, measure")
    cases = re.findall(r"^(pf_(\w+)_index)\s*= cp.asarray", src, re.M)
    if len(cases) not in (5, 6):
        raise ValueError("Unrecognized momentum tables")
    tables = ", ".join(f"{name!r}: {var}" for var, name in cases)
    init = f'''
_indices = {{{tables}, "plain": None}}
_sink = Sink(cp, latt_info, delta_params, boost_direction, gamma_list, gamma_names,
             G4, G5, charge, eps_color, pf_plain_lattice, boosted_gaussian_kernel,
             [(name, np.asarray(q), _indices[name]) for name, q, _, _ in save_list])
'''
    src = once(src, "#======== saving per t_src", init + "\n#======== saving per t_src")
    start = src.index("\n", src.index('core.getLogger().info(f"SOURCE POSITION = {src_pos}")'))
    stop = src.index("                    free, total = cp.cuda.runtime.memGetInfo()", start)
    if src[start:stop].count("core.invertPropagator(") != 2:
        raise ValueError("Unexpected solve loop")
    return src[:start] + f'''
                    measure(dirac, _sink, corr_dic, src_pos, src_phase_sign, n_spatial_src,
                            {delta}, release_cupy_cache, core.getLogger())
''' + src[stop:]


def reuse_main(src, delta):
    # If both ends have zero k the read-only smeared propagators coincide.
    call = re.search(r"^ +prop2 = coulomb_boosted_sink\([^\n]+(?:\n +nt_chunk=[^\n]+)?", src, re.M)
    if not call or not call.group().rstrip().endswith(")"):
        raise ValueError("Unexpected sink call")
    src = once(src, call.group(), """                            if not np.any(k_src) and not np.any(k_sink):
                                prop2 = prop1
                            else:
""" + indent(call.group(), "    "))
    if delta and "cuCtxSetCacheConfig" not in src:
        start = src.index("                        for i_snk,")
        stop = src.index("                    free, total = cp.cuda.runtime.memGetInfo()", start)
        src = (src[:start] + "                        from measure import cache_scope\n"
               "                        with cache_scope(True):\n" +
               indent(src[start:stop], "    ") + src[stop:])
    return src


def main_copy(src, mode, smear, delta, fine):
    if mode == "resident":
        src = resident_main(src, smear, delta)
    elif mode == "reuse":
        src = reuse_main(src, delta)
    if fine:
        src = once(src, "nu_post[1] = 4", f"nu_post[0] = {fine}\nnu_post[1] = 4")
    # This is the MPI critical path, not rank 0's fraction of a masked slab.
    src = once(src, "    #READ GAUGE", '''    latt_info.mpi_comm.Barrier()
    _wall_start = perf_counter()
    #READ GAUGE''')
    src = once(src, '                    core.getLogger().info(f"UNTIL CONTRACTION:',
               '                    latt_info.mpi_comm.Barrier()\n                    core.getLogger().info(f"UNTIL CONTRACTION:')
    return once(src, '    core.getLogger().info(f"END CFG #',
                '''    latt_info.mpi_comm.Barrier()
    core.getLogger().info(f"BENCHMARK WALL: {perf_counter() - _wall_start} secs")
    core.getLogger().info(f"END CFG #''')


def launcher(src, delta, ensemble, mode, pool):
    # Keep original rank placement, site env, monitors, Flux/srun, and error handling.
    src = sub(src, r"^COMM=.*$", 'COMM=' + Path(setting(src, "COMM")).name)
    src = sub(src, r"^SUBMIT=.*$", "SUBMIT=bench.sh")
    src = sub(src, r"^#SBATCH -J .*", f"#SBATCH -J ab_{mode}_{ensemble[:3]}")
    src = sub(src, r"^#SBATCH (?:--time=|-t ).*", "#SBATCH --time=02:00:00")
    src = re.sub(r"^#SBATCH --array=.*\n", "", src, flags=re.M)
    if delta:
        nodes = int(re.search(r"^#SBATCH --nodes=(\d+)", src, re.M)[1])
        src = src.replace("--n 3 --boost_direction", "--n 1 --boost_direction")
        src = sub(src, r"^RUNDIR=.*", 'RUNDIR="$PT2_AB_ROOT/runs/$SLURM_JOB_ID"')
    else:
        nodes = 4 if ensemble == "a04m310" else 1
        src = sub(src, r"^#SBATCH -N .*", f"#SBATCH -N {nodes}")
        src = sub(src, r"^export QUDA_PROFILE_OUTPUT_BASE=.*", "export QUDA_PROFILE_OUTPUT_BASE=profile_")
    # Discard old submission examples and production-sized resource estimates.
    start = src.index("\n", src.rindex("#SBATCH "))
    end = re.search(r'^cd "?\$SLURM_SUBMIT_DIR"?$', src, re.M).end()
    src = src[:start] + ("\n#SBATCH --array=0" if delta else "") + f'''

# Paired benchmark, one cfg. The setup pins cfg_list[0] to the requested file.
cd "$SLURM_SUBMIT_DIR" || exit 1
[ "$SLURM_NNODES" = {nodes} ] && [ "${{SLURM_ARRAY_TASK_ID:-0}}" = 0 ] || exit 1
export PT2_AB_ROOT="$SLURM_SUBMIT_DIR"
export ICFG_START=0
echo "PT2_AB {mode} {nodes} nodes, root $PT2_AB_ROOT"
''' + src[end:]
    src = once(src, 'cp "$SCRIPT" "$SETUP" "$SMEAR" "$COMM" "$RUNDIR"/',
               'cp "$SCRIPT" "$SETUP" "$SMEAR" "$COMM" measure.py source_rhs.py "$RUNDIR"/')
    python = "python" if delta else "python3"
    seed = f'''SEED=$(cd "$RUNDIR" && {python} -c "from ${{SETUP%.py}} import seed_cache; print(seed_cache)") || exit 1
mkdir -p "$PT2_AB_ROOT/quda" || exit 1
if [ ! -f "$PT2_AB_ROOT/quda/tunecache.tsv" ]; then
    [ -s "$SEED/tunecache.tsv" ] || {{ echo "missing seed $SEED/tunecache.tsv"; exit 1; }}
    cp "$SEED/tunecache.tsv" "$PT2_AB_ROOT/quda/" || exit 1
fi
'''
    src = once(src, "export QUDA_ENABLE_TUNING=1", seed + "export QUDA_ENABLE_TUNING=1")
    if pool:
        src = once(src, "export QUDA_ENABLE_DEVICE_MEMORY_POOL=0", "export QUDA_ENABLE_DEVICE_MEMORY_POOL=1")
    if not delta:
        src = once(src, "export SCRIPT STEP_TIME BOOST_DIRECTION", """export SCRIPT STEP_TIME BOOST_DIRECTION
if command -v rocm-smi >/dev/null; then
    (while true; do rocm-smi --showmeminfo vram --csv 2>/dev/null | awk -F, '/^card/ {print $1 "," $NF}'; sleep 2; done) > "$RUNDIR/gpu_mem.csv" &
    MONITOR=$!
    trap 'kill "$MONITOR" 2>/dev/null || true' EXIT
fi""")
    return src


def setting(shell, key):
    return re.search(rf"^{key}=(\S+)", shell, re.M)[1]


def prepare(cluster, ensemble, direction, dest, *, stream=None, cfg=1002, full=False,
            variant="resident", fine=None, pool=False):
    if direction == "xyz":
        if ensemble != "a06m310" or variant != "resident" or stream:
            raise ValueError("Joint xyz requires a06m310 resident mode")
        return prepare_joint(cluster, dest, cfg, full, fine, pool)
    if (fine or pool) and (ensemble != "a06m310" or variant != "resident"):
        raise ValueError("Solver experiments require a06m310 resident mode")
    if ensemble == "a09m310" and stream not in ("d", "e"):
        raise ValueError("Choose --stream d or e on a09m310")
    if ensemble != "a09m310" and stream:
        raise ValueError("--stream is only for a09m310")
    match = f"*_stream_{stream}_direction_{direction}" if stream else f"*_direction_{direction}"
    folder, = (FINAL[cluster] / ensemble).glob(match)
    script, = folder.glob("2pt*.sh")
    shell = script.read_text()
    main, setup, smear = [folder / setting(shell, k) for k in ("SCRIPT", "SETUP", "SMEAR")]
    comm = (folder / setting(shell, "COMM")).resolve()
    files = {p.name: p.read_text() for p in (smear, comm, HERE / "source_rhs.py", HERE / "measure.py")}
    files[setup.name] = setup_copy(setup.read_text(), ensemble, cfg, full)
    delta = cluster == "delta"
    copies = {}
    for mode in ("reference", variant):
        candidate = mode != "reference"
        files[main.name] = main_copy(main.read_text(), mode, smear.stem, delta, fine if candidate else None)
        for name, content in files.items():
            compile(content, name, "exec")
        files["bench.sh"] = launcher(shell, delta, ensemble, mode, pool and candidate)
        copies[mode] = files.copy()
        del files["bench.sh"]
    dest.mkdir(parents=True, exist_ok=False)
    for mode, outputs in copies.items():
        (dest / mode / "logs").mkdir(parents=True)
        for name, content in outputs.items():
            (dest / mode / name).write_text(content)
    return folder


def _axis_code(path):
    # Compare executable statements, including strings containing '#'.
    # The original root differs by direction and is overridden in all copies.
    return [dump(node) for node in parse(path.read_text()).body
            if not (isinstance(node, Assign) and isinstance(node.targets[0], Name)
                    and node.targets[0].id == "current_dir")]


def prepare_joint(cluster, dest, cfg, full, fine, pool):
    # Generate all three references from their own originals. Use the z
    # candidate as template only after checking the inputs coincide.
    with TemporaryDirectory() as tmp:
        dirs = [Path(tmp) / d for d in "xyz"]
        for d, folder in zip("xyz", dirs):
            prepare(cluster, "a06m310", d, folder, cfg=cfg, full=full, fine=fine, pool=pool)
        job = dirs[2] / "resident"
        shell = (job / "bench.sh").read_text()
        for key in ("SCRIPT", "SETUP", "SMEAR", "COMM"):
            name = setting(shell, key)
            reference = _axis_code(job / name)
            if any(_axis_code(folder / "resident" / name) != reference for folder in dirs[:2]):
                raise ValueError(f"Direction copies differ in {name}")
        main = job / setting(shell, "SCRIPT")
        src = joint_main(main.read_text(), cluster == "delta")
        compile(src, main.name, "exec")
        main.write_text(src)
        shell = sub(shell, r"^\[ .*BOOST_DIRECTION.*refused:.*$", "")
        shell = sub(shell, r"^BOOST_DIRECTION=z .*", "BOOST_DIRECTION=xyz")
        (job / "bench.sh").write_text(shell.replace("direction_z", "direction_xyz")
                                       .replace("ab_resident", "ab_xyz")
                                       .replace("PT2_AB resident", "PT2_AB xyz"))
        dest.mkdir(parents=True, exist_ok=False)
        for d, folder in zip("xyz", dirs):
            copytree(folder / "reference", dest / ("reference_" + d))
        copytree(job, dest / "xyz")
    return FINAL[cluster] / "a06m310"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cluster", choices=FINAL)
    parser.add_argument("ensemble", choices=("a06m310", "a04m310", "a09m310"))
    parser.add_argument("direction", choices=("x", "y", "z", "xyz"))
    parser.add_argument("dest", type=Path, help="new directory, preferably on scratch")
    parser.add_argument("--cfg", type=int, required=True, help="gauge number, not list index")
    parser.add_argument("--stream", choices=("d", "e"))
    parser.add_argument("--variant", choices=("resident", "reuse"), default="resident")
    parser.add_argument("--full", action="store_true", help="use all sources, keep checkpoint/restart")
    parser.add_argument("--fine", type=int, choices=(4, 6), help="experiment with fine-level nu_post")
    parser.add_argument("--pool", action="store_true", help="experimental QUDA device pool, check peak memory")
    args = parser.parse_args()
    base = prepare(**vars(args))
    print(f"Built {args.dest} from {base}. No jobs submitted.")
