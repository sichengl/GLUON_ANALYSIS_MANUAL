"""Optional a06 writer test in fresh temporary folders. Run as a script.

CPU fixture only. Visits both ranks with saved slices and one inactive rank.
PT2_ALL_RANKS=1 also executes the 33 remaining inactive ranks.
"""

import ctypes
import gc
import hashlib
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS, ModuleType
from unittest.mock import patch

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np
from compare import compare
from prepare import prepare
from test_measure import Info as Base, phase, matrix
from test_source_rhs import Batch, invert


def check(cluster, root):
    prepare(cluster, "a06m310", "xyz", root, cfg=1002)
    for axis in ("x", "y", "z", "xyz"):
        job = root / ("xyz" if axis == "xyz" else "reference_" + axis)
        subprocess.run([sys.executable, "-B", __file__, "--fixture", str(job), axis], check=True)
    for axis in "xyz":
        pattern = f"results/*_direction_{axis}_*/cfg1002"
        (ref,) = (root / ("reference_" + axis)).glob(pattern)
        (got,) = (root / "xyz").glob(pattern)
        if not compare(ref, got, 1e-12):
            raise SystemExit(f"Failed {cluster} {axis}")


if __name__ != "__main__":
    raise ImportError("Run smoke.py in a standalone interpreter")
if len(sys.argv) == 1:
    with TemporaryDirectory() as scratch:
        for name in ("delta", "frontier"):
            check(name, Path(scratch) / name)
    sys.exit(0)

if len(sys.argv) != 4 or sys.argv[1] != "--fixture":
    raise SystemExit("Usage: python smoke.py")
job, axis = Path(sys.argv[2]).resolve(), sys.argv[3]
(script,) = job.glob("2pt*.py")
(setup,) = job.glob("setup_2pt*.py")
assert "a06m310" in script.name
assert not (job / "results").exists()
os.environ["PT2_AB_ROOT"] = str(job)
sys.path.insert(0, str(job))
sys.modules.pop("measure", None)
sys.modules.pop("source_rhs", None)


def noop(*a, **k):
    pass


def module(name, **attrs):
    obj = ModuleType(name)
    vars(obj).update(attrs)
    sys.modules[name] = obj
    return obj


class Device(np.ndarray):
    __module__ = "numpy"

    def get(self):
        return np.asarray(self).copy()


def device(f):
    def wrapper(*a, **kw):
        return f(*a, **kw).view(Device)

    return wrapper


pool = NS(total_bytes=lambda: 0, used_bytes=lambda: 0, free_all_blocks=noop)
runtime = module("cupy.cuda.runtime", deviceSynchronize=noop, memGetInfo=lambda: (0, 0))
cuda = module("cupy.cuda", runtime=runtime)
fft = NS(fftn=np.fft.fftn, ifftn=np.fft.ifftn, config=NS(get_plan_cache=lambda: NS(clear=noop)))
cp = module(
    "cupy",
    __getattr__=lambda name: getattr(np, name),
    zeros=device(np.zeros),
    empty=device(np.empty),
    asarray=device(np.array),
    asnumpy=np.asarray,
    fft=fft,
    cuda=cuda,
    get_array_module=lambda a: np,
    get_default_memory_pool=lambda: pool,
)


class Driver:
    def cuCtxGetCacheConfig(self, p):
        p._obj.value = 2
        return 0

    def cuCtxSetCacheConfig(self, n):
        return 0


class Comm:
    def Barrier(self):
        pass

    def bcast(self, obj, root=0):
        return False if obj is None else obj

    def allreduce(self, val):
        return val

    def Abort(self, status):
        raise RuntimeError(f"abort {status}")


comm = Comm()
module("mpi4py", MPI=NS(COMM_WORLD=comm))


class Info(Base):
    grid_size = (1, 1, 1, 36)
    global_size = (4, 4, 4, 144)
    global_volume = 4**3 * 144
    field_shape = (2, 4, 4, 4, 2)
    mpi_comm = comm

    def __init__(self, shape, *args, **kwargs):
        assert tuple(shape) == self.global_size, shape
        super().__init__(rank)
        self.mpi_rank = rank


class Prop:
    def __init__(self, info, data=None):
        self.data = cp.zeros(info.field_shape + (4, 4, 3, 3), "<c16") if data is None else cp.asarray(data)

    def setFermion(self, x, s, c):
        self.data[..., :, s, :, c] = x.data


invert.__globals__["LatticePropagator"] = Prop


class Gauge:
    data = np.broadcast_to(np.eye(3, dtype=complex), (4,) + Info.field_shape + (3, 3))

    def copy(self):
        return self

    def plaquette(self):
        return 1.0

    fixingOVR = hypSmear = noop


seeds = []


class Dirac:
    def __init__(self, info, *a, **k):
        self.latt_info = info
        self.multigrid = NS(
            param=NS(
                n_block_ortho=[1] * 5,
                nu_pre=[0] * 5,
                nu_post=[8] * 5,
                coarse_solver_tol=[0.25] * 5,
                coarse_solver_maxiter=[16] * 5,
                setup_maxiter_refresh=[100] * 5,
            )
        )

    def invertMultiSrcRestart(self, b, restart):
        global count
        assert restart == 0
        x = Batch(self.latt_info, b.L5)
        for i in range(b.L5):
            if rank == 35:
                assert np.any(b[i].data)
                # Deterministic test propagator for each actual RHS. Stable
                # across joint and independent runs even when solve order changes.
                digest = hashlib.sha256(b[i].data.tobytes()).digest()
                seeds.append(int.from_bytes(digest[:8], "little"))
            else:
                assert not np.any(b[i].data)
            rng = np.random.default_rng([seeds[count], rank])
            x[i].data[:] = rng.normal(size=x[i].data.shape) + 1j * rng.normal(size=x[i].data.shape)
            count += 1
        return x

    loadGauge = freeGauge = noop


memory = {}


def gather(data, axes):
    global ng
    assert axes == [data.ndim - 1, -1, -1, -1], axes
    ng += 1
    if rank == 35:
        memory[ng] = data.copy()
    if rank:
        return None
    # t0=143 and tsep=0,1,2 keep only times 141..143 and 0..1.
    # Discard unused ranks at gather to bound the memory footprint.
    full = np.zeros(data.shape[:-1] + (144,), dtype=data.dtype)
    full[..., :4] = data
    full[..., -4:] = memory.pop(ng)
    return full


def log(msg):
    if rank == 0 and any(x in str(msg) for x in ("SOURCE POSITION", "END CFG", "SKIP", "BENCHMARK WALL")):
        print(msg, flush=True)


core = module(
    "pyquda_utils.core",
    getLogger=lambda: NS(info=log),
    init=noop,
    LatticeInfo=Info,
    getDirac=Dirac,
    gatherLattice=gather,
    invertPropagator=invert,
    LatticePropagator=Prop,
    MultiLatticeFermion=Batch,
)
module(
    "pyquda_utils",
    core=core,
    io=NS(readMILCGauge=lambda *a, **k: Gauge()),
    phase=phase,
    gamma=NS(gamma=matrix),
)
fields = module("pyquda.field", LatticePropagator=Prop, MultiLatticeFermion=Batch)
module("pyquda", field=fields)
module("pyquda.enum_quda", QudaBoolean=NS(QUDA_BOOLEAN_FALSE=False))
module("tqdm", tqdm=lambda it, **k: it)

src = setup.read_text()
for attr, value in dict(
    GLs=4,
    grid_size=[1, 1, 1, 36],
    tsep_max=3,
    t_base="np.array([143])",
    x_base="np.array([1])",
    y_base="np.array([1])",
    z_base="np.array([1])",
).items():
    src, n = re.subn(
        r"^delta_params\." + attr + r"\s*=.*$", f"delta_params.{attr} = {value}", src, count=1, flags=re.M
    )
    assert n == 1, attr
# Fake gauge inventory in this setup only. Keep the original gauge filename in attributes.
src = src.replace("import os\n", "os = _mock_os\n")
gauge_os = NS(
    path=NS(isdir=lambda path: True, join=os.path.join, getsize=lambda path: 4**3 * 144 * 4 * 18 * 4 + 96),
    listdir=lambda d: ["l48144f211b672m0048m024m286a.1002"],
    environ=os.environ,
)
setup_code = compile(src, str(setup), "exec")
sys.argv = [str(script), "--icfg", "0", "--n", "1", "--boost_direction", axis]
ranks = range(35, -1, -1) if os.getenv("PT2_ALL_RANKS") == "1" else (35, 1, 0)
old_cdll = ctypes.CDLL


def cdll(name, *args, **kw):
    return Driver() if name == "libcuda.so.1" else old_cdll(name, *args, **kw)


hook = sys.excepthook
for rank in ranks:
    count = ng = 0
    setup_mod = module(setup.stem, _mock_os=gauge_os)
    exec(setup_code, vars(setup_mod))
    setup_mod.os = os
    assert setup_mod.current_dir.startswith(str(job))
    assert len(setup_mod.cfg_list) == 1 and setup_mod.cfg_list[0] == 1002
    try:
        with patch.object(ctypes, "CDLL", cdll):
            runpy.run_path(str(script), run_name="__main__")
    finally:
        sys.excepthook = hook
    if rank == 35:
        expected = count, ng
    assert (count, ng) == expected == ((84, 42) if axis == "xyz" else (36, 14)), (count, ng, expected)
    gc.collect()
assert not memory
print(job, axis, "ranks", len(ranks), "solves/gathers each", expected, "HDF5", len(list(job.rglob("*.h5"))))
