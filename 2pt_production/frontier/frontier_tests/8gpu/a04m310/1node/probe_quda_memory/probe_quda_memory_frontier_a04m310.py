#MEMORY PROBE (2026-11-30): QUDA's own GPU memory for a04m310 on ONE Frontier node (8 GCDs, grid [1,1,1,8], 64^3 x 24 sites per GCD).
#Question: does QUDA alone (gauge, clover, multigrid setup, one-column solves) stay well below the 68.7 GB of a GCD (target: under ~60 GB)?
#If not, a04 cannot run on one node even if every propagator, phase and contraction array were kept in host memory.
#Steps: those of the 2pt main (read the gauge field, HYP, loadGauge = gauge + clover + multigrid setup, solve), without the Coulomb gauge
#fixing (QUDA's memory for the Dirac operator does not depend on the gauge) and without any propagator, smearing or contraction: every source
#is one point-source column (one LatticeFermion, 192 bytes per site), solved with dirac.invert.
#Output: MEMORY lines in the .out log (unix time, GPU used on rank 0's GCD from memGetInfo, cupy pool) to line up with gpu_mem.csv in the run
#folder (rocm-smi of all 8 GCDs every ~2 s, with the unix time), and the SOLVE times.
import sys
import time
import traceback
from mpi4py import MPI
from pyquda_utils import core, io, source
from cupy.cuda.runtime import deviceSynchronize
from pt2_comm_tools import release_cupy_cache, log_gpu_memory      # tools/pt2_comm_tools.py
from sepq_2pt_setup_frontier_a04m310 import delta_params, cfg_list, gauge_file_prefix, quda_resource_path

#STOP ON ERROR: as in the 2pt main, an error on any rank (for example out of memory) ends the whole job at once
def abort_on_error(exc_type, exc_value, exc_tb):
    traceback.print_exception(exc_type, exc_value, exc_tb)
    sys.stderr.flush()
    MPI.COMM_WORLD.Abort(1)
sys.excepthook = abort_on_error

def memory(tag):
    deviceSynchronize()
    log_gpu_memory(f"MEMORY {tag} (unix time {time.time():.0f})")


#QUDA and the Dirac operator, as in the 2pt main (multigrid self-test off)
delta_params.init_quda(quda_resource_path)
latt_info = delta_params.make_latt_info()
dirac = delta_params.make_dirac_nocheck(latt_info)
memory("after QUDA init")

#gauge field of the first cfg (a host array), then HYP as in the 2pt main
cfg = cfg_list[0]
gauge = io.readMILCGauge(f"{gauge_file_prefix}.{cfg}", checksum=True, reunitarize_sigma=1e-6)
memory(f"after reading cfg {cfg}")
gauge.hypSmear(delta_params.hyp_n_steps, delta_params.hyp_alpha1, delta_params.hyp_alpha2, delta_params.hyp_alpha3, delta_params.hyp_dir_ignore,
               delta_params.hyp_compute_plaquette, delta_params.hyp_compute_qcharge)
memory("after HYP")

#LOAD GAUGE: QUDA's gauge copies, the clover term and the multigrid setup (the step expected to be the highest)
release_cupy_cache()
dirac.loadGauge(gauge)
gauge = None
release_cupy_cache()
memory("after loadGauge (gauge, clover, multigrid setup)")

#three one-column solves: the first one includes QUDA's tuning; source and solution stay on the GPU until the MEMORY line
for i, (spin, color) in enumerate([(0, 0), (1, 1), (2, 2)]):
    b = source.point(latt_info, [0, 0, 0, 0], spin, color)
    s = time.perf_counter()
    x = dirac.invert(b)
    deviceSynchronize()
    core.getLogger().info(f"SOLVE {i} (spin {spin}, color {color}): {time.perf_counter() - s:.1f} secs")
    memory(f"after solve {i} (one source and one solution column on the GPU)")
    b = x = None
    release_cupy_cache()

memory("end")
core.getLogger().info("PROBE FINISHED")
