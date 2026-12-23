#SOLVER SETTINGS TEST (2026-12-23): times only the solves of the a06m310 2pt code, for one setting of the MPI grid, grid_map, multigrid blocks and memory pool
#(TEST_SETTING, table in the setup). Mass, clover, tolerance 1e-8, precisions, multigrid passes, gauge field and boosted sources are the production's.
#For 3 source positions it solves the boosted source with -k and +k (72 solves) and saves two numbers per time slice that must not depend on the setting:
#the sum of |S|^2 and the zero-momentum sum of S. The first position tunes the kernels; the comparison uses the other two.
import os
import sys
import numpy as np
import cupy as cp
from mpi4py import MPI
from time import perf_counter
from cupy.cuda.runtime import deviceSynchronize
from pyquda_utils import core, io
from coulomb_smearing_myownfft import coulomb_boosted_source                          # works on every MPI grid
from pt2_comm_tools_pair_gridmap import release_cupy_cache, log_gpu_memory
from setup_solver_settings_test_a06m310_streama_delta import *

cfg = cfg_list[0]
t_src, x_src, y_src, z_src = delta_params.make_sources(cfg_list)
delta_params.init_quda(quda_resource_path)
latt_info = delta_params.make_latt_info()                                             # stops if PyQUDA uses another grid than the setup's
log = core.getLogger().info
log(f"TEST SETTING {test_setting}: grid {delta_params.grid_size}, grid_map {delta_params.grid_map}, blocks {delta_params.multigrid}, memory pool {os.environ['QUDA_ENABLE_DEVICE_MEMORY_POOL']}, tol {delta_params.tol}")
dirac = delta_params.make_dirac_nocheck(latt_info)
nu_post = list(dirac.multigrid.param.nu_post)                                         # as the production: 4 smoothing sweeps on the middle level
nu_post[1] = 4
dirac.multigrid.param.nu_post = nu_post

#======== gauge field, HYP, two multigrid setup passes (the production's lines) ========
gauge = io.readNERSCGauge(f"{gauge_file_prefix}.{cfg}", checksum=True, link_trace=True, plaquette=False)      # fixed with GLU
gauge.hypSmear(delta_params.hyp_n_steps, delta_params.hyp_alpha1, delta_params.hyp_alpha2, delta_params.hyp_alpha3, delta_params.hyp_dir_ignore,
               delta_params.hyp_compute_plaquette, delta_params.hyp_compute_qcharge)
log(f"plaq_hyp_after = {gauge.plaquette()}")
release_cupy_cache()
for name in ["LOAD GAUGE AND MULTIGRID SETUP", "SECOND MULTIGRID SETUP PASS"]:
    deviceSynchronize()
    s = perf_counter()
    dirac.loadGauge(gauge)
    deviceSynchronize()
    log(f"{name}: {perf_counter() - s} secs")
gauge = None
release_cupy_cache()
log_gpu_memory("AFTER SECOND SETUP PASS")

#======== solves ========
rho_T, rho_z, frac = delta_params.smear_list[0]                                       # the boosted smearing
k = delta_params.k_list[0]
norm, trace = [], []                                                                  # one entry per position and boost sign
for z0 in z_src[0]:
    src_pos = [x_src[0][0], y_src[0][0], z0, t_src[0][0]]
    for sign in [-1, +1]:
        source = coulomb_boosted_source(latt_info, sign * k, src_pos, rho_T, rho_z, "z")
        MPI.COMM_WORLD.Barrier()
        deviceSynchronize()
        s = perf_counter()
        solution = core.invertPropagator(dirac, source, mrhs=1)                       # 12 solves, one column at a time
        deviceSynchronize()
        MPI.COMM_WORLD.Barrier()
        log(f"TWELVE SOLVES at {src_pos}, {sign:+d}k: {perf_counter() - s} secs")
        source = None
        data = solution.data                                                          # (2, Lt_local, Lz, Ly, Lx//2, spin, spin, color, color)
        norm.append(core.gatherLattice(cp.sum(cp.abs(data)**2, axis=(0, 2, 3, 4, 5, 6, 7, 8)).get(), [0, -1, -1, -1]))      # (GLt,) on rank 0
        trace.append(core.gatherLattice(cp.sum(data, axis=(0, 2, 3, 4)).get(), [0, -1, -1, -1]))                             # (GLt, 4, 4, 3, 3) on rank 0
        solution = data = None
        log_gpu_memory("AFTER INVERT")
        release_cupy_cache()
if latt_info.mpi_rank == 0:
    np.savez(f"{current_dir}/solutions.npz", norm=np.array(norm), trace=np.array(trace))
log("SOLVER SETTINGS TEST FINISHED")
dirac.freeGauge()
