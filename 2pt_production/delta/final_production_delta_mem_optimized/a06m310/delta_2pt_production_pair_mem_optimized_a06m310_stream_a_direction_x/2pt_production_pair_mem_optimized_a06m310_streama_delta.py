import os
import shutil
import argparse
import h5py
import numpy as np
import cupy as cp
from opt_einsum import contract
from pyquda_utils import core, io, phase, gamma
from pyquda.field import LatticePropagator      # wraps the GPU copy of a solution kept in host memory
from time import perf_counter
from cupy.cuda.runtime import deviceSynchronize
from tqdm import tqdm
from coulomb_smearing_boost_direction_tchunk import coulomb_boosted_source, coulomb_boosted_sink, coulomb_gauge_theta      # the sink smearing can run on nt_chunk time slices at a time
from pt2_comm_tools_pair import make_eps, release_cupy_cache, log_gpu_memory      # tools/pt2_comm_tools_pair.py, copied into the run folder by the job script
from setup_2pt_production_pair_a06m310_streama_delta import *      # delta_params (the TwoPtParams of this run, with the pairs of every case), cfg list, smearing, notes, paths

import sys, traceback
from mpi4py import MPI

#STOP ON ERROR: an uncaught error on any rank prints its traceback and kills all ranks of this run at once, so the job ends as FAILED instead of
#hanging until walltime (PyQUDA's endQuda at exit waits for the other ranks, which are waiting in a collective for this one)
def abort_on_error(exc_type, exc_value, exc_tb):
    traceback.print_exception(exc_type, exc_value, exc_tb)
    sys.stderr.flush()
    MPI.COMM_WORLD.Abort(1)
sys.excepthook = abort_on_error

#2pt production with (p_f, p_i) pairs: pion and proton 2pt for the 3pt with the gluon operator. Every source position is solved with the boosted
#Coulomb-gauge smearing of each row of smear_list, sink smeared with every row and contracted with the gammas of gamma_ids: the full GEVP matrix
#(2 smearings x 3 gammas at source and sink). One Fourier sum over all momenta of pf_plain_list; each case of the setup takes the p_f column of
#its pairs and averages over the spatial sources with the weight exp(-i 2pi/Ls q.x_src), q = p_f - p_i. Output: one pion and one proton file per
#case and cfg; in each file one group per pair, pf_<x>_<y>_<z>_pi_<x>_<y>_<z>, with the datasets pt2_forward and pt2_backward.
#--boost_direction x, y or z is the lattice axis of the boost; every place that depends on it is marked DIRECTION.
#Delta a06 settings: QUDA's multigrid self-test off (make_dirac_nocheck), nu_post [8, 4, 8], a second multigrid setup pass, every solution
#kept in host memory until its sink smearing (sink smearing on nt_chunk time slices, in place), and the GPU cache preference set to 0
#for sink smearing and contraction (QUDA's value for everything else).
#The comments of the earlier versions of this file (its history) are in README.txt.
#MEMORY-OPTIMIZED VERSION (2026-12-21): copy of delta/final_decision_for_production_delta/a06m310/delta_2pt_production_pair_a06m310_stream_a_direction_x/2pt_production_pair_a06m310_streama_delta.py (md5 2f9926c8).
#The GPU memory of this version does not grow with the number of sink momenta (every changed line is marked MEMORY or SPEED):
#- the sink phase of a momentum is a product of one factor per lattice axis, so the GPU holds one small phase table per axis (phase_x,
#  phase_y, phase_z) instead of one array over all momenta of pf_plain_list (pf_phases_plain, 16 bytes per site and momentum), and the
#  Fourier sums run one axis at a time over the values each axis takes (the momentum grid: every momentum of pf_plain_list is a point of it);
#- the source gamma is applied on the momentum grid before each case takes the p_f of its pairs: no copy of the open spins for every pair;
#- the second Wick term of the proton is the first term with the source spins of quarks 1 and 3 exchanged: one site-local contraction less
#  (faster, the same memory; marked SPEED).
#Physics, solver, sources, smearings, output names and files are those of the base; the numbers agree with the base's to rounding.


parser = argparse.ArgumentParser()
parser.add_argument("--icfg", type=int, default=delta_params.icfg)      # starting position in cfg_list, e.g., icfg=100 means we start with the 100th cfg in the list, namely, 204+6*100=804
parser.add_argument("--n", type=int, default=delta_params.n_cfg)        # number of configs to measure in this one job
parser.add_argument("--boost_direction", type=str, default="z", choices=["x", "y", "z"])      # lattice axis of the boost
args = parser.parse_args()
boost_direction = args.boost_direction


#======== DIRECTION: the setup values that depend on the boost direction ========
#The setup is written for a boost along z. Its momentum lists (the pairs, pz_list, pf_plain_list) stay as they are: they are labels
#as seen from the boost direction, (a, b, c) with c along the boost.
# boost_direction x: the label (a, b, c) is the lattice momentum (c, a, b)
# boost_direction y: the label (a, b, c) is the lattice momentum (b, c, a)
assert delta_params.gamma_ids == [15, 7, 11], "this block expects the setup's gammas G5, G5G4, G3G5"
if boost_direction == "x":
    delta_params.k_list = [np.array([frac * delta_params.mom_max, 0, 0]) for rho_T, rho_z, frac in delta_params.smear_list]      # quark boost along x
    delta_params.gamma_ids = [15, 7, 14]                    # G5, G5G4, G1G5: the third gamma goes with the boost axis (z: Gamma(11) = G3G5)
    delta_params.x_base, delta_params.y_base, delta_params.z_base = delta_params.z_base, delta_params.x_base, delta_params.y_base      # the 8 sources with spacing 4 are along x
    pf_plain_lattice = [[pz, px, py] for px, py, pz in delta_params.pf_plain_list]      # the sink momenta on the lattice axes, for the sink phases
    boost_direction_note = ("boost along lattice x. The momentum labels of this file (pair names, pf_list, pi_list, pz_list, frame) are written as seen from the boost "
                            "direction, (a, b, c) with c along the boost: the label (a, b, c) is the lattice momentum (c, a, b). In the smearing and momentum "
                            "notes read z as lattice x: the width rho_z and the quark boost are along x. k_list, x_src_list, y_src_list, z_src_list, "
                            "gamma_list and the proton Dirac indices are lattice quantities")
if boost_direction == "y":
    delta_params.k_list = [np.array([0, frac * delta_params.mom_max, 0]) for rho_T, rho_z, frac in delta_params.smear_list]      # quark boost along y
    delta_params.gamma_ids = [15, 7, 13]                    # G5, G5G4, Gamma(13) = G5G2 = -G2G5: made G2G5 after make_gamma_list
    delta_params.x_base, delta_params.y_base, delta_params.z_base = delta_params.y_base, delta_params.z_base, delta_params.x_base      # the 8 sources with spacing 4 are along y
    pf_plain_lattice = [[py, pz, px] for px, py, pz in delta_params.pf_plain_list]
    boost_direction_note = ("boost along lattice y. The momentum labels of this file (pair names, pf_list, pi_list, pz_list, frame) are written as seen from the boost "
                            "direction, (a, b, c) with c along the boost: the label (a, b, c) is the lattice momentum (b, c, a). In the smearing and momentum "
                            "notes read z as lattice y: the width rho_z and the quark boost are along y. k_list, x_src_list, y_src_list, z_src_list, "
                            "gamma_list and the proton Dirac indices are lattice quantities. The third interpolator is G2G5 = -Gamma(13) of PyQUDA and its "
                            "proton source diquark is -C G2G5, so that all signs agree with the z and x files")
if boost_direction == "z":
    pf_plain_lattice = delta_params.pf_plain_list
    boost_direction_note = "boost along lattice z: all labels are lattice labels"
smear_tag = f"{smear_tag}_direction_{boost_direction}"      # folder and file names carry the direction (x, y and z): never the names of the old code


#======== configurations and sources of this job ========
icfg0 = args.icfg
n = args.n
measurement_list = cfg_list[icfg0::cfg_measure_spacing][:n]
t_src, x_src, y_src, z_src = delta_params.make_sources(measurement_list)


#======== QUDA initialization ========
delta_params.init_quda(quda_resource_path)
#the cache preference QUDA left in this process's CUDA context (job 24900427: 2). 0 none (the driver's default), 1 shared memory,
#2 L1 cache, 3 equal. cuCtxGetCacheConfig and cuCtxSetCacheConfig are the NVIDIA driver's calls, used as in contraction_rewrite_timing_test.
import ctypes
cuda_driver = ctypes.CDLL("libcuda.so.1")                                         # the NVIDIA driver library, already loaded by QUDA and cupy
cp.zeros(1)                                                                       # cupy uses the GPU, so its CUDA context is the current one (as in the timing test)
quda_cache_config = ctypes.c_int(-1)
cache_status = cuda_driver.cuCtxGetCacheConfig(ctypes.byref(quda_cache_config))
assert cache_status == 0 and quda_cache_config.value in (0, 1, 2, 3), f"cuCtxGetCacheConfig returned {cache_status}, value {quda_cache_config.value}"      # stop before any work
core.getLogger().info(f"CACHE PREFERENCE left by QUDA: {quda_cache_config.value}. Sink smearing and contraction run with 0, everything else with {quda_cache_config.value}")
latt_info = delta_params.make_latt_info()
if latt_info.mpi_rank == 0:
    print({**delta_params.make_run_parameters(n, t_src, x_src, y_src, z_src), "tsep_max": delta_params.tsep_max, "boost_direction": boost_direction})
dirac = delta_params.make_dirac_nocheck(latt_info)      # QUDA multigrid self-test off (make_dirac_nocheck in tools/pt2_comm_tools.py)
#nu_post = smoothing sweeps after every coarse correction, one entry per level: [fine grid, middle level, coarsest level, unused, unused].
#PyQUDA sets 8 on every level. Here the middle level gets 4 and the fine grid keeps 8 (the coarsest level has no smoother: its entry is not used).
#QUDA reads the values when the multigrid is built (first loadGauge). The smoother keeps nu_post work vectors, so this needs no extra GPU memory.
nu_post = list(dirac.multigrid.param.nu_post)      # PyQUDA's [8, 8, 8, 8, 8]
nu_post[1] = 4                                      # the middle level
dirac.multigrid.param.nu_post = nu_post
core.getLogger().info(f"MULTIGRID n_block_ortho {dirac.multigrid.param.n_block_ortho}")      # the value in use, for the log
core.getLogger().info(f"MULTIGRID PARAMS blocks {delta_params.multigrid} nu_pre {dirac.multigrid.param.nu_pre} nu_post {dirac.multigrid.param.nu_post} coarse_solver_tol {dirac.multigrid.param.coarse_solver_tol} coarse_solver_maxiter {dirac.multigrid.param.coarse_solver_maxiter} setup_maxiter_refresh {dirac.multigrid.param.setup_maxiter_refresh}")      # the values in use, for the log


#======== gamma matrices, epsilon tensor, containers (cupy arrays: after core.init) ========
gamma_list, gamma_names = delta_params.make_gamma_list()                   # the interpolators Gamma(n), n in delta_params.gamma_ids, and their names
#DIRECTION: PyQUDA's Gamma(13) is G5G2 = -G2G5. With the minus sign the third interpolator is G2G5, the same convention as G3G5 (z) and G1G5 (x)
if boost_direction == "y":
    gamma_list[2] = -gamma_list[2]
    gamma_names[2] = "G2G5"
G4, G5, charge = gamma.gamma(8), gamma.gamma(15), gamma.gamma(10)     # g4, g5 and C = g2 g4, in PyQUDA's DeGrand-Rossi convention
#the gamma factors of every interpolator, made once here (after the DIRECTION line above, so that G2G5 has its sign), 2026-12-21:
#sink (C Gamma, G5 Gamma) and source (Gamma_bar G5, -Gamma_bar C) with Gamma_bar = G4 Gamma^dagger G4. The proton source diquark -Gamma_bar C
#equals C Gamma for G5, G5G4, G3G5 and G1G5, and gives the same rule for G2G5 (y), for which C G2G5 = +Gamma_bar C (C = g2 g4 contains g2)
gamma_bar_list = [G4 @ g.conj().T @ G4 for g in gamma_list]
sink_factors = [(charge @ g, G5 @ g) for g in gamma_list]
source_factors = [(g @ G5, -g @ charge) for g in gamma_bar_list]
parity_p = (gamma.gamma(0) + gamma.gamma(8)) / 2                      # (1 + g4) / 2
parity_m = (gamma.gamma(0) - gamma.gamma(8)) / 2                      # (1 - g4) / 2
eps_color = make_eps()
site = ["eo", "t", "z", "y", "x"]      # index names of a lattice site in the contractions: even-odd half, local t, z, y, x (x halved); a propagator is (site, snk_spin, src_spin, snk_color, src_color)
corr_dic = delta_params.make_containers_one_tsrc(latt_info)
#MEMORY: the momentum grid. The sink phase exp(-2pi i p.(x - x_src)/L) of a momentum p = (px, py, pz) is phase_x[px] phase_y[py] phase_z[pz],
#so the Fourier sums run over the values that each lattice axis takes in pf_plain_lattice (mom_values) and give every point (px, py, pz)
#of that grid; every momentum of pf_plain_list is one grid point (the production pairs: 5 x 5 values across the boost x 11 along it = the 275 momenta)
mom_values = []                                 # [values of px, values of py, values of pz], sorted. DIRECTION: lattice axes
for mu in range(3):
    mom_values.append(sorted(set(p[mu] for p in pf_plain_lattice)))
n_px, n_py, n_pz = len(mom_values[0]), len(mom_values[1]), len(mom_values[2])
#for every case: q = p_f - p_i of each pair, and the grid point of its p_f in the Fourier sums (on this GPU)
plain_column = {}                               # momentum label -> its position in pf_plain_list (and pf_plain_lattice)
for column, p in enumerate(delta_params.pf_plain_list):
    plain_column[p] = column
q_pair = {}
pf_grid = {}
for case, case_pairs in delta_params.pairs.items():
    q_list = []
    grid_list = []
    for pf, pi in case_pairs:
        q_list.append([pf[0] - pi[0], pf[1] - pi[1], pf[2] - pi[2]])
        pf_lattice = pf_plain_lattice[plain_column[pf]]                                   # DIRECTION: the lattice momentum of the label p_f
        grid_list.append([mom_values[mu].index(pf_lattice[mu]) for mu in range(3)])       # MEMORY: its grid point
    q_pair[case] = np.array(q_list)                     # (pair, 3): q = p_f - p_i
    pf_grid[case] = cp.asarray(np.array(grid_list).T)   # (3, pair): index of px, of py and of pz of p_f in mom_values. MEMORY
mom_phase = phase.MomentumPhase(latt_info)      # MEMORY: only its site coordinates mom_phase.x are used: x, y, z, t of every site (even-odd layout)


#======== output: one pion and one proton file per case and cfg ========
gevp_dir = f"{current_dir}/{smear_tag}_GEVP_sepq_{len(delta_params.t_base) * n_spatial_src}src_phyp_fb_tsep{delta_params.tsep_max}"      # new directory: never mixed with the full-time files of *_tsrcsave.py
frame_note = {   # the frame of each case, written into its files (every pair: p_f and p_i in its name, pf_list and pi_list)
    "forward":    "forward: p_f = p_i = (0,0,pz)",
    "sym_0xi":    "symmetric frame, qz = 0: P = (p_f + p_i)/2 = (0,0,pz), p_f = P + q/2, p_i = P - q/2",
    "sym_non0xi": "symmetric frame, qz != 0: P = (p_f + p_i)/2 = (0,0,pz), p_f = P + q/2, p_i = P - q/2",
    "asy_0xi":    "asymmetric frame, qz = 0: p_i = (0,0,pz), p_f = p_i + q, and swapped: p_f = (0,0,pz), p_i = p_f - q",
    "asy_non0xi": "asymmetric frame, qz != 0: p_i = (0,0,pz), p_f = p_i + q, and swapped: p_f = (0,0,pz), p_i = p_f - q",
    "Equal_energy_perp_q": "equal energy, q perpendicular to the boost: |p_f,T| = |p_i,T|, p_f,z = p_i,z, E_f = E_i, xi = 0, t = -q_T^2",
    "plain":      "plain 2pt, q = 0: (p, p) at every p_f and p_i of the other cases",
}
#the notes written into the .h5 attributes (smearing_note, gauge_fix_note, momentum_note, source_note, time_reflection_note, time_index_note) are in the setup file

#======== saving per t_src ========
file_list = [(case, particle) for case in delta_params.pairs for particle in ["pion", "proton"]]

def h5_name(cfg_dir, case, particle, cfg):
    return f"{cfg_dir}/{particle}_{smear_tag}_GEVP_sepq_pair_{case}_phyp_fb_tsep{delta_params.tsep_max}_cfg{cfg}.h5"

def part_name(cfg_dir, case, particle, cfg, t_idx, pt2):
    return f"{cfg_dir}/parts/{particle}_{smear_tag}_GEVP_sepq_{case}_phyp_fb_tsep{delta_params.tsep_max}_cfg{cfg}_t{t_idx}_{pt2}.npy"

def all_on_disk(names):
    #rank 0 checks and tells the other ranks, so that every rank skips the same work (gatherLattice is collective)
    found = all(os.path.exists(name) for name in names) if latt_info.mpi_rank == 0 else None
    return latt_info.mpi_comm.bcast(found, root=0)

for i_cfg, cfg in tqdm(enumerate(measurement_list),desc=f"Processing cfgs"):

    cfg_dir = f"{gevp_dir}/cfg{cfg}"
    if all_on_disk([h5_name(cfg_dir, case, particle, cfg) for case, particle in file_list]):
        core.getLogger().info(f"SKIP CFG #{cfg}: its .h5 files are already saved")
        continue
    if latt_info.mpi_rank == 0:
        os.makedirs(f"{cfg_dir}/parts", exist_ok=True)      # also creates gevp_dir and cfg_dir

    for key in corr_dic:
        corr_dic[key][...] = 0
    prop1 = prop2 = prop1_inv_host = prop2_inv_host = phase_x = phase_y = phase_z = None      # drop the previous cfg's arrays before QUDA works on the new gauge field
    release_cupy_cache()

    #READ GAUGE
    deviceSynchronize()
    s = perf_counter()
    gauge_file = f"{gauge_file_prefix}.{cfg}"
    gauge = io.readMILCGauge(gauge_file,checksum=True, reunitarize_sigma=1e-6)
    deviceSynchronize()
    core.getLogger().info(f"READ GAUGE #{cfg}: {perf_counter() - s} secs")

    #COULOMB GAUGE FIXING of the unsmeared links
    deviceSynchronize()
    s = perf_counter()
    gauge.fixingOVR(gauge_dir=delta_params.gauge_fix_dir, Nsteps=delta_params.gauge_fix_Nsteps, verbose_interval=delta_params.gauge_fix_verbose_interval,
                    relax_boost=delta_params.gauge_fix_relax_boost, tolerance=delta_params.gauge_fix_tolerance,
                    reunit_interval=delta_params.gauge_fix_reunit_interval, stopWtheta=delta_params.gauge_fix_stopWtheta)     # overrelaxation, since QUDA's FFT method runs on one GPU only
    theta = coulomb_gauge_theta(latt_info, gauge)
    deviceSynchronize()
    core.getLogger().info(f"COULOMB GAUGE FIXING: {perf_counter() - s} secs, theta {theta:.3e}")
    if theta > 2e-6:                                # QUDA stops silently after Nsteps; cfg 204 ends at 7.8e-9, cfg 306 at 1.5e-6 after 20000 steps
        core.getLogger().info(f"SKIP CFG #{cfg}: Coulomb gauge fixing stopped at theta {theta:.3e} after {delta_params.gauge_fix_Nsteps} steps")
        continue                                    # theta is an allreduce, so every rank skips the same cfg

    #HYP on the gauge-fixed links: HYP is gauge covariant, so the propagators live in the same Coulomb gauge as the smearing
    deviceSynchronize()
    s = perf_counter()
    gauge_hyp = gauge.copy()
    del gauge
    core.getLogger().info(f"DOING HYP SMEARING")
    core.getLogger().info(f"plaq_hyp_before = {gauge_hyp.plaquette()}")
    gauge_hyp.hypSmear(delta_params.hyp_n_steps, delta_params.hyp_alpha1, delta_params.hyp_alpha2, delta_params.hyp_alpha3, delta_params.hyp_dir_ignore,
                       delta_params.hyp_compute_plaquette, delta_params.hyp_compute_qcharge)
    deviceSynchronize()
    core.getLogger().info(f"plaq_hyp_after = {gauge_hyp.plaquette()}")
    core.getLogger().info(f"HYP SMEAR: {perf_counter() - s} secs")

    #LOAD GAUGE (also builds the multigrid setup)
    release_cupy_cache()
    deviceSynchronize()                                 # the multigrid setup is timed
    s = perf_counter()
    dirac.loadGauge(gauge_hyp)
    deviceSynchronize()
    core.getLogger().info(f"LOAD GAUGE AND MULTIGRID SETUP: {perf_counter() - s} secs")
    log_gpu_memory("AFTER MULTIGRID SETUP")             # GPU memory with the setup in place, before any propagator exists
    #second pass of the multigrid setup on the same links. Loading the same gauge field again does not start a new setup:
    #QUDA keeps the null vectors of the first pass, iterates each of them further (at most setup_maxiter_refresh = 100 iterations, against
    #up to 1000 in the first pass) and rebuilds the coarse operators from them (PyQUDA loadMultigrid -> updateMultigridQuda -> MG::reset).
    #It is what every later cfg of a job already does with the vectors of the cfg before it. No new arrays: the memory line below
    #should equal the one above.
    deviceSynchronize()
    s = perf_counter()
    dirac.loadGauge(gauge_hyp)
    deviceSynchronize()
    core.getLogger().info(f"SECOND MULTIGRID SETUP PASS: {perf_counter() - s} secs")
    log_gpu_memory("AFTER SECOND SETUP PASS")
    gauge_hyp = None                                    # QUDA keeps its own copies of the links, and the Coulomb smearing uses no links
    release_cupy_cache()

    for t_idx, t0 in enumerate(t_src[i_cfg]):
        if all_on_disk([part_name(cfg_dir, case, particle, cfg, t_idx, pt2) for case, particle in file_list for pt2 in delta_params.fb_index]):
            core.getLogger().info(f"SKIP T_SRC {t0}: already saved")
            continue
        for key in corr_dic:
            corr_dic[key][...] = 0                              # the containers hold one t_src: start it from zero
        for x_idx, x0 in enumerate(x_src[i_cfg]):
            for y_idx, y0 in enumerate(y_src[i_cfg]):
                for z_idx, z0 in enumerate(z_src[i_cfg]):

                    deviceSynchronize()
                    inner_loop = perf_counter()
                    core.getLogger().info(f"INNER LOOP STARTS")

                    src_pos = [x0, y0, z0, t0]
                    core.getLogger().info(f"SOURCE POSITION = {src_pos}")
                    #the sink phases are made after the solves of each source smearing (below), so that they are not on the GPU during an inversion
                    phase_x = phase_y = phase_z = None                                                     # drop the previous source position's phases first
                    #source weights exp(-i 2pi/Ls q.x_src) / n_spatial_src, one per pair of each case, q = p_f - p_i
                    #DIRECTION: the pairs are labels as seen from the boost direction, so the source position is written the same way: then q.x is the lattice product
                    if boost_direction == "x":
                        x_vec = np.array([y0, z0, x0])
                    if boost_direction == "y":
                        x_vec = np.array([z0, x0, y0])
                    if boost_direction == "z":
                        x_vec = np.array([x0, y0, z0])
                    src_phase = {}                  # case -> (pair,)
                    for case in delta_params.pairs:
                        src_phase[case] = cp.asarray(np.exp(src_phase_sign * 1j * 2 * np.pi / delta_params.GLs * (q_pair[case] @ x_vec)) / n_spatial_src)

                    for i_src, (rho_T_src, rho_z_src, frac_src) in enumerate(delta_params.smear_list):
                        k_src = delta_params.k_list[i_src]

                        #SRC: boosted Gaussian in Coulomb gauge, -k for prop1 and +k for prop2
                        #prop1 is conjugated, and will be used for anti-quark
                        #prop2 is not conjugated, and will be used for quark
                        prop1 = prop2 = prop1_inv_host = prop2_inv_host = phase_x = phase_y = phase_z = None      # drop the previous source smearing's arrays before allocating new ones (+ phases, host copies)
                        deviceSynchronize()
                        s = perf_counter()
                        core.getLogger().info(f"SRC SMEARING: {smear_names[i_src]} rho_T {rho_T_src} rho_z {rho_z_src}, frac {frac_src}")
                        source = coulomb_boosted_source(latt_info, -k_src, src_pos, rho_T_src, rho_z_src, boost_direction)
                        deviceSynchronize()
                        core.getLogger().info(f"SOURCE SMEAR: {perf_counter() - s} secs")

                        #INVERT. the +k source is made only after the -k solve, and every solution waits in host memory
                        #(prop1_inv_host, prop2_inv_host: numpy arrays) until its sink smearing, so the GPU holds at most one source and one solution
                        deviceSynchronize()
                        release_cupy_cache()
                        s = perf_counter()
                        core.getLogger().info(f"SOLVING DIRAC EQ")
                        prop1_inv_host = core.invertPropagator(dirac, source, mrhs=delta_params.mrhs).data.get()
                        source = None
                        if np.any(k_src):
                            release_cupy_cache()
                            source = coulomb_boosted_source(latt_info, +k_src, src_pos, rho_T_src, rho_z_src, boost_direction)
                            prop2_inv_host = core.invertPropagator(dirac, source, mrhs=delta_params.mrhs).data.get()
                            source = None
                        else:
                            prop2_inv_host = prop1_inv_host
                        release_cupy_cache()
                        core.getLogger().info(f"INVERT 2 propagagors: {perf_counter() - s} secs")
                        log_gpu_memory("AFTER INVERT")
                        #sink phases, one table per lattice axis (MEMORY: instead of one array over all momenta); conjugated so that the label is the physical momentum (made after the solves)
                        phase_x = cp.exp(-2j * np.pi / delta_params.GLs * cp.asarray(mom_values[0]).reshape(-1, 1, 1, 1, 1, 1) * (mom_phase.x[0] - x0))      # (px, 2, Lt_local, Lz, Ly, Lx//2): x of every site. MEMORY
                        phase_y = cp.exp(-2j * np.pi / delta_params.GLs * cp.outer(cp.asarray(mom_values[1]), mom_phase.x[1, 0, 0, 0, :, 0] - y0))           # (py, Ly): y of this GPU's sites. MEMORY
                        phase_z = cp.exp(-2j * np.pi / delta_params.GLs * cp.outer(cp.asarray(mom_values[2]), mom_phase.x[2, 0, 0, :, 0, 0] - z0))           # (pz, Lz): z of this GPU's sites. MEMORY

                        cache_status = cuda_driver.cuCtxSetCacheConfig(0)                           # sink smearing and contraction with the driver's default
                        assert cache_status == 0, f"cuCtxSetCacheConfig(0) returned {cache_status}"
                        for i_snk, (rho_T_sink, rho_z_sink, frac_sink) in enumerate(delta_params.smear_list):

                            k_sink = delta_params.k_list[i_snk]

                            #SINK: the same smearing with the sink parameters, from the unsmeared solution each time
                            prop1 = prop2 = None      # drop the previous sink smearing's propagators before allocating new ones
                            deviceSynchronize()
                            s = perf_counter()
                            core.getLogger().info(f"SINK SMEARING: {smear_names[i_snk]} rho_T {rho_T_sink} rho_z {rho_z_sink}, frac {frac_sink}")
                            #a GPU copy of the host solution is smeared in place, nt_chunk time slices at a time
                            prop1 = coulomb_boosted_sink(latt_info, LatticePropagator(latt_info, cp.asarray(prop1_inv_host)), -k_sink, rho_T_sink, rho_z_sink, boost_direction,
                                                         nt_chunk=delta_params.nt_chunk, in_place=True)
                            prop2 = coulomb_boosted_sink(latt_info, LatticePropagator(latt_info, cp.asarray(prop2_inv_host)), +k_sink, rho_T_sink, rho_z_sink, boost_direction,
                                                         nt_chunk=delta_params.nt_chunk, in_place=True)
                            deviceSynchronize()
                            core.getLogger().info(f"SINK SMEAR: {perf_counter() - s} secs")

                            #CONTRACT
                            deviceSynchronize()
                            s = perf_counter()

                            for i_gamma_sink, (CG_sink, G5G_sink) in enumerate(sink_factors):      # C Gamma_sink (proton), G5 Gamma_sink (pion)

                                pion_open_grid   = cp.empty((4, 4, n_px, n_py, n_pz, latt_info.Lt), "<c16")          # (4,4,px,py,pz,Lt_local). MEMORY: on the momentum grid
                                proton_open_grid = cp.empty((4, 4, 4, 4, n_px, n_py, n_pz, latt_info.Lt), "<c16")    # (4,4,4,4,px,py,pz,Lt_local)
                                for tc in range(0, latt_info.Lt, delta_params.nt_chunk):
                                    ts = slice(tc, tc + delta_params.nt_chunk)
                                    p1, p2, ph_x = prop1.data[:, ts], prop2.data[:, ts], phase_x[:, :, ts]

                                    # diquark at each site: two quark lines of p2 joined by epsilon over the sink colors and C Gamma_sink; its source spins and colors stay
                                    # open, and the third sink color is left for the third quark
                                    diquark = contract(eps_color, ["snk_color_1", "snk_color_2", "snk_color_3"],
                                                       CG_sink,   ["snk_spin_1", "snk_spin_2"],
                                                       p2,        site + ["snk_spin_2", "src_spin_2", "snk_color_2", "src_color_2"],
                                                       p2,        site + ["snk_spin_1", "src_spin_1", "snk_color_1", "src_color_1"],
                                                       site + ["src_spin_1", "src_spin_2", "src_color_1", "src_color_2", "snk_color_3"])

                                    # pion: colors and sink gamma summed at each site (step 1), then sites summed with the phases (step 2), one axis at a time:
                                    # x (the even-odd half and x), then y, then z (opt_einsum's order). The two source spins stay open for the source gamma. MEMORY
                                    pion_site = contract(p1.conj(), site + ["snk_spin_1", "src_spin_1", "snk_color", "src_color"],
                                                         G5G_sink,  ["snk_spin_1", "snk_spin_2"],
                                                         p2,        site + ["snk_spin_2", "src_spin_2", "snk_color", "src_color"],
                                                         site + ["src_spin_2", "src_spin_1"])                                                     # step 1
                                    pion_open_grid[..., ts] = contract(ph_x,      ["px"] + site,
                                                                       phase_y,   ["py", "y"],
                                                                       phase_z,   ["pz", "z"],
                                                                       pion_site, site + ["src_spin_2", "src_spin_1"],
                                                                       ["src_spin_2", "src_spin_1", "px", "py", "pz", "t"])                       # step 2

                                    # proton: colors and epsilon summed at each site, both Wick terms (step 1), then sites summed with the phases (step 2);
                                    # the source spins of quarks 1 and 2 and both spins of quark 3 stay open
                                    proton_site  = contract(eps_color, ["src_color_1", "src_color_2", "src_color_3"],                                   # step 1, first term
                                                            diquark,   site + ["src_spin_1", "src_spin_2", "src_color_1", "src_color_2", "snk_color_3"],
                                                            p2,        site + ["snk_spin_3", "src_spin_3", "snk_color_3", "src_color_3"],
                                                            site + ["src_spin_1", "src_spin_2", "snk_spin_3", "src_spin_3"])
                                    #step 1, second term: quarks 1 and 3 exchanged at the source. Renaming the summed colors src_color_1 <-> src_color_3 makes it
                                    #minus the first term with src_spin_1 and src_spin_3 exchanged (epsilon changes sign), so first - second = first + first with the
                                    #axes of src_spin_1 (5) and src_spin_3 (8) swapped. SPEED: one site-local contraction less, the same memory
                                    proton_site = proton_site + proton_site.swapaxes(5, 8)      # axes: site (0-4), src_spin_1, src_spin_2, snk_spin_3, src_spin_3
                                    proton_open_grid[..., ts] = contract(ph_x,        ["px"] + site,                                                        # step 2, one axis
                                                                         phase_y,     ["py", "y"],                                                          # at a time as for
                                                                         phase_z,     ["pz", "z"],                                                          # the pion. MEMORY
                                                                         proton_site, site + ["src_spin_1", "src_spin_2", "snk_spin_3", "src_spin_3"],
                                                                         ["src_spin_1", "src_spin_2", "snk_spin_3", "src_spin_3", "px", "py", "pz", "t"])
                                    del diquark, proton_site, pion_site, p1, p2, ph_x

                                for i_gamma_source, (GbarG5, CG_source) in enumerate(source_factors):      # Gamma_bar_source G5 (pion), -Gamma_bar_source C (proton)

                                    #MEMORY: the source gamma on every point of the momentum grid first (no copy of the open spins for every pair);
                                    #then every case takes the grid point of the p_f of each pair, times the source weight of its q
                                    pion_grid   = contract(GbarG5,                ["src_spin_2", "src_spin_1"],
                                                           pion_open_grid,        ["src_spin_2", "src_spin_1", "px", "py", "pz", "t"],
                                                           ["px", "py", "pz", "t"])                                                                 # (px,py,pz,Lt_local)
                                    proton_grid = contract(CG_source,             ["src_spin_1", "src_spin_2"],
                                                           proton_open_grid,      ["src_spin_1", "src_spin_2", "snk_spin_3", "src_spin_3", "px", "py", "pz", "t"],
                                                           ["px", "py", "pz", "snk_spin_3", "src_spin_3", "t"])                                     # (px,py,pz,4,4,Lt_local)
                                    for case in delta_params.pairs:
                                        ix, iy, iz = pf_grid[case]                                                                  # (pair,) each
                                        corr_dic[f"pion_{case}"][i_snk, i_src, i_gamma_sink, i_gamma_source] += contract(
                                            src_phase[case],           ["pair"],
                                            pion_grid[ix, iy, iz],     ["pair", "t"],
                                            ["pair", "t"])                                                                          # (pair, Lt_local)
                                        corr_dic[f"proton_{case}_dirac"][i_snk, i_src, i_gamma_sink, i_gamma_source] += contract(
                                            src_phase[case],           ["pair"],
                                            proton_grid[ix, iy, iz],   ["pair", "snk_spin_3", "src_spin_3", "t"],
                                            ["snk_spin_3", "src_spin_3", "pair", "t"])                                              # (4, 4, pair, Lt_local)

                            deviceSynchronize()
                            core.getLogger().info(f"CONTRACT ALL: {perf_counter() - s} secs")
                        cache_status = cuda_driver.cuCtxSetCacheConfig(quda_cache_config.value)     # QUDA's value back before the next source smearing, solve and gauge fixing
                        assert cache_status == 0, f"cuCtxSetCacheConfig({quda_cache_config.value}) returned {cache_status}"

                    free, total = cp.cuda.runtime.memGetInfo()
                    pool = cp.get_default_memory_pool()
                    core.getLogger().info(f"GPU used {(total - free)/1e9:.1f} GB, cupy pool {pool.total_bytes()/1e9:.1f} GB, cupy live {pool.used_bytes()/1e9:.1f} GB")
                    core.getLogger().info(f"UNTIL CONTRACTION: {perf_counter() - inner_loop} secs")

        #SAVE THIS T_SRC: every rank gathers each slab in the same order (gatherLattice is collective), rank 0 rolls it, keeps its forward and backward
        #time slices and writes them to parts/. Each part is written as .tmp and renamed when complete, so a job killed while saving leaves no half-written part.
        deviceSynchronize()
        s = perf_counter()
        for case, particle in file_list:
            key = f"pion_{case}" if particle == "pion" else f"proton_{case}_dirac"
            corr = corr_dic[key]
            corr_slab = core.gatherLattice(corr.get(), [corr.ndim - 1, -1, -1, -1])                          # ALL ranks; time is the last axis
            if latt_info.mpi_rank == 0:
                #ROLL so that time index 0 is t_src:  rolled[..., tau] = C[..., (t_src + tau) % 96]
                corr_slab = np.roll(corr_slab, -t0, axis=-1)
                if particle == "proton":
                    corr_slab[..., delta_params.GLt - t0:] *= -1                                  # antiperiodic sign for the times that wrapped around
                #FORWARD AND BACKWARD: pt2_forward[..., tsep] = C(t_src + tsep), pt2_backward[..., tsep] = C(t_src - tsep), tsep = 0 .. tsep_max-1
                for pt2, t_index in delta_params.fb_index.items():
                    part = part_name(cfg_dir, case, particle, cfg, t_idx, pt2)
                    with open(f"{part}.tmp", "wb") as f:
                        np.save(f, corr_slab[..., t_index])     # (..., pair, tsep): saved straight from corr_slab, no fb_dic copy (2026-12-21; the same file bytes)
                        f.flush(); os.fsync(f.fileno())                 # wait until the part is really on disk: if the storage fails, an OSError here, never a damaged part under its final name
                    os.replace(f"{part}.tmp", part)
            del corr_slab
        core.getLogger().info(f"SAVE T_SRC {t0}: {perf_counter() - s} secs")

    #MERGE: rank 0 builds the .h5 files from the parts, then deletes the parts. Each file holds one group per pair, named pf_<x>_<y>_<z>_pi_<x>_<y>_<z>,
    #with the two datasets pt2_forward and pt2_backward; pf_list and pi_list give the pairs in order. The notes are attributes of the file, written once.
    #Files are written as .tmp and renamed when complete, so a job killed while merging leaves no half-filled file under the final name.
    deviceSynchronize()
    saving_started = perf_counter()
    for case, case_pairs in delta_params.pairs.items():
        pair_names = []
        for pf, pi in case_pairs:
            pair_names.append(f"pf_{pf[0]}_{pf[1]}_{pf[2]}_pi_{pi[0]}_{pi[1]}_{pi[2]}")
        for particle in ["pion", "proton"]:
            key = f"pion_{case}" if particle == "pion" else f"proton_{case}_dirac"
            filename = h5_name(cfg_dir, case, particle, cfg)
            dim_head = ["smear_sink","smear_source","gamma_sink","gamma_source"] + (["dirac_sink","dirac_source"] if particle == "proton" else [])

            if latt_info.mpi_rank == 0:
                with h5py.File(f"{filename}.tmp", "w") as f:
                    f.create_dataset("pf_list", data=np.array([pf for pf, pi in case_pairs]))                    # (pair, 3): p_f of every pair, in the order of pair_names
                    f.create_dataset("pi_list", data=np.array([pi for pf, pi in case_pairs]))                    # (pair, 3): p_i of every pair
                    f.create_dataset("pz_list", data=np.array(delta_params.pz_list))
                    f.create_dataset("smear_list", data=np.array(delta_params.smear_list))                      # (smear, 3): rows [rho_T, rho_z, mom_frac]
                    f.create_dataset("k_list", data=np.array(delta_params.k_list))
                    if particle == "proton":
                        f.create_dataset("parity_p", data=cp.asnumpy(parity_p))      # (1+g4)/2, for pt2_forward
                        f.create_dataset("parity_m", data=cp.asnumpy(parity_m))      # (1-g4)/2, for pt2_backward, enters with a minus sign
                    f.attrs["kinematic_case"] = case
                    f.attrs["frame"] = frame_note[case]
                    f.attrs["dim_spec"] = np.array(dim_head + ["t_src_list","tsep"], dtype=h5py.string_dtype())      # axes of every pt2_forward and pt2_backward
                    f.attrs["gamma_list"] = np.array(gamma_names, dtype=h5py.string_dtype())
                    f.attrs["smear_names"] = np.array(smear_names, dtype=h5py.string_dtype())
                    f.attrs["smear_list"] = np.array(delta_params.smear_list)                  # row i = [rho_T, rho_z, mom_frac] of smear index i (smear_sink and smear_source)
                    f.attrs["smear_list_note"] = f"rows [rho_T, rho_z, mom_frac] of smear_sink and smear_source; quark boost k = mom_frac * mom_max in units of 2pi/L along {boost_direction} (k_list dataset)"
                    f.attrs["spatial_sources"] = source_note
                    f.attrs["smearing"] = smearing_note
                    f.attrs["gauge_fixing"] = gauge_fix_note
                    f.attrs["momentum_convention"] = momentum_note
                    f.attrs["momentum_transfer"] = transfer_note
                    f.attrs["src_phase_sign"] = src_phase_sign                 # -1: weight exp(src_phase_sign * i 2pi/Ls q.x_src)
                    f.attrs["boost_direction"] = boost_direction
                    f.attrs["boost_direction_note"] = boost_direction_note
                    f.attrs["gauge_file"] = gauge_file
                    f.attrs["measurements"] = [cfg]
                    f.attrs["x_src_list"] = x_src[i_cfg]
                    f.attrs["y_src_list"] = y_src[i_cfg]
                    f.attrs["z_src_list"] = z_src[i_cfg]
                    f.attrs["t_src_list"] = t_src[i_cfg]
                    f.attrs["time_index"] = time_index_note
                    for pt2 in delta_params.fb_index:
                        f.attrs[f"dim_time_{pt2}"] = delta_params.fb_index[pt2]                     # time after the roll, (t - t_src) % Lt, of every tsep of pt2
                    if particle == "pion":
                        f.attrs["time_reflection"] = "pt2_backward[..., tsep] = s_a s_b pt2_forward[..., tsep] for tsep >= 1: " + time_reflection_note
                        f.attrs["propagator"] = f"prop1 smeared with boost -k and prop2 with +k, at source and sink (quarks boosted toward physical +{boost_direction})"
                    else:
                        f.attrs["diquark"] = "C Gamma_sink at the sink, C Gamma_source at the source (equal to -Gamma_bar_source C for G5 and G5G4, an overall sign)"
                        f.attrs["how_to_project"] = ("NOT projected. Positive parity: C_forward(tsep) = sum_kl parity_p[k,l] M[l,k] with M = pt2_forward, "
                                                     "C_backward(tsep) = -sum_kl parity_m[k,l] M[l,k] with M = pt2_backward, l = dirac_sink, k = dirac_source. "
                                                     "Antiperiodic sign already applied. pt2_backward[..., 0] is the source slice projected with parity_m: do not use it. "
                                                     "The time reflection holds for the projected correlators, not for M: C_backward(tsep) = s_a s_b C_forward(tsep) "
                                                     "for tsep >= 1: " + time_reflection_note)
                        f.attrs["propagator"] = "prop2 (boost +k) for all three quark lines; source smearing = smear_list[smear_source], sink smearing = smear_list[smear_sink]"
                    shape = corr_dic[key].shape[:-2] + (len(t_src[i_cfg]), delta_params.tsep_max)      # (..., t_src, tsep): one pair (corr_dic[key] is (..., pair, Lt_local))
                    for name in pair_names:
                        for pt2 in delta_params.fb_index:
                            f.create_dataset(f"{name}/{pt2}", shape=shape, dtype="<c16")
                    for pt2 in delta_params.fb_index:
                        dsets = [f[f"{name}/{pt2}"] for name in pair_names]
                        for t_idx in range(len(t_src[i_cfg])):                   # the slabs saved during the run, already rolled, signed and cut to tsep_max
                            part = np.load(part_name(cfg_dir, case, particle, cfg, t_idx, pt2))      # (..., pair, tsep)
                            for e, dset in enumerate(dsets):
                                dset[..., t_idx, :] = part[..., e, :]
                fd = os.open(f"{filename}.tmp", os.O_RDONLY); os.fsync(fd); os.close(fd)   # wait until the .h5 is really on disk, as for the parts
                os.replace(f"{filename}.tmp", filename)

    #After all tsrc's files are gathered, delete the "parts" folder
    if latt_info.mpi_rank == 0:
        shutil.rmtree(f"{cfg_dir}/parts")                   
    core.getLogger().info(f"SAVING SECTION:{perf_counter()-saving_started} secs")

    free, total = cp.cuda.runtime.memGetInfo()
    pool = cp.get_default_memory_pool()
    core.getLogger().info(f"END CFG #{cfg}: GPU used {(total - free)/1e9:.1f} GB, cupy pool {pool.total_bytes()/1e9:.1f} GB, cupy live {pool.used_bytes()/1e9:.1f} GB")

dirac.freeGauge()