import os
import shutil
import argparse
import h5py
import numpy as np
import cupy as cp
from opt_einsum import contract
from pyquda_utils import core, io, phase, gamma
from pyquda.field import LatticePropagator      # NODE TEST hostpark: wraps the GPU copy of a solution kept in host memory
from time import perf_counter
from cupy.cuda.runtime import deviceSynchronize
from tqdm import tqdm
from coulomb_smearing_boost_direction_tchunk import coulomb_boosted_source, coulomb_boosted_sink, coulomb_gauge_theta      # NODE TEST: the sink smearing can run on nt_chunk time slices at a time
from pt2_comm_tools_Equal_energy_perp_q import make_eps, release_cupy_cache, log_gpu_memory # tools/pt2_comm_tools_Equal_energy_perp_q.py: tools/pt2_comm_tools.py + the case Equal_energy_perp_q
from setup_2pt_production_a06m310_streama_delta import *  # delta_params (the TwoPtParams of this run), cfg list, smearing operators, momentum tables, notes, paths

import sys, traceback
from mpi4py import MPI

#STOP ON ERROR: an uncaught error on any rank prints its traceback and kills all ranks of this run at once, so the job ends as FAILED instead of
#hanging until walltime (PyQUDA's endQuda at exit waits for the other ranks, which are waiting in a collective for this one)
def abort_on_error(exc_type, exc_value, exc_tb):
    traceback.print_exception(exc_type, exc_value, exc_tb)
    sys.stderr.flush()
    MPI.COMM_WORLD.Abort(1)
sys.excepthook = abort_on_error

#NODE TEST (hostpark) copy of a09m310/delta_2pt_production_a09m310_stream_e_direction_x/2pt_coulomb_boosted_sepq_3072srcs_delta_final_a09m310_streame.py
#(md5 93906d35) for the a06m310 / a04m310 node tests: lean, plus every solved propagator waits in host memory until its sink smearing, which then works in place on a GPU copy.
#Every changed line is marked NODE TEST; the physics (smearings, gammas, momenta, contractions, files) is the production's.
#NOCHECK (2026-11-29): the Dirac operator comes from make_dirac_nocheck, without QUDA's multigrid self-test (it aborted a06 cfg 1026); marked NOCHECK.
#SOLVER TEST (2026-12-03), method_2_second_setup_pass: renamed copy of a06m310/2node_gpuA100x4/method_3_hostpark/2pt_coulomb_boosted_sepq_delta_a06m310_streama_hostpark.py
#(md5 11a98a3b) for the multigrid setup test (../README.txt). As method_1_reference, plus ONE change of what is computed: the gauge field is loaded
#a second time, which makes QUDA run a second pass of the multigrid setup (see LOAD GAUGE). Every changed line is marked SOLVER TEST.
#COMBINED TEST (2026-12-05): renamed copy of ../multigrid_setup_test_2node_gpuA100x4/method_2_second_setup_pass/2pt_coulomb_boosted_sepq_delta_a06m310_streama_hostpark_second_setup_pass.py
#(md5 bc6d6981, job 24901487) with the CACHE TEST lines of ../cache_switch_test_2node_gpuA100x4/2pt_coulomb_boosted_sepq_delta_a06m310_streama_hostpark_cache_switch.py
#(md5 156709b4, job 24979198) added unchanged: the second multigrid setup pass AND the cache switch, together for the first time. Nothing that
#is computed changes with the cache switch, so the output should equal 24901487's bit for bit. Changed: the setup import, these lines, CACHE TEST lines.
#PRODUCTION (2026-12-08): renamed copy of a06m310/second_pass_cache_switch_test_2node_gpuA100x4/
#2pt_coulomb_boosted_sepq_delta_a06m310_streama_hostpark_second_pass_cache_switch.py (md5 e02653d5, job 25015660), the setting decided for the
#Delta a06 production: second pass of the multigrid setup + cache switch, no nu_post. The only changed line is the setup import; the timer and
#memory log lines of the tests stay as they ran.
#NU_POST (2026-12-08, user: "let's use nu_post for the delta a06 production too"): the six lines of job 25038828 after make_dirac_nocheck and
#the MULTIGRID PARAMS log line, copied unchanged from a06m310/techniques_together_test_2node_gpuA100x4/method_1_cache_switch_nu_post/
#2pt_coulomb_boosted_sepq_delta_a06m310_streama_hostpark_second_pass_cache_switch_nu_post_8_4_8.py (md5 37bbfbb7): 4 smoothing sweeps on the
#middle multigrid level instead of 8 (the Frontier a06 production has the same lines). Marked NU_POST. The setting is now that of job 25038828:
#second multigrid setup pass + cache switch + nu_post [8, 4, 8] (31.61 s per source; 2pt = 25015660's within solver precision, 4.0e-8).
#
#Final run: 2pt (pion + proton) in the sepq kinematics with the two tuned smearings of smear_list ([4.5, 2.25, 0.8] and [1.5, 1.5, 0]) and three
#gammas. Every source smearing is inverted once and its solutions are sink smeared with every entry of smear_list, so the files hold the full
#(2 smearings x 3 gammas) = 6 x 6 matrix for the GEVP. The Delta copy of 2pt_coulomb_boosted_sepq_1024srcs_delta_streame_test.py with the setup
#sepq_2pt_setup_delta_final_streame.py; the only change in this file is the gauge-fixing check, which skips a cfg instead of stopping the job.
#
#Direction version (a09m310/delta_2pt_production_a09m310_stream_e_direction_x: the copy of a09m310/smear_v1_directionxyz whose only change is the
#setup import, sepq_2pt_setup_delta_final_a09m310_streame.py): --boost_direction x, y or z (default z) is the lattice axis of the boost. Every place that depends on it
#is marked DIRECTION and is an "if boost_direction ==". With z this file does what the script of smear_v1_running/delta_stream_e_running does.


#PRODUCTION (2026-12-08): main of the new production folders of a06m310 streama on delta (the same file in the x, y and z folders). Copy of
#delta/final_decision_for_production_delta/a06m310/delta_2pt_production_a06m310_stream_a_direction_x/2pt_coulomb_boosted_sepq_3072srcs_delta_final_a06m310_streama.py (md5 ed1dbda5) with the case Equal_energy_perp_q (lines marked Equal_energy_perp_q) and the setup import.

parser = argparse.ArgumentParser()
parser.add_argument("--icfg", type=int, default=delta_params.icfg)      # starting position in cfg_list, e.g., icfg=100 means we start with the 100th cfg in the list, namely, 204+6*100=804
parser.add_argument("--n", type=int, default=delta_params.n_cfg)        # number of configs to measure in this one job
parser.add_argument("--boost_direction", type=str, default="z", choices=["x", "y", "z"])      # lattice axis of the boost
args = parser.parse_args()
boost_direction = args.boost_direction


#======== DIRECTION: the setup values that depend on the boost direction ========
#The setup is written for a boost along z. Its momentum lists (the q lists, pz_list, the pf tables, pf_plain_list) stay as they are: they are labels
#as seen from the boost direction, (a, b, c) with c along the boost.
#    boost_direction x: the label (a, b, c) is the lattice momentum (c, a, b)
#    boost_direction y: the label (a, b, c) is the lattice momentum (b, c, a)
assert delta_params.gamma_ids == [15, 7, 11], "this block expects the setup's gammas G5, G5G4, G3G5"
if boost_direction == "x":
    delta_params.k_list = [np.array([frac * delta_params.mom_max, 0, 0]) for rho_T, rho_z, frac in delta_params.smear_list]      # quark boost along x
    delta_params.gamma_ids = [15, 7, 14]                    # G5, G5G4, G1G5: the third gamma goes with the boost axis (z: Gamma(11) = G3G5)
    delta_params.x_base, delta_params.y_base, delta_params.z_base = delta_params.z_base, delta_params.x_base, delta_params.y_base      # the 8 sources with spacing 4 are along x
    pf_plain_lattice = [[pz, px, py] for px, py, pz in delta_params.pf_plain_list]      # the 99 sink momenta on the lattice axes, for the sink phases
    boost_direction_note = ("boost along lattice x. The momentum labels of this file (q_list, momentum_list, pz_list, frame) are written as seen from the boost "
                            "direction, (a, b, c) with c along the boost: the label (a, b, c) is the lattice momentum (c, a, b). In the smearing and momentum "
                            "notes read z as lattice x: the width rho_z and the quark boost are along x. k_list, x_src_list, y_src_list, z_src_list, "
                            "gamma_list and the proton Dirac indices are lattice quantities")
if boost_direction == "y":
    delta_params.k_list = [np.array([0, frac * delta_params.mom_max, 0]) for rho_T, rho_z, frac in delta_params.smear_list]      # quark boost along y
    delta_params.gamma_ids = [15, 7, 13]                    # G5, G5G4, Gamma(13) = G5G2 = -G2G5: made G2G5 after make_gamma_list
    delta_params.x_base, delta_params.y_base, delta_params.z_base = delta_params.y_base, delta_params.z_base, delta_params.x_base      # the 8 sources with spacing 4 are along y
    pf_plain_lattice = [[py, pz, px] for px, py, pz in delta_params.pf_plain_list]
    boost_direction_note = ("boost along lattice y. The momentum labels of this file (q_list, momentum_list, pz_list, frame) are written as seen from the boost "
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
#CACHE TEST: the cache preference QUDA left in this process's CUDA context (job 24900427: 2). 0 none (the driver's default), 1 shared memory,
#2 L1 cache, 3 equal. cuCtxGetCacheConfig and cuCtxSetCacheConfig are the NVIDIA driver's calls, used as in contraction_rewrite_timing_test.
import ctypes                                                                     # CACHE TEST
cuda_driver = ctypes.CDLL("libcuda.so.1")                                         # CACHE TEST: the NVIDIA driver library, already loaded by QUDA and cupy
cp.zeros(1)                                                                       # CACHE TEST: cupy uses the GPU, so its CUDA context is the current one (as in the timing test)
quda_cache_config = ctypes.c_int(-1)                                              # CACHE TEST
cache_status = cuda_driver.cuCtxGetCacheConfig(ctypes.byref(quda_cache_config))   # CACHE TEST
assert cache_status == 0 and quda_cache_config.value in (0, 1, 2, 3), f"cuCtxGetCacheConfig returned {cache_status}, value {quda_cache_config.value}"      # CACHE TEST: stop before any work
core.getLogger().info(f"CACHE PREFERENCE left by QUDA: {quda_cache_config.value}. Sink smearing and contraction run with 0, everything else with {quda_cache_config.value}")      # CACHE TEST
latt_info = delta_params.make_latt_info()
if latt_info.mpi_rank == 0:
    print({**delta_params.make_run_parameters(n, t_src, x_src, y_src, z_src), "tsep_max": delta_params.tsep_max, "boost_direction": boost_direction})
dirac = delta_params.make_dirac_nocheck(latt_info)      # NOCHECK: QUDA multigrid self-test off (make_dirac_nocheck in tools/pt2_comm_tools.py)
#NU_POST: nu_post = smoothing sweeps after every coarse correction, one entry per level: [fine grid, middle level, coarsest level, unused, unused].
#PyQUDA sets 8 on every level. Here the middle level gets 4 and the fine grid keeps 8 (the coarsest level has no smoother: its entry is not used).
#QUDA reads the values when the multigrid is built (first loadGauge). The smoother keeps nu_post work vectors, so this needs no extra GPU memory.
nu_post = list(dirac.multigrid.param.nu_post)      # NU_POST: PyQUDA's [8, 8, 8, 8, 8]
nu_post[1] = 4                                      # NU_POST: the middle level
dirac.multigrid.param.nu_post = nu_post             # NU_POST
core.getLogger().info(f"MULTIGRID n_block_ortho {dirac.multigrid.param.n_block_ortho}")      # SOLVER TEST: the value in use, for the log
core.getLogger().info(f"MULTIGRID PARAMS blocks {delta_params.multigrid} nu_pre {dirac.multigrid.param.nu_pre} nu_post {dirac.multigrid.param.nu_post} coarse_solver_tol {dirac.multigrid.param.coarse_solver_tol} coarse_solver_maxiter {dirac.multigrid.param.coarse_solver_maxiter} setup_maxiter_refresh {dirac.multigrid.param.setup_maxiter_refresh}")      # NU_POST: the values in use, for the log


#======== gamma matrices, epsilon tensor, containers (cupy arrays: after core.init) ========
gamma_list, gamma_names = delta_params.make_gamma_list()                   # the interpolators Gamma(n), n in delta_params.gamma_ids, and their names
#DIRECTION: PyQUDA's Gamma(13) is G5G2 = -G2G5. With the minus sign the third interpolator is G2G5, the same convention as G3G5 (z) and G1G5 (x)
if boost_direction == "y":
    gamma_list[2] = -gamma_list[2]
    gamma_names[2] = "G2G5"
G4, G5, charge = gamma.gamma(8), gamma.gamma(15), gamma.gamma(10)     # g4, g5 and C = g2 g4, in PyQUDA's DeGrand-Rossi convention
parity_p = (gamma.gamma(0) + gamma.gamma(8)) / 2                      # (1 + g4) / 2
parity_m = (gamma.gamma(0) - gamma.gamma(8)) / 2                      # (1 - g4) / 2
eps_color = make_eps()
corr_dic = delta_params.make_containers_one_tsrc(latt_info)
fb_dic = delta_params.make_containers_one_tsrc_fb() if latt_info.mpi_rank == 0 else None
pion_forward,    proton_forward_dirac    = corr_dic["pion_forward"],    corr_dic["proton_forward_dirac"]
pion_sym_0xi,    proton_sym_0xi_dirac    = corr_dic["pion_sym_0xi"],    corr_dic["proton_sym_0xi_dirac"]
pion_sym_non0xi, proton_sym_non0xi_dirac = corr_dic["pion_sym_non0xi"], corr_dic["proton_sym_non0xi_dirac"]
pion_asy_0xi,    proton_asy_0xi_dirac    = corr_dic["pion_asy_0xi"],    corr_dic["proton_asy_0xi_dirac"]
pion_asy_non0xi, proton_asy_non0xi_dirac = corr_dic["pion_asy_non0xi"], corr_dic["proton_asy_non0xi_dirac"]
pion_Equal_energy_perp_q, proton_Equal_energy_perp_q_dirac = corr_dic["pion_Equal_energy_perp_q"], corr_dic["proton_Equal_energy_perp_q_dirac"]      # Equal_energy_perp_q (2026-12-08)
pion_plain,      proton_plain_dirac      = corr_dic["pion_plain"],      corr_dic["proton_plain_dirac"]
#column index tables on this GPU: they pick each case's p_f out of the sums over the 99 momenta of pf_plain_list
pf_forward_index    = cp.asarray(pf_forward_index_list)       # (1, 7)
pf_sym_0xi_index    = cp.asarray(pf_sym_0xi_index_list)       # (8, 7)
pf_sym_non0xi_index = cp.asarray(pf_sym_non0xi_index_list)    # (18, 7)
pf_asy_0xi_index    = cp.asarray(pf_asy_0xi_index_list)       # (8, 7)
pf_asy_non0xi_index = cp.asarray(pf_asy_non0xi_index_list)    # (36, 7)
pf_Equal_energy_perp_q_index = cp.asarray(pf_Equal_energy_perp_q_index_list)      # Equal_energy_perp_q (2026-12-08)
mom_phase = phase.MomentumPhase(latt_info)


#======== output: one pion and one proton file per case and cfg ========
gevp_dir = f"{current_dir}/{smear_tag}_GEVP_sepq_{len(delta_params.t_base) * n_spatial_src}src_phyp_fb_tsep{delta_params.tsep_max}"      # new directory: never mixed with the full-time files of *_tsrcsave.py
save_list = [   # (case, q list, p_f of every entry, frame)
    ("forward",    delta_params.q_forward_list,    pf_forward_table,    "forward: p_f = p_i = (0,0,pz), pz = pz_list[iz]"),
    ("sym_0xi",    delta_params.q_sym_0xi_list,    pf_sym_0xi_table,    "symmetric frame: P = (p_f + p_i)/2 = (0,0,pz), p_f = P + q/2, p_i = P - q/2, pz = pz_list[iz]"),
    ("sym_non0xi", delta_params.q_sym_non0xi_list, pf_sym_non0xi_table, "symmetric frame: P = (p_f + p_i)/2 = (0,0,pz), p_f = P + q/2, p_i = P - q/2, pz = pz_list[iz]"),
    ("asy_0xi",    delta_params.q_asy_0xi_list,    pf_asy_0xi_table,    "asymmetric frame: p_i = (0,0,pz), p_f = p_i + q, pz = pz_list[iz]"),
    ("asy_non0xi", delta_params.q_asy_non0xi_list, pf_asy_non0xi_table, "asymmetric frame: p_i = (0,0,pz), p_f = p_i + q, pz = pz_list[iz]"),
    ("Equal_energy_perp_q", delta_params.q_Equal_energy_perp_q_list, pf_Equal_energy_perp_q_table, "equal energy, q perpendicular to the boost: p_f = (qx,0,pz), p_i = p_f - q = (0,-qy,pz), q = (qx,qy,0), E_f = E_i, xi = 0, t = -q_T^2; pz = pz_list[iz]"),      # Equal_energy_perp_q (2026-12-08)
    ("plain",      delta_params.q_plain_list,      delta_params.pf_plain_list,       "plain 2pt, q = 0, at every p_f and p_i = p_f - q of the other cases"),
]
#the notes written into the .h5 attributes (smearing_note, gauge_fix_note, momentum_note, source_note, time_reflection_note, time_index_note) are in the setup file

#======== saving per t_src ========
file_list = [(case, particle) for case, q_case, pf_case, frame_note in save_list for particle in ["pion", "proton"]]

def h5_name(cfg_dir, case, particle, cfg):
    return f"{cfg_dir}/{particle}_{smear_tag}_GEVP_sepq_{case}_phyp_fb_tsep{delta_params.tsep_max}_cfg{cfg}.h5"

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
    prop1 = prop2 = prop1_inv_host = prop2_inv_host = pf_phases_plain = None      # drop the previous cfg's arrays before QUDA works on the new gauge field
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
    deviceSynchronize()                                 # SOLVER TEST: the multigrid setup is timed
    s = perf_counter()                                  # SOLVER TEST
    dirac.loadGauge(gauge_hyp)
    deviceSynchronize()                                 # SOLVER TEST
    core.getLogger().info(f"LOAD GAUGE AND MULTIGRID SETUP: {perf_counter() - s} secs")      # SOLVER TEST
    log_gpu_memory("AFTER MULTIGRID SETUP")             # SOLVER TEST: GPU memory with the setup in place, before any propagator exists
    #SOLVER TEST: second pass of the multigrid setup on the same links. Loading the same gauge field again does not start a new setup:
    #QUDA keeps the null vectors of the first pass, iterates each of them further (at most setup_maxiter_refresh = 100 iterations, against
    #up to 1000 in the first pass) and rebuilds the coarse operators from them (PyQUDA loadMultigrid -> updateMultigridQuda -> MG::reset).
    #It is what every later cfg of a job already does with the vectors of the cfg before it. No new arrays: the memory line below
    #should equal the one above.
    deviceSynchronize()                                 # SOLVER TEST
    s = perf_counter()                                  # SOLVER TEST
    dirac.loadGauge(gauge_hyp)                          # SOLVER TEST
    deviceSynchronize()                                 # SOLVER TEST
    core.getLogger().info(f"SECOND MULTIGRID SETUP PASS: {perf_counter() - s} secs")      # SOLVER TEST
    log_gpu_memory("AFTER SECOND SETUP PASS")           # SOLVER TEST
    gauge_hyp = None                                    # NODE TEST: QUDA keeps its own copies of the links, and the Coulomb smearing uses no links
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
                    #NODE TEST: the sink phases are made after the solves of each source smearing (below), so that they are not on the GPU during an inversion
                    pf_phases_plain = None                                                     # drop the previous source position's phases first
                    #source weights exp(-i 2pi/Ls q.x_src) / n_spatial_src, one per q of each case
                    #DIRECTION: the q lists are labels as seen from the boost direction, so the source position is written the same way: then q.x is the lattice product
                    if boost_direction == "x":
                        x_vec = np.array([y0, z0, x0])
                    if boost_direction == "y":
                        x_vec = np.array([z0, x0, y0])
                    if boost_direction == "z":
                        x_vec = np.array([x0, y0, z0])
                    src_phase_forward    = cp.asarray(np.exp(src_phase_sign * 1j * 2 * np.pi / delta_params.GLs * (delta_params.q_forward_list    @ x_vec)) / n_spatial_src)
                    src_phase_sym_0xi    = cp.asarray(np.exp(src_phase_sign * 1j * 2 * np.pi / delta_params.GLs * (delta_params.q_sym_0xi_list    @ x_vec)) / n_spatial_src)
                    src_phase_sym_non0xi = cp.asarray(np.exp(src_phase_sign * 1j * 2 * np.pi / delta_params.GLs * (delta_params.q_sym_non0xi_list @ x_vec)) / n_spatial_src)
                    src_phase_asy_0xi    = cp.asarray(np.exp(src_phase_sign * 1j * 2 * np.pi / delta_params.GLs * (delta_params.q_asy_0xi_list    @ x_vec)) / n_spatial_src)
                    src_phase_asy_non0xi = cp.asarray(np.exp(src_phase_sign * 1j * 2 * np.pi / delta_params.GLs * (delta_params.q_asy_non0xi_list @ x_vec)) / n_spatial_src)
                    src_phase_Equal_energy_perp_q = cp.asarray(np.exp(src_phase_sign * 1j * 2 * np.pi / delta_params.GLs * (delta_params.q_Equal_energy_perp_q_list @ x_vec)) / n_spatial_src)      # Equal_energy_perp_q (2026-12-08)
                    src_phase_plain      = cp.asarray(np.exp(src_phase_sign * 1j * 2 * np.pi / delta_params.GLs * (delta_params.q_plain_list      @ x_vec)) / n_spatial_src)

                    for i_src, (rho_T_src, rho_z_src, frac_src) in enumerate(delta_params.smear_list):
                        k_src = delta_params.k_list[i_src]

                        #SRC: boosted Gaussian in Coulomb gauge, -k for prop1 and +k for prop2
                        #prop1 is conjugated, and will be used for anti-quark
                        #prop2 is not conjugated, and will be used for quark
                        prop1 = prop2 = prop1_inv_host = prop2_inv_host = pf_phases_plain = None      # drop the previous source smearing's arrays before allocating new ones (NODE TEST: + phases, host copies)
                        deviceSynchronize()
                        s = perf_counter()
                        core.getLogger().info(f"SRC SMEARING: {smear_names[i_src]} rho_T {rho_T_src} rho_z {rho_z_src}, frac {frac_src}")
                        source = coulomb_boosted_source(latt_info, -k_src, src_pos, rho_T_src, rho_z_src, boost_direction)
                        deviceSynchronize()
                        core.getLogger().info(f"SOURCE SMEAR: {perf_counter() - s} secs")

                        #INVERT. NODE TEST hostpark: the +k source is made only after the -k solve, and every solution waits in host memory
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
                        #sink phases on the 99 momenta of pf_plain_list; conjugated so that the label is the physical momentum (NODE TEST: made after the solves)
                        pf_phases_plain = mom_phase.getPhases(pf_plain_lattice, src_pos).conj()      # (99, 2, Lt_local, Lz, Ly, Lx//2). DIRECTION: the lattice momenta

                        cache_status = cuda_driver.cuCtxSetCacheConfig(0)                           # CACHE TEST: sink smearing and contraction with the driver's default
                        assert cache_status == 0, f"cuCtxSetCacheConfig(0) returned {cache_status}"      # CACHE TEST
                        for i_snk, (rho_T_sink, rho_z_sink, frac_sink) in enumerate(delta_params.smear_list):

                            k_sink = delta_params.k_list[i_snk]

                            #SINK: the same smearing with the sink parameters, from the unsmeared solution each time
                            prop1 = prop2 = None      # drop the previous sink smearing's propagators before allocating new ones
                            deviceSynchronize()
                            s = perf_counter()
                            core.getLogger().info(f"SINK SMEARING: {smear_names[i_snk]} rho_T {rho_T_sink} rho_z {rho_z_sink}, frac {frac_sink}")
                            #NODE TEST hostpark: a GPU copy of the host solution is smeared in place, nt_chunk time slices at a time
                            prop1 = coulomb_boosted_sink(latt_info, LatticePropagator(latt_info, cp.asarray(prop1_inv_host)), -k_sink, rho_T_sink, rho_z_sink, boost_direction,
                                                         nt_chunk=delta_params.nt_chunk, in_place=True)
                            prop2 = coulomb_boosted_sink(latt_info, LatticePropagator(latt_info, cp.asarray(prop2_inv_host)), +k_sink, rho_T_sink, rho_z_sink, boost_direction,
                                                         nt_chunk=delta_params.nt_chunk, in_place=True)
                            deviceSynchronize()
                            core.getLogger().info(f"SINK SMEAR: {perf_counter() - s} secs")

                            #CONTRACT
                            deviceSynchronize()
                            s = perf_counter()

                            for i_gamma_sink, gamma_sink in enumerate(gamma_list):

                                CG_sink, G5G_sink = charge @ gamma_sink, G5 @ gamma_sink
                                pion_open_plain   = cp.empty((4, 4, len(delta_params.pf_plain_list), latt_info.Lt), "<c16")          # (4,4,99,Lt_local)
                                proton_open_plain = cp.empty((4, 4, 4, 4, len(delta_params.pf_plain_list), latt_info.Lt), "<c16")    # (4,4,4,4,99,Lt_local)
                                for tc in range(0, latt_info.Lt, delta_params.nt_chunk):
                                    ts = slice(tc, tc + delta_params.nt_chunk)
                                    p1, p2, ph = prop1.data[:, ts], prop2.data[:, ts], pf_phases_plain[:, :, ts]

                                    diquark = contract("def,gh,wtzyxhjeb,wtzyxgida->wtzyxijabf", eps_color, CG_sink, p2, p2)

                                    # pion: colors and sink gamma summed at each site, then sites summed with the phases of the 99 momenta
                                    #       source spins l,i left open for the source gamma
                                    pion_open_plain[..., ts] = contract("pwtzyx,wtzyxjiba,jk,wtzyxklba->lipt", ph, p1.conj(), G5G_sink, p2)

                                    # proton: colors and epsilon summed at each site, both Wick terms (step 1), then sites summed with the phases (step 2)
                                    #         source spins i,j and sink spins l,k left open
                                    proton_site  = contract("abc,wtzyxijabf,wtzyxlkfc->wtzyxijlk", eps_color, diquark, p2)    # step 1, first term, 256 per site
                                    proton_site -= contract("abc,wtzyxkjcbf,wtzyxlifa->wtzyxijlk", eps_color, diquark, p2)   # step 1, second term
                                    proton_open_plain[..., ts] = contract("pwtzyx,wtzyxijlk->ijlkpt", ph, proton_site)       # step 2
                                    del diquark, proton_site, p1, p2, ph

                                # each case: its p_f columns, laid out as (q, pz)
                                pion_open_forward      = pion_open_plain[:, :, pf_forward_index]                   # (4,4,1,7,Lt_local)
                                pion_open_sym_0xi      = pion_open_plain[:, :, pf_sym_0xi_index]                   # (4,4,8,7,Lt_local)
                                pion_open_sym_non0xi   = pion_open_plain[:, :, pf_sym_non0xi_index]                # (4,4,18,7,Lt_local)
                                pion_open_asy_0xi      = pion_open_plain[:, :, pf_asy_0xi_index]                   # (4,4,8,7,Lt_local)
                                pion_open_asy_non0xi   = pion_open_plain[:, :, pf_asy_non0xi_index]                # (4,4,36,7,Lt_local)
                                pion_open_Equal_energy_perp_q   = pion_open_plain[:, :, pf_Equal_energy_perp_q_index]      # Equal_energy_perp_q (2026-12-08)
                                proton_open_forward    = proton_open_plain[:, :, :, :, pf_forward_index]           # (4,4,4,4,1,7,Lt_local)
                                proton_open_sym_0xi    = proton_open_plain[:, :, :, :, pf_sym_0xi_index]           # (4,4,4,4,8,7,Lt_local)
                                proton_open_sym_non0xi = proton_open_plain[:, :, :, :, pf_sym_non0xi_index]        # (4,4,4,4,18,7,Lt_local)
                                proton_open_asy_0xi    = proton_open_plain[:, :, :, :, pf_asy_0xi_index]           # (4,4,4,4,8,7,Lt_local)
                                proton_open_asy_non0xi = proton_open_plain[:, :, :, :, pf_asy_non0xi_index]        # (4,4,4,4,36,7,Lt_local)
                                proton_open_Equal_energy_perp_q = proton_open_plain[:, :, :, :, pf_Equal_energy_perp_q_index]      # Equal_energy_perp_q (2026-12-08)

                                for i_gamma_source, gamma_source in enumerate(gamma_list):

                                    gamma_source_bar = G4 @ gamma_source.conj().T @ G4
                                    #DIRECTION: the proton source diquark C Gamma_source. C Gamma = -Gamma_bar C for G5, G5G4, G3G5 and G1G5, but C G2G5 = +Gamma_bar C
                                    #(C = g2 g4 contains g2), so G2G5 gets a minus sign to follow the same convention
                                    CG_source = charge @ gamma_source
                                    if boost_direction == "y" and gamma_names[i_gamma_source] == "G2G5":
                                        CG_source = -CG_source

                                    pion_forward[i_snk, i_src, i_gamma_sink, i_gamma_source] += contract(
                                    "q,li,liqzt->qzt", src_phase_forward, gamma_source_bar @ G5, pion_open_forward)                            # (1, 7, Lt_local)
                                    proton_forward_dirac[i_snk, i_src, i_gamma_sink, i_gamma_source] += contract(
                                    "q,ij,ijlkqzt->lkqzt", src_phase_forward, CG_source, proton_open_forward)                     # (4, 4, 1, 7, Lt_local)

                                    pion_sym_0xi[i_snk, i_src, i_gamma_sink, i_gamma_source] += contract(
                                    "q,li,liqzt->qzt", src_phase_sym_0xi, gamma_source_bar @ G5, pion_open_sym_0xi)                            # (8, 7, Lt_local)
                                    proton_sym_0xi_dirac[i_snk, i_src, i_gamma_sink, i_gamma_source] += contract(
                                    "q,ij,ijlkqzt->lkqzt", src_phase_sym_0xi, CG_source, proton_open_sym_0xi)                     # (4, 4, 8, 7, Lt_local)

                                    pion_sym_non0xi[i_snk, i_src, i_gamma_sink, i_gamma_source] += contract(
                                    "q,li,liqzt->qzt", src_phase_sym_non0xi, gamma_source_bar @ G5, pion_open_sym_non0xi)                      # (18, 7, Lt_local)
                                    proton_sym_non0xi_dirac[i_snk, i_src, i_gamma_sink, i_gamma_source] += contract(
                                    "q,ij,ijlkqzt->lkqzt", src_phase_sym_non0xi, CG_source, proton_open_sym_non0xi)               # (4, 4, 18, 7, Lt_local)

                                    pion_asy_0xi[i_snk, i_src, i_gamma_sink, i_gamma_source] += contract(
                                    "q,li,liqzt->qzt", src_phase_asy_0xi, gamma_source_bar @ G5, pion_open_asy_0xi)                            # (8, 7, Lt_local)
                                    proton_asy_0xi_dirac[i_snk, i_src, i_gamma_sink, i_gamma_source] += contract(
                                    "q,ij,ijlkqzt->lkqzt", src_phase_asy_0xi, CG_source, proton_open_asy_0xi)                     # (4, 4, 8, 7, Lt_local)

                                    pion_asy_non0xi[i_snk, i_src, i_gamma_sink, i_gamma_source] += contract(
                                    "q,li,liqzt->qzt", src_phase_asy_non0xi, gamma_source_bar @ G5, pion_open_asy_non0xi)                      # (36, 7, Lt_local)
                                    proton_asy_non0xi_dirac[i_snk, i_src, i_gamma_sink, i_gamma_source] += contract(
                                    "q,ij,ijlkqzt->lkqzt", src_phase_asy_non0xi, CG_source, proton_open_asy_non0xi)               # (4, 4, 36, 7, Lt_local)

                                    pion_Equal_energy_perp_q[i_snk, i_src, i_gamma_sink, i_gamma_source] += contract(      # Equal_energy_perp_q (2026-12-08)
                                    "q,li,liqzt->qzt", src_phase_Equal_energy_perp_q, gamma_source_bar @ G5, pion_open_Equal_energy_perp_q)      # Equal_energy_perp_q (2026-12-08)
                                    proton_Equal_energy_perp_q_dirac[i_snk, i_src, i_gamma_sink, i_gamma_source] += contract(      # Equal_energy_perp_q (2026-12-08)
                                    "q,ij,ijlkqzt->lkqzt", src_phase_Equal_energy_perp_q, CG_source, proton_open_Equal_energy_perp_q)      # Equal_energy_perp_q (2026-12-08)

                                    pion_plain[i_snk, i_src, i_gamma_sink, i_gamma_source] += contract(
                                    "q,li,lipt->qpt", src_phase_plain, gamma_source_bar @ G5, pion_open_plain)                                 # (1, 99, Lt_local)
                                    proton_plain_dirac[i_snk, i_src, i_gamma_sink, i_gamma_source] += contract(
                                    "q,ij,ijlkpt->lkqpt", src_phase_plain, CG_source, proton_open_plain)                          # (4, 4, 1, 99, Lt_local)

                            deviceSynchronize()
                            core.getLogger().info(f"CONTRACT ALL: {perf_counter() - s} secs")
                        cache_status = cuda_driver.cuCtxSetCacheConfig(quda_cache_config.value)     # CACHE TEST: QUDA's value back before the next source smearing, solve and gauge fixing
                        assert cache_status == 0, f"cuCtxSetCacheConfig({quda_cache_config.value}) returned {cache_status}"      # CACHE TEST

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
                    fb_dic[pt2][key][...] = corr_slab[..., t_index]
                    part = part_name(cfg_dir, case, particle, cfg, t_idx, pt2)
                    with open(f"{part}.tmp", "wb") as f:
                        np.save(f, fb_dic[pt2][key])
                        f.flush(); os.fsync(f.fileno())                 # wait until the part is really on disk: if the storage fails, an OSError here, never a damaged part under its final name
                    os.replace(f"{part}.tmp", part)
            del corr_slab
        core.getLogger().info(f"SAVE T_SRC {t0}: {perf_counter() - s} secs")

    #MERGE: rank 0 builds the .h5 files from the parts, then deletes the parts. Each file has two datasets, pt2_forward and pt2_backward, with the attributes
    #of the full-time files of *_tsrcsave.py, except dim_spec ("tsep" for "time"), dim_time, the new time_index and the proton's how_to_project.
    #Files are written as .tmp and renamed when complete, so a job killed while merging leaves no half-filled file under the final name.
    deviceSynchronize()
    saving_started = perf_counter()
    for case, q_case, pf_case, frame_note in save_list:
        for particle in ["pion", "proton"]:
            key = f"pion_{case}" if particle == "pion" else f"proton_{case}_dirac"
            filename = h5_name(cfg_dir, case, particle, cfg)
            dim_head = ["smear_sink","smear_source","gamma_sink","gamma_source"] + (["dirac_sink","dirac_source"] if particle == "proton" else [])
            dim_tail = ["t_src_list","q_list","momentum_list","tsep"] if case == "plain" else ["t_src_list","q_list","pz","tsep"]

            if latt_info.mpi_rank == 0:
                with h5py.File(f"{filename}.tmp", "w") as f:
                    f.create_dataset("q_list", data=np.array(q_case))
                    f.create_dataset("momentum_list", data=np.array(pf_case))                                   # p_f of every entry: [iq, iz] (cases) or [ip] (plain)
                    f.create_dataset("pz_list", data=np.array(delta_params.pz_list))
                    f.create_dataset("smear_list", data=np.array(delta_params.smear_list))                      # (smear, 3): rows [rho_T, rho_z, mom_frac]
                    f.create_dataset("k_list", data=np.array(delta_params.k_list))
                    if particle == "proton":
                        f.create_dataset("parity_p", data=cp.asnumpy(parity_p))      # (1+g4)/2, for pt2_forward
                        f.create_dataset("parity_m", data=cp.asnumpy(parity_m))      # (1-g4)/2, for pt2_backward, enters with a minus sign
                    for pt2 in delta_params.fb_index:                                             # pt2_forward and pt2_backward
                        fb = fb_dic[pt2][key]
                        dset = f.create_dataset(pt2, shape=fb.shape[:-3] + (len(t_src[i_cfg]),) + fb.shape[-3:], dtype="<c16")      # the t_src index is put back here; filled per t_src below
                        dset.attrs["kinematic_case"] = case
                        dset.attrs["frame"] = frame_note
                        dset.attrs["dim_spec"] = np.array(dim_head + dim_tail, dtype=h5py.string_dtype())
                        dset.attrs["gamma_list"] = np.array(gamma_names, dtype=h5py.string_dtype())
                        dset.attrs["smear_names"] = np.array(smear_names, dtype=h5py.string_dtype())
                        dset.attrs["smear_list"] = np.array(delta_params.smear_list)                  # row i = [rho_T, rho_z, mom_frac] of smear index i (smear_sink and smear_source)
                        dset.attrs["smear_list_note"] = f"rows [rho_T, rho_z, mom_frac] of smear_sink and smear_source; quark boost k = mom_frac * mom_max in units of 2pi/L along {boost_direction} (k_list dataset)"
                        dset.attrs["spatial_sources"] = source_note
                        dset.attrs["smearing"] = smearing_note
                        dset.attrs["gauge_fixing"] = gauge_fix_note
                        dset.attrs["momentum_convention"] = momentum_note
                        dset.attrs["momentum_transfer"] = transfer_note
                        dset.attrs["src_phase_sign"] = src_phase_sign                 # -1: weight exp(src_phase_sign * i 2pi/Ls q.x_src)
                        dset.attrs["boost_direction"] = boost_direction
                        dset.attrs["boost_direction_note"] = boost_direction_note
                        dset.attrs["gauge_file"] = gauge_file
                        dset.attrs["measurements"] = [cfg]
                        dset.attrs["x_src_list"] = x_src[i_cfg]
                        dset.attrs["y_src_list"] = y_src[i_cfg]
                        dset.attrs["z_src_list"] = z_src[i_cfg]
                        dset.attrs["t_src_list"] = t_src[i_cfg]
                        dset.attrs["time_index"] = time_index_note
                        dset.attrs["dim_time"] = delta_params.fb_index[pt2]                       # time after the roll, (t - t_src) % Lt, of every tsep
                        if particle == "pion":
                            dset.attrs["time_reflection"] = "pt2_backward[..., tsep] = s_a s_b pt2_forward[..., tsep] for tsep >= 1: " + time_reflection_note
                            dset.attrs["propagator"] = f"prop1 smeared with boost -k and prop2 with +k, at source and sink (quarks boosted toward physical +{boost_direction})"
                        else:
                            dset.attrs["diquark"] = "C Gamma_sink at the sink, C Gamma_source at the source (equal to -Gamma_bar_source C for G5 and G5G4, an overall sign)"
                            dset.attrs["how_to_project"] = ("NOT projected. Positive parity: C_forward(tsep) = sum_kl parity_p[k,l] M[l,k] with M = pt2_forward, "
                                                            "C_backward(tsep) = -sum_kl parity_m[k,l] M[l,k] with M = pt2_backward, l = dirac_sink, k = dirac_source. "
                                                            "Antiperiodic sign already applied. pt2_backward[..., 0] is the source slice projected with parity_m: do not use it. "
                                                            "The time reflection holds for the projected correlators, not for M: C_backward(tsep) = s_a s_b C_forward(tsep) "
                                                            "for tsep >= 1: " + time_reflection_note)
                            dset.attrs["propagator"] = "prop2 (boost +k) for all three quark lines; source smearing = smear_list[smear_source], sink smearing = smear_list[smear_sink]"

            if latt_info.mpi_rank == 0:
                with h5py.File(f"{filename}.tmp", "a") as f:
                    for pt2 in delta_params.fb_index:
                        for t_idx in range(len(t_src[i_cfg])):                   # the slabs saved during the run, already rolled, signed and cut to tsep_max
                            f[pt2][..., t_idx, :, :, :] = np.load(part_name(cfg_dir, case, particle, cfg, t_idx, pt2))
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