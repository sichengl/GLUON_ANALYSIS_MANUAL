import os
import glob
import shutil
import argparse
import h5py
import numpy as np
import cupy as cp
from opt_einsum import contract
from pyquda_utils import core, io, gamma
from pyquda.field import LatticePropagator, MultiLatticeFermion      # RESIDENT: the solution and the source of one column
from time import perf_counter
from types import SimpleNamespace
from cupy.cuda.runtime import deviceSynchronize
from tqdm import tqdm
from coulomb_smearing_boost_direction_tchunk import boosted_gaussian_kernel, evenodd_to_lexico_slab, lexico_to_evenodd_slab, coulomb_gauge_theta      # RESIDENT: the pieces of the source and sink smearing
from pt2_comm_tools_pair import make_eps, release_cupy_cache, log_gpu_memory      # tools/final_production_tools/pt2_comm_tools_pair.py, copied into the run folder by the job script
from setup_speed_1cfg_test_a04m310_unknownstream_frontier import *      # delta_params (the TwoPtParams of this run, with the pairs of every case), cfg list, smearing, notes, paths

#JOINT x, y, z (2026-12-23, user): one run measures the boost directions x, y and z on the same source positions. The unboosted source is the same for all
#directions, so its 12 solves are done once (84 solves per position instead of 3 x 36 = 108), and the gauge field and the multigrid setup are made once.
#Everything that depends on the direction is kept in dirs[d], d = "x", "y", "z". The output files are those of three separate runs. Marked JOINT; README.txt.

import sys, traceback
from mpi4py import MPI

#STOP ON ERROR: an uncaught error on any rank prints its traceback and kills all ranks of this run at once, so the job ends as FAILED instead of
#hanging until walltime (PyQUDA's endQuda at exit waits for the other ranks, which are waiting in a collective for this one)
def abort_on_error(exc_type, exc_value, exc_tb):
    traceback.print_exception(exc_type, exc_value, exc_tb)
    sys.stderr.flush()
    MPI.COMM_WORLD.Abort(1)
sys.excepthook = abort_on_error

#What this code computes, its ensemble settings, the memory optimizations and the history of the file: README.txt of this folder.


parser = argparse.ArgumentParser()
parser.add_argument("--icfg", type=int, default=delta_params.icfg)      # starting position in cfg_list, e.g., icfg=100 means we start with the 100th cfg in the list, namely, 204+6*100=804
parser.add_argument("--n", type=int, default=delta_params.n_cfg)        # number of configs to measure in this one job
parser.add_argument("--boost_directions", type=str, default="xyz", choices=["xyz", "x", "y", "z"])      # JOINT: lattice axes of the boost measured in this run
args = parser.parse_args()


#======== DIRECTION: the setup values that depend on the boost direction ========
#The setup is written for a boost along z. Its momentum lists (the pairs, pz_list, pf_plain_list) stay as they are: they are labels
#as seen from the boost direction, (a, b, c) with c along the boost.
# boost_direction x: the label (a, b, c) is the lattice momentum (c, a, b)
# boost_direction y: the label (a, b, c) is the lattice momentum (b, c, a)
assert delta_params.gamma_ids == [15, 7, 11], "this block expects the setup's gammas G5, G5G4, G3G5"
#JOINT: the three directions use the same source positions x_src x y_src x z_src. The one-direction mains turn the grid with the boost (z_base is their boost
#axis); this main does not. With equal grids on the three axes the positions are those of three separate runs
dirs = {}                                                   # JOINT: direction -> everything that depends on it
for boost_direction in args.boost_directions:
    if boost_direction == "x":
        k_list = [np.array([frac * delta_params.mom_max, 0, 0]) for rho_T, rho_z, frac in delta_params.smear_list]      # quark boost along x
        gamma_ids = [15, 7, 14]                    # G5, G5G4, G1G5: the third gamma goes with the boost axis (z: Gamma(11) = G3G5)
        pf_plain_lattice = [[pz, px, py] for px, py, pz in delta_params.pf_plain_list]      # the sink momenta on the lattice axes, for the sink phases
        boost_direction_note = ("boost along lattice x. The momentum labels of this file (pair names, pf_list, pi_list, pz_list, frame) are written as seen from the boost "
                                "direction, (a, b, c) with c along the boost: the label (a, b, c) is the lattice momentum (c, a, b). In the smearing and momentum "
                                "notes read z as lattice x: the width rho_z and the quark boost are along x. k_list, x_src_list, y_src_list, z_src_list, "
                                "gamma_list and the proton Dirac indices are lattice quantities")
    if boost_direction == "y":
        k_list = [np.array([0, frac * delta_params.mom_max, 0]) for rho_T, rho_z, frac in delta_params.smear_list]      # quark boost along y
        gamma_ids = [15, 7, 13]                    # G5, G5G4, Gamma(13) = G5G2 = -G2G5: made G2G5 after make_gamma_list
        pf_plain_lattice = [[py, pz, px] for px, py, pz in delta_params.pf_plain_list]
        boost_direction_note = ("boost along lattice y. The momentum labels of this file (pair names, pf_list, pi_list, pz_list, frame) are written as seen from the boost "
                                "direction, (a, b, c) with c along the boost: the label (a, b, c) is the lattice momentum (b, c, a). In the smearing and momentum "
                                "notes read z as lattice y: the width rho_z and the quark boost are along y. k_list, x_src_list, y_src_list, z_src_list, "
                                "gamma_list and the proton Dirac indices are lattice quantities. The third interpolator is G2G5 = -Gamma(13) of PyQUDA and its "
                                "proton source diquark is -C G2G5, so that all signs agree with the z and x files")
    if boost_direction == "z":
        k_list = delta_params.k_list
        gamma_ids = [15, 7, 11]                    # G5, G5G4, G3G5
        pf_plain_lattice = delta_params.pf_plain_list
        boost_direction_note = "boost along lattice z: all labels are lattice labels"
    dirs[boost_direction] = SimpleNamespace(k_list=k_list, gamma_ids=gamma_ids, pf_plain_lattice=pf_plain_lattice, boost_direction_note=boost_direction_note,
                                            smear_tag=f"{smear_tag}_direction_{boost_direction}")      # folder and file names carry the direction (x, y and z)


#======== configurations and sources of this job ========
icfg0 = args.icfg
n = args.n
measurement_list = cfg_list[icfg0::cfg_measure_spacing][:n]
t_src, x_src, y_src, z_src = delta_params.make_sources(measurement_list)


#======== QUDA initialization ========
delta_params.init_quda(quda_resource_path)
latt_info = delta_params.make_latt_info()
if latt_info.mpi_rank == 0:
    print({**delta_params.make_run_parameters(n, t_src, x_src, y_src, z_src), "tsep_max": delta_params.tsep_max, "boost_directions": args.boost_directions, "gamma_ids of each direction": {d: dirs[d].gamma_ids for d in dirs}})
dirac = delta_params.make_dirac_nocheck(latt_info)      # QUDA multigrid self-test off (make_dirac_nocheck in tools/pt2_comm_tools.py)
if test_precondition_single:      # TEST: arm C
    from pyquda.enum_quda import QudaPrecision
    dirac.setPrecision(precondition=QudaPrecision.QUDA_SINGLE_PRECISION)
    assert dirac.invert_param.cuda_prec_precondition == QudaPrecision.QUDA_SINGLE_PRECISION and dirac.multigrid.param.precision_null[0] == QudaPrecision.QUDA_SINGLE_PRECISION, "TEST: the precision was not set"
core.getLogger().info(f"TEST ARM {test_arm}: preconditioner precision {getattr(getattr(dirac, 'invert_param', None), 'cuda_prec_precondition', 'not readable')}, null vectors {getattr(dirac.multigrid.param, 'precision_null', ['not readable'])[:3]}, tol {delta_params.tol}, mrhs {delta_params.mrhs}, third setup pass {test_third_pass}")
core.getLogger().info(f"MULTIGRID n_block_ortho {dirac.multigrid.param.n_block_ortho}")      # the value in use, for the log
core.getLogger().info(f"MULTIGRID PARAMS blocks {delta_params.multigrid} nu_pre {dirac.multigrid.param.nu_pre} nu_post {dirac.multigrid.param.nu_post} coarse_solver_tol {dirac.multigrid.param.coarse_solver_tol} coarse_solver_maxiter {dirac.multigrid.param.coarse_solver_maxiter} setup_maxiter_refresh {dirac.multigrid.param.setup_maxiter_refresh}")      # the values in use, for the log


#======== gamma matrices, epsilon tensor, containers (cupy arrays: after core.init) ========
G4, G5, charge = gamma.gamma(8), gamma.gamma(15), gamma.gamma(10)     # g4, g5 and C = g2 g4, in PyQUDA's DeGrand-Rossi convention
for boost_direction in dirs:                      # JOINT
    delta_params.gamma_ids = dirs[boost_direction].gamma_ids
    gamma_list, gamma_names = delta_params.make_gamma_list()                   # the interpolators Gamma(n), n in delta_params.gamma_ids, and their names
    #DIRECTION: PyQUDA's Gamma(13) is G5G2 = -G2G5. With the minus sign the third interpolator is G2G5, the same convention as G3G5 (z) and G1G5 (x)
    if boost_direction == "y":
        gamma_list[2] = -gamma_list[2]
        gamma_names[2] = "G2G5"
    dirs[boost_direction].time_reflection_note = time_reflection_note.replace("G3G5", gamma_names[2])      # the third interpolator of this direction (z: G3G5, x: G1G5, y: G2G5)
    #the gamma factors of every interpolator, made once here (after the DIRECTION line above, so that G2G5 has its sign), 2026-12-21:
    #sink (C Gamma, G5 Gamma) and source (Gamma_bar G5, -Gamma_bar C) with Gamma_bar = G4 Gamma^dagger G4. The proton source diquark -Gamma_bar C
    #equals C Gamma for G5, G5G4, G3G5 and G1G5, and gives the same rule for G2G5 (y), for which C G2G5 = +Gamma_bar C (C = g2 g4 contains g2)
    gamma_bar_list = [G4 @ g.conj().T @ G4 for g in gamma_list]
    dirs[boost_direction].sink_factors = [(charge @ g, G5 @ g) for g in gamma_list]
    dirs[boost_direction].source_factors = [(g @ G5, -g @ charge) for g in gamma_bar_list]
    dirs[boost_direction].gamma_names = gamma_names
parity_p = (gamma.gamma(0) + gamma.gamma(8)) / 2                      # (1 + g4) / 2
parity_m = (gamma.gamma(0) - gamma.gamma(8)) / 2                      # (1 - g4) / 2
eps_color = make_eps()
site = ["t", "z", "y", "x"]      # index names of a lattice site in the contractions: local t, z, y, x. RESIDENT: the smeared time slices stay in this order after the FFT (no even-odd half); a propagator is (site, snk_spin, src_spin, snk_color, src_color)
#MEMORY: the momentum grid. The sink phase exp(-2pi i p.(x - x_src)/L) of a momentum p = (px, py, pz) is phase_x[px] phase_y[py] phase_z[pz],
#so the Fourier sums run over the values that each lattice axis takes in pf_plain_lattice (mom_values) and give every point (px, py, pz)
#of that grid; every momentum of pf_plain_list is one grid point (the production pairs: 5 x 5 values across the boost x 11 along it = the 275 momenta)
for boost_direction in dirs:                      # JOINT
    dirs[boost_direction].corr_dic = delta_params.make_containers_one_tsrc(latt_info)
    mom_values = []                                 # [values of px, values of py, values of pz], sorted. DIRECTION: lattice axes
    for mu in range(3):
        mom_values.append(sorted(set(p[mu] for p in dirs[boost_direction].pf_plain_lattice)))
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
            pf_lattice = dirs[boost_direction].pf_plain_lattice[plain_column[pf]]                                   # DIRECTION: the lattice momentum of the label p_f
            grid_list.append([mom_values[mu].index(pf_lattice[mu]) for mu in range(3)])       # MEMORY: its grid point
        q_pair[case] = np.array(q_list)                     # (pair, 3): q = p_f - p_i
        pf_grid[case] = cp.asarray(np.array(grid_list).T)   # (3, pair): index of px, of py and of pz of p_f in mom_values. MEMORY
    #RESIDENT: the kernels of the sink smearing in momentum space, made once per run: (sink smearing, sign of the quark boost) -> (Lz, Ly, Lx)
    sink_kernel_ft = {}
    for i_snk, (rho_T_sink, rho_z_sink, frac_sink) in enumerate(delta_params.smear_list):
        for sign in (-1, +1):
            sink_kernel_ft[i_snk, sign] = cp.fft.fftn(boosted_gaussian_kernel(cp, latt_info.size[:3], sign * dirs[boost_direction].k_list[i_snk], rho_T_sink, rho_z_sink, boost_direction))
    dirs[boost_direction].mom_values, dirs[boost_direction].pf_grid, dirs[boost_direction].sink_kernel_ft = mom_values, pf_grid, sink_kernel_ft
#q_pair (case -> q of its pairs, as labels) is the same for every direction


#======== output: one pion and one proton file per case and cfg ========
for boost_direction in dirs:                      # JOINT: one output folder per direction, current_dir of the setup is a dictionary
    dirs[boost_direction].gevp_dir = f"{current_dir[boost_direction]}/{dirs[boost_direction].smear_tag}_GEVP_sepq_{len(delta_params.t_base) * n_spatial_src}src_phyp_fb_tsep{delta_params.tsep_max}"      # new directory: never mixed with the full-time files of *_tsrcsave.py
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

def h5_name(d, case, particle, cfg):      # JOINT: d is the boost direction
    return f"{dirs[d].gevp_dir}/cfg{cfg}/{particle}_{dirs[d].smear_tag}_GEVP_sepq_pair_{case}_phyp_fb_tsep{delta_params.tsep_max}_cfg{cfg}.h5"

def part_name(d, case, particle, cfg, t_idx, pt2):
    return f"{dirs[d].gevp_dir}/cfg{cfg}/parts/{particle}_{dirs[d].smear_tag}_GEVP_sepq_{case}_phyp_fb_tsep{delta_params.tsep_max}_cfg{cfg}_t{t_idx}_{pt2}.npy"

def all_on_disk(names):
    #rank 0 checks and tells the other ranks, so that every rank skips the same work (gatherLattice is collective)
    found = all(os.path.exists(name) for name in names) if latt_info.mpi_rank == 0 else None
    return latt_info.mpi_comm.bcast(found, root=0)

#RESIDENT: the 12 solves of one source smearing. The source of column (spin, color) is K(x - x_src) on the time slice t0 for that spin and color and zero
#elsewhere, so only this one slice is made and each column is filled just before its solve: no propagator-sized source on the GPU (4.6 GB on a06)
assert 12 % delta_params.mrhs == 0, "the 12 columns are solved in groups of mrhs"      # TEST: arm E solves several columns together
def solve_smeared_source(k, src_pos, rho_T, rho_z, boost_direction):
    x0, y0, z0, t0 = src_pos
    t_local = t0 - latt_info.gt * latt_info.Lt                      # local time index of the source slice
    source_on_this_gpu = 0 <= t_local < latt_info.Lt
    if source_on_this_gpu:
        kernel = boosted_gaussian_kernel(cp, latt_info.size[:3], k, rho_T, rho_z, boost_direction)                     # (Lz, Ly, Lx)
        source_slice = cp.roll(kernel, shift=(z0, y0, x0), axis=(0, 1, 2))[None]                                         # (1, Lz, Ly, Lx): K(x - x_src)
        source_slice = lexico_to_evenodd_slab(cp, source_slice, t_local)[:, 0]                                           # (2, Lz, Ly, Lx//2)
    solution = LatticePropagator(latt_info)
    columns = [(spin, color) for spin in range(4) for color in range(3)]                    # TEST: the 12 columns in groups of mrhs (1 = one at a time)
    for first in range(0, 12, delta_params.mrhs):
        group = columns[first:first + delta_params.mrhs]
        b = MultiLatticeFermion(latt_info, delta_params.mrhs)       # b[i].data: (2, Lt_local, Lz, Ly, Lx//2, spin, color)
        for i, (spin, color) in enumerate(group):
            b[i].data[:] = 0
            if source_on_this_gpu:
                b[i].data[:, t_local, :, :, :, spin, color] = source_slice
        x = dirac.invertMultiSrc(b)
        for i, (spin, color) in enumerate(group):
            solution.setFermion(x[i], spin, color)
    return solution                                                 # stays on the GPU until its sink smearing

#CHECKPOINT (2026-12-23): one source time (16 positions x 3 directions) takes about an hour on a04. After every checkpoint_every positions each rank writes its sums of this
#source time to a file; when all ranks have written, rank 0 writes the marker file .done. A restarted job takes the newest complete checkpoint and goes on
#with the next position. Every checkpoint holds the sums of all positions so far, so the older one is deleted.
def checkpoint_name(cfg, t_idx, n_done, rank):
    return f"{next(iter(dirs.values())).gevp_dir}/cfg{cfg}/parts/checkpoint_t{t_idx}_n{n_done}_rank{rank}of{latt_info.mpi_size}.npz"

def save_checkpoint(cfg, t_idx, n_done):
    name = checkpoint_name(cfg, t_idx, n_done, latt_info.mpi_rank)
    with open(f"{name}.tmp", "wb") as f:
        np.savez(f, **{f"{d}_{key}": cp.asnumpy(dirs[d].corr_dic[key]) for d in dirs for key in dirs[d].corr_dic})
        f.flush(); os.fsync(f.fileno())
    os.replace(f"{name}.tmp", name)
    latt_info.mpi_comm.Barrier()                                # every rank has its file on disk
    if latt_info.mpi_rank == 0:
        open(checkpoint_name(cfg, t_idx, n_done, "s") + ".done", "w").close()
        for f in glob.glob(checkpoint_name(cfg, t_idx, "*", "*") + "*"):
            if f"_n{n_done}_rank" not in f:
                os.remove(f)                                    # the older checkpoint of this source time

def load_checkpoint(cfg, t_idx):
    #the number of positions already summed (0: no checkpoint); their sums are put into the containers
    n_done = 0
    if latt_info.mpi_rank == 0:
        n_done = max([int(f.split("_n")[-1].split("_rank")[0]) for f in glob.glob(checkpoint_name(cfg, t_idx, "*", "s") + ".done")], default=0)
    n_done = latt_info.mpi_comm.bcast(n_done, root=0)
    if n_done > 0:
        with np.load(checkpoint_name(cfg, t_idx, n_done, latt_info.mpi_rank)) as f:
            for d in dirs:
                for key in dirs[d].corr_dic:
                    dirs[d].corr_dic[key][...] = cp.asarray(f[f"{d}_{key}"])
        core.getLogger().info(f"CHECKPOINT: {n_done} positions of this source time taken over")
    return n_done

for i_cfg, cfg in tqdm(enumerate(measurement_list),desc=f"Processing cfgs"):

    if all_on_disk([h5_name(d, case, particle, cfg) for d in dirs for case, particle in file_list]):      # JOINT: every direction
        core.getLogger().info(f"SKIP CFG #{cfg}: its .h5 files are already saved")
        continue
    if latt_info.mpi_rank == 0:
        for d in dirs:
            os.makedirs(f"{dirs[d].gevp_dir}/cfg{cfg}/parts", exist_ok=True)      # also creates gevp_dir and the folder of the cfg

    prop1_inv = prop2_inv = prop1_ft = prop2_ft = p1 = p2 = None      # drop the previous cfg's arrays before QUDA works on the new gauge field
    release_cupy_cache()

    #READ GAUGE: the Coulomb-gauge-fixed file of this cfg (GAUGE FIXED OFFLINE, 2026-12-21). gauge_format of the setup chooses the file fixed with
    #GLU (nersc, double precision) or the file fixed with PyQUDA's fixingOVR at the gauge_fix_* values of this setup (milc, single precision).
    #A cfg the gauge fixing held back (theta above 2e-6) has no file and is skipped here.
    gauge_file = f"{gauge_file_prefix}.{cfg}"
    if not os.path.exists(gauge_file):
        core.getLogger().info(f"SKIP CFG #{cfg}: no gauge-fixed file {gauge_file}")
        continue                                    # every rank sees the same folder, so every rank skips the same cfg
    deviceSynchronize()
    s = perf_counter()
    if gauge_format == "nersc":
        gauge = io.readNERSCGauge(gauge_file, checksum=True, link_trace=True, plaquette=False)
    if gauge_format == "milc":
        gauge = io.readMILCGauge(gauge_file,checksum=True, reunitarize_sigma=1e-6)
    deviceSynchronize()
    core.getLogger().info(f"READ GAUGE #{cfg} ({gauge_format}): {perf_counter() - s} secs, {gauge_file}")

    #COULOMB GAUGE FIXING of the read links once more, for safety (2026-12-22, user): QUDA stops as soon as theta is below
    #gauge_fix_tolerance (the GLU files are far below it when they are read); then the theta and the cut of the job that fixed the gauge itself
    deviceSynchronize()
    s = perf_counter()
    gauge.fixingOVR(gauge_dir=delta_params.gauge_fix_dir, Nsteps=delta_params.gauge_fix_Nsteps, verbose_interval=delta_params.gauge_fix_verbose_interval,
                    relax_boost=delta_params.gauge_fix_relax_boost, tolerance=delta_params.gauge_fix_tolerance,
                    reunit_interval=delta_params.gauge_fix_reunit_interval, stopWtheta=delta_params.gauge_fix_stopWtheta)     # overrelaxation, since QUDA's FFT method runs on one GPU only
    theta = coulomb_gauge_theta(latt_info, gauge)
    deviceSynchronize()
    core.getLogger().info(f"COULOMB GAUGE FIXING (of the gauge-fixed file): {perf_counter() - s} secs, theta {theta:.3e}")
    if theta > 2e-6:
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
    if test_third_pass:      # TEST: arm D
        deviceSynchronize()
        s = perf_counter()
        dirac.loadGauge(gauge_hyp)
        deviceSynchronize()
        core.getLogger().info(f"THIRD MULTIGRID SETUP PASS: {perf_counter() - s} secs")
    gauge_hyp = None                                    # QUDA keeps its own copies of the links, and the Coulomb smearing uses no links
    release_cupy_cache()

    for t_idx, t0 in enumerate(t_src[i_cfg]):
        if all_on_disk([part_name(d, case, particle, cfg, t_idx, pt2) for d in dirs for case, particle in file_list for pt2 in delta_params.fb_index]):
            core.getLogger().info(f"SKIP T_SRC {t0}: already saved")
            continue
        for d in dirs:
            for key in dirs[d].corr_dic:
                dirs[d].corr_dic[key][...] = 0                  # the containers hold one t_src: start it from zero
        n_position = 0                                          # CHECKPOINT: positions of this source time done so far
        n_loaded = load_checkpoint(cfg, t_idx)
        for x_idx, x0 in enumerate(x_src[i_cfg]):
            for y_idx, y0 in enumerate(y_src[i_cfg]):
                for z_idx, z0 in enumerate(z_src[i_cfg]):

                    n_position += 1
                    if n_position <= n_loaded:
                        continue                                # CHECKPOINT: already in the sums

                    deviceSynchronize()
                    inner_loop = perf_counter()
                    core.getLogger().info(f"INNER LOOP STARTS")

                    src_pos = [x0, y0, z0, t0]
                    core.getLogger().info(f"SOURCE POSITION = {src_pos}")
                    for boost_direction in dirs:      # JOINT
                        #sink phases, one small table per lattice axis; conjugated so that the label is the physical momentum. RESIDENT: x is a plain axis now
                        phase_x = cp.exp(-2j * np.pi / delta_params.GLs * cp.outer(cp.asarray(dirs[boost_direction].mom_values[0]), cp.arange(delta_params.GLs) - x0))      # (px, Lx)
                        phase_y = cp.exp(-2j * np.pi / delta_params.GLs * cp.outer(cp.asarray(dirs[boost_direction].mom_values[1]), cp.arange(delta_params.GLs) - y0))      # (py, Ly)
                        phase_z = cp.exp(-2j * np.pi / delta_params.GLs * cp.outer(cp.asarray(dirs[boost_direction].mom_values[2]), cp.arange(delta_params.GLs) - z0))      # (pz, Lz)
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
                        dirs[boost_direction].phases, dirs[boost_direction].src_phase = (phase_x, phase_y, phase_z), src_phase

                    for i_src, (rho_T_src, rho_z_src, frac_src) in enumerate(delta_params.smear_list):
                        #JOINT: a source without boost and with equal widths does not know the direction: one set of solves serves all of them. A boosted source needs
                        #its own solves for every direction. group = the directions that use the same solves
                        if rho_T_src == rho_z_src and frac_src == 0:
                            groups = [list(dirs)]
                        else:
                            groups = [[d] for d in dirs]
                        for group in groups:
                            k_src = dirs[group[0]].k_list[i_src]

                            #SRC AND INVERT: boosted Gaussian in Coulomb gauge, -k for prop1 and +k for prop2
                            #prop1 is conjugated, and will be used for anti-quark
                            #prop2 is not conjugated, and will be used for quark
                            #RESIDENT: both solutions stay on the GPU (before: copied to host memory after the solve and back for every sink smearing)
                            prop1_inv = prop2_inv = prop1_ft = prop2_ft = p1 = p2 = None      # drop the previous source smearing's arrays before allocating new ones
                            deviceSynchronize()
                            release_cupy_cache()
                            s = perf_counter()
                            core.getLogger().info(f"SOLVING DIRAC EQ: source smearing {smear_names[i_src]} rho_T {rho_T_src} rho_z {rho_z_src}, frac {frac_src}, boost direction {' '.join(group)}")
                            prop1_inv = solve_smeared_source(-k_src, src_pos, rho_T_src, rho_z_src, group[0])
                            if np.any(k_src):
                                prop2_inv = solve_smeared_source(+k_src, src_pos, rho_T_src, rho_z_src, group[0])
                            else:
                                prop2_inv = prop1_inv
                            deviceSynchronize()
                            release_cupy_cache()
                            core.getLogger().info(f"INVERT 2 propagagors: {perf_counter() - s} secs")
                            log_gpu_memory("AFTER INVERT")


                            #SINK SMEARING AND CONTRACTION, nt_chunk time slices at a time. RESIDENT: the loop over the time slices is outside, the sink smearings inside,
                            #so each solution is Fourier transformed once and only nt_chunk smeared time slices exist at a time
                            deviceSynchronize()
                            s = perf_counter()
                            n_snk, n_gamma = len(delta_params.smear_list), len(delta_params.gamma_ids)
                            for d in group:      # JOINT: the momentum grid of a direction is 5 x 5 across its boost and 11 along it
                                n_px, n_py, n_pz = [len(values) for values in dirs[d].mom_values]
                                dirs[d].pion_open_grid   = cp.empty((n_snk, n_gamma, 4, 4, n_px, n_py, n_pz, latt_info.Lt), "<c16")          # (snk,g_snk,4,4,px,py,pz,Lt_local)
                                dirs[d].proton_open_grid = cp.empty((n_snk, n_gamma, 4, 4, 4, 4, n_px, n_py, n_pz, latt_info.Lt), "<c16")    # (snk,g_snk,4,4,4,4,px,py,pz,Lt_local)
                            for tc in range(0, latt_info.Lt, delta_params.nt_chunk):
                                ts = slice(tc, tc + delta_params.nt_chunk)
                                prop1_ft = cp.fft.fftn(evenodd_to_lexico_slab(cp, prop1_inv.data[:, ts], tc), axes=(1, 2, 3))            # (t, kz, ky, kx, 4, 4, 3, 3)
                                if prop2_inv is prop1_inv:                                                                               # source without boost
                                    prop2_ft = prop1_ft
                                else:
                                    prop2_ft = cp.fft.fftn(evenodd_to_lexico_slab(cp, prop2_inv.data[:, ts], tc), axes=(1, 2, 3))

                                for d in group:      # JOINT: the same spectra, the sink smearing, gammas and momenta of direction d
                                    phase_x, phase_y, phase_z = dirs[d].phases
                                    for i_snk in range(n_snk):

                                        #SINK: the same smearing with the sink parameters: multiply with the kernel in momentum space and transform back
                                        p1 = cp.fft.ifftn(prop1_ft * dirs[d].sink_kernel_ft[i_snk, -1][None, :, :, :, None, None, None, None], axes=(1, 2, 3))      # (t, z, y, x, 4, 4, 3, 3)
                                        p2 = cp.fft.ifftn(prop2_ft * dirs[d].sink_kernel_ft[i_snk, +1][None, :, :, :, None, None, None, None], axes=(1, 2, 3))

                                        # pion: the colors summed at each site, all four spins open. RESIDENT: once for all sink gammas (before: once per sink gamma)
                                        pion_spins = contract(p1.conj(), site + ["snk_spin_1", "src_spin_1", "snk_color", "src_color"],
                                                              p2,        site + ["snk_spin_2", "src_spin_2", "snk_color", "src_color"],
                                                              site + ["snk_spin_1", "snk_spin_2", "src_spin_2", "src_spin_1"])

                                        for i_gamma_sink, (CG_sink, G5G_sink) in enumerate(dirs[d].sink_factors):      # C Gamma_sink (proton), G5 Gamma_sink (pion)

                                            # diquark at each site: two quark lines of p2 joined by epsilon over the sink colors and C Gamma_sink; its source spins and colors stay
                                            # open, and the third sink color is left for the third quark
                                            diquark = contract(eps_color, ["snk_color_1", "snk_color_2", "snk_color_3"],
                                                               CG_sink,   ["snk_spin_1", "snk_spin_2"],
                                                               p2,        site + ["snk_spin_2", "src_spin_2", "snk_color_2", "src_color_2"],
                                                               p2,        site + ["snk_spin_1", "src_spin_1", "snk_color_1", "src_color_1"],
                                                               site + ["src_spin_1", "src_spin_2", "src_color_1", "src_color_2", "snk_color_3"])

                                            # pion: sink gamma at each site (step 1), then sites summed with the phases (step 2), one axis at a time:
                                            # x, then y, then z (opt_einsum's order). The two source spins stay open for the source gamma. MEMORY
                                            pion_site = contract(G5G_sink,   ["snk_spin_1", "snk_spin_2"],
                                                                 pion_spins, site + ["snk_spin_1", "snk_spin_2", "src_spin_2", "src_spin_1"],
                                                                 site + ["src_spin_2", "src_spin_1"])                                                             # step 1
                                            dirs[d].pion_open_grid[i_snk, i_gamma_sink][..., ts] = contract(phase_x,   ["px", "x"],
                                                                                                    phase_y,   ["py", "y"],
                                                                                                    phase_z,   ["pz", "z"],
                                                                                                    pion_site, site + ["src_spin_2", "src_spin_1"],
                                                                                                    ["src_spin_2", "src_spin_1", "px", "py", "pz", "t"])          # step 2

                                            # proton: colors and epsilon summed at each site, both Wick terms (step 1), then sites summed with the phases (step 2);
                                            # the source spins of quarks 1 and 2 and both spins of quark 3 stay open
                                            proton_site  = contract(eps_color, ["src_color_1", "src_color_2", "src_color_3"],                                   # step 1, first term
                                                                    diquark,   site + ["src_spin_1", "src_spin_2", "src_color_1", "src_color_2", "snk_color_3"],
                                                                    p2,        site + ["snk_spin_3", "src_spin_3", "snk_color_3", "src_color_3"],
                                                                    site + ["src_spin_1", "src_spin_2", "snk_spin_3", "src_spin_3"])
                                            #step 1, second term: quarks 1 and 3 exchanged at the source. Renaming the summed colors src_color_1 <-> src_color_3 makes it
                                            #minus the first term with src_spin_1 and src_spin_3 exchanged (epsilon changes sign), so first - second = first + first with the
                                            #axes of src_spin_1 (4) and src_spin_3 (7) swapped. SPEED: one site-local contraction less, the same memory
                                            proton_site = proton_site + proton_site.swapaxes(4, 7)      # axes: site (0-3), src_spin_1, src_spin_2, snk_spin_3, src_spin_3
                                            dirs[d].proton_open_grid[i_snk, i_gamma_sink][..., ts] = contract(phase_x,     ["px", "x"],                                  # step 2, one axis
                                                                                                      phase_y,     ["py", "y"],                                  # at a time as for
                                                                                                      phase_z,     ["pz", "z"],                                  # the pion. MEMORY
                                                                                                      proton_site, site + ["src_spin_1", "src_spin_2", "snk_spin_3", "src_spin_3"],
                                                                                                      ["src_spin_1", "src_spin_2", "snk_spin_3", "src_spin_3", "px", "py", "pz", "t"])
                                            del diquark, proton_site, pion_site
                                        del pion_spins
                                prop1_ft = prop2_ft = p1 = p2 = None

                            for d in group:
                                for i_snk in range(n_snk):
                                    for i_gamma_sink in range(n_gamma):
                                        for i_gamma_source, (GbarG5, CG_source) in enumerate(dirs[d].source_factors):      # Gamma_bar_source G5 (pion), -Gamma_bar_source C (proton)

                                            #MEMORY: the source gamma on every point of the momentum grid first (no copy of the open spins for every pair);
                                            #then every case takes the grid point of the p_f of each pair, times the source weight of its q
                                            pion_grid   = contract(GbarG5,                ["src_spin_2", "src_spin_1"],
                                                                   dirs[d].pion_open_grid[i_snk, i_gamma_sink],   ["src_spin_2", "src_spin_1", "px", "py", "pz", "t"],
                                                                   ["px", "py", "pz", "t"])                                                                 # (px,py,pz,Lt_local)
                                            proton_grid = contract(CG_source,             ["src_spin_1", "src_spin_2"],
                                                                   dirs[d].proton_open_grid[i_snk, i_gamma_sink], ["src_spin_1", "src_spin_2", "snk_spin_3", "src_spin_3", "px", "py", "pz", "t"],
                                                                   ["px", "py", "pz", "snk_spin_3", "src_spin_3", "t"])                                     # (px,py,pz,4,4,Lt_local)
                                            for case in delta_params.pairs:
                                                ix, iy, iz = dirs[d].pf_grid[case]                                                                  # (pair,) each
                                                dirs[d].corr_dic[f"pion_{case}"][i_snk, i_src, i_gamma_sink, i_gamma_source] += contract(
                                                    dirs[d].src_phase[case],           ["pair"],
                                                    pion_grid[ix, iy, iz],     ["pair", "t"],
                                                    ["pair", "t"])                                                                          # (pair, Lt_local)
                                                dirs[d].corr_dic[f"proton_{case}_dirac"][i_snk, i_src, i_gamma_sink, i_gamma_source] += contract(
                                                    dirs[d].src_phase[case],           ["pair"],
                                                    proton_grid[ix, iy, iz],   ["pair", "snk_spin_3", "src_spin_3", "t"],
                                                    ["snk_spin_3", "src_spin_3", "pair", "t"])                                              # (4, 4, pair, Lt_local)
                                dirs[d].pion_open_grid = dirs[d].proton_open_grid = None
                            deviceSynchronize()
                            core.getLogger().info(f"SINK SMEAR AND CONTRACT ALL: {perf_counter() - s} secs")

                    free, total = cp.cuda.runtime.memGetInfo()
                    pool = cp.get_default_memory_pool()
                    core.getLogger().info(f"GPU used {(total - free)/1e9:.1f} GB, cupy pool {pool.total_bytes()/1e9:.1f} GB, cupy live {pool.used_bytes()/1e9:.1f} GB")
                    core.getLogger().info(f"UNTIL CONTRACTION: {perf_counter() - inner_loop} secs")

                    if n_position % checkpoint_every == 0 and n_position < n_spatial_src:
                        s = perf_counter()
                        save_checkpoint(cfg, t_idx, n_position)
                        core.getLogger().info(f"CHECKPOINT after {n_position} positions: {perf_counter() - s} secs")

        #SAVE THIS T_SRC: every rank gathers each slab in the same order (gatherLattice is collective), rank 0 rolls it, keeps its forward and backward
        #time slices and writes them to parts/. Each part is written as .tmp and renamed when complete, so a job killed while saving leaves no half-written part.
        deviceSynchronize()
        s = perf_counter()
        for d in dirs:      # JOINT
            for case, particle in file_list:
                key = f"pion_{case}" if particle == "pion" else f"proton_{case}_dirac"
                corr = dirs[d].corr_dic[key]
                corr_slab = core.gatherLattice(corr.get(), [corr.ndim - 1, -1, -1, -1])                          # ALL ranks; time is the last axis
                if latt_info.mpi_rank == 0:
                    #ROLL so that time index 0 is t_src:  rolled[..., tau] = C[..., (t_src + tau) % 96]
                    corr_slab = np.roll(corr_slab, -t0, axis=-1)
                    if particle == "proton":
                        corr_slab[..., delta_params.GLt - t0:] *= -1                                  # antiperiodic sign for the times that wrapped around
                    #FORWARD AND BACKWARD: pt2_forward[..., tsep] = C(t_src + tsep), pt2_backward[..., tsep] = C(t_src - tsep), tsep = 0 .. tsep_max-1
                    for pt2, t_index in delta_params.fb_index.items():
                        part = part_name(d, case, particle, cfg, t_idx, pt2)
                        with open(f"{part}.tmp", "wb") as f:
                            np.save(f, corr_slab[..., t_index])     # (..., pair, tsep): saved straight from corr_slab, no fb_dic copy (2026-12-21; the same file bytes)
                            f.flush(); os.fsync(f.fileno())                 # wait until the part is really on disk: if the storage fails, an OSError here, never a damaged part under its final name
                        os.replace(f"{part}.tmp", part)
                del corr_slab
        latt_info.mpi_comm.Barrier()
        if latt_info.mpi_rank == 0:                             # CHECKPOINT: this source time is saved, its checkpoints are not needed any more
            for f in glob.glob(checkpoint_name(cfg, t_idx, "*", "*") + "*"):
                os.remove(f)
        core.getLogger().info(f"SAVE T_SRC {t0}: {perf_counter() - s} secs")

    #MERGE: rank 0 builds the .h5 files from the parts, then deletes the parts. Each file holds one group per pair, named pf_<x>_<y>_<z>_pi_<x>_<y>_<z>,
    #with the two datasets pt2_forward and pt2_backward; pf_list and pi_list give the pairs in order. The notes are attributes of the file, written once.
    #Files are written as .tmp and renamed when complete, so a job killed while merging leaves no half-filled file under the final name.
    deviceSynchronize()
    saving_started = perf_counter()
    for d in dirs:      # JOINT
        for case, case_pairs in delta_params.pairs.items():
            pair_names = []
            for pf, pi in case_pairs:
                pair_names.append(f"pf_{pf[0]}_{pf[1]}_{pf[2]}_pi_{pi[0]}_{pi[1]}_{pi[2]}")
            for particle in ["pion", "proton"]:
                key = f"pion_{case}" if particle == "pion" else f"proton_{case}_dirac"
                filename = h5_name(d, case, particle, cfg)
                dim_head = ["smear_sink","smear_source","gamma_sink","gamma_source"] + (["dirac_sink","dirac_source"] if particle == "proton" else [])

                if latt_info.mpi_rank == 0:
                    with h5py.File(f"{filename}.tmp", "w") as f:
                        f.create_dataset("pf_list", data=np.array([pf for pf, pi in case_pairs]))                    # (pair, 3): p_f of every pair, in the order of pair_names
                        f.create_dataset("pi_list", data=np.array([pi for pf, pi in case_pairs]))                    # (pair, 3): p_i of every pair
                        f.create_dataset("pz_list", data=np.array(delta_params.pz_list))
                        f.create_dataset("smear_list", data=np.array(delta_params.smear_list))                      # (smear, 3): rows [rho_T, rho_z, mom_frac]
                        f.create_dataset("k_list", data=np.array(dirs[d].k_list))
                        if particle == "proton":
                            f.create_dataset("parity_p", data=cp.asnumpy(parity_p))      # (1+g4)/2, for pt2_forward
                            f.create_dataset("parity_m", data=cp.asnumpy(parity_m))      # (1-g4)/2, for pt2_backward, enters with a minus sign
                        f.attrs["kinematic_case"] = case
                        f.attrs["frame"] = frame_note[case]
                        f.attrs["dim_spec"] = np.array(dim_head + ["t_src_list","tsep"], dtype=h5py.string_dtype())      # axes of every pt2_forward and pt2_backward
                        f.attrs["gamma_list"] = np.array(dirs[d].gamma_names, dtype=h5py.string_dtype())
                        f.attrs["smear_names"] = np.array(smear_names, dtype=h5py.string_dtype())
                        f.attrs["smear_list"] = np.array(delta_params.smear_list)                  # row i = [rho_T, rho_z, mom_frac] of smear index i (smear_sink and smear_source)
                        f.attrs["smear_list_note"] = f"rows [rho_T, rho_z, mom_frac] of smear_sink and smear_source; quark boost k = mom_frac * mom_max in units of 2pi/L along {d} (k_list dataset)"
                        f.attrs["spatial_sources"] = source_note
                        f.attrs["smearing"] = smearing_note
                        f.attrs["gauge_fixing"] = gauge_fix_note
                        f.attrs["momentum_convention"] = momentum_note
                        f.attrs["momentum_transfer"] = transfer_note
                        f.attrs["src_phase_sign"] = src_phase_sign                 # -1: weight exp(src_phase_sign * i 2pi/Ls q.x_src)
                        f.attrs["boost_direction"] = d
                        f.attrs["boost_direction_note"] = dirs[d].boost_direction_note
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
                            f.attrs["time_reflection"] = "pt2_backward[..., tsep] = s_a s_b pt2_forward[..., tsep] for tsep >= 1: " + dirs[d].time_reflection_note
                            f.attrs["propagator"] = f"prop1 smeared with boost -k and prop2 with +k, at source and sink (quarks boosted toward physical +{d})"
                        else:
                            f.attrs["diquark"] = "C Gamma_sink at the sink, -Gamma_bar_source C at the source, Gamma_bar = G4 Gamma^dagger G4"
                            f.attrs["how_to_project"] = ("NOT projected. Positive parity: C_forward(tsep) = sum_kl parity_p[k,l] M[l,k] with M = pt2_forward, "
                                                         "C_backward(tsep) = -sum_kl parity_m[k,l] M[l,k] with M = pt2_backward, l = dirac_sink, k = dirac_source. "
                                                         "Antiperiodic sign already applied. pt2_backward[..., 0] is the source slice projected with parity_m: do not use it. "
                                                         "The time reflection holds for the projected correlators, not for M: C_backward(tsep) = s_a s_b C_forward(tsep) "
                                                         "for tsep >= 1: " + dirs[d].time_reflection_note)
                            f.attrs["propagator"] = "prop2 (boost +k) for all three quark lines; source smearing = smear_list[smear_source], sink smearing = smear_list[smear_sink]"
                        shape = dirs[d].corr_dic[key].shape[:-2] + (len(t_src[i_cfg]), delta_params.tsep_max)      # (..., t_src, tsep): one pair (corr_dic[key] is (..., pair, Lt_local))
                        for name in pair_names:
                            for pt2 in delta_params.fb_index:
                                f.create_dataset(f"{name}/{pt2}", shape=shape, dtype="<c16")
                        for pt2 in delta_params.fb_index:
                            dsets = [f[f"{name}/{pt2}"] for name in pair_names]
                            for t_idx in range(len(t_src[i_cfg])):                   # the slabs saved during the run, already rolled, signed and cut to tsep_max
                                part = np.load(part_name(d, case, particle, cfg, t_idx, pt2))      # (..., pair, tsep)
                                for e, dset in enumerate(dsets):
                                    dset[..., t_idx, :] = part[..., e, :]
                    fd = os.open(f"{filename}.tmp", os.O_RDONLY); os.fsync(fd); os.close(fd)   # wait until the .h5 is really on disk, as for the parts
                    os.replace(f"{filename}.tmp", filename)

    #After all files of every direction are written, delete the "parts" folders (JOINT: not before, a restart needs the parts of all directions)
    if latt_info.mpi_rank == 0:
        for d in dirs:
            shutil.rmtree(f"{dirs[d].gevp_dir}/cfg{cfg}/parts")                   
    core.getLogger().info(f"SAVING SECTION:{perf_counter()-saving_started} secs")

    free, total = cp.cuda.runtime.memGetInfo()
    pool = cp.get_default_memory_pool()
    core.getLogger().info(f"END CFG #{cfg}: GPU used {(total - free)/1e9:.1f} GB, cupy pool {pool.total_bytes()/1e9:.1f} GB, cupy live {pool.used_bytes()/1e9:.1f} GB")

dirac.freeGauge()