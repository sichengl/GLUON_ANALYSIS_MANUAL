import os
import hashlib, itertools, json
from pathlib import Path
import argparse
import numpy as np
import cupy as cp
from pyquda_utils import core, io, phase, gamma
from time import perf_counter
from cupy.cuda.runtime import deviceSynchronize
from tqdm import tqdm
from coulomb_smearing_myownfft import coulomb_boosted_source, coulomb_gauge_theta      # SOLVER GRID TEST: source on a spatially split grid
from pt2_comm_tools_Equal_energy_perp_q import make_eps, release_cupy_cache, log_gpu_memory # tools/pt2_comm_tools_Equal_energy_perp_q.py: tools/pt2_comm_tools.py + the case Equal_energy_perp_q
from setup_2pt_solver_grid2226_test_a04m310_delta import *  # delta_params (the TwoPtParams of this run), cfg list, smearing operators, momentum tables, notes, paths

import sys, traceback
from mpi4py import MPI

#STOP ON ERROR: an uncaught error on any rank prints its traceback and kills all ranks of this run at once, so the job ends as FAILED instead of
#hanging until walltime (PyQUDA's endQuda at exit waits for the other ranks, which are waiting in a collective for this one)
def abort_on_error(exc_type, exc_value, exc_tb):
    traceback.print_exception(exc_type, exc_value, exc_tb)
    sys.stderr.flush()
    MPI.COMM_WORLD.Abort(1)
sys.excepthook = abort_on_error

#NODE TEST (asis) copy of a09m310/delta_2pt_production_a09m310_stream_e_direction_x/2pt_coulomb_boosted_sepq_3072srcs_delta_final_a09m310_streame.py
#(md5 93906d35) for the a06m310 / a04m310 node tests: the production code unchanged; only the setup (lattice, grid, multigrid, mrhs, nt_chunk, paths) differs.
#Every changed line is marked NODE TEST; the physics (smearings, gammas, momenta, contractions, files) is the production's.
#NOCHECK (2026-11-29): the Dirac operator comes from make_dirac_nocheck, without QUDA's multigrid self-test (it aborted a06 cfg 1026); marked NOCHECK.
#
#Final run: 2pt (pion + proton) in the sepq kinematics with the two tuned smearings of smear_list ([4.5, 2.25, 0.8] and [1.5, 1.5, 0]) and three
#gammas. Every source smearing is inverted once and its solutions are sink smeared with every entry of smear_list, so the files hold the full
#(2 smearings x 3 gammas) = 6 x 6 matrix for the GEVP. The Delta copy of 2pt_coulomb_boosted_sepq_1024srcs_delta_streame_test.py with the setup
#sepq_2pt_setup_delta_final_streame.py; the only change in this file is the gauge-fixing check, which skips a cfg instead of stopping the job.
#
#Direction version (a09m310/delta_2pt_production_a09m310_stream_e_direction_x: the copy of a09m310/smear_v1_directionxyz whose only change is the
#setup import, sepq_2pt_setup_delta_final_a09m310_streame.py): --boost_direction x, y or z (default z) is the lattice axis of the boost. Every place that depends on it
#is marked DIRECTION and is an "if boost_direction ==". With z this file does what the script of smear_v1_running/delta_stream_e_running does.


#PRODUCTION (2026-12-08): main of the Delta a04m310 production folders (the same file in the x, y and z folders). Copy of
#delta/delta_tests/a04m310/12node_gpuA100x4/method_1_mrhs1/2pt_coulomb_boosted_sepq_delta_a04m310_asis.py (md5 c5594dd3, job 24715815, the
#12-node production code) with the case Equal_energy_perp_q (lines marked Equal_energy_perp_q) and the setup import. No second multigrid setup pass, no nu_post,
#no cache switch: on Delta a04 every multigrid setup after the first one of a process may diverge, so the job script runs ONE cfg per process.

#SOLVER GRID TEST: from 2pt_production_a04m310_unknownstream_delta.py (md5 af562300).
#Each srun follows the production script through INVERT. Only t48 does gauge fixing and HYP.
#The other two steps read its links. Each builds its own MG once. No sink FFT, contraction or HDF5.
#Keep the production containers, phases, simultaneous boosted sources and QUDA call order.
parser = argparse.ArgumentParser()
parser.add_argument("--icfg", type=int, default=delta_params.icfg)      # starting position in cfg_list, e.g., icfg=100 means we start with the 100th cfg in the list, namely, 204+6*100=804
parser.add_argument("--n", type=int, default=delta_params.n_cfg)        # number of configs to measure in this one job
parser.add_argument("--boost_direction", type=str, default="z", choices=["x", "y", "z"])      # lattice axis of the boost
args = parser.parse_args()
boost_direction = args.boost_direction
if args.icfg != 0 or args.n != 1 or boost_direction != "z":
    parser.error("SOLVER GRID TEST requires --icfg 0 --n 1 --boost_direction z")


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
if grid_test == "xfast":      # SOLVER GRID TEST: consecutive ranks cover the two x and two y blocks
    core.init(delta_params.grid_size, grid_map="x_fastest", resource_path=quda_resource_path)
else:
    delta_params.init_quda(quda_resource_path)
latt_info = delta_params.make_latt_info()
if latt_info.mpi_rank == 0:
    print({**delta_params.make_run_parameters(n, t_src, x_src, y_src, z_src), "tsep_max": delta_params.tsep_max, "boost_direction": boost_direction})
dirac = delta_params.make_dirac_nocheck(latt_info)      # NOCHECK: QUDA multigrid self-test off (make_dirac_nocheck in tools/pt2_comm_tools.py)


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


#======== SOLVER GRID TEST: check the common links and sample solutions after each INVERT ========
def require(ok, message):
    if not ok:
        raise RuntimeError(message)


#======== compare the same physical blocks on different grids ========
def tiles(links, offset, shape=(4, 32, 32, 32)):
    """Grid-independent hashes. The links are [mu,t,z,y,x,row,col]."""
    require(links.dtype == np.complex128 and links.shape[0] == 4 and links.shape[5:] == (3, 3),
            f"unexpected link field {links.shape}, {links.dtype}")
    extents = links.shape[1:5]
    require(all(n % b == 0 for n, b in zip(extents, shape)), "non-integral gauge tiles")
    result = []
    for pos in itertools.product(*(range(0, n, b) for n, b in zip(extents, shape))):
        idx = (slice(None),) + tuple(slice(a, a + b) for a, b in zip(pos, shape))
        key = tuple(int(a + b) for a, b in zip(pos, offset))
        result.append((key, hashlib.sha256(np.ascontiguousarray(links[idx])).hexdigest()))
    return result


def fingerprint(gauge, info, comm):
    offset = [c*n for c, n in zip(info.grid_coord[::-1], info.size[::-1])]
    parts = comm.allgather(tiles(gauge.lexico(), offset))
    pairs = sorted(itertools.chain.from_iterable(parts))
    expected = list(itertools.product(range(0, 192, 4), *[range(0, 64, 32)]*3))
    require([key for key, _ in pairs] == expected, "missing/duplicated HYP tiles")
    return hashlib.sha256("".join(h for _, h in pairs).encode()).hexdigest()


def probes(data, info, pos, cp, comm):
    """Read all 144 spin/color entries at the source and two periodic offsets."""
    origin = np.multiply(info.grid_coord, info.size)
    found = []
    for i, shift in enumerate([(0, 0, 0, 0), (-1, -1, -1, -1), (1, 0, 2, 3)]):
        local = (np.add(pos, shift) % info.global_size) - origin
        if np.all(local >= 0) and np.all(local < info.size):
            x, y, z, t = map(int, local)
            value = cp.asnumpy(data[(x + y + z + t) % 2, t, z, y, x // 2])
            found.append((i, value))
    chunks = comm.gather(found, root=0)
    if comm.rank == 0:
        items = sorted(itertools.chain.from_iterable(chunks), key=lambda x: x[0])
        require([i for i, _ in items] == [0, 1, 2], "probe ownership error")
        return np.stack([a for _, a in items])


def write_record(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, allow_nan=False, indent=2))
    tmp.replace(path)

comm = latt_info.mpi_comm
grid_map = "x_fastest" if grid_test == "xfast" else "default"
coord = tuple(int(c) for c in latt_info.grid_coord)
expected_coord = np.unravel_index(comm.rank, delta_params.grid_size, order="F" if grid_test == "xfast" else "C")
require(comm.size == 48 and list(latt_info.grid_size) == delta_params.grid_size and coord == expected_coord,
        "Unexpected MPI grid or rank mapping")
require(tuple(latt_info.global_size) == (64, 64, 64, 192) and latt_info.t_boundary == -1, "Unexpected lattice")
placement = comm.allgather((MPI.Get_processor_name(), int(cp.cuda.runtime.getDevice()), coord))
require(len({h for h, _, _ in placement}) == 12 and len({(h, g) for h, g, _ in placement}) == 48,
        "Expected 48 distinct GPUs on 12 nodes")
core.getLogger().info(f"SOLVER GRID TEST: {grid_test}, grid {delta_params.grid_size}, mapping {grid_map}")
field = Path(current_dir) / "hyp.npy"

for i_cfg, cfg in tqdm(enumerate(measurement_list),desc=f"Processing cfgs"):

    for key in corr_dic:
        corr_dic[key][...] = 0
    prop1 = prop2 = prop1_inv = prop2_inv = pf_phases_plain = None      # drop the previous cfg's arrays before QUDA works on the new gauge field
    release_cupy_cache()

    #SOLVER GRID TEST: t48 uses the production gauge sequence and saves the links BEFORE loadGauge.
    if grid_test == "t48":
        from pyquda_io.npy import readGauge, writeGauge
        require(all(callable(f) for f in (io.readNPYGauge, io.writeNPYGauge, readGauge, writeGauge)),
                "missing double-precision PyQUDA gauge I/O")
        prepare_started = perf_counter()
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
        if not np.isfinite(theta) or theta < 0 or theta > 2e-6:
            raise RuntimeError(f"cfg {cfg}: Coulomb gauge fixing failed, theta={theta}")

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

        digest = fingerprint(gauge_hyp, latt_info, comm)
        io.writeNPYGauge(str(field), gauge_hyp)
        comm.Barrier()
        if latt_info.mpi_rank == 0:
            write_record(Path("prepare.json"), dict(cfg=int(cfg), theta=float(theta), digest=digest,
                         job=os.environ["SLURM_JOB_ID"], seconds=perf_counter()-prepare_started))
            core.getLogger().info(f"SHARED HYP SAVED: cfg {cfg}, SHA256 {digest}")
        comm.Barrier()
    else:
        prep = json.loads(Path("prepare.json").read_text())
        require(prep["cfg"] == cfg and prep["job"] == os.environ["SLURM_JOB_ID"], "Wrong shared gauge")
        gauge_hyp = io.readNPYGauge(str(field))
        digest = fingerprint(gauge_hyp, latt_info, comm)
        require(digest == prep["digest"], "Shared HYP links changed during redistribution")
        core.getLogger().info(f"SHARED HYP VERIFIED: cfg {cfg}, SHA256 {digest}")

    #LOAD GAUGE (also builds the multigrid setup)
    release_cupy_cache()
    deviceSynchronize()
    comm.Barrier()
    s = perf_counter()
    dirac.loadGauge(gauge_hyp)
    deviceSynchronize()
    setup_s = comm.allreduce(perf_counter() - s, op=MPI.MAX)
    core.getLogger().info(f"LOAD GAUGE AND MULTIGRID SETUP: {setup_s} secs")
    samples, positions = [], []

    for t_idx, t0 in enumerate(t_src[i_cfg]):
        for key in corr_dic:
            corr_dic[key][...] = 0                              # the containers hold one t_src: start it from zero
        for x_idx, x0 in enumerate(x_src[i_cfg]):
            for y_idx, y0 in enumerate(y_src[i_cfg]):
                for z_idx, z0 in enumerate(z_src[i_cfg]):
                    if (t_idx, x_idx, y_idx, z_idx) not in solver_source_indices:    # SOLVER GRID TEST
                        continue
                    times = {}

                    deviceSynchronize()
                    inner_loop = perf_counter()
                    core.getLogger().info(f"INNER LOOP STARTS")

                    src_pos = [x0, y0, z0, t0]
                    core.getLogger().info(f"SOURCE POSITION = {src_pos}")
                    #sink phases once, on the 99 momenta of pf_plain_list; conjugated so that the label is the physical momentum
                    pf_phases_plain = None                                                     # drop the previous source position's phases first
                    pf_phases_plain = mom_phase.getPhases(pf_plain_lattice, src_pos).conj()      # (99, 2, Lt_local, Lz, Ly, Lx//2). DIRECTION: the lattice momenta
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
                        prop1 = prop2 = prop1_inv = prop2_inv = None      # drop the previous source smearing's propagators before allocating new ones
                        deviceSynchronize()
                        s = perf_counter()
                        core.getLogger().info(f"SRC SMEARING: {smear_names[i_src]} rho_T {rho_T_src} rho_z {rho_z_src}, frac {frac_src}")
                        prop1_inv = coulomb_boosted_source(latt_info, -k_src, src_pos, rho_T_src, rho_z_src, boost_direction)
                        if np.any(k_src):
                            prop2_inv = coulomb_boosted_source(latt_info, +k_src, src_pos, rho_T_src, rho_z_src, boost_direction)
                        else:
                            prop2_inv = prop1_inv
                        
                        deviceSynchronize()
                        core.getLogger().info(f"SOURCE SMEAR: {perf_counter() - s} secs")

                        #INVERT
                        deviceSynchronize()
                        release_cupy_cache()
                        comm.Barrier()      # SOLVER GRID TEST: time the same two groups as production
                        s = perf_counter()
                        core.getLogger().info(f"SOLVING DIRAC EQ")
                        prop1_inv = core.invertPropagator(dirac, prop1_inv, mrhs=delta_params.mrhs)
                        if np.any(k_src):
                            prop2_inv = core.invertPropagator(dirac, prop2_inv, mrhs=delta_params.mrhs)
                        else:
                            prop2_inv = prop1_inv
                        #SOLVER GRID TEST: wait for the whole pair. No extra work between -k and +k.
                        deviceSynchronize()
                        elapsed = comm.allreduce(perf_counter() - s, op=MPI.MAX)
                        times["boosted" if np.any(k_src) else "zero"] = elapsed
                        core.getLogger().info(f"INVERT 2 propagagors: {elapsed} secs")
                        log_gpu_memory("AFTER INVERT")

                        # Sample only after stopping the timer. The zero-momentum solution is shared.
                        samples.append(probes(prop1_inv.data, latt_info, src_pos, cp, comm))
                        if np.any(k_src):
                            samples.append(probes(prop2_inv.data, latt_info, src_pos, cp, comm))

                    if latt_info.mpi_rank == 0:
                        row = dict(pos=list(map(int, src_pos)), warmup=(len(positions) == 0), times=times)
                        positions.append(row)
                        print("A04_POSITION", json.dumps(row, allow_nan=False), flush=True)

    #SOLVER GRID TEST: save the 3 propagator probes and 2 inversion intervals per source.
    comm.Barrier()
    if latt_info.mpi_rank == 0:
        require(len(positions) == len(solver_source_indices), "Incomplete source selection")
        samples = np.stack(samples)
        require(np.isfinite(samples).all(), "Nonfinite propagator probe")
        np.save(grid_test + "_probes.npy", samples, allow_pickle=False)
        write_record(Path(grid_test + ".json"), dict(stage=grid_test, cfg=int(cfg), job=os.environ["SLURM_JOB_ID"],
                     digest=digest, grid=delta_params.grid_size, placement=placement, mapping=grid_map,
                     mass=delta_params.mass, csw=delta_params.clover_coeff_t, tol=delta_params.tol, mrhs=delta_params.mrhs,
                     blocks=delta_params.multigrid, direction=boost_direction, boundary=latt_info.t_boundary,
                     positions=positions, setup_s=setup_s))

    free, total = cp.cuda.runtime.memGetInfo()
    pool = cp.get_default_memory_pool()
    core.getLogger().info(f"END CFG #{cfg}: GPU used {(total - free)/1e9:.1f} GB, cupy pool {pool.total_bytes()/1e9:.1f} GB, cupy live {pool.used_bytes()/1e9:.1f} GB")

dirac.freeGauge()
comm.Barrier()
if latt_info.mpi_rank == 0:
    print("A04_FINISHED", grid_test, flush=True)
