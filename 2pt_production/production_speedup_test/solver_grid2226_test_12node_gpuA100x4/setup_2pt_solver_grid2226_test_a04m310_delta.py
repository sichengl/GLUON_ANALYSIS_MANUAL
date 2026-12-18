#DELTA PRODUCTION (2026-12-08): setup of delta/a04m310/delta_2pt_production_a04m310_unknownstream_direction_z. Copy of frontier/final_production_frontier/8gpu/a04m310/
#frontier_2pt_production_a04m310_unknownstream_direction_z/setup_2pt_production_a04m310_unknownstream_frontier.py (md5 b1b93afa), so that a cfg
#has the same physics, sources and names on both clusters (apart from the cluster). Changed (marked DELTA PRODUCTION): the GPU grid (12 gpuA100x4
#nodes = 48 GPUs) and multigrid blocks of job 24715815, nt_chunk 1 (24715815; 40 GB GPUs), the Delta gauge folder, output root, tuning cache
#and cluster. The comments below that describe the Frontier copy are those of the base.
#PRODUCTION (2026-12-08): setup of frontier/a04m310/frontier_2pt_production_a04m310_unknownstream_direction_z. Copy of frontier/final_production_frontier/8gpu/a04m310/frontier_2pt_production_a04m310_direction_x (12-07, scratchpad only)/sepq_2pt_setup_frontier_final_32gcd_a04m310.py (md5 51073bbb).
#Changed (marked PRODUCTION 2026-12-08 or Equal_energy_perp_q): the case Equal_energy_perp_q, cluster + stream + direction in the output names, direction z. Every physics and solver value is the base's.
#NODE TEST setup for a04m310 (l64192f211b700m00316m0158m188, 64^3 x 192) on 4 Frontier node(s), 32 GCDs along t (6 time slices each), folder frontier/final_production_frontier/8gpu/a04m310/frontier_2pt_production_a04m310_unknownstream_direction_z.
#PRODUCTION (2026-12-07): renamed copy of a04m310/nu_post_nt_chunk_test_4node/method_2_nt_chunk_2/sepq_2pt_setup_frontier_a04m310_nu_post_nt_chunk_test.py
#(md5 042324e9, job 6097266), the setting decided for the Frontier a04 production. Changed (marked PRODUCTION): the sources (3072 per cfg instead
#of 24), the output names (now with the mass), the output folder and the tuning cache. Every other value is that of job 6097266: grid, c_SW,
#multigrid blocks, mrhs 1, gauge fixing 80000 steps, nt_chunk 2, smearings, tsep_max 42.
#NOT FINAL: the smearings are a09's scaled in fm, not tuned on a04. MASS (2026-12-08): -0.0358, tuned on the Frontier pion scan (mass line below).
#The mass is part of every output folder and file name, so runs at different masses can never mix.
#NU POST TEST (2026-12-06): renamed copy of a04m310/multigrid_setup_test_4node/method_2_second_setup_pass/sepq_2pt_setup_frontier_a04m310_multigrid_setup_test.py
#(md5 df4160b4, job 6092661) for the a04 nu_post and nt_chunk test (../README.txt). Changed (marked NU POST TEST): the test and method name in the
#output names, the output folder and the tuning cache, and nt_chunk (2 instead of 1).
#FRONTIER MG TEST (2026-12-05): copy of ../../4node/method_1_mrhs1/sepq_2pt_setup_frontier_a04m310.py (md5 4a38855f). Changed (marked FRONTIER MG TEST): c_SW 1.029 -> 1.03144 (the measured value, as on Delta),
#smear_tag, current_dir and quda_resource_path (ONE tuning cache for both methods, started from a copy of the node test's tunecache.tsv).
#Every other value is the node test's: cfg 1002 first, 24 sources, gauge fixing 80000 steps, mrhs 1, tolerance 1e-8, grid and multigrid blocks.
#FRONTIER copy of delta/final_decision_for_production_delta/a04m310/4node/method_1_mrhs1/sepq_2pt_setup_delta_a04m310.py: only the Orion paths differ (gauge_dir, current_dir,
#quda_resource_path) and the comments that name the machine.
#Copy of a09m310/delta_2pt_production_a09m310_stream_e_direction_x/sepq_2pt_setup_delta_final_a09m310_streame.py (md5 fd51fd80): the same 2pt
#(pion + proton, sepq kinematics, two smearings, three gammas, 99 sink momenta); every changed value is marked NODE TEST. Choices still to be
#confirmed for the production: the smearing widths (a09's in fm, scale 2 = a09/a04 (0.0871/~0.042)), tsep_max (a09's 20 in fm), the source grid
#(this test: 24 sources per cfg; production: 3072 on a09's spacing in fm) and, for a04, the mass and c_SW.
#SOLVER GRID TEST: copy of setup_2pt_production_a04m310_unknownstream_delta.py (md5 b904ba46).
#Keep the production source arrays, momentum tables, smearing parameters, mass, clover and MG.
#Pin cfg 1002 for all steps. The job supplies an independent QUDA cache for each grid.
import os
import numpy as np
from pt2_comm_tools_Equal_energy_perp_q import TwoPtParams          # tools/pt2_comm_tools_Equal_energy_perp_q.py (tools/pt2_comm_tools.py + the case Equal_energy_perp_q): the job script copies it into the run folder


#======== parameters of the 2pt run, kept in the class; those not set here keep the defaults of TwoPtParams ========
#(temporal_shift 5, spatial_shift 3, t_boundary -1, anisotropy 1.0, xi_0 1.0, mrhs 12, gauge_fix_dir 3, hyp_dir_ignore -1, --icfg 0, --n 20)
delta_params = TwoPtParams()

#lattice and cfgs
delta_params.GLs = 64                                     # NODE TEST
delta_params.GLt = 192                                    # NODE TEST
delta_params.cfg_first = 1002                              # NODE TEST: the first cfg of the Delta copy (the same cfgs as on Delta)
delta_params.cfg_step = 6

#sources of the first cfg; they move by temporal_shift and spatial_shift from one cfg to the next
delta_params.t_base = np.arange(0, delta_params.GLt, 8)      # 24 t_src (PRODUCTION: a09's step 4 in fm)
delta_params.x_base = np.arange(0, delta_params.GLs, 16)     # 4 x (PRODUCTION: a09's step 8 in fm)
delta_params.y_base = np.arange(0, delta_params.GLs, 16)     # 4 y
delta_params.z_base = np.arange(0, delta_params.GLs, 8)      # 8 z (PRODUCTION: a09's step 4 in fm)      # 24 x 4 x 4 x 8 = 3072 sources, the a09 production layout

#QUDA: grid of 32 GPUs along t (NODE TEST), clover Wilson Dirac operator, multigrid solver
delta_params.grid_size = [1, 1, 1, 48]                # DELTA PRODUCTION: 12 gpuA100x4 nodes x 4 GPUs (job 24715815)
#SOLVER GRID TEST: t48 keeps the production grid. Only the last layout changes the rank mapping.
grid_test = os.environ.get("SOLVER_GRID", "t48")
if grid_test not in ("t48", "split", "xfast"):
    raise ValueError(f"unknown SOLVER_GRID={grid_test}")
if grid_test in ("split", "xfast"):
    delta_params.grid_size = [2, 2, 2, 6]          # local 32^4 -> 8 x 8 x 8 x 16 -> 4 x 4 x 4 x 16

delta_params.mass = -0.0358                         # MASS 2026-12-08: tuned on the Frontier pion scan (masses -0.032 .. -0.037, 10 cfgs, point sources): a M_pi = 0.068 (the sea pion, 315 MeV) at m = -0.03576(6) (linear fit of (a M_pi)^2; quadratic -0.03575), rounded to 4 decimals (a M_pi ~0.0676)
delta_params.tol = 1e-8
delta_params.maxiter = 1000
delta_params.clover_coeff_t = 1.03144                  # FRONTIER MG TEST: c_SW from the HYP plaquette
delta_params.clover_coeff_r = 1.03144                  # FRONTIER MG TEST
delta_params.multigrid = [[4, 4, 4, 2], [2, 2, 2, 1]]        # DELTA PRODUCTION (job 24715815): local t 4 -> 2 -> 2, x y z 64 -> 16 -> 8: every coarse extent even
delta_params.mrhs = 1                                    # NODE TEST: columns solved together (default 12); each one costs QUDA and PyQUDA workspace

#Coulomb gauge fixing by overrelaxation, then one HYP step
delta_params.gauge_fix_Nsteps = 80000
delta_params.gauge_fix_verbose_interval = 500
delta_params.gauge_fix_relax_boost = 1.7
delta_params.gauge_fix_tolerance = 1e-12
delta_params.gauge_fix_reunit_interval = 10
delta_params.gauge_fix_stopWtheta = 1
delta_params.hyp_n_steps = 1
delta_params.hyp_alpha1 = 0.75
delta_params.hyp_alpha2 = 0.6
delta_params.hyp_alpha3 = 0.3

#40 GB A100s: the site-local contractions run on nt_chunk local time slices at a time
delta_params.nt_chunk = 1                                # DELTA PRODUCTION: as job 24715815 (40 GB A100s)
                                                         # (Frontier: 2 of its 6 local time slices at a time; here one of the 4)

#smearings [rho_T, rho_z, mom_frac], each with its own quark boost k = mom_frac * mom_max along z; interpolators
delta_params.smear_list = [[9.0, 4.5, 0.8],       # boosted, for pz >= 2   (NODE TEST: a09's [4.5, 2.25, 0.8] in fm)
                           [3.0, 3.0, 0.0]]        # unboosted, for pz 0-1 (NODE TEST: a09's [1.5, 1.5, 0] in fm)
delta_params.mom_min = 0
delta_params.mom_max = 6
delta_params.k_list = [np.array([0, 0, frac * delta_params.mom_max]) for rho_T, rho_z, frac in delta_params.smear_list]
delta_params.gamma_ids = [15, 7, 11]                # Gamma(15) = G5, Gamma(7) = G5G4 = -G4G5, Gamma(11) = G3G5

#momentum transfers and sink momenta
delta_params.q_forward_list     = [[ 0, 0, 0]]
delta_params.q_sym_0xi_list     = [[ 2, 0, 0],[-2, 0, 0],[ 0, 2, 0],[ 0,-2, 0],[ 2, 2, 0],[ 2,-2, 0],[-2, 2, 0],[-2,-2, 0]]
delta_params.q_sym_non0xi_list  = [[ 0, 0, 2],[ 2, 0, 2],[-2, 0, 2],[ 0, 2, 2],[ 0,-2, 2],[ 2, 2, 2],[ 2,-2, 2],[-2, 2, 2],[-2,-2, 2],
                                   [ 0, 0,-2],[ 2, 0,-2],[-2, 0,-2],[ 0, 2,-2],[ 0,-2,-2],[ 2, 2,-2],[ 2,-2,-2],[-2, 2,-2],[-2,-2,-2]]
delta_params.q_asy_0xi_list     = [[ 1, 0, 0],[-1, 0, 0],[ 0, 1, 0],[ 0,-1, 0],[ 1, 1, 0],[ 1,-1, 0],[-1, 1, 0],[-1,-1, 0]]
delta_params.q_asy_non0xi_list  = [[ 0, 0, 1],[ 1, 0, 1],[-1, 0, 1],[ 0, 1, 1],[ 0,-1, 1],[ 1, 1, 1],[ 1,-1, 1],[-1, 1, 1],[-1,-1, 1],
                                   [ 0, 0,-1],[ 1, 0,-1],[-1, 0,-1],[ 0, 1,-1],[ 0,-1,-1],[ 1, 1,-1],[ 1,-1,-1],[-1, 1,-1],[-1,-1,-1],
                                   [ 0, 0, 2],[ 1, 0, 2],[-1, 0, 2],[ 0, 1, 2],[ 0,-1, 2],[ 1, 1, 2],[ 1,-1, 2],[-1, 1, 2],[-1,-1, 2],
                                   [ 0, 0,-2],[ 1, 0,-2],[-1, 0,-2],[ 0, 1,-2],[ 0,-1,-2],[ 1, 1,-2],[ 1,-1,-2],[-1, 1,-2],[-1,-1,-2]]
delta_params.q_Equal_energy_perp_q_list = [[ 1, 1, 0],[ 1,-1, 0],[-1, 1, 0],[-1,-1, 0]]      # Equal_energy_perp_q (2026-12-08): q = (qx,qy,0), p_f = (qx,0,pz), p_i = (0,-qy,pz)
delta_params.q_plain_list       = [[ 0, 0, 0]]
delta_params.pz_list = list(range(delta_params.mom_min, delta_params.mom_max + 1))
delta_params.pf_plain_list = [[px, py, pz] for px in [0,-1,1] for py in [0,-1,1] for pz in range(delta_params.mom_min - 2, delta_params.mom_max + 3)]

#forward and backward time slices of the *_fb output (taken after the roll, so index 0 is t_src)
delta_params.tsep_max = 42                                # NODE TEST: a09's 20 in fm
forward_index  = np.arange(delta_params.tsep_max)                           # 0, 1, 2, ..., 41:   C(t_src + tsep)
backward_index = (-np.arange(delta_params.tsep_max)) % delta_params.GLt     # 0, 191, 190, ..., 151: C(t_src - tsep)
delta_params.fb_index = {"pt2_forward": forward_index, "pt2_backward": backward_index}      # dataset name in the .h5 file: its time slices after the roll


#======== cfgs, smearing operators and momentum tables (not in the class) ========
#NODE TEST: the cfgs are the complete gauge files <ensemble>.<N> in the Frontier gauge folder with N >= cfg_first (a file still being copied stops here)
ensemble = "l64192f211b700m00316m0158m188"
gauge_dir = "/work/hdd/biqz/MILC/l64192f211b700m00316m0158m188"      # DELTA PRODUCTION: the Delta gauge folder (copied from Frontier with Globus)
gauge_file_bytes = delta_params.GLs**3 * delta_params.GLt * 4 * 18 * 4 + 96     # MILC single precision links + 96-byte header
#SOLVER GRID TEST: use the same file even if other gauge files arrive during the job.
#The launch script checks its size. This also lets the comparison run without access to MILC files.
cfg_list = np.array([delta_params.cfg_first])
cfg_measure_spacing = 1
src_phase_sign = -1
n_spatial_src = len(delta_params.x_base) * len(delta_params.y_base) * len(delta_params.z_base)
smear_names = ["rho9z4p5", "rho3"]           # one name per row of delta_params.smear_list
frac_str = [("%.3f" % frac).rstrip("0").rstrip(".").replace(".", "p") for rho_T, rho_z, frac in delta_params.smear_list]
cluster = "delta"      # DELTA PRODUCTION 2026-12-08: the cluster, in every output name
stream = "unknownstream"      # PRODUCTION 2026-12-08: the stream, in every output name
smear_tag = f"a04m310_{stream}_{cluster}_m{delta_params.mass:.4f}_coulomb_{'-'.join(smear_names)}_frac{'-'.join(frac_str)}_smear"      # PRODUCTION 2026-12-08: ensemble, stream and cluster, mass in every folder and file name (the main adds _direction_<d>); _smear: one smear axis per end

P_list = np.array([[0, 0, pz] for pz in delta_params.pz_list])
pf_forward_table    = P_list + np.array(delta_params.q_forward_list)[:, None]
pf_sym_0xi_table    = P_list + np.array(delta_params.q_sym_0xi_list)[:, None] // 2
pf_sym_non0xi_table = P_list + np.array(delta_params.q_sym_non0xi_list)[:, None] // 2
pf_asy_0xi_table    = P_list + np.array(delta_params.q_asy_0xi_list)[:, None]
pf_asy_non0xi_table = P_list + np.array(delta_params.q_asy_non0xi_list)[:, None]
pf_Equal_energy_perp_q_table = P_list + np.array([[qx, 0, 0] for qx, qy, qz in delta_params.q_Equal_energy_perp_q_list])[:, None]      # Equal_energy_perp_q (2026-12-08): (q:4, pz:7, xyz:3), p_f = (qx,0,pz)

pf_forward_index_list    = [[delta_params.pf_plain_list.index(pf) for pf in row] for row in pf_forward_table.tolist()]
pf_sym_0xi_index_list    = [[delta_params.pf_plain_list.index(pf) for pf in row] for row in pf_sym_0xi_table.tolist()]
pf_sym_non0xi_index_list = [[delta_params.pf_plain_list.index(pf) for pf in row] for row in pf_sym_non0xi_table.tolist()]
pf_asy_0xi_index_list    = [[delta_params.pf_plain_list.index(pf) for pf in row] for row in pf_asy_0xi_table.tolist()]
pf_asy_non0xi_index_list = [[delta_params.pf_plain_list.index(pf) for pf in row] for row in pf_asy_non0xi_table.tolist()]
pf_Equal_energy_perp_q_index_list = [[delta_params.pf_plain_list.index(pf) for pf in row] for row in pf_Equal_energy_perp_q_table.tolist()]      # Equal_energy_perp_q (2026-12-08)


#======== notes written into the .h5 attributes ========
smearing_note = ("boosted Gaussian in Coulomb gauge, no gauge links: K(d) = exp(-(dx^2+dy^2)/rho_T^2 - dz^2/rho_z^2) exp(+i 2pi/L k.d), d = x - y, "
                 "Gaussian part normalized to sum 1; source and sink smearings each run over the rows of smear_list, [rho_T, rho_z, mom_frac] with "
                 "quark boost k = mom_frac * mom_max along z: [9.0, 4.5, 0.8] (k = 4.8) and [3.0, 3.0, 0] (k = 0)")
gauge_fix_note = (f"Coulomb gauge fixing of the unsmeared links by overrelaxation, fixingOVR(gauge_dir={delta_params.gauge_fix_dir}, "
                  f"Nsteps={delta_params.gauge_fix_Nsteps}, verbose_interval={delta_params.gauge_fix_verbose_interval}, "
                  f"relax_boost={delta_params.gauge_fix_relax_boost}, tolerance={delta_params.gauge_fix_tolerance}, "
                  f"reunit_interval={delta_params.gauge_fix_reunit_interval}, stopWtheta={delta_params.gauge_fix_stopWtheta}), before HYP")
momentum_note = ("sink phase exp(-2 pi i p.(x - x_src)/L) (conjugate of PyQUDA MomentumPhase): the momentum_list dataset gives the physical sink "
                 "momentum p_f of every entry; the quarks are boosted toward physical +z, so +pz has the best overlap")
source_note = (f"spatial sources contracted: for every t_src, mean over the {n_spatial_src} positions x_src_list x y_src_list x z_src_list, weighted by "
               "exp(-i 2pi/Ls q.x_src) with q from the q_list dataset. This phase is ALREADY APPLIED: do not apply it again in the 3pt build")
time_reflection_note = ("C_ab(Lt - t) = s_a s_b C_ab(t) with s = +1 for G5, -1 for G5G4, +1 for G3G5 (a = gamma_sink, b = gamma_source): "
                        "the elements pairing G5G4 with G5 or G3G5 are odd, include the sign when averaging forward and backward")
time_index_note = (f"pt2_forward[..., tsep] = C(t_src + tsep), pt2_backward[..., tsep] = C(t_src - tsep), tsep = 0 .. {delta_params.tsep_max - 1}; "
                   "index 0 is the source slice in both. dim_time gives the time after the roll, (t - t_src) % Lt, of every tsep; the other time slices are not saved")
transfer_note = ("P_f = P_i + q (physical momenta, equal to the labels): source weight exp(-i 2pi/Ls q.x_src), gluon operator "
                    "Fourier transformed with exp(+i 2pi/Ls q.z) (FF q_phase_sign = +1). The initial-state 2pt of a 3pt at sink "
                    "label pf and transfer q is at label pf - q.")


#======== path definitions ========
#SOLVER GRID TEST: no production files are written. Each array task has a new run folder.
current_dir = os.getcwd()
quda_resource_path = os.path.join(current_dir, "quda_" + grid_test)
gauge_file_prefix = f"{gauge_dir}/{ensemble}"     # gauge file of cfg N: {gauge_file_prefix}.{N}


#SOLVER GRID TEST: indices into the production t_src, x_src, y_src, z_src arrays.
#Same nine positions as the first solver test, now in the production loop order.
#Warm up at the origin. Time eight positions, one in each spatial octant.
solver_source_indices = (
    (0, 0, 0, 0),
    (0, 0, 2, 4), (0, 2, 2, 4),
    (6, 0, 0, 0), (6, 2, 0, 0),
    (12, 0, 0, 4), (12, 2, 0, 4),
    (18, 0, 2, 0), (18, 2, 2, 0),
)
