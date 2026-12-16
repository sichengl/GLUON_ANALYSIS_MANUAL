#PROTON SMEAR TEST (2026-12-15): setup of frontier/frontier_tests/8gpu/a06m310/frontier_proton_smearing_test_a06m310_streama_direction_x: a scan of ten Coulomb-gauge smearings
#for the proton 2pt (overlap and noise at low and high pz), the same physical smearings on a09 and a06. Renamed copy of
#frontier/final_production_frontier/8gpu/a06m310/frontier_2pt_production_a06m310_stream_a_direction_x/setup_2pt_production_a06m310_streama_frontier.py (md5 5d3165c1), the Frontier a06 x production setup.
#Changed (marked PROTON SMEAR TEST): smear_list (0 [6.75, 3.375, 0.8]; 1 [2.25, 2.25, 0.0]; 2 [4.5, 4.5, 0.0]; 3 [6.75, 6.75, 0.0]; 4 [9.0, 9.0, 0.0]; 5 [9.0, 4.5, 0.8]; 6 [11.25, 5.625, 0.8]; 7 [9.0, 4.5, 0.5]; 8 [9.0, 4.5, 0.65]; 9 [9.0, 4.5, 1.0]), smear_names, smear_tag (short),
#the sources (32 per cfg) and the output folder (current_dir). Every physics and solver value is the production's (mass, c_SW, gammas, momenta,
#tsep_max, grid, multigrid, mrhs, nt_chunk, gauge fixing, tolerance, cfg list, tuning cache).
#PRODUCTION (2026-12-08): setup of frontier/a06m310/frontier_2pt_production_a06m310_stream_a_direction_x. Copy of frontier/final_production_frontier/8gpu/a06m310/frontier_2pt_production_a06m310_stream_a_direction_x (12-07, scratchpad only)/sepq_2pt_setup_frontier_final_8gcd_a06m310_streama.py (md5 c1d5d947).
#Changed (marked PRODUCTION 2026-12-08 or Equal_energy_perp_q): the case Equal_energy_perp_q, cluster + stream + direction in the output names, direction x. Every physics and solver value is the base's.
#SOURCES (2026-12-08, decided): 36 t_src x 3 x x 3 y x 3 z = 972 sources per cfg and direction (t step 4, x/y/z step 16) instead of
#24 x 4 x 4 x 8 = 3072; the output folder says 972src. Lines marked SOURCES. Delta and Frontier keep the same sources for a cfg.
#NODE TEST setup for a06m310 (l48144f211b672m0048m024m286a, 48^3 x 144) on 1 Frontier node(s), 8 GCDs along t (18 time slices each), folder frontier/final_production_frontier/8gpu/a06m310/frontier_2pt_production_a06m310_stream_a_direction_x.
#PRODUCTION (2026-12-07): renamed copy of a06m310/techniques_together_test_1node/method_1_nu_post_nt_chunk_4/
#sepq_2pt_setup_frontier_a06m310_streama_techniques_together_test.py (md5 0620538d, job 6099220), the setting decided for the Frontier a06
#production. Changed (marked PRODUCTION): the sources (3072 per cfg instead of 24), the output names, the output folder and the tuning cache.
#Every other value is that of job 6099220: grid, mass, c_SW, multigrid blocks, mrhs 1, gauge fixing 80000 steps, nt_chunk 4, smearings, tsep_max 30.
#TOGETHER TEST (2026-12-06): renamed copy of a06m310/multigrid_middle_level_test_1node/method_1_nu_post_8_4_8/sepq_2pt_setup_frontier_a06m310_streama_multigrid_middle_level_test.py
#(md5 c41a173d, job 6092745) for the techniques together test (../README.txt). Changed (marked TOGETHER TEST): the test and method name in the
#output names, the output folder and the tuning cache, and nt_chunk (4 instead of 1).
#LEVEL TEST (2026-12-05): renamed copy of a06m310/1node/method_1_mrhs1/sepq_2pt_setup_frontier_a06m310_streama.py (md5 ffcd5fd1, job 6015480) for the
#multigrid middle level test (../README.txt). Changed (marked LEVEL TEST): the test and method name in the output names, the output folder and
#the tuning cache. Everything else is unchanged (gauge fixing 80000 steps, cfg 1002 first, 24 sources).
#FRONTIER copy of delta/final_decision_for_production_delta/a06m310/1node/method_1_mrhs1/sepq_2pt_setup_delta_a06m310_streama.py: only the Orion paths differ (gauge_dir, current_dir,
#quda_resource_path) and the comments that name the machine.
#Copy of a09m310/delta_2pt_production_a09m310_stream_e_direction_x/sepq_2pt_setup_delta_final_a09m310_streame.py (md5 fd51fd80): the same 2pt
#(pion + proton, sepq kinematics, two smearings, three gammas, 99 sink momenta); every changed value is marked NODE TEST. Choices still to be
#confirmed for the production: the smearing widths (a09's in fm, scale 1.5 = a09/a06 (0.0871/0.0582)), tsep_max (a09's 20 in fm), the source grid
#(this test: 24 sources per cfg; production: 3072 on a09's spacing in fm) and, for a04, the mass and c_SW.
import os
import numpy as np
from pt2_comm_tools_Equal_energy_perp_q import TwoPtParams          # tools/pt2_comm_tools_Equal_energy_perp_q.py (tools/pt2_comm_tools.py + the case Equal_energy_perp_q): the job script copies it into the run folder


#======== parameters of the 2pt run, kept in the class; those not set here keep the defaults of TwoPtParams ========
#(temporal_shift 5, spatial_shift 3, t_boundary -1, anisotropy 1.0, xi_0 1.0, mrhs 12, gauge_fix_dir 3, hyp_dir_ignore -1, --icfg 0, --n 20)
delta_params = TwoPtParams()

#lattice and cfgs
delta_params.GLs = 48                                     # NODE TEST
delta_params.GLt = 144                                    # NODE TEST
delta_params.cfg_first = 1002                              # NODE TEST: the first cfg of the Delta copy (the same cfgs as on Delta)
delta_params.cfg_step = 6

#sources of the first cfg; they move by temporal_shift and spatial_shift from one cfg to the next
delta_params.t_base = np.arange(0, delta_params.GLt, 72)     # 2 t_src (PROTON SMEAR TEST: the sources of the 2026-12-06 Delta a06 smearing tuning)
delta_params.x_base = np.arange(0, delta_params.GLs, 24)     # 2 x (PROTON SMEAR TEST)
delta_params.y_base = np.arange(0, delta_params.GLs, 24)     # 2 y (PROTON SMEAR TEST)
delta_params.z_base = np.arange(0, delta_params.GLs, 12)     # 4 z (PROTON SMEAR TEST)      # 2 x 2 x 2 x 4 = 32 sources per cfg, as the Delta tuning (x run: the 4 are along lattice x)
delta_params.spatial_shift = 5                          # NODE TEST: the default 3 is not coprime to 48

#QUDA: grid of 8 GPUs along t (NODE TEST), clover Wilson Dirac operator, multigrid solver
delta_params.grid_size = [1, 1, 1, 8]                # NODE TEST: 1 node(s) x 8 GCDs
delta_params.mass = -0.0398                          # NODE TEST: PNDME / Sergey
delta_params.tol = 1e-8
delta_params.maxiter = 1000
delta_params.clover_coeff_t = 1.03493
delta_params.clover_coeff_r = 1.03493
delta_params.multigrid = [[4, 4, 4, 3], [2, 2, 2, 3]]        # NODE TEST: local t 18 -> 6 -> 2, x y z 48 -> 12 -> 6: every coarse extent even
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
delta_params.nt_chunk = 4                                # TOGETHER TEST (was 1, the value for Delta's 40 GB GPUs; a Frontier GPU has 64 GB): the
                                                         # contraction takes 4 of the 18 local time slices at a time (pieces of 4, 4, 4, 4, 2), as in job 6096869

#smearings [rho_T, rho_z, mom_frac], each with its own quark boost k = mom_frac * mom_max along z; interpolators
#PROTON SMEAR TEST: ten smearings = the a09 test's in fm (widths x 1.5, same mom_frac), rows 0-1 the production pair (same index as in the production files)
delta_params.smear_list = [[6.75, 3.375, 0.8],       # 0: production, boosted (pz >= 2): reference (a09 [4.5,2.25,0.8] in fm)
                           [2.25, 2.25, 0.0],        # 1: production, unboosted (pz 0-1): reference (a09 [1.5,1.5,0])
                           [4.5, 4.5, 0.0],          # 2: unboosted: the proton's best of the 2026-12-06 a06 tuning (a09 [3,3,0])
                           [6.75, 6.75, 0.0],        # 3: unboosted, wider (a09 [4.5,4.5,0])
                           [9.0, 9.0, 0.0],          # 4: unboosted, widest: brackets the low-pz proton optimum (a09 [6,6,0])
                           [9.0, 4.5, 0.8],          # 5: boosted, wider (a09 [6,3,0.8]); on 12-06 the widest tried, [7.875,3.9375,0.8], was still the best
                           [11.25, 5.625, 0.8],      # 6: boosted, widest: brackets the high-pz proton optimum (a09 [7.5,3.75,0.8])
                           [9.0, 4.5, 0.5],          # 7: boost scan at the row-5 widths: k 3 (a09 [6,3,0.5])
                           [9.0, 4.5, 0.65],         # 8: boost scan at the row-5 widths: k 3.9 (a09 [6,3,0.65])
                           [9.0, 4.5, 1.0]]          # 9: boost scan at the row-5 widths: k 6 (a09 [6,3,1.0])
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
delta_params.tsep_max = 30                                # NODE TEST: a09's 20 in fm
forward_index  = np.arange(delta_params.tsep_max)                           # 0, 1, 2, ..., 29:   C(t_src + tsep)
backward_index = (-np.arange(delta_params.tsep_max)) % delta_params.GLt     # 0, 143, 142, ..., 115: C(t_src - tsep)
delta_params.fb_index = {"pt2_forward": forward_index, "pt2_backward": backward_index}      # dataset name in the .h5 file: its time slices after the roll


#======== cfgs, smearing operators and momentum tables (not in the class) ========
#NODE TEST: the cfgs are the complete gauge files <ensemble>.<N> in the Frontier gauge folder with N >= cfg_first (a file still being copied stops here)
ensemble = "l48144f211b672m0048m024m286a"
gauge_dir = "/lustre/orion/lgt132/world-shared/DATA/MILC/a06m310/l48144f211b672m0048m024m286a"      # Orion world-shared (Sergey's copy)
gauge_file_bytes = delta_params.GLs**3 * delta_params.GLt * 4 * 18 * 4 + 96     # MILC single precision links + 96-byte header
assert os.path.isdir(gauge_dir), f"gauge folder {gauge_dir} does not exist"
found = {}
for name in os.listdir(gauge_dir):
    head, dot, tail = name.rpartition(".")
    if head == ensemble and tail.isdigit():
        found[int(tail)] = os.path.getsize(os.path.join(gauge_dir, name))
not_complete = sorted((cfg, size) for cfg, size in found.items() if size != gauge_file_bytes)
assert not not_complete, f"{len(not_complete)} gauge files are not {gauge_file_bytes} bytes (still being copied?), e.g. (cfg, bytes) {not_complete[:5]}"
cfg_list = np.array([cfg for cfg in sorted(found) if cfg >= delta_params.cfg_first])
assert len(cfg_list) > 0, f"no gauge file {ensemble}.<cfg> with cfg >= {delta_params.cfg_first} in {gauge_dir}"
cfg_measure_spacing = 1
src_phase_sign = -1
n_spatial_src = len(delta_params.x_base) * len(delta_params.y_base) * len(delta_params.z_base)
smear_names = ['rho6p75z3p375k4p8', 'rho2p25', 'rho4p5', 'rho6p75', 'rho9', 'rho9z4p5k4p8', 'rho11p25z5p625k4p8', 'rho9z4p5k3', 'rho9z4p5k3p9', 'rho9z4p5k6']      # PROTON SMEAR TEST: one name per row of delta_params.smear_list (k = mom_frac x 6)
frac_str = [("%.3f" % frac).rstrip("0").rstrip(".").replace(".", "p") for rho_T, rho_z, frac in delta_params.smear_list]
cluster = "frontier"      # PRODUCTION 2026-12-08: the cluster, in every output name
stream = "streama"      # PRODUCTION 2026-12-08: the stream, in every output name
smear_tag = f"a06m310_{stream}_{cluster}_proton_smear_test_10smear"      # PROTON SMEAR TEST: short tag (ten names would pass the 255-character file name limit); the files keep smear_list and smear_names as attributes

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
                 "quark boost k = mom_frac * mom_max along z: [6.75, 3.375, 0.8] (k = 4.8) and [2.25, 2.25, 0] (k = 0)")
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
current_dir = f"/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/a06m310_proton_smearing_test_32src_{stream}_{cluster}_direction_x"      # PROTON SMEAR TEST: own folder, never the production folder
quda_resource_path = "/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/.cache/quda_a06m310_final_8gcd"      # PRODUCTION: ONE tuning cache for every run, started from a copy of the tunecache.tsv of job 6099220 (README.txt) so that no run tunes
gauge_file_prefix = f"{gauge_dir}/{ensemble}"     # gauge file of cfg N: {gauge_file_prefix}.{N}
