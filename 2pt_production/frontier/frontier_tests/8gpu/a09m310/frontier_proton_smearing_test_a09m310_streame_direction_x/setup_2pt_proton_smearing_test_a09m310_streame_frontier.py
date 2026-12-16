#PROTON SMEAR TEST (2026-12-15): setup of frontier/frontier_tests/8gpu/a09m310/frontier_proton_smearing_test_a09m310_streame_direction_x: a scan of ten Coulomb-gauge smearings
#for the proton 2pt (overlap and noise at low and high pz), the same physical smearings on a09 and a06. Renamed copy of
#frontier/final_production_frontier/8gpu/a09m310/frontier_2pt_production_a09m310_stream_e_direction_x/sepq_2pt_setup_frontier_final_8gcd_a09m310_streame.py (md5 74c53a38), the Frontier a09 x production setup.
#Changed (marked PROTON SMEAR TEST): smear_list (0 [4.5, 2.25, 0.8]; 1 [1.5, 1.5, 0.0]; 2 [3.0, 3.0, 0.0]; 3 [4.5, 4.5, 0.0]; 4 [6.0, 6.0, 0.0]; 5 [6.0, 3.0, 0.8]; 6 [7.5, 3.75, 0.8]; 7 [6.0, 3.0, 0.5]; 8 [6.0, 3.0, 0.65]; 9 [6.0, 3.0, 1.0]), smear_names, smear_tag (short),
#the sources (32 per cfg) and the output folder (current_dir). Every physics and solver value is the production's (mass, c_SW, gammas, momenta,
#tsep_max, grid, multigrid, mrhs, nt_chunk, gauge fixing, tolerance, cfg list, tuning cache).
#Frontier final run on a09m310 stream e, 8 GCDs per run (2pt_coulomb_boosted_sepq_3072srcs_frontier_final_8gcd_a09m310_streame.py): the setup of the Delta final run
#(delta/final_decision_for_production_delta/smear_v1/sepq_2pt_setup_delta_final.py) as it is, except the GPU grid (the 8 GCDs of one node instead of 4 A100s)
#and the directories. The parameter object keeps Delta's name, delta_params, and Delta's 800 cfg numbers (204, 210, ..., 4998).
import numpy as np
from pt2_comm_tools import TwoPtParams          # tools/pt2_comm_tools.py: the job script copies it into the run folder


#======== parameters of the 2pt run, kept in the class; those not set here keep the defaults of TwoPtParams ========
#(temporal_shift 5, spatial_shift 3, t_boundary -1, anisotropy 1.0, xi_0 1.0, mrhs 12, gauge_fix_dir 3, hyp_dir_ignore -1, --icfg 0, --n 20)
delta_params = TwoPtParams()

#lattice and cfgs
delta_params.GLs = 32
delta_params.GLt = 96
delta_params.cfg_first = 204
delta_params.cfg_step = 6

#sources of the first cfg; they move by temporal_shift and spatial_shift from one cfg to the next
delta_params.t_base = np.arange(0, delta_params.GLt, 48)    # 2 t_src (PROTON SMEAR TEST; production step 4: 24 t_src)
delta_params.x_base = np.arange(0, delta_params.GLs, 16)    # 2 x (PROTON SMEAR TEST; production step 8: 4 x)
delta_params.y_base = np.arange(0, delta_params.GLs, 16)    # 2 y (PROTON SMEAR TEST; production step 8: 4 y)
delta_params.z_base = np.arange(0, delta_params.GLs, 8)     # 4 z (PROTON SMEAR TEST; production step 4: 8 z)      # 2 x 2 x 2 x 4 = 32 sources, all on the production grid

#QUDA: grid of 8 GCDs along t (12 time slices each), clover Wilson Dirac operator, multigrid solver. With 12 time slices the multigrid blocks
#below would give odd coarse time extents; QUDA then halves those blocks itself (warning in the log), as it did once on Delta
delta_params.grid_size = [1, 1, 1, 8]
delta_params.mass = -0.05138
delta_params.tol = 1e-8
delta_params.maxiter = 1000
delta_params.clover_coeff_t = 1.04243
delta_params.clover_coeff_r = 1.04243
delta_params.multigrid = [[4, 4, 4, 4], [2, 2, 2, 2]]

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
delta_params.nt_chunk = 4

#smearings [rho_T, rho_z, mom_frac], each with its own quark boost k = mom_frac * mom_max along z; interpolators
#PROTON SMEAR TEST: ten smearings, rows 0-1 the production pair (same index as in the production files)
delta_params.smear_list = [[4.5, 2.25, 0.8],         # 0: production, boosted (pz >= 2): reference
                           [1.5, 1.5, 0.0],          # 1: production, unboosted (pz 0-1): reference
                           [3.0, 3.0, 0.0],          # 2: unboosted: the proton pick of the 2026-10 Delta tuning (its widest unboosted); = a06's 12-06 best [4.5,4.5,0] in fm
                           [4.5, 4.5, 0.0],          # 3: unboosted, wider
                           [6.0, 6.0, 0.0],          # 4: unboosted, widest: brackets the low-pz proton optimum ([5,5,0]: proton dE(4) -53e-3 at pz 0, 2026-10-26)
                           [6.0, 3.0, 0.8],          # 5: boosted, wider ([6,3,0.8]: proton dE(4) -28..-13e-3 at every pz, 2026-10-26)
                           [7.5, 3.75, 0.8],         # 6: boosted, widest: brackets the high-pz proton optimum
                           [6.0, 3.0, 0.5],          # 7: boost scan at the row-5 widths: k 3 (a proton quark carries about pz/3)
                           [6.0, 3.0, 0.65],         # 8: boost scan at the row-5 widths: k 3.9
                           [6.0, 3.0, 1.0]]          # 9: boost scan at the row-5 widths: k 6 (the proton boost identity breaks from mom_frac ~1.2)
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
delta_params.q_plain_list       = [[ 0, 0, 0]]
delta_params.pz_list = list(range(delta_params.mom_min, delta_params.mom_max + 1))
delta_params.pf_plain_list = [[px, py, pz] for px in [0,-1,1] for py in [0,-1,1] for pz in range(delta_params.mom_min - 2, delta_params.mom_max + 3)]

#forward and backward time slices of the *_fb output (taken after the roll, so index 0 is t_src)
delta_params.tsep_max = 20
forward_index  = np.arange(delta_params.tsep_max)                           # 0, 1, 2, ..., 19:   C(t_src + tsep)
backward_index = (-np.arange(delta_params.tsep_max)) % delta_params.GLt     # 0, 95, 94, ..., 77: C(t_src - tsep)
delta_params.fb_index = {"pt2_forward": forward_index, "pt2_backward": backward_index}      # dataset name in the .h5 file: its time slices after the roll


#======== cfgs, smearing operators and momentum tables (not in the class) ========
cfg_list = np.arange(delta_params.cfg_first, delta_params.cfg_first + 800 * delta_params.cfg_step, delta_params.cfg_step)    # stream e 204, 210, ..., 4998
cfg_measure_spacing = 1
src_phase_sign = -1
n_spatial_src = len(delta_params.x_base) * len(delta_params.y_base) * len(delta_params.z_base)
smear_names = ['rho4p5z2p25k4p8', 'rho1p5', 'rho3', 'rho4p5', 'rho6', 'rho6z3k4p8', 'rho7p5z3p75k4p8', 'rho6z3k3', 'rho6z3k3p9', 'rho6z3k6']      # PROTON SMEAR TEST: one name per row of delta_params.smear_list (k = mom_frac x 6)
frac_str = [("%.3f" % frac).rstrip("0").rstrip(".").replace(".", "p") for rho_T, rho_z, frac in delta_params.smear_list]
cluster = "frontier"      # 2026-12-08: the cluster, in every output name (the x data made before 2026-12-08 keep the old names)
stream = "streame"      # 2026-12-08: the stream, in every output name
smear_tag = f"a09m310_{stream}_{cluster}_proton_smear_test_10smear"      # PROTON SMEAR TEST: short tag (ten names would pass the 255-character file name limit); the files keep smear_list and smear_names as attributes

P_list = np.array([[0, 0, pz] for pz in delta_params.pz_list])
pf_forward_table    = P_list + np.array(delta_params.q_forward_list)[:, None]
pf_sym_0xi_table    = P_list + np.array(delta_params.q_sym_0xi_list)[:, None] // 2
pf_sym_non0xi_table = P_list + np.array(delta_params.q_sym_non0xi_list)[:, None] // 2
pf_asy_0xi_table    = P_list + np.array(delta_params.q_asy_0xi_list)[:, None]
pf_asy_non0xi_table = P_list + np.array(delta_params.q_asy_non0xi_list)[:, None]

pf_forward_index_list    = [[delta_params.pf_plain_list.index(pf) for pf in row] for row in pf_forward_table.tolist()]
pf_sym_0xi_index_list    = [[delta_params.pf_plain_list.index(pf) for pf in row] for row in pf_sym_0xi_table.tolist()]
pf_sym_non0xi_index_list = [[delta_params.pf_plain_list.index(pf) for pf in row] for row in pf_sym_non0xi_table.tolist()]
pf_asy_0xi_index_list    = [[delta_params.pf_plain_list.index(pf) for pf in row] for row in pf_asy_0xi_table.tolist()]
pf_asy_non0xi_index_list = [[delta_params.pf_plain_list.index(pf) for pf in row] for row in pf_asy_non0xi_table.tolist()]


#======== notes written into the .h5 attributes ========
smearing_note = ("boosted Gaussian in Coulomb gauge, no gauge links: K(d) = exp(-(dx^2+dy^2)/rho_T^2 - dz^2/rho_z^2) exp(+i 2pi/L k.d), d = x - y, "
                 "Gaussian part normalized to sum 1; source and sink smearings each run over the rows of smear_list, [rho_T, rho_z, mom_frac] with "
                 "quark boost k = mom_frac * mom_max along z: [4.5, 2.25, 0.8] (k = 4.8) and [1.5, 1.5, 0] (k = 0)")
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
current_dir = f"/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/a09m310_proton_smearing_test_32src_{stream}_{cluster}_direction_x"      # PROTON SMEAR TEST: own folder, never the production folder
quda_resource_path = "/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/.cache/quda_final_8gcd"      # its own tuning cache: other GCD counts tune other kernels
gauge_file_prefix = "/lustre/orion/lgt132/world-shared/DATA/MILC/a09m310/gauge/l3296f211b630m0074m037m440e"     # stream e
