#TEST setup of the speed test on one cfg (2026-12-23), used by every arm: the setup of the new x, y, z code; changed lines are marked TEST.
import os
import numpy as np
from pt2_comm_tools_pair import TwoPtParams      # tools/final_production_tools/pt2_comm_tools_pair.py, copied into the run folder by the job script


#======== parameters of the 2pt run, kept in the class; those not set here keep the defaults of TwoPtParams ========
#(temporal_shift 5, spatial_shift 3, t_boundary -1, anisotropy 1.0, xi_0 1.0, mrhs 12, gauge_fix_dir 3, hyp_dir_ignore -1, --icfg 0, --n 20)
delta_params = TwoPtParams()

#lattice and cfgs
delta_params.GLs = 64
delta_params.GLt = 192
delta_params.cfg_first = 1002                              # the first cfg of the Delta copy (the same cfgs as on Delta)
delta_params.cfg_step = 6

#sources of the first cfg; they move by temporal_shift and spatial_shift from one cfg to the next
delta_params.t_base = np.array([7])      # TEST: 1 t_src, on the second GPU (local time 1); cfg 1002 is the first cfg, so nothing is shifted
delta_params.x_base = np.array([5])      # TEST: not 0, so that a wrong source phase shows
delta_params.y_base = np.array([11])      # TEST
delta_params.z_base = 3 + np.arange(0, delta_params.GLs, delta_params.GLs//4)     # TEST: z 3 19 35 51, 4 sources in all
checkpoint_every = 2      # TEST: one checkpoint in the run, to see what it costs

#QUDA: grid of 32 GPUs along t, clover Wilson Dirac operator, multigrid solver
delta_params.grid_size = [1, 1, 1, 32]                # 4 node(s) x 8 GCDs
delta_params.mass = -0.0358                         # MASS 2026-12-08: tuned on the Frontier pion scan (masses -0.032 .. -0.037, 10 cfgs, point sources): a M_pi = 0.068 (the sea pion, 315 MeV) at m = -0.03576(6) (linear fit of (a M_pi)^2; quadratic -0.03575), rounded to 4 decimals (a M_pi ~0.0676)
delta_params.tol = 1e-8
delta_params.maxiter = 1000
delta_params.clover_coeff_t = 1.03144                  # c_SW from the HYP plaquette
delta_params.clover_coeff_r = 1.03144
delta_params.multigrid = [[4, 4, 4, 3], [2, 2, 2, 1]]        # local t 6 -> 2 -> 2, x y z 64 -> 16 -> 8: every coarse extent even
delta_params.mrhs = 4 if os.environ["TEST_ARM"] == "E" else 1      # TEST: arm E solves 4 columns together

#GAUGE FORMAT (2026-12-22, user): which Coulomb-gauge-fixed file the job reads, both in <ensemble>/gauge_<stream>_coulomb
gauge_format = "nersc"      # "nersc": fixed with GLU, file <name>_nersc.<cfg> (double precision);  "milc": fixed with PyQUDA's fixingOVR, file <name>.<cfg> (single precision)
assert gauge_format in ["nersc", "milc"], f"gauge_format {gauge_format}: use nersc or milc"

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
delta_params.nt_chunk = 2                                # (was 1, the value for Delta's 40 GB GPUs; a Frontier GPU has 64 GB): the
                                                         # contraction takes 2 of the 6 local time slices at a time (pieces of 2, 2, 2)

#smearings [rho_T, rho_z, mom_frac], each with its own quark boost k = mom_frac * mom_max along z; interpolators
delta_params.smear_list = [[9.0, 4.5, 0.8],       # boosted, for pz >= 2   (a09's [4.5, 2.25, 0.8] in fm)
                           [3.0, 3.0, 0.0]]        # unboosted, for pz 0-1 (a09's [1.5, 1.5, 0] in fm)
delta_params.mom_min = 0
delta_params.mom_max = 6
delta_params.k_list = [np.array([0, 0, frac * delta_params.mom_max]) for rho_T, rho_z, frac in delta_params.smear_list]
delta_params.gamma_ids = [15, 7, 11]                # Gamma(15) = G5, Gamma(7) = G5G4 = -G4G5, Gamma(11) = G3G5

#momentum pairs: every case is a list of (p_f, p_i) pairs, labels as seen from the boost direction (the third entry is along the boost).
#Only these pairs are computed and saved, each as its own dataset. The main takes q = p_f - p_i of each pair for its source phase.
delta_params.pz_list = list(range(delta_params.mom_min, delta_params.mom_max + 1))     # 0, 1, ..., 6

#forward: p_f = p_i = (0,0,pz)
pairs_forward = []
for pz in delta_params.pz_list:
    pairs_forward.append(((0, 0, pz), (0, 0, pz)))

#sym_0xi: P = (0,0,pz), p_f = (px,py,pz), p_i = (-px,-py,pz), so q = (2px,2py,0)
p_T_sym_0xi = [( 1, 0), (-1, 0), ( 0, 1), ( 0,-1), ( 1, 1), ( 1,-1), (-1, 1), (-1,-1)]      # q_T^2 = 4, 8 (the old 8); -t <= 3 GeV^2
pairs_sym_0xi = []
for px, py in p_T_sym_0xi:
    for pz in delta_params.pz_list:
        pairs_sym_0xi.append(((px, py, pz), (-px, -py, pz)))

#sym_non0xi: P = (0,0,pz), p_f = (px,py,pz+dz), p_i = (-px,-py,pz-dz) with dz = +1 or -1, so q = (2px,2py,2dz)
p_T_sym_non0xi = [( 0, 0), ( 1, 0), (-1, 0), ( 0, 1), ( 0,-1), ( 1, 1), ( 1,-1), (-1, 1), (-1,-1)]      # q_T^2 = 0, 4, 8 (the old 9); -t <= 3 GeV^2
pairs_sym_non0xi = []
for dz in [1, -1]:
    for px, py in p_T_sym_non0xi:
        for pz in delta_params.pz_list:
            pairs_sym_non0xi.append(((px, py, pz + dz), (-px, -py, pz - dz)))

#asy_0xi: one of p_f and p_i is (0,0,pz), the other is (px,py,pz)
p_T_asy = [( 1, 0), (-1, 0), ( 0, 1), ( 0,-1), ( 1, 1), ( 1,-1), (-1, 1), (-1,-1),      # q_T^2 = 1, 2 (the old 8)
           ( 2, 0), (-2, 0), ( 0, 2), ( 0,-2),                                          # q_T^2 = 4
           ( 2, 1), ( 2,-1), (-2, 1), (-2,-1), ( 1, 2), ( 1,-2), (-1, 2), (-1,-2),      # q_T^2 = 5
           ( 2, 2), ( 2,-2), (-2, 2), (-2,-2)]                                          # q_T^2 = 8
pairs_asy_0xi = []
for px, py in p_T_asy:
    for pz in delta_params.pz_list:
        pairs_asy_0xi.append(((px, py, pz), (0, 0, pz)))      # p_i = (0,0,pz)
        pairs_asy_0xi.append(((0, 0, pz), (px, py, pz)))      # swapped: p_f = (0,0,pz)

#asy_non0xi: one of p_f and p_i is (0,0,pz), the other is (px,py,pz+dz) with dz = +1, -1, +2 or -2
pairs_asy_non0xi = []
for dz in [1, -1, 2, -2]:
    for px, py in [(0, 0)] + p_T_asy:
        for pz in delta_params.pz_list:

            pair = ((px, py, pz + dz), (0, 0, pz))      # p_i = (0,0,pz)
            if pair not in pairs_asy_non0xi:             # with p_T = 0 the same pair can come from two dz
                pairs_asy_non0xi.append(pair)

            pair = ((0, 0, pz), (px, py, pz + dz))      # swapped: p_f = (0,0,pz)
            if pair not in pairs_asy_non0xi:
                pairs_asy_non0xi.append(pair)

#Equal_energy_perp_q: p_f = (pfx,pfy,pz), p_i = (pix,piy,pz) with |p_f,T| = |p_i,T|, so E_f = E_i
pf_pi_T_Equal_energy_perp_q = [                       # ((p_f,x, p_f,y), (p_i,x, p_i,y)), both at pz
    (( 1, 0), ( 0,-1)), (( 1, 0), ( 0, 1)), ((-1, 0), ( 0,-1)), ((-1, 0), ( 0, 1)),     # the old 4: q = (+-1,+-1,0), p_f = (qx,0,pz), p_i = (0,-qy,pz)
    (( 0, 1), (-1, 0)), (( 0,-1), (-1, 0)), (( 0, 1), ( 1, 0)), (( 0,-1), ( 1, 0)),     # q_T^2 = 2,  p_T^2 = 1
    (( 1, 1), (-1, 1)), (( 1,-1), (-1,-1)), ((-1, 1), ( 1, 1)), ((-1,-1), ( 1,-1)),     # q_T^2 = 4,  p_T^2 = 2
    (( 1, 1), ( 1,-1)), ((-1, 1), (-1,-1)), (( 1,-1), ( 1, 1)), ((-1,-1), (-1, 1)),
    (( 2, 0), ( 0,-2)), (( 0, 2), (-2, 0)), (( 2, 0), ( 0, 2)), (( 0,-2), (-2, 0)),     # q_T^2 = 8,  p_T^2 = 4
    ((-2, 0), ( 0,-2)), (( 0, 2), ( 2, 0)), ((-2, 0), ( 0, 2)), (( 0,-2), ( 2, 0)),
    (( 2,-1), ( 1,-2)), ((-1, 2), (-2, 1)), (( 2, 1), ( 1, 2)), ((-1,-2), (-2,-1)),     # q_T^2 = 2,  p_T^2 = 5
    ((-2,-1), (-1,-2)), (( 1, 2), ( 2, 1)), ((-2, 1), (-1, 2)), (( 1,-2), ( 2,-1)),
    (( 1, 2), (-1, 2)), (( 1,-2), (-1,-2)), ((-1, 2), ( 1, 2)), ((-1,-2), ( 1,-2)),     # q_T^2 = 4,  p_T^2 = 5
    (( 2, 1), ( 2,-1)), ((-2, 1), (-2,-1)), (( 2,-1), ( 2, 1)), ((-2,-1), (-2, 1)),
    (( 2,-1), (-1,-2)), (( 1, 2), (-2, 1)), (( 2, 1), (-1, 2)), (( 1,-2), (-2,-1)),     # q_T^2 = 10, p_T^2 = 5
    ((-2,-1), ( 1,-2)), ((-1, 2), ( 2, 1)), ((-2, 1), ( 1, 2)), ((-1,-2), ( 2,-1)),
    (( 2, 1), ( 1,-2)), ((-1, 2), (-2,-1)), (( 2,-1), ( 1, 2)), ((-1,-2), (-2, 1)),
    ((-2, 1), (-1,-2)), (( 1, 2), ( 2,-1)), ((-2,-1), (-1, 2)), (( 1,-2), ( 2, 1)),
]
pairs_Equal_energy_perp_q = []
for (pfx, pfy), (pix, piy) in pf_pi_T_Equal_energy_perp_q:
    for pz in delta_params.pz_list:
        pairs_Equal_energy_perp_q.append(((pfx, pfy, pz), (pix, piy, pz)))

#plain: q = 0, the pair (p, p) for every p_f and p_i of the cases above (275 momenta); these are also the sink momenta of the phase sums
delta_params.pf_plain_list = []
for case_pairs in [pairs_forward, pairs_sym_0xi, pairs_sym_non0xi, pairs_asy_0xi, pairs_asy_non0xi, pairs_Equal_energy_perp_q]:
    for pf, pi in case_pairs:

        if pf not in delta_params.pf_plain_list:
            delta_params.pf_plain_list.append(pf)

        if pi not in delta_params.pf_plain_list:
            delta_params.pf_plain_list.append(pi)
delta_params.pf_plain_list.sort()
pairs_plain = []
for p in delta_params.pf_plain_list:
    pairs_plain.append((p, p))

#case name -> its pairs; the case name is in the file names
delta_params.pairs = {"forward": pairs_forward, "sym_0xi": pairs_sym_0xi, "sym_non0xi": pairs_sym_non0xi, "asy_0xi": pairs_asy_0xi,
                      "asy_non0xi": pairs_asy_non0xi, "Equal_energy_perp_q": pairs_Equal_energy_perp_q, "plain": pairs_plain}

#forward and backward time slices of the *_fb output (taken after the roll, so index 0 is t_src)
delta_params.tsep_max = 42                                # a09's 20 in fm
forward_index  = np.arange(delta_params.tsep_max)                           # 0, 1, 2, ..., 41:   C(t_src + tsep)
backward_index = (-np.arange(delta_params.tsep_max)) % delta_params.GLt     # 0, 191, 190, ..., 151: C(t_src - tsep)
delta_params.fb_index = {"pt2_forward": forward_index, "pt2_backward": backward_index}      # dataset name in the .h5 file: its time slices after the roll


#======== cfgs, smearing operators and momentum tables (not in the class) ========
#the cfgs are the complete gauge files <gauge_name>.<N> in the Frontier gauge folder with N >= cfg_first (a file still being copied stops here)
ensemble = "l64192f211b700m00316m0158m188"
gauge_dir = "/lustre/orion/lgt132/scratch/sicheng/MILC/a04m310/gauge_unknownstream_coulomb"      # fixed with GLU on Riker (own folder: world-shared/DATA/MILC/a04m310 is read only for us)
gauge_name = f"{ensemble}_nersc" if gauge_format == "nersc" else ensemble      # file name before .<cfg>
if gauge_format == "nersc":
    gauge_file_bytes = delta_params.GLs**3 * delta_params.GLt * 4 * 18 * 8           # double precision links; the header (its length varies) comes on top
if gauge_format == "milc":
    gauge_file_bytes = delta_params.GLs**3 * delta_params.GLt * 4 * 18 * 4 + 96      # single precision links + 96-byte header
assert os.path.isdir(gauge_dir), f"gauge folder {gauge_dir} does not exist"
found = {}
for name in os.listdir(gauge_dir):
    head, dot, tail = name.rpartition(".")
    if head == gauge_name and tail.isdigit():
        found[int(tail)] = os.path.getsize(os.path.join(gauge_dir, name))
found = {cfg: size for cfg, size in found.items() if cfg == int(os.environ["TEST_CFG"])}      # TEST: other files of the folder may still be arriving
not_complete = sorted((cfg, size) for cfg, size in found.items() if size < gauge_file_bytes)
assert not not_complete, f"{len(not_complete)} gauge files are smaller than {gauge_file_bytes} bytes (still being copied?), e.g. (cfg, bytes) {not_complete[:5]}"
cfg_list = np.array([cfg for cfg in sorted(found) if cfg >= delta_params.cfg_first])
assert len(cfg_list) > 0, f"no gauge file {gauge_name}.<cfg> with cfg >= {delta_params.cfg_first} in {gauge_dir}"
test_arm, test_cfg = os.environ["TEST_ARM"], int(os.environ["TEST_CFG"])      # TEST: set by the job script
assert test_cfg in cfg_list, f"TEST: no gauge file {gauge_dir}/{gauge_name}.{test_cfg}"
cfg_list = np.array([test_cfg])      # TEST: one cfg, so --icfg 0 is this cfg
test_precondition_single = test_arm == "C"      # TEST: single instead of half precision inside the multigrid
test_third_pass = test_arm == "D"      # TEST: one more pass of the multigrid setup
cfg_measure_spacing = 1
src_phase_sign = -1
n_spatial_src = len(delta_params.x_base) * len(delta_params.y_base) * len(delta_params.z_base)
smear_names = ["rho9z4p5", "rho3"]           # one name per row of delta_params.smear_list
frac_str = [("%.3f" % frac).rstrip("0").rstrip(".").replace(".", "p") for rho_T, rho_z, frac in delta_params.smear_list]
cluster = "frontier"      # the cluster, in every output name
stream = "unknownstream"      # the stream, in every output name
smear_tag = f"a04m310_mem_opt_{stream}_{cluster}_m{delta_params.mass:.4f}_coulomb_{'-'.join(smear_names)}_frac{'-'.join(frac_str)}_smear"      # ensemble, stream and cluster, mass in every folder and file name (the main adds _direction_<d>); _smear: one smear axis per end

#======== notes written into the .h5 attributes ========
smearing_note = ("boosted Gaussian in Coulomb gauge, no gauge links: K(d) = exp(-(dx^2+dy^2)/rho_T^2 - dz^2/rho_z^2) exp(+i 2pi/L k.d), d = x - y, "
                 "Gaussian part normalized to sum 1; source and sink smearings each run over the rows of smear_list, [rho_T, rho_z, mom_frac] with "
                 "quark boost k = mom_frac * mom_max along z: [9.0, 4.5, 0.8] (k = 4.8) and [3.0, 3.0, 0] (k = 0)")
ovr_note = (f"fixingOVR(gauge_dir={delta_params.gauge_fix_dir}, "
                  f"Nsteps={delta_params.gauge_fix_Nsteps}, verbose_interval={delta_params.gauge_fix_verbose_interval}, "
                  f"relax_boost={delta_params.gauge_fix_relax_boost}, tolerance={delta_params.gauge_fix_tolerance}, "
                  f"reunit_interval={delta_params.gauge_fix_reunit_interval}, stopWtheta={delta_params.gauge_fix_stopWtheta})")
if gauge_format == "nersc":
    gauge_fix_note = ("Coulomb gauge fixing of the unsmeared links, projected to SU(3) as in PyQUDA's reader, with GLU (commit c159bbf, Fourier accelerated conjugate gradient, every time slice to accuracy 1e-14), "
                      "done offline on Riker by 2pt_production/riker/gauge_fixing/riker_gauge_fix_glu; the job reads its NERSC file (double precision) from ")
if gauge_format == "milc":
    gauge_fix_note = (f"Coulomb gauge fixing of the unsmeared links by overrelaxation, {ovr_note}, done offline on Frontier by "
                      "2pt_production/frontier/gauge_fixing_frontier/frontier_gauge_fix; the job reads its MILC file (single precision) from ")
gauge_fix_note = (gauge_fix_note + f"<ensemble>/gauge_<stream>_coulomb and runs {ovr_note} once more; theta <= 2e-6; before HYP")
momentum_note = ("sink phase exp(-2 pi i p.(x - x_src)/L) (conjugate of PyQUDA MomentumPhase): the pair names and pf_list give the physical sink "
                 "momentum p_f of every pair (pf_list; each pair is the group pf_<x>_<y>_<z>_pi_<x>_<y>_<z>); the quarks are boosted toward physical +z, so +pz has the best overlap")
source_note = (f"spatial sources contracted: for every t_src, mean over the {n_spatial_src} positions x_src_list x y_src_list x z_src_list, weighted by "
               "exp(-i 2pi/Ls q.x_src) with q = p_f - p_i of the pair. This phase is ALREADY APPLIED: do not apply it again in the 3pt build")
time_reflection_note = ("C_ab(Lt - t) = s_a s_b C_ab(t) with s = +1 for G5, -1 for G5G4, +1 for G3G5 (a = gamma_sink, b = gamma_source): "
                        "the elements pairing G5G4 with G5 or G3G5 are odd, include the sign when averaging forward and backward")
time_index_note = (f"pt2_forward[..., tsep] = C(t_src + tsep), pt2_backward[..., tsep] = C(t_src - tsep), tsep = 0 .. {delta_params.tsep_max - 1}; "
                   "index 0 is the source slice in both. dim_time gives the time after the roll, (t - t_src) % Lt, of every tsep; the other time slices are not saved")
transfer_note = ("P_f = P_i + q (physical momenta, equal to the labels): source weight exp(-i 2pi/Ls q.x_src), gluon operator "
                    "Fourier transformed with exp(+i 2pi/Ls q.z) (FF q_phase_sign = +1). The initial-state 2pt of a 3pt at sink "
                    "label pf and transfer q is at label pf - q: the plain pair (p_i, p_i).")


#======== path definitions ========
current_dir = os.environ["TEST_OUTPUT_DIR"]      # TEST: one output folder per arm and job
if test_arm != "A":
    current_dir = {d: f"{current_dir}/{d}" for d in "xyz"}      # TEST: the new main writes one folder per direction
quda_resource_path = os.environ["TEST_QUDA_RESOURCE_PATH"]      # TEST: one tuning cache per arm and job, seeded by the job script
gauge_file_prefix = f"{gauge_dir}/{gauge_name}"     # gauge file of cfg N: {gauge_file_prefix}.{N}
