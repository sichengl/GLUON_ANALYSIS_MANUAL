#TEST copy with grid_map (made for the a04 MPI grid test, 2026-12-21): renamed copy of 2pt_production/tools/pt2_comm_tools_pair.py (md5 03b5a15b).
#Changed (marked GRID MAP): the parameter grid_map, passed to core.init with the lattice size; with grid_map "minimize" PyQUDA chooses the
#grid itself (it refuses a given grid_size), and make_latt_info stops if the grid PyQUDA uses is not grid_size (the multigrid blocks of the
#setup are made for that grid) and logs the grid and the map (MPI GRID line). Nothing else changed.
#Shared functions of the pair-layout 2pt production: every case is a list of (p_f, p_i) pairs (self.pairs), and the containers have a pair axis.
#The comments of the earlier versions of this file are in README.txt of the production run folders.
#Functions shared by the 2pt production scripts, written once here instead of once per setup file.
#They do not depend on where the 2pt script runs: everything machine-specific (sources, cfg list, paths) stays in the setup file.

#TwoPtParams holds the parameters of a setup file and its methods are the shared functions. Build it empty, then set the parameters one by one:
# from pt2_comm_tools import TwoPtParams, release_cupy_cache, log_gpu_memory
# fermilab_params = TwoPtParams()
# fermilab_params.GLs = 32
# fermilab_params.GLt = 96
# fermilab_params.t_base = np.arange(0, fermilab_params.GLt, 6)
# ...
#and call the functions on it, passing what they need at run time:
# t_src, x_src, y_src, z_src = fermilab_params.make_sources(measurement_list)
# fermilab_params.init_quda(quda_resource_path)
# latt_info = fermilab_params.make_latt_info()
# dirac = fermilab_params.make_dirac(latt_info)
# corr_dic = fermilab_params.make_containers_one_tsrc(latt_info)
#cupy and pyquda_utils are imported inside the functions: importing pyquda calls MPI_Init, and the job scripts import the setup outside srun.
import math
import numpy as np


#======== GPU memory (QUDA allocates with cudaMalloc and cannot use the blocks cupy keeps cached) ========
def release_cupy_cache():
    import cupy as cp
    cp.get_default_memory_pool().free_all_blocks()
    cp.fft.config.get_plan_cache().clear()

def log_gpu_memory(tag):
    import cupy as cp
    from pyquda_utils import core
    free, total = cp.cuda.runtime.memGetInfo()
    pool = cp.get_default_memory_pool()
    core.getLogger().info(f"{tag}: GPU used {(total - free)/1e9:.1f} GB, cupy pool {pool.total_bytes()/1e9:.1f} GB, cupy live {pool.used_bytes()/1e9:.1f} GB")


#======== gamma matrices: PyQUDA's convention ========
#DeGrand-Rossi basis as in Chroma: Gamma(n) = g1^n0 g2^n1 g3^n2 g4^n3 with n = 8 n3 + 4 n2 + 2 n1 + n0,
#g5 = Gamma(15) = g1 g2 g3 g4 = diag(1, 1, -1, -1), C = Gamma(10) = g2 g4, C g5 = Gamma(5) = g1 g3.
#GAMMA_NAMES[n] is exactly Gamma(n), sign included, written with G5 where that is shorter:
#Gamma(7) = g1 g2 g3 = G5 G4 = -G4 G5, Gamma(11) = g1 g2 g4 = G3 G5, Gamma(13) = g1 g3 g4 = G5 G2 = -G2 G5, Gamma(14) = g2 g3 g4 = G1 G5
GAMMA_NAMES = ["1",  "G1",   "G2",   "G1G2", "G3",   "G1G3", "G2G3", "G5G4",
               "G4", "G1G4", "G2G4", "G3G5", "G3G4", "G5G2", "G1G5", "G5"]


#======== color epsilon tensor (call after core.init, so that it is created on this rank's GPU) ========
def make_eps():
    import cupy as cp
    eps_color = cp.zeros((3, 3, 3), dtype=cp.complex128)
    eps_color[0,1,2] = eps_color[1,2,0] = eps_color[2,0,1] = +1
    eps_color[0,2,1] = eps_color[2,1,0] = eps_color[1,0,2] = -1
    return eps_color


#======== parameters of one setup file, and the functions that use them ========
class TwoPtParams:

    def __init__(self):
        #the parameters of a 2pt run: the methods below use some, the 2pt scripts read the others directly.
        #The setup file sets them one by one (those with a value here have a default)
        #lattice, cfgs and sources
        self.GLs = None                 #global lattice size, as PyQUDA names it: GLs = GLx = GLy = GLz in space, GLt in time
        self.GLt = None                 #(latt_info.Lt is the local time extent of one rank, GLt / Gt)
        self.cfg_first = None           #number of the first cfg of the ensemble
        self.cfg_step = None            #step between cfg numbers: cfg = cfg_first + cfg_step * (index of the cfg)
        self.t_base = None
        self.x_base = None
        self.y_base = None
        self.z_base = None
        self.temporal_shift = 5         #the sources move by these many lattice units from one cfg to the next: t by temporal_shift,
        self.spatial_shift = 3          #x, y and z each by spatial_shift
        #QUDA: the arguments of core.init, core.LatticeInfo and core.getDirac, with PyQUDA's names
        self.grid_size = None           #number of GPUs (MPI processes) along x, y, z, t, e.g. [1, 1, 1, 4]: local size = global size / grid_size
        self.grid_map = "default"       #GRID MAP: PyQUDA's rank-to-grid mapping (default = t fastest, t_fastest, x_fastest, shared, minimize, dist_graph)
        self.t_boundary = -1            #fermion boundary condition in t: -1 antiperiodic (PyQUDA flips the sign of the t links that wrap around), +1 periodic
        self.anisotropy = 1.0           #renormalized anisotropy xi = a_s / a_t: 1.0 is isotropic
        self.mass = None                #bare quark mass m0: kappa = 1 / (2 (m0 + 1 + 3 / xi)), = 1 / (2 (m0 + 4)) at xi = 1
        self.tol = None                 #the solver stops when the relative residual |r| / |b| is below tol
        self.maxiter = None             #maximum number of solver iterations
        self.xi_0 = 1.0                 #bare anisotropy: enters the clover coefficient only when anisotropy != 1
        self.clover_coeff_t = None      #clover coefficients: at anisotropy 1, csw = clover_coeff_t and clover_coeff_r is not used
        self.clover_coeff_r = None
        self.multigrid = None           #multigrid block sizes, e.g. [[4, 4, 4, 4], [2, 2, 2, 2]]: 3 levels, blocking 4^4 sites, then 2^4
        self.mrhs = 12                  #right-hand sides solved together by invertPropagator: 12 = all spin-color columns at once
        #gauge field preparation: the arguments of gauge.fixingOVR and gauge.hypSmear, with PyQUDA's names
        self.gauge_fix_dir = 3                  #3 Coulomb gauge (the boosted smearing needs it), 4 Landau
        self.gauge_fix_Nsteps = None            #maximum number of overrelaxation steps
        self.gauge_fix_verbose_interval = None  #print the gauge fixing status every this many steps
        self.gauge_fix_relax_boost = None       #overrelaxation parameter, usually 1.5 or 1.7
        self.gauge_fix_tolerance = None         #stop when the gauge fixing quality is below this (0: always run Nsteps)
        self.gauge_fix_reunit_interval = None   #reunitarize the links every this many steps
        self.gauge_fix_stopWtheta = None        #quantity compared with tolerance: 1 theta, 0 the MILC criterion
        self.hyp_n_steps = None                 #number of HYP smearing steps
        self.hyp_alpha1 = None                  #the three HYP smearing parameters
        self.hyp_alpha2 = None
        self.hyp_alpha3 = None
        self.hyp_dir_ignore = -1                #direction left unsmeared: -1 smears all four
        self.hyp_compute_plaquette = True       #print the plaquette after smearing (diagnostic only)
        self.hyp_compute_qcharge = True         #print the topological charge after smearing (diagnostic only)
        #contraction and job
        self.nt_chunk = None            #local time slices per site-local contraction, to save GPU memory: must be set where the script chunks (delta)
        self.icfg = 0                   #default of --icfg: position in cfg_list of the job's first cfg
        self.n_cfg = 20                 #default of --n: number of cfgs the job measures
        #smearing and gammas
        self.smear_list = None          #rows [rho_T, rho_z, mom_frac]: the smearing operators, each with its own quark boost k = mom_frac * mom_max along z
        self.k_list = None              #k of every row of smear_list, in units of 2pi/L
        self.mom_min = None
        self.mom_max = None
        self.gamma_ids = None
        #momentum pairs and sink momenta
        self.pairs = None               #case -> list of (p_f, p_i), the plain case included: each pair is one dataset of the case's file
        self.pz_list = None
        self.pf_plain_list = None       #every p_f and p_i of the pairs: the sink momenta of the phase sums
        #forward and backward time slices of the *_fb output
        self.tsep_max = None
        self.fb_index = None


    #======== sources and run parameters ========
    def make_sources(self, cfgs):
        #Sicheng's comments: cfg is the measurement_list, that is, the cfgs to be measured.
        #ncfg is the index of measured cfgs in the cfg_list
        ncfg, rest = np.divmod(np.asarray(cfgs) - self.cfg_first, self.cfg_step)
        assert np.all(rest == 0), f"every cfg must be cfg_first + cfg_step * n (cfg_first {self.cfg_first}, cfg_step {self.cfg_step})"
        #check if they are coprime to lattice lengths
        assert math.gcd(self.temporal_shift, self.GLt) == 1, f"temporal_shift {self.temporal_shift} is not coprime to GLt {self.GLt}"
        assert math.gcd(self.spatial_shift, self.GLs) == 1, f"spatial_shift {self.spatial_shift} is not coprime to GLs {self.GLs}"
        t_src = (self.t_base[None, :] + self.temporal_shift*ncfg[:, None]) % self.GLt
        x_src = (self.x_base[None, :] + self.spatial_shift*ncfg[:, None]) % self.GLs
        y_src = (self.y_base[None, :] + self.spatial_shift*ncfg[:, None]) % self.GLs
        z_src = (self.z_base[None, :] + self.spatial_shift*ncfg[:, None]) % self.GLs
        return t_src, x_src, y_src, z_src


    def make_run_parameters(self, n, t_src, x_src, y_src, z_src):
        return {
            "GLs": self.GLs,
            "GLt": self.GLt,
            "cfgs_to_meas": n,
            "smear_list": self.smear_list,
            "k_list": self.k_list,
            "mom_min": self.mom_min,
            "mom_max": self.mom_max,
            "x_src_list_shifted": x_src,
            "y_src_list_shifted": y_src,
            "z_src_list_shifted": z_src,
            "t_src_list_shifted": t_src,
            "pairs_per_case": {case: len(case_pairs) for case, case_pairs in self.pairs.items()},
            "pz_list": self.pz_list,
            "pf_plain_list": self.pf_plain_list,
        }


    #======== QUDA: initialization, lattice and Dirac operator ========
    def init_quda(self, resource_path):
        from pyquda_utils import core
        latt_size = [self.GLs, self.GLs, self.GLs, self.GLt]
        if self.grid_map == "minimize":        # GRID MAP: PyQUDA chooses the grid itself and refuses a given grid_size
            core.init(latt_size=latt_size, grid_map="minimize", resource_path=resource_path)
        else:                                  # GRID MAP: the grid of the setup, placed on the ranks by grid_map
            core.init(self.grid_size, latt_size=latt_size, grid_map=self.grid_map, resource_path=resource_path)

    def make_latt_info(self):
        from pyquda_utils import core
        latt_info = core.LatticeInfo([self.GLs, self.GLs, self.GLs, self.GLt], self.t_boundary, self.anisotropy)
        #GRID MAP: the grid PyQUDA uses must be grid_size (with "minimize" it chose it); the multigrid blocks are made for that grid
        assert list(latt_info.grid_size) == list(self.grid_size), f"PyQUDA uses grid {list(latt_info.grid_size)}, the setup expects {self.grid_size}"
        core.getLogger().info(f"MPI GRID {list(latt_info.grid_size)} map {self.grid_map}, local {list(latt_info.size)}")
        return latt_info

    def make_dirac(self, latt_info):
        from pyquda_utils import core
        return core.getDirac(latt_info, self.mass, self.tol, self.maxiter, self.xi_0, self.clover_coeff_t, self.clover_coeff_r, self.multigrid)

    #make_dirac without QUDA's multigrid self-test (run_verify, MG::verify in QUDA's lib/multigrid.cpp, run at every cfg's multigrid setup).
    #On a06m310 cfg 1026 its "coarse span" test, a half-precision rounding check with tolerance 5e-2, gave 5.5e-2 and aborted the job.
    #The test only compares temporary fields: the multigrid setup and the propagators are the same with or without it.
    def make_dirac_nocheck(self, latt_info):
        from pyquda.enum_quda import QudaBoolean
        dirac = self.make_dirac(latt_info)
        dirac.multigrid.param.run_verify = QudaBoolean.QUDA_BOOLEAN_FALSE      # read by QUDA at every loadGauge (first cfg: new setup, later cfgs: update)
        return dirac


    #======== gamma matrices of the interpolators (call after core.init) ========
    #Gamma(n) from PyQUDA for every n in gamma_ids, and its name from GAMMA_NAMES: gamma_ids = [15, 7, 11] gives G5, G5G4, G3G5
    def make_gamma_list(self):
        from pyquda_utils import gamma
        gamma_list = [gamma.gamma(n) for n in self.gamma_ids]
        gamma_names = [GAMMA_NAMES[n] for n in self.gamma_ids]
        return gamma_list, gamma_names


    #======== container definitions (call after core.init): the time axis is latt_info.Lt, the local time slices of this rank ========
    #axes (smear_sink, smear_source, gamma_sink, gamma_source, [dirac_sink, dirac_source,] [t_src,] pair, time): smear i is row i of smear_list
    #one container per case and particle, its pair axis as long as the case's list of pairs
    def make_containers(self, latt_info):
        import cupy as cp
        n_smear, n_gamma, n_t = len(self.smear_list), len(self.gamma_ids), len(self.t_base)
        pion   = lambda n_pair: cp.zeros((n_smear, n_smear, n_gamma, n_gamma,       n_t, n_pair, latt_info.Lt), "<c16")
        proton = lambda n_pair: cp.zeros((n_smear, n_smear, n_gamma, n_gamma, 4, 4, n_t, n_pair, latt_info.Lt), "<c16")
        containers = {}
        for case, case_pairs in self.pairs.items():
            containers[f"pion_{case}"] = pion(len(case_pairs))
            containers[f"proton_{case}_dirac"] = proton(len(case_pairs))
        return containers


    #containers without the t_src index: they hold only the t_src being computed, so the GPU never holds more than one t_src of results
    def make_containers_one_tsrc(self, latt_info):
        import cupy as cp
        n_smear, n_gamma = len(self.smear_list), len(self.gamma_ids)
        pion   = lambda n_pair: cp.zeros((n_smear, n_smear, n_gamma, n_gamma,       n_pair, latt_info.Lt), "<c16")
        proton = lambda n_pair: cp.zeros((n_smear, n_smear, n_gamma, n_gamma, 4, 4, n_pair, latt_info.Lt), "<c16")
        containers = {}
        for case, case_pairs in self.pairs.items():
            containers[f"pion_{case}"] = pion(len(case_pairs))
            containers[f"proton_{case}_dirac"] = proton(len(case_pairs))
        return containers


    #forward and backward 2pt of one t_src: numpy arrays on the host (no core.init needed), tsep_max time slices instead of GLt.
    #Two containers per particle and case: fb_dic["pt2_forward"][key] and fb_dic["pt2_backward"][key], key as in make_containers_one_tsrc
    def make_containers_one_tsrc_fb(self):
        n_smear, n_gamma = len(self.smear_list), len(self.gamma_ids)
        pion   = lambda n_pair: np.zeros((n_smear, n_smear, n_gamma, n_gamma,       n_pair, self.tsep_max), "<c16")
        proton = lambda n_pair: np.zeros((n_smear, n_smear, n_gamma, n_gamma, 4, 4, n_pair, self.tsep_max), "<c16")
        fb_dic = {}
        for pt2 in self.fb_index:
            fb_dic[pt2] = {}
            for case, case_pairs in self.pairs.items():
                fb_dic[pt2][f"pion_{case}"] = pion(len(case_pairs))
                fb_dic[pt2][f"proton_{case}_dirac"] = proton(len(case_pairs))
        return fb_dic
