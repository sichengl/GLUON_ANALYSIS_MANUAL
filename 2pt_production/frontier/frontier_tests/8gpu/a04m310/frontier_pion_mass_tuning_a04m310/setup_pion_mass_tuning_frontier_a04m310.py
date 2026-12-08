#FRONTIER a04 (2026-12-08): renamed copy of delta/delta_tests/a04m310/delta_valence_tuning_a04m310/setup_pion_mass_tuning_delta_a04m310.py (md5 a0210fa7).
#Changed (marked FRONTIER a04): the grid and the multigrid blocks (the Frontier a04 layout of job 6097266: 4 nodes, 32 GCDs, 6 local time slices),
#the gauge folder, the output folder and the tuning cache. Sources, c_SW, HYP, the 10 cfgs and MASS are the Delta file's, so a cfg gets the same
#sources and file names as on Delta. The header below is the Delta file's.
#Pion mass tuning on a04m310 (MILC l64192f211b700m00316m0158m188, 64^3 x 192) on Delta, 12 gpuA100x4 nodes per run (48 A100-40GB, grid [1,1,1,48]:
#the only a04 layout that has run on Delta, a04m310/12node_gpuA100x4), for pion_point_delta_a04m310.py: the clover-on-HISQ pion 2pt with point
#sources at ONE bare light mass per run, the mass given by the job script (MASS=-0.022 sbatch pion_point_delta_a04m310.sh).
#Sergey's plan: the pion mass at several bare masses near the chiral limit, a fit of (a M_pi)^2 = A (m - B), and the bare mass m at which the valence
#pion equals the sea pion in lattice units (fit_pion_mass_delta_a04m310.py). Sea pion of this ensemble (MILC, arXiv:1712.09262 Table 1, "0.042 fm, ms/5",
#beta 7.00, am_l 0.00316): 315 MeV, M_pi L 4.3; with a = 0.04259 fm (Table 9) a M_pi = 315 x 0.04259 / 197.327 = 0.068.
#Copy of setup_valence_tuning_delta_a04m310.py (the plaquette setup, grid [1,1,1,8]) with the pion lines of
#frontier/final_production_frontier/8gpu/a06m310/frontier_valence_tuning_a06m310_stream_a/setup_valence_tuning_frontier_a06m310.py; the grid, the
#multigrid blocks and the QUDA tuning cache are those of a04m310/12node_gpuA100x4/method_1_mrhs1.
import os
import numpy as np
from pt2_comm_tools import TwoPtParams          # tools/pt2_comm_tools.py: the job script copies it into the run folder


#======== parameters, kept in the class; those not set here keep the defaults of TwoPtParams ========
tune_params = TwoPtParams()

#lattice
tune_params.GLs = 64
tune_params.GLt = 192

#cfgs: cfg_list (below) is read from the gauge folder, so the sources move with the POSITION of a cfg in cfg_list, not with its number:
#cfg_first = 0 and cfg_step = 1 make make_sources take the position (the script passes positions 0, 1, 2, ...)
tune_params.cfg_first = 0
tune_params.cfg_step = 1

#point sources of the first cfg: 8 t_src x 2 x x 2 y x 1 z = 32 per cfg; they move by temporal_shift and spatial_shift from one cfg to the next
tune_params.t_base = np.arange(0, tune_params.GLt, 24)     # 8 t_src, 24 apart (about 1.0 fm)
tune_params.x_base = np.arange(0, tune_params.GLs, 32)     # 2 x
tune_params.y_base = np.arange(0, tune_params.GLs, 32)     # 2 y
tune_params.z_base = np.array([0])                         # 1 z
tune_params.temporal_shift = 5                              # coprime to 192
tune_params.spatial_shift = 5                               # coprime to 64

#QUDA: 48 GPUs along t (4 time slices each), clover Wilson Dirac operator, multigrid solver
tune_params.grid_size = [1, 1, 1, 32]                     # FRONTIER a04: 4 nodes x 8 GCDs
#bare light mass of this run: set by the job script, one run (and one output folder) per mass
assert "MASS" in os.environ, "set MASS, the bare light mass of this run, e.g. MASS=-0.033 ICFG_START=0 sbatch -N 4 pion_point_frontier_a04m310_srun.sh"
tune_params.mass = float(os.environ["MASS"])
tune_params.tol = 1e-8
tune_params.maxiter = 1000
#c_SW = P^(-3/4) with P the HYP plaquette (PNDME's tadpole recipe, checked on a09m310 and a06m310): cfgs 1002, 1008, 1014 of the Frontier node tests
#(4node_method_1_mrhs1 logs, plaq_hyp_after) give P = 0.959562095 -> 1.031443 (per cfg 1.031441 - 1.031444); every run logs plaq_hyp_after of its cfgs
tune_params.clover_coeff_t = 1.03144
tune_params.clover_coeff_r = 1.03144
tune_params.multigrid = [[4, 4, 4, 3], [2, 2, 2, 1]]        # FRONTIER a04: as job 6097266, local t 6 -> 2 -> 2, x y z 64 -> 16 -> 8: every coarse extent even
tune_params.mrhs = 1                                        # one column per solve, as 12node_gpuA100x4 (QUDA workspace per column)

#HYP smearing of the links in the Dirac operator: the a09m310 production values (c_SW comes from the same smearing)
tune_params.hyp_n_steps = 1
tune_params.hyp_alpha1 = 0.75
tune_params.hyp_alpha2 = 0.6
tune_params.hyp_alpha3 = 0.3
tune_params.hyp_dir_ignore = -1                             # all four directions smeared
tune_params.hyp_compute_plaquette = True
tune_params.hyp_compute_qcharge = False

n_spatial_src = len(tune_params.x_base) * len(tune_params.y_base) * len(tune_params.z_base)


#======== paths ========
ensemble = "l64192f211b700m00316m0158m188"
ens_tag = "a04m310"                                         # in every folder and file name of the output
gauge_dir = "/lustre/orion/lgt132/world-shared/DATA/MILC/a04m310/l64192f211b700m00316m0158m188"      # FRONTIER a04: Orion world-shared (10 cfgs)
gauge_file_prefix = f"{gauge_dir}/{ensemble}"               # gauge file of cfg N: {gauge_file_prefix}.{N}
out_dir = f"/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/{ens_tag}_valence_tuning"      # FRONTIER a04
pion_tag = f"{ens_tag}_point_m{tune_params.mass:.4f}_csw{tune_params.clover_coeff_t}"     # a04m310_point_m-0.0220_csw1.03144
pion_dir = f"{out_dir}/pion_{pion_tag}"                     # one folder per mass and c_SW: cfg<N>/pion_<pion_tag>_cfg<N>_t<t_idx>.npz
quda_resource_path = "/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/.cache/quda_a04m310_32gpu_4node_pion_mass_tuning"   # FRONTIER a04: started from a copy of the a04 4-node test cache (README.txt): same grid, solver and kernels


#======== cfgs: the gauge files in gauge_dir, by cfg number; the first n_cfg_use of them are measured ========
#A MILC file holds GLs^3 x GLt sites x 4 links x 18 reals x 4 bytes (single precision) and a 96-byte header. Every file of the ensemble in gauge_dir must
#have this size: a file still being copied stops the run here, so every rank sees the same list.
n_cfg_use = 10
gauge_file_bytes = tune_params.GLs**3 * tune_params.GLt * 4 * 18 * 4 + 96      # 14,495,514,720
assert os.path.isdir(gauge_dir), f"gauge folder {gauge_dir} does not exist (not copied yet?)"
found = {}
for name in os.listdir(gauge_dir):
    head, dot, tail = name.rpartition(".")
    if head == ensemble and tail.isdigit():
        found[int(tail)] = os.path.getsize(os.path.join(gauge_dir, name))
assert found, f"no gauge file {ensemble}.<cfg> in {gauge_dir}"
not_complete = sorted((cfg, size) for cfg, size in found.items() if size != gauge_file_bytes)
assert not not_complete, f"{len(not_complete)} gauge files are not {gauge_file_bytes} bytes (still being copied?), e.g. (cfg, bytes) {not_complete[:5]}"
assert len(found) >= n_cfg_use, f"{len(found)} gauge files in {gauge_dir}, {n_cfg_use} needed"
cfg_list = np.array(sorted(found)[:n_cfg_use])
