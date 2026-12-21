frontier_2pt_production_pair_mem_optimized_a09m310_stream_d_direction_x (written 2026-12-21): memory-optimized 2pt production with (p_f, p_i) pairs, a09m310, boost direction x only, on frontier.

THE CODE
    main      2pt_production_pair_mem_optimized_a09m310_streamd_frontier.py: the base main with the memory changes below (every changed line is marked MEMORY or SPEED)
    setup     setup_2pt_production_pair_a09m310_streamd_frontier.py: byte copy of the base's (the same parameters, output folder and tuning cache)
    job       2pt_production_pair_mem_optimized_a09m310_streamd_frontier.sh: the base's job script with new names only (-J, log names, run folder, SCRIPT, SUBMIT and the comment lines)
    smearing  coulomb_smearing_boost_direction.py: byte copy of the base's
    tools     2pt_production/tools/pt2_comm_tools_pair.py (md5 03b5a15b), unchanged, copied into the run folder by the job script
    base      frontier/final_production_frontier/8gpu/a09m310/frontier_2pt_production_pair_a09m310_stream_d_direction_x (main md5 94d41c23)
    changed   (main only)
              1. MEMORY: the sink phase of a momentum is a product of one factor per lattice axis, exp(-2pi i p.(x - x_src)/L) =
                 phase_x[px] phase_y[py] phase_z[pz]. The GPU holds three small tables (phase_x over the sites, phase_y and phase_z over
                 one axis) instead of one array over all momenta of pf_plain_list, and the Fourier sums run one axis at a time (x, then y,
                 then z; checked that opt_einsum takes this order at the production sizes). They give every point of the grid of momentum
                 values; the 275 momenta of pf_plain_list are exactly the 11 x 5 x 5 grid points (lattice x, y, z).
                 The pion contraction is split in two calls for this (site sums, then the Fourier sum); the proton already had two steps.
              2. MEMORY: the source gamma is contracted on the momentum grid, then every case takes the grid point of each pair's p_f and
                 multiplies by the source weight of its q. The base first copied the open spins of every pair of every case
                 (pion_open_pairs, proton_open_pairs) and contracted the source gamma per pair: 10.5 times more of that work.
              3. SPEED: the second Wick term of the proton is the first term with src_spin_1 and src_spin_3 exchanged (rename the summed
                 colors src_color_1 <-> src_color_3: epsilon changes sign), so proton_site = first + first.swapaxes(5, 8): one site-local
                 contraction less, the same memory (the swap result replaces the second contraction's output).
              4. (2026-12-21, user) the proton source diquark is written CG_source = -gamma_source_bar @ charge for every gamma. It equals
                 C Gamma_source for G5, G5G4, G3G5 and G1G5 and the former y line -C G2G5 for G2G5 (C = g2 g4 contains g2), so the
                 special case for direction y is gone. The matrices have entries 0, +-1, +-i: the output is bitwise unchanged.
                 Main before this change: md5 7b042d81 (this version of the z mains, with the setup import changed, is what the GPU tests Delta 25542918-20 and Frontier 6211639 run).
              5. (2026-12-21, user) no fb_dic: each forward or backward part is saved straight from corr_slab[..., t_index] (the same .npy
                 bytes), and the merge takes the dataset shape from corr_dic. Saves host memory of rank 0: fb_dic held both directions of
                 every case, 1.13 GB here (tsep 20, 2894 pairs). GPU memory unchanged.
              6. (2026-12-21, user) the gamma factors of every interpolator are made once, after the DIRECTION line that makes G2G5:
                 sink_factors = (C Gamma, G5 Gamma) and source_factors = (Gamma_bar G5, -Gamma_bar C); the sink and source loops read them
                 (for i_gamma_sink, (CG_sink, G5G_sink) ...; for i_gamma_source, (GbarG5, CG_source) ...). Bitwise unchanged.
                 Main before changes 5 and 6: md5 c2e92dce.
    unchanged physics, solver, sources, smearings, gammas, tsep, MPI and job layout, output folder, file names and file contents (to rounding)

GPU MEMORY THAT DEPENDS ON THE MOMENTA (frontier, 8 GPUs, 12 local time slices = 0.39 M sites per GPU, nt_chunk 4, 275 momenta, 2894 pairs)
                                                              base        this code
    sink phases, during the solves and contractions           1.73 GB     0.07 GB   (base: 275 x 16 B per site; this: 11 x 16 B per site + two 1-d tables)
    second copy while the base made them (.conj())            1.73 GB    -
    one time chunk of the phases, copied by the einsum         0.58 GB    -        (likely; this: the phase_x chunk, 0.023 GB)
    open spins copied for every pair (pion + proton)           0.15 GB    -
    containers corr_dic (unchanged)                           0.34 GB     0.34 GB   (17 x 36 x pairs x Lt_local x 16 B)
    The phase tables grow with the number of values per axis, not with the number of momenta: 9 x 9 x 15 momenta would take
    0.09 GB here. What still grows with more pairs is corr_dic (and the host-side files): about 0.12 GB per 1000 pairs per GPU.

OUTPUT
    the base's: current_dir of the setup, the same file names. A cfg whose .h5 files the base already wrote is skipped (and the reverse);
    do not run the base and this code on the same cfg at the same time.

RUN (from this folder)
    mkdir -p logs && BOOST_DIRECTION=x ICFG_START=0 sbatch --time=12:00:00 -N <cfgs> 2pt_production_pair_mem_optimized_a09m310_streamd_frontier.sh      (a second job with --dependency=afterany:<first job id> finishes the cfgs)

CHECKED WITHOUT A GPU (2026-12-21)
    Built by a script from the base files (scratchpad memopt/build.py), every replacement asserted to occur once.
    CPU mock: numpy stand-ins for cupy and PyQUDA (PyQUDA's MomentumPhase layout), 14^3 x 6 lattice, 2 t_src x 4 spatial sources at a
    shifted cfg, both smearings, all gammas and all 2894 pairs, random but reproducible propagators; the real main, setup and tools.
    - all 24 folders of both clusters (8 different mains: Delta a09 d, a09 e, a06, a04, Frontier a09 d, a09 e, a06, a04; each with its
      own x, y or z): this code and the base write the same 14 files with the same groups, attributes (gauge_file: the same file name) and pf/pi lists, and all
      11576 correlator datasets per run agree to at most 3.0e-15 of the largest value of their file (rounding: sums in another order);
      no dataset is all zero. The Delta a06 run includes the host parking and the cache switch (driver calls stubbed).

    Change 4 (2026-12-21): CPU mock, main before vs after the change, Delta a09 e on x, y and z, Delta a06 on y, Frontier a04 on y:
    the 14 files and all 11576 correlator datasets bitwise identical in each.

    Changes 5 and 6 (2026-12-21): CPU mock, main before vs after each change separately, Delta a09 e on x, y and z, Delta a06 on y,
    Frontier a04 on y: the 14 files, their groups and attributes and all 11576 correlator datasets bitwise identical in each; no parts
    folder left after the merge.

NOT CHECKED
    anything on a GPU: the GPU memory (the numbers above are array sizes, not a measured peak), the time per source (the contraction does
    far fewer operations: the Fourier sums about 275/11 = 25 times fewer, the source gamma 10.5 times fewer, one proton Wick
    contraction less; not timed), the cupy einsum speed of the per-axis sums.

FILES (md5, first 8 characters)
    a366751b  2pt_production_pair_mem_optimized_a09m310_streamd_frontier.py
    f8031d3f  2pt_production_pair_mem_optimized_a09m310_streamd_frontier.sh
    86169bf4  coulomb_smearing_boost_direction.py
    21815692  setup_2pt_production_pair_a09m310_streamd_frontier.py

HISTORY: README.txt of the base folder, frontier/final_production_frontier/8gpu/a09m310/frontier_2pt_production_pair_a09m310_stream_d_direction_x

frontier_2pt_production_pair_a09m310_stream_d_direction_x (written 2026-12-18): 2pt production with (p_f, p_i) pairs, a09m310 stream d, boost direction x only, on frontier.

THE CODE
    main      2pt_production_pair_a09m310_streamd_frontier.py: the a09 production code, in the pair version
    setup     setup_2pt_production_pair_a09m310_streamd_frontier.py
    job       2pt_production_pair_a09m310_streamd_frontier.sh
    smearing  coulomb_smearing_boost_direction.py: byte copy of the base's
    tools     2pt_production/tools/pt2_comm_tools_pair.py (md5 03b5a15b), copied into the run folder by the job script
    base      frontier/old_production_code/8gpu/a09m310/frontier_2pt_production_a09m310_stream_d_direction_y (its direction y; this folder is direction x: current_dir, the job script's direction guard and names)
    changed   every case is a list of (p_f, p_i) pairs, written directly in the setup (no q lists). The main does one Fourier sum over the
              union of all p_f and p_i (pf_plain_list, 275 momenta), takes each pair's p_f column by index, and averages over the spatial
              sources with exp(-i 2pi/Ls q.x_src), q = p_f - p_i, as before. The contractions name every index (opt_einsum with index names).
              The containers (tools) have a pair axis. 'pair' is in the folder, file, output-folder and output-file names. The comments of the
              earlier versions were moved from the code into HISTORY below.
    unchanged physics, solver, sources, smearings, gammas, tsep, MPI and job layout of the base

PAIRS PER CASE (the same in every ensemble, stream and direction; labels as seen from the boost direction)
    forward 7, sym_0xi 140, sym_non0xi 198, asy_0xi 336, asy_non0xi 1378, Equal_energy_perp_q 560, plain 275: 2894 in all
    chosen for a09m310 (-t < 4 GeV^2 at a = 0.088 fm, |p_x|, |p_y| <= 2 for p_f and p_i); the 16 sym_non0xi pairs with q_T^2 = 20 are at pz = 6 only.
    asy_0xi and asy_non0xi hold both p_i = (0,0,pz) and the swapped p_f = (0,0,pz); a pair is saved once per case.

OUTPUT
    folder  /lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/a09m310_final_production_pair_3072src_streamd_frontier_direction_x
    files   <particle>_<smear_tag>_direction_x_GEVP_sepq_pair_<case>_phyp_fb_tsep20_cfg<cfg>.h5, one per case and particle (14 per cfg)
    inside  one group per pair, pf_<x>_<y>_<z>_pi_<x>_<y>_<z>, with pt2_forward and pt2_backward of shape (smear_sink, smear_source, gamma_sink,
            gamma_source, [dirac_sink, dirac_source,] t_src, tsep); pf_list and pi_list give the pairs in order; the notes are file attributes
    size    about 27.2 GB per cfg (24 t_src x tsep 20, pion + proton); the base wrote about 5.9 GB per cfg (624 entries)

RUN (from this folder)
    mkdir -p logs && BOOST_DIRECTION=x ICFG_START=0 sbatch --time=12:00:00 -N <cfgs> 2pt_production_pair_a09m310_streamd_frontier.sh      (a second job with --dependency=afterany:<first job id> finishes the cfgs)
    The comments of the earlier job script (cfgs per task, times, batches) are in HISTORY; their times and sizes are those of the base code.

CHECKED WITHOUT A GPU (2026-12-18)
    Built by a script from the base files, every replacement asserted (scratchpad newprod/build.py and build2.py).
    CPU mock: numpy stand-ins for cupy and PyQUDA, 14^3 x 4 lattice (no momentum aliasing), 4 spatial sources at a shifted cfg, both smearings,
    all gammas, random but reproducible propagators; the real main, setup and tools of this folder's code.
    - every pair of the base code (its current momentum lists) equals this code's to 1.6e-11 of values up to 1.1e5, boost along z and along x
      (rounding: the spin sums run in another order);
    - all 2894 pairs of this code equal the base code run with all the new momenta in its old layout, to 2.9e-11 (z and x);
    - the Fermilab main and setup give the Delta numbers exactly (the same code with other paths);
    - the files: one group per pair, the groups match pf_list and pi_list, no attributes on the datasets.

NOT CHECKED
    anything on a GPU: GPU memory (the sink phases grow from 99 to 275 momenta), the time per source (more momenta in the Fourier sum),
    the merge time on the cluster file system (one small write per pair, t_src, particle and pt2), whether the walltime and cfgs per task
    still fit. Packer and storage check of this layout: tools/package_2pt_production_pair.py and tools/check_2pt_storage_pair.py (tested on
    the CPU mock output: the packs equal the old packer's for the old series, and the pair groups for the new ones).

FILES (md5, first 8 characters)
    94d41c23  2pt_production_pair_a09m310_streamd_frontier.py
    dcfa649c  2pt_production_pair_a09m310_streamd_frontier.sh
    86169bf4  coulomb_smearing_boost_direction.py
    21815692  setup_2pt_production_pair_a09m310_streamd_frontier.py

HISTORY: the comments of the earlier versions, moved out of the code on 2026-12-18. The line markers PRODUCTION 2026-12-08, NODE TEST,
SOLVER TEST, CACHE TEST, LEVEL TEST, NU_POST, NOCHECK, SOURCES 2026-12-08, Equal_energy_perp_q (2026-12-08) and DELTA PRODUCTION were removed
from the remaining comments; the explanations after them stay in the code.

--- main: comment block of frontier/old_production_code/8gpu/a09m310/frontier_2pt_production_a09m310_stream_d_direction_y/2pt_production_a09m310_streamd_frontier.py (md5 074b82f4) ---
#Final run: 2pt (pion + proton) in the sepq kinematics with the two tuned smearings of smear_list ([4.5, 2.25, 0.8] and [1.5, 1.5, 0]) and three
#gammas. Every source smearing is inverted once and its solutions are sink smeared with every entry of smear_list, so the files hold the full
#(2 smearings x 3 gammas) = 6 x 6 matrix for the GEVP. The Delta copy of 2pt_coulomb_boosted_sepq_1024srcs_delta_streame_test.py with the setup
#sepq_2pt_setup_delta_final_streame.py; the only change in this file is the gauge-fixing check, which skips a cfg instead of stopping the job.
#
#Direction version (smear_v1_directionxyz): --boost_direction x, y or z (default z) is the lattice axis of the boost. Every place that depends on it
#is marked DIRECTION and is an "if boost_direction ==". With z this file does what the script of smear_v1_running/delta_stream_e_running does.
#Frontier copy (a09m310/frontier_2pt_production_a09m310_stream_d_direction_x) of delta/final_decision_for_production_delta/smear_v1_directionxyz/2pt_coulomb_boosted_sepq_3072srcs_delta_final_streame.py:
#the only change in this file is the setup import, sepq_2pt_setup_frontier_final_8gcd_a09m310_streamd.py (the a09m310 stream-d setup: 8 GCDs [1,1,1,8], Orion directories).


#PRODUCTION (2026-12-08): main of the new production folders of a09m310 streamd on frontier (the same file in the x, y and z folders). Copy of
#frontier/final_production_frontier/8gpu/a09m310/frontier_2pt_production_a09m310_stream_d_direction_x/2pt_coulomb_boosted_sepq_3072srcs_frontier_final_8gcd_a09m310_streamd.py (md5 a8667b6f) with the case Equal_energy_perp_q (lines marked Equal_energy_perp_q) and the setup import.

--- setup: header of frontier/old_production_code/8gpu/a09m310/frontier_2pt_production_a09m310_stream_d_direction_y/setup_2pt_production_a09m310_streamd_frontier.py (md5 3e50590b) ---
#PRODUCTION (2026-12-08): setup of frontier/a09m310/frontier_2pt_production_a09m310_stream_d_direction_y. Copy of frontier/final_production_frontier/8gpu/a09m310/frontier_2pt_production_a09m310_stream_d_direction_x/sepq_2pt_setup_frontier_final_8gcd_a09m310_streamd.py (md5 7cc095bd).
#Changed (marked PRODUCTION 2026-12-08 or Equal_energy_perp_q): the case Equal_energy_perp_q, cluster + stream + direction in the output names, direction y. Every physics and solver value is the base's.
#Frontier final run on a09m310 stream d, 8 GCDs per run (2pt_coulomb_boosted_sepq_3072srcs_frontier_final_8gcd_a09m310_streamd.py): the setup of the Delta final run
#(delta/final_decision_for_production_delta/smear_v1/sepq_2pt_setup_delta_final.py) as it is, except the GPU grid (the 8 GCDs of one node instead of 4 A100s)
#and the directories. The parameter object keeps Delta's name, delta_params, and Delta's 800 cfg numbers (204, 210, ..., 4998).

--- job script: header of frontier/old_production_code/8gpu/a09m310/frontier_2pt_production_a09m310_stream_d_direction_y/2pt_production_a09m310_streamd_frontier.sh ---
# Final run on Frontier, a09m310 stream d, direction y, many nodes at once: one cfg per node, each run the same 8-rank run as 2pt_coulomb_boosted_sepq_3072srcs_frontier_final_8gcd.sh
# (same python files, --n 1), launched through Flux inside the Slurm job instead of one srun per node: the Frontier guide does not recommend more than
# ~100 simultaneous sruns (each one talks to the shared Slurm controller) and recommends Flux for this ("Ensemble Jobs" -> "Flux in a Slurm allocation").
# The job measures cfg_list[ICFG_START], ..., cfg_list[ICFG_START + nodes - 1]; a cfg whose gauge file is missing is skipped (its node stays idle).
# One cfg takes about 18.2 h (21.3 s per source, tol 1e-10 test), longer than the 12-h limit of 184+ node jobs, so each batch of cfgs takes two jobs:
#   job A:  ICFG_START=0 sbatch <this file>                                                          (12 h: about 15 of the 24 t_src per cfg)
#   job B:  ICFG_START=0 STEP_TIME=8.5h sbatch -t 09:00:00 --dependency=afterany:<job A id> <this file>   (skips the saved t_src, finishes, merges the .h5)
# STEP_TIME is a time limit for each cfg's run: a stuck run is killed at that time instead of keeping the 199 finished nodes waiting (charged) until the
# job limit; its saved t_src stay on disk for a later job. Next batches: ICFG_START=200, 400, 600.
# Test first:  ICFG_START=0 sbatch -N 2 -t 02:00:00 <this file>      (cfgs 204, 210: Flux starts both runs, about 1-2 t_src each are saved)
# Every job runs in its own folder runs/a09m310_streamd_frontier_direction_y_flux_<jobid>, on copies of the python files; the folder also keeps this sbatch script, the Flux
# submit script and one log per cfg (flux_logs/).
# Direction: the code takes the boost axis from BOOST_DIRECTION; this folder is the y production (current_dir ends in _direction_y): only y is accepted:
#     BOOST_DIRECTION=y ICFG_START=0 sbatch 2pt_production_a09m310_streamd_frontier.sh
# Each direction (x, y, z) has its own folder (..._direction_x, _direction_y, _direction_z): the same main, its own current_dir, RUNDIR and direction check.
# Output: current_dir a09m310_final_production_3072src_streamd_frontier_direction_y of the setup; folder and file names start with a09m310_streamd_frontier (smear_tag of the setup) and carry _direction_y. The 92 y cfgs of frontier_stream_d_directionxyz (old names, old folder) are computed again here.
# PRODUCTION (2026-12-08): job script of frontier/a09m310/frontier_2pt_production_a09m310_stream_d_direction_y: Flux, one cfg per node. Copy of frontier/final_production_frontier/8gpu/a09m310/frontier_2pt_production_a09m310_stream_d_direction_x/2pt_coulomb_boosted_sepq_3072srcs_frontier_final_8gcd_flux.sh (md5 53c51455);
# changed (lines marked PRODUCTION 2026-12-08): the file names, -J, the log and run-folder names, the tools copy pt2_comm_tools_Equal_energy_perp_q.py,
# and the direction: only BOOST_DIRECTION=y (comments above updated to this folder on 2026-12-08).

--- tools: header of tools/pt2_comm_tools_pairs.py (the checked scratch version of tools/pt2_comm_tools_pair.py) ---
#PAIRS (2026-12-18): renamed copy of tools/pt2_comm_tools_Equal_energy_perp_q.py (md5 830382e3). Every case is a list of (p_f, p_i) pairs (self.pairs):
#__init__ and make_run_parameters hold the pairs instead of the q lists, and the three container methods make one container per case in a loop
#(axis pair instead of q, pz). Lines marked PAIRS 2026-12-18. Nothing else changed.
#Equal_energy_perp_q (2026-12-08): renamed copy of tools/pt2_comm_tools.py (md5 8d7ff619) with the new 2pt case Equal_energy_perp_q added next to asy_non0xi:
#q_Equal_energy_perp_q_list in __init__ and make_run_parameters, pion_Equal_energy_perp_q and proton_Equal_energy_perp_q_dirac in the three container methods (lines marked Equal_energy_perp_q).
#Nothing else changed. The original file stays as it is: the running and finished jobs use it.

--- README.txt of frontier/old_production_code/8gpu/a09m310/frontier_2pt_production_a09m310_stream_d_direction_y ---
frontier_2pt_production_a09m310_stream_d_direction_y (written 2026-12-08): 2pt production of a09m310 streamd on frontier, boost direction y only.

THE CODE
    setting   the a09 Frontier x production code (a09m310/frontier_2pt_production_a09m310_stream_d_direction_x): one node (8 GCDs, grid [1, 1, 1, 8]) per cfg through Flux
    base      frontier/final_production_frontier/8gpu/a09m310/frontier_2pt_production_a09m310_stream_d_direction_x
    new       the 2pt case Equal_energy_perp_q: q = (+-1, +-1, 0), p_f = (qx, 0, pz), p_i = p_f - q = (0, -qy, pz): E_f = E_i, xi = 0, t = -q_T^2
              (lines marked Equal_energy_perp_q in the main and the setup; tools/pt2_comm_tools_Equal_energy_perp_q.py = tools/pt2_comm_tools.py + the case)
    names     ensemble, stream, cluster and direction in every output folder and file name (setup: cluster, stream, smear_tag, current_dir)
    direction the job script accepts only BOOST_DIRECTION=y; the main is the same file in the x, y and z folders
    gauge: as the base folder
Everything else (physics, solver, MPI layout, job layout) is the base's. Delta and Frontier folders of one ensemble and stream give a cfg
the same sources and differ only in the MPI layout, nt_chunk / methods, paths and job scripts: do not measure one cfg on both clusters.

RUN (from this folder)
    mkdir -p logs && BOOST_DIRECTION=y ICFG_START=0 sbatch -N <cfgs> 2pt_production_a09m310_streamd_frontier.sh      (one cfg per node; 12 h jobs need 184 nodes or more, see the base README)

CHECKED WITHOUT A GPU (2026-12-08)
    Built by a script with asserted replacements from the base files. Against the base: the main differs in the setup import, the tools
    import and the Equal_energy_perp_q lines; the setup in the tools import, the case lines, cluster/stream/smear_tag/current_dir; the job script in
    the names, -J, the log and run-folder names, the tools path and the direction guard. Every delta_params value equals the base's.
    CPU mock (numpy stand-ins for cupy and PyQUDA, 4^3 x 8 lattice, one spatial source): the real main writes 28 files per 2 cfgs, no NaN,
    and Equal_energy_perp_q[q, pz] = exp(-i 2pi/L q.x_src) * plain[p_f] to 3e-16 for pion and proton (q -> -q fails, as it must); the two-source run
    equals the mean of the one-source runs exactly. The Delta job scripts with stub commands: the srun line, run folder and direction guard.
NOT CHECKED: anything on a GPU; the new case has never run on a cluster.

FILES (md5, first 8 characters)
    074b82f4  2pt_production_a09m310_streamd_frontier.py
    285b1847  2pt_production_a09m310_streamd_frontier.sh
    86169bf4  coulomb_smearing_boost_direction.py
    3e50590b  setup_2pt_production_a09m310_streamd_frontier.py
