delta_2pt_production_pair_mem_optimized_a04m310_unknownstream_direction_x (written 2026-12-21): memory-optimized 2pt production with (p_f, p_i) pairs, a04m310, boost direction x only, on delta.

THE CODE
    main      2pt_production_pair_mem_optimized_a04m310_unknownstream_delta.py: the base main with the memory changes below (every changed line is marked MEMORY or SPEED)
    setup     setup_2pt_production_pair_a04m310_unknownstream_delta.py: byte copy of the base's (the same parameters, output folder and tuning cache)
    job       2pt_production_pair_mem_optimized_a04m310_unknownstream_delta.sh: the base's job script with new names only (-J, log names, run folder, SCRIPT, SUBMIT and the comment lines)
    smearing  coulomb_smearing_boost_direction.py: byte copy of the base's
    tools     2pt_production/tools/pt2_comm_tools_pair.py (md5 03b5a15b), unchanged, copied into the run folder by the job script
    base      delta/final_decision_for_production_delta/a04m310/delta_2pt_production_pair_a04m310_unknownstream_direction_x (main md5 1c020ca3)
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
                 Main before this change: md5 3c759d2b (this version of the z mains, with the setup import changed, is what the GPU tests Delta 25542918-20 and Frontier 6211639 run).
              5. (2026-12-21, user) no fb_dic: each forward or backward part is saved straight from corr_slab[..., t_index] (the same .npy
                 bytes), and the merge takes the dataset shape from corr_dic. Saves host memory of rank 0: fb_dic held both directions of
                 every case, 2.38 GB here (tsep 42, 2894 pairs). GPU memory unchanged.
              6. (2026-12-21, user) the gamma factors of every interpolator are made once, after the DIRECTION line that makes G2G5:
                 sink_factors = (C Gamma, G5 Gamma) and source_factors = (Gamma_bar G5, -Gamma_bar C); the sink and source loops read them
                 (for i_gamma_sink, (CG_sink, G5G_sink) ...; for i_gamma_source, (GbarG5, CG_source) ...). Bitwise unchanged.
                 Main before changes 5 and 6: md5 cdaf9928.
    unchanged physics, solver, sources, smearings, gammas, tsep, MPI and job layout, output folder, file names and file contents (to rounding)

GPU MEMORY THAT DEPENDS ON THE MOMENTA (delta, 48 GPUs, 4 local time slices = 1.05 M sites per GPU, nt_chunk 1, 275 momenta, 2894 pairs)
                                                              base        this code
    sink phases, during the solves and contractions           4.61 GB     0.18 GB   (base: 275 x 16 B per site; this: 11 x 16 B per site + two 1-d tables)
    second copy while the base made them (.conj())            4.61 GB    -
    one time chunk of the phases, copied by the einsum         1.15 GB    -        (likely; this: the phase_x chunk, 0.046 GB)
    open spins copied for every pair (pion + proton)           0.05 GB    -
    containers corr_dic (unchanged)                           0.11 GB     0.11 GB   (17 x 36 x pairs x Lt_local x 16 B)
    The phase tables grow with the number of values per axis, not with the number of momenta: 9 x 9 x 15 momenta would take
    0.25 GB here. What still grows with more pairs is corr_dic (and the host-side files): about 0.04 GB per 1000 pairs per GPU.

OUTPUT
    the base's: current_dir of the setup, the same file names. A cfg whose .h5 files the base already wrote is skipped (and the reverse);
    do not run the base and this code on the same cfg at the same time.

RUN (from this folder)
    mkdir -p logs && BOOST_DIRECTION=x sbatch --time=40:00:00 --array=<first>-<last> 2pt_production_pair_mem_optimized_a04m310_unknownstream_delta.sh      (first test: --array=0)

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
    8d5d9bde  2pt_production_pair_mem_optimized_a04m310_unknownstream_delta.py
    d4c0de1a  2pt_production_pair_mem_optimized_a04m310_unknownstream_delta.sh
    86169bf4  coulomb_smearing_boost_direction.py
    06557ad8  setup_2pt_production_pair_a04m310_unknownstream_delta.py

HISTORY: README.txt of the base folder, delta/final_decision_for_production_delta/a04m310/delta_2pt_production_pair_a04m310_unknownstream_direction_x

delta_2pt_production_pair_a04m310_unknownstream_direction_x (written 2026-12-18): 2pt production with (p_f, p_i) pairs, a04m310 unknown stream, boost direction x only, on delta.

THE CODE
    main      2pt_production_pair_a04m310_unknownstream_delta.py: the Delta a04 production code (make_dirac_nocheck), in the pair version
    setup     setup_2pt_production_pair_a04m310_unknownstream_delta.py
    job       2pt_production_pair_a04m310_unknownstream_delta.sh
    smearing  coulomb_smearing_boost_direction.py: byte copy of the base's
    tools     2pt_production/tools/pt2_comm_tools_pair.py (md5 03b5a15b), copied into the run folder by the job script
    base      delta/old_production_code/a04m310/delta_2pt_production_a04m310_unknownstream_direction_x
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
    folder  /work/hdd/biqz/sliu54/2pt_production/a04m310_final_production_pair_3072src_unknownstream_delta_direction_x
    files   <particle>_<smear_tag>_direction_x_GEVP_sepq_pair_<case>_phyp_fb_tsep42_cfg<cfg>.h5, one per case and particle (14 per cfg)
    inside  one group per pair, pf_<x>_<y>_<z>_pi_<x>_<y>_<z>, with pt2_forward and pt2_backward of shape (smear_sink, smear_source, gamma_sink,
            gamma_source, [dirac_sink, dirac_source,] t_src, tsep); pf_list and pi_list give the pairs in order; the notes are file attributes
    size    about 57.1 GB per cfg (24 t_src x tsep 42, pion + proton); the base wrote about 12.3 GB per cfg (624 entries)

RUN (from this folder)
    mkdir -p logs && BOOST_DIRECTION=x sbatch --time=40:00:00 --array=<first>-<last> 2pt_production_pair_a04m310_unknownstream_delta.sh      (first test: --array=0)
    The comments of the earlier job script (cfgs per task, times, batches) are in HISTORY; their times and sizes are those of the base code.

CHECKED WITHOUT A GPU (2026-12-18)
    Built by a script from the base files, every replacement asserted (scratchpad newprod/build.py and build2.py).
    CPU mock: numpy stand-ins for cupy and PyQUDA, 14^3 x 4 lattice (no momentum aliasing), 4 spatial sources at a shifted cfg, both smearings,
    all gammas, random but reproducible propagators; the real main, setup and tools of this folder's code.
    - every pair of the base code (its current momentum lists) equals this code's to 1.5e-11 of values up to 1e5, boost along z
      (rounding: the spin sums run in another order);
    - the new pairs come from the same lines as in the a09 code, where all 2894 pairs equal the base code run with the new momenta;
    - the files: one group per pair, the groups match pf_list and pi_list, no attributes on the datasets.

NOT CHECKED
    anything on a GPU: GPU memory (the sink phases grow from 99 to 275 momenta), the time per source (more momenta in the Fourier sum),
    the merge time on the cluster file system (one small write per pair, t_src, particle and pt2), whether the walltime and cfgs per task
    still fit. Packer and storage check of this layout: tools/package_2pt_production_pair.py and tools/check_2pt_storage_pair.py (tested on
    the CPU mock output: the packs equal the old packer's for the old series, and the pair groups for the new ones).

FILES (md5, first 8 characters)
    1c020ca3  2pt_production_pair_a04m310_unknownstream_delta.py
    e93e04d0  2pt_production_pair_a04m310_unknownstream_delta.sh
    86169bf4  coulomb_smearing_boost_direction.py
    06557ad8  setup_2pt_production_pair_a04m310_unknownstream_delta.py

HISTORY: the comments of the earlier versions, moved out of the code on 2026-12-18. The line markers PRODUCTION 2026-12-08, NODE TEST,
SOLVER TEST, CACHE TEST, LEVEL TEST, NU_POST, NOCHECK, SOURCES 2026-12-08, Equal_energy_perp_q (2026-12-08) and DELTA PRODUCTION were removed
from the remaining comments; the explanations after them stay in the code.

--- main: comment block of delta/old_production_code/a04m310/delta_2pt_production_a04m310_unknownstream_direction_x/2pt_production_a04m310_unknownstream_delta.py (md5 af562300) ---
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

--- setup: header of delta/old_production_code/a04m310/delta_2pt_production_a04m310_unknownstream_direction_x/setup_2pt_production_a04m310_unknownstream_delta.py (md5 e2516efd) ---
#DELTA PRODUCTION (2026-12-08): setup of delta/a04m310/delta_2pt_production_a04m310_unknownstream_direction_x. Copy of frontier/final_production_frontier/8gpu/a04m310/
#frontier_2pt_production_a04m310_unknownstream_direction_x/setup_2pt_production_a04m310_unknownstream_frontier.py (md5 429483af), so that a cfg
#has the same physics, sources and names on both clusters (apart from the cluster). Changed (marked DELTA PRODUCTION): the GPU grid (12 gpuA100x4
#nodes = 48 GPUs) and multigrid blocks of job 24715815, nt_chunk 1 (24715815; 40 GB GPUs), the Delta gauge folder, output root, tuning cache
#and cluster. The comments below that describe the Frontier copy are those of the base.
#PRODUCTION (2026-12-08): setup of frontier/a04m310/frontier_2pt_production_a04m310_unknownstream_direction_x. Copy of frontier/final_production_frontier/8gpu/a04m310/frontier_2pt_production_a04m310_direction_x (12-07, scratchpad only)/sepq_2pt_setup_frontier_final_32gcd_a04m310.py (md5 51073bbb).
#Changed (marked PRODUCTION 2026-12-08 or Equal_energy_perp_q): the case Equal_energy_perp_q, cluster + stream + direction in the output names, direction x. Every physics and solver value is the base's.
#NODE TEST setup for a04m310 (l64192f211b700m00316m0158m188, 64^3 x 192) on 4 Frontier node(s), 32 GCDs along t (6 time slices each), folder frontier/final_production_frontier/8gpu/a04m310/frontier_2pt_production_a04m310_unknownstream_direction_x.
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

--- job script: header of delta/old_production_code/a04m310/delta_2pt_production_a04m310_unknownstream_direction_x/2pt_production_a04m310_unknownstream_delta.sh ---
# DELTA PRODUCTION (2026-12-08): the Delta 2pt production of a04m310 (l64192f211b700m00316m0158m188, 64^3 x 192, no stream letter), direction x.
# Code: job 24715815 (a04m310/12node_gpuA100x4/method_1_mrhs1, the 12-node production code: mrhs 1, nt_chunk 1, no second multigrid setup
# pass, no nu_post, no cache switch). 12 gpuA100x4 nodes per cfg, 4 ranks per node, grid [1, 1, 1, 48] (4 local time slices), 3072 sources.
# Copy of delta/a06m310/delta_2pt_production_a06m310_stream_a_direction_x/2pt_production_a06m310_streama_delta.sh (md5 d07b75cd):
# the same array job, run folder, environment, QUDA variables and srun line (--kill-on-bad-exit=1, --n 1; the srun line of the a04 12-node
# tests). Changed (marked DELTA PRODUCTION): --nodes 12, --mem 208G (the a04 12-node tests), --time, -J, the file, log and run-folder names,
# the smearing file and these comments.
# ONE CFG PER ARRAY TASK, on purpose: on Delta a04 the first multigrid setup of a process has never failed, but a later one in the same
# process (refresh for the next cfg, second setup pass, destroy + new) diverged often ("MG level 1: Solver appears to have diverged"),
# most at the light masses. Never raise --n.
# Array task i measures cfg_list[i] of the setup = the i-th complete gauge file l64192f211b700m00316m0158m188.<N> with N >= 1002, in order
# (the list is read from the gauge folder when each task starts: upload every gauge file before submitting, add none while tasks run):
#     mkdir -p logs && BOOST_DIRECTION=x sbatch --array=0-9 2pt_production_a04m310_unknownstream_delta.sh
#     one task alone: sbatch --array=3 ...      at most K tasks (12 K nodes) at a time: --array=0-9%K
# TIME (job 24715815, mass -0.022: 24.5 s per source): one cfg = 3072 sources = about 20.9 h, plus about 50 min at the start (read, Coulomb
# gauge fixing 80000 steps ~45 min on 48 GPUs, HYP, multigrid setup) = about 21.8 h = about 1045 charged h (12 nodes x 4 GPUs). The tuned mass is
# lighter and needs more iterations: expect about 26-28 h (1250-1350 charged h). --time 40 h. A task stopped at the time limit continues from
# its saved t_src when its index is submitted again (sbatch --array=<i> ...); it then makes a new first multigrid setup.
# Output: current_dir a04m310_final_production_3072src_unknownstream_delta_direction_x of the setup (/work/hdd); folder and file names start with
# a04m310_unknownstream_delta_m<mass> (smear_tag of the setup) and carry _direction_x.
# NOT FINAL in the setup: the smearings (a09's scaled in fm), as in the Frontier a04 production. The mass is the tuned -0.0358 (2026-12-08).
# Delta and Frontier a04 give a cfg the same sources: never measure one cfg on both clusters.
# Every task runs in its own folder testruns/a04m310_unknownstream_delta_direction_x_<jobid>_<task>, on copies of the python files; the folder also keeps this sbatch script.
# Slurm opens the -o/-e files before this script starts: run "mkdir -p logs" in the submit directory before the first sbatch.

--- tools: header of tools/pt2_comm_tools_pairs.py (the checked scratch version of tools/pt2_comm_tools_pair.py) ---
#PAIRS (2026-12-18): renamed copy of tools/pt2_comm_tools_Equal_energy_perp_q.py (md5 830382e3). Every case is a list of (p_f, p_i) pairs (self.pairs):
#__init__ and make_run_parameters hold the pairs instead of the q lists, and the three container methods make one container per case in a loop
#(axis pair instead of q, pz). Lines marked PAIRS 2026-12-18. Nothing else changed.
#Equal_energy_perp_q (2026-12-08): renamed copy of tools/pt2_comm_tools.py (md5 8d7ff619) with the new 2pt case Equal_energy_perp_q added next to asy_non0xi:
#q_Equal_energy_perp_q_list in __init__ and make_run_parameters, pion_Equal_energy_perp_q and proton_Equal_energy_perp_q_dirac in the three container methods (lines marked Equal_energy_perp_q).
#Nothing else changed. The original file stays as it is: the running and finished jobs use it.

--- README.txt of delta/old_production_code/a04m310/delta_2pt_production_a04m310_unknownstream_direction_x ---
delta_2pt_production_a04m310_unknownstream_direction_x (written 2026-12-08): 2pt production of a04m310 (no stream letter: unknownstream) on delta, boost direction x only.

THE CODE
    setting   decided 2026-12-08 for Delta a04 = the code of job 24715815 (a04m310/12node_gpuA100x4/method_1_mrhs1): 12 gpuA100x4 nodes per cfg,
              grid [1, 1, 1, 48], multigrid blocks [[4, 4, 4, 2], [2, 2, 2, 1]], mrhs 1, nt_chunk 1, NO second multigrid setup pass, NO nu_post,
              NO cache switch, one cfg per array task (--n 1)
    why       on Delta a04 the first multigrid setup of a process has never failed; later setups in the same process (refresh for the next cfg,
              second setup pass, destroy + new) diverged often, most at light masses. One cfg per task = one setup per process. Never raise --n.
    main      delta/delta_tests/a04m310/12node_gpuA100x4/method_1_mrhs1/2pt_coulomb_boosted_sepq_delta_a04m310_asis.py (md5 c5594dd3) + the case
              Equal_energy_perp_q (lines marked Equal_energy_perp_q) + the setup import; the same file in the x, y and z folders. Against the
              Frontier a04 production main it lacks only the second setup pass and its log lines.
    setup     the Frontier a04 production setup of the same direction, changed only in the GPU grid, multigrid blocks, nt_chunk (1), Delta gauge
              folder, output root, tuning cache and cluster: a cfg has the same physics, sources (3072) and file names (apart from the cluster)
              on both clusters. Against the setup of job 24715815: c_SW 1.03144 (measured; the test had 1.029) and the 3072 production sources.
    job       the Delta a06 production array script of the same direction resized: 12 nodes, --mem 208G (the a04 12-node tests), --time 40 h,
              names; same srun line (--kill-on-bad-exit=1, --n 1), environment and QUDA variables. The direction guard accepts only x.
    names     a04m310_unknownstream_delta_m<mass>_... with _direction_x; current_dir /work/hdd/biqz/sliu54/2pt_production/a04m310_final_production_3072src_unknownstream_delta_direction_x
    NOT FINAL the smearings are a09's scaled in fm (the mass is the tuned -0.0358 of 2026-12-08, Frontier pion scan; it replaced the test value -0.022),
              as in the Frontier a04 production. Delta and Frontier give a cfg the same sources: never measure one cfg on both clusters.
    gauge     /work/hdd/biqz/MILC/l64192f211b700m00316m0158m188 (10 files 1002 .. 1056 on 2026-12-08). The cfg list is read from this folder when a
              task starts: upload every gauge file before submitting, add none while tasks run.
    time      job 24715815 (mass -0.022): 24.5 s per source -> about 21.8 h and 1045 charged h per cfg; the tuned (lighter) mass: about 26-28 h,
              1250-1350 charged h.

RUN (from this folder)
    mkdir -p /u/sliu54/QUDA_resources/.cache/quda_a04m310_final_48gpu_12node_gpuA100x4
    cp -n /u/sliu54/QUDA_resources/.cache/quda_a04m310_48gpu_12node_gpuA100x4/tunecache.tsv /u/sliu54/QUDA_resources/.cache/quda_a04m310_final_48gpu_12node_gpuA100x4/
    mkdir -p logs && BOOST_DIRECTION=x sbatch --array=<first>-<last> 2pt_production_a04m310_unknownstream_delta.sh      (task i measures cfg_list[i]: the complete gauge files >= 1002, in order)

CHECKED WITHOUT A GPU (2026-12-08)
    Built by a script with asserted replacements. Code lines: main = c5594dd3 + the case + setup import; job script = the Delta a06 production
    script apart from names and the smearing file. Setup values: Delta vs Frontier a04 production differ only in grid_size, multigrid, nt_chunk,
    cluster, current_dir, gauge folder, tuning cache and smear_tag (x, y, z); same 10 cfgs and 3072 sources.
    CPU mock (numpy stand-ins for cupy and PyQUDA, 4^3 x 8 lattice, 2 cfgs, one spatial source) in x, y and z: 28 files, no NaN,
    Equal_energy_perp_q = exp(-i 2pi/L q.x_src) * plain[p_f] to 3e-16 (asy_0xi control the same, q -> -q fails with 2.0).
    Job script with stub commands: srun -N 12 -n 48 --kill-on-bad-exit=1 ... --icfg <task> --n 1 --boost_direction x; other directions and
    non-array submissions refused.
ON A GPU: the code of job 24715815 (cfg 1002, 24 sources, c_SW 1.029, 25000 gauge-fixing steps) and the first multigrid setup of every Delta a04
    job so far. NOT CHECKED: this folder itself, 3072 sources on Delta, the tuned mass.

FILES (md5, first 8 characters)
    af562300  2pt_production_a04m310_unknownstream_delta.py
    f56e21a2  2pt_production_a04m310_unknownstream_delta.sh
    86169bf4  coulomb_smearing_boost_direction.py
    e2516efd  setup_2pt_production_a04m310_unknownstream_delta.py
