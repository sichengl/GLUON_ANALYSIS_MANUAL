frontier_2pt_production_pair_a04m310_unknownstream_direction_x (written 2026-12-18): 2pt production with (p_f, p_i) pairs, a04m310 unknown stream, boost direction x only, on frontier.

THE CODE
    main      2pt_production_pair_a04m310_unknownstream_frontier.py: the Frontier a04 production code (make_dirac_nocheck, second multigrid setup pass), in the pair version
    setup     setup_2pt_production_pair_a04m310_unknownstream_frontier.py
    job       2pt_production_pair_a04m310_unknownstream_frontier.sh
    smearing  coulomb_smearing_boost_direction.py: byte copy of the base's
    tools     2pt_production/tools/final_production_tools/pt2_comm_tools_pair.py (md5 03b5a15b), copied into the run folder by the job script
    base      frontier/old_production_code/8gpu/a04m310/frontier_2pt_production_a04m310_unknownstream_direction_x
    changed   every case is a list of (p_f, p_i) pairs, written directly in the setup (no q lists). The main does one Fourier sum over the
              union of all p_f and p_i (pf_plain_list, 275 momenta), takes each pair's p_f column by index, and averages over the spatial
              sources with exp(-i 2pi/Ls q.x_src), q = p_f - p_i, as before. The contractions name every index (opt_einsum with index names).
              The containers (tools) have a pair axis. 'pair' is in the folder, file, output-folder and output-file names. The comments of the
              earlier versions were moved from the code into HISTORY below.
    unchanged physics, solver, sources, smearings, gammas, tsep, MPI and job layout of the base

PAIRS PER CASE (the same in every ensemble, stream and direction; labels as seen from the boost direction)
    forward 7, sym_0xi 56, sym_non0xi 126, asy_0xi 336, asy_non0xi 1378, Equal_energy_perp_q 392, plain 275: 2570 in all
    pion -t <= 3 GeV^2 with |p_x|, |p_y| <= 2 for p_f and p_i: the list of GPD_kinematics.pdf (user, 2026-12-21), the same in every
    ensemble. 2026-12-21 (user): cut from the 2894 pairs of 2026-12-18 (chosen for a09m310 -t < 4 GeV^2 at a = 0.088 fm): removed
    sym_0xi q_T^2 = 16, 20 (84), sym_non0xi q_T^2 = 16 and the pz = 6 q_T^2 = 20 rows (72), Equal_energy_perp_q q_T^2 = 16, 18 (168),
    all at pion -t 3.15-4.25 GeV^2; the 275 momenta of pf_plain_list are unchanged. Setup before the cut: md5 9faeb987.
    asy_0xi and asy_non0xi hold both p_i = (0,0,pz) and the swapped p_f = (0,0,pz); a pair is saved once per case.

OUTPUT
    folder  /lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/a04m310_final_production_pair_3072src_unknownstream_frontier_direction_x
    files   <particle>_<smear_tag>_direction_x_GEVP_sepq_pair_<case>_phyp_fb_tsep42_cfg<cfg>.h5, one per case and particle (14 per cfg)
    inside  one group per pair, pf_<x>_<y>_<z>_pi_<x>_<y>_<z>, with pt2_forward and pt2_backward of shape (smear_sink, smear_source, gamma_sink,
            gamma_source, [dirac_sink, dirac_source,] t_src, tsep); pf_list and pi_list give the pairs in order; the notes are file attributes
    size    about 50.7 GB per cfg (2570 pairs; 57.1 GB with the 2894 pairs before 2026-12-21) (24 t_src x tsep 42, pion + proton); the base wrote about 12.3 GB per cfg (624 entries)

RUN (from this folder)
    mkdir -p logs && BOOST_DIRECTION=x ICFG_START=0 sbatch --time=12:00:00 -N <4 x cfgs> 2pt_production_pair_a04m310_unknownstream_frontier.sh      (a second job with --dependency=afterany:<first job id> finishes the cfgs)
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
    still fit. Packer and storage check of this layout: tools/final_production_tools/package_2pt_production_pair.py and tools/final_production_tools/check_2pt_storage_pair.py (tested on
    the CPU mock output: the packs equal the old packer's for the old series, and the pair groups for the new ones).

GAUGE FIXED OFFLINE (2026-12-21, user)
    The main reads the Coulomb-gauge-fixed MILC file of /lustre/orion/lgt132/world-shared/DATA/MILC/<ensemble>/gauge_<stream>_coulomb instead of calling
    gauge.fixingOVR. The files are made on Frontier by 2pt_production/frontier/gauge_fixing_frontier/frontier_gauge_fix at the gauge_fix_*
    values of this setup. A cfg without a fixed file (held back by the gauge fixing) is skipped; a cfg whose
    field as read has theta > 2e-6 is skipped as before. Setup: the gauge path and gauge_fix_note. Before this change: main md5
    4cde0f35, setup md5 30f030d0.

GAUGE FIXING AGAIN IN THE JOB (2026-12-22, user: for safety)
    After reading the gauge-fixed file the main runs gauge.fixingOVR once more with the gauge_fix_* values of the setup (the field starts at
    theta ~1e-12, so QUDA stops after a few hundred steps at most), then the theta check and the 2e-6 cut, then HYP. This replaces
    "instead of calling gauge.fixingOVR" of the GAUGE FIXED OFFLINE note; gauge_fix_note says so in the output.
    Before: main md5 bf94dd58, setup md5 a77e6d26.

GAUGE FORMAT SWITCH (2026-12-22, user)
    gauge_format in the setup chooses the gauge-fixed file. Both kinds are in <ensemble>/gauge_<stream>_coulomb and hold the links before HYP.
        "nersc"   <name>_nersc.<cfg>: fixed with GLU on Riker, double precision, theta ~1e-15 or smaller (io.readNERSCGauge). The value now.
        "milc"    <name>.<cfg>: fixed with PyQUDA's fixingOVR on Frontier, single precision (io.readMILCGauge). As before the switch.
    The files are made by 2pt_production/riker/gauge_fixing/riker_gauge_fix_glu (GLU) and by
    2pt_production/frontier/gauge_fixing_frontier/frontier_gauge_fix (PyQUDA). The rest of the job is the same for both.
    The gauge_fixing and gauge_file attributes of every .h5 file say which one was read; the output names do not. The two fields are different
    Gribov copies: do not change gauge_format for a cfg that has saved parts, or its source times would come from two different fields.
    Before: main md5 c81cd50a, setup md5 dcccf09f.

FILES (md5, first 8 characters)
    22ea089f  2pt_production_pair_a04m310_unknownstream_frontier.py
    c8c0eb12  2pt_production_pair_a04m310_unknownstream_frontier.sh
    86169bf4  coulomb_smearing_boost_direction.py
    48a765be  setup_2pt_production_pair_a04m310_unknownstream_frontier.py

HISTORY: the comments of the earlier versions, moved out of the code on 2026-12-18. The line markers PRODUCTION 2026-12-08, NODE TEST,
SOLVER TEST, CACHE TEST, LEVEL TEST, NU_POST, NOCHECK, SOURCES 2026-12-08, Equal_energy_perp_q (2026-12-08) and DELTA PRODUCTION were removed
from the remaining comments; the explanations after them stay in the code.

--- main: comment block of frontier/old_production_code/8gpu/a04m310/frontier_2pt_production_a04m310_unknownstream_direction_x/2pt_production_a04m310_unknownstream_frontier.py (md5 54ddb7ff) ---
#NODE TEST (asis) copy of a09m310/delta_2pt_production_a09m310_stream_e_direction_x/2pt_coulomb_boosted_sepq_3072srcs_delta_final_a09m310_streame.py
#(md5 93906d35) for the a06m310 / a04m310 node tests: the production code unchanged; only the setup (lattice, grid, multigrid, mrhs, nt_chunk, paths) differs.
#FRONTIER copy of delta/final_decision_for_production_delta/a04m310/4node/method_1_mrhs1/2pt_coulomb_boosted_sepq_delta_a04m310_asis.py: the only change is the setup import
#(sepq_2pt_setup_frontier_a04m310: the same setup with Orion paths).
#Every changed line is marked NODE TEST; the physics (smearings, gammas, momenta, contractions, files) is the production's.
#NOCHECK (2026-11-29): the Dirac operator comes from make_dirac_nocheck, without QUDA's multigrid self-test (it aborted a06 cfg 1026); marked NOCHECK.
#FRONTIER MG TEST (2026-12-05), method_2_second_setup_pass: renamed copy of ../../4node/method_1_mrhs1/2pt_coulomb_boosted_sepq_frontier_a04m310_asis.py (md5 ce55b8b4, the Frontier
#production code) for the multigrid setup test on Frontier (../README.txt). As method_1_reference, plus ONE change of what is computed: the gauge field is loaded a
#second time, which makes QUDA run a second pass of the multigrid setup (see LOAD GAUGE). The lines are those of the Delta test
#delta/final_decision_for_production_delta/a06m310/multigrid_setup_test_2node_gpuA100x4/method_2_second_setup_pass (jobs 24901486 / 24901487), copied verbatim
#and marked SOLVER TEST.
#NU POST TEST (2026-12-06), method_2_nt_chunk_2: renamed copy of a04m310/multigrid_setup_test_4node/method_2_second_setup_pass/
#2pt_coulomb_boosted_sepq_frontier_a04m310_asis_second_setup_pass.py (md5 dfef03d2, job 6092661) for the a04 nu_post and nt_chunk test on Frontier
#(../README.txt). Added in both methods: one log line of the multigrid values.
#The code of the reference; the ONE change is in the setup: nt_chunk 2 instead of 1. Every changed line is marked NU POST TEST.
#PRODUCTION (2026-12-07): renamed copy of a04m310/nu_post_nt_chunk_test_4node/method_2_nt_chunk_2/
#2pt_coulomb_boosted_sepq_frontier_a04m310_asis_second_setup_pass_nt_chunk_2.py (md5 6e29d91f, job 6097266), the setting decided for the
#Frontier a04 production: second pass of the multigrid setup (nt_chunk 2 is in the setup). The only changed line is the setup import.
#
#Final run: 2pt (pion + proton) in the sepq kinematics with the two tuned smearings of smear_list ([4.5, 2.25, 0.8] and [1.5, 1.5, 0]) and three
#gammas. Every source smearing is inverted once and its solutions are sink smeared with every entry of smear_list, so the files hold the full
#(2 smearings x 3 gammas) = 6 x 6 matrix for the GEVP. The Delta copy of 2pt_coulomb_boosted_sepq_1024srcs_delta_streame_test.py with the setup
#sepq_2pt_setup_delta_final_streame.py; the only change in this file is the gauge-fixing check, which skips a cfg instead of stopping the job.
#
#Direction version (a09m310/delta_2pt_production_a09m310_stream_e_direction_x: the copy of a09m310/smear_v1_directionxyz whose only change is the
#setup import, sepq_2pt_setup_delta_final_a09m310_streame.py): --boost_direction x, y or z (default z) is the lattice axis of the boost. Every place that depends on it
#is marked DIRECTION and is an "if boost_direction ==". With z this file does what the script of smear_v1_running/delta_stream_e_running does.


#PRODUCTION (2026-12-08): main of the new production folders of a04m310 unknownstream on frontier (the same file in the x, y and z folders). Copy of
#frontier/final_production_frontier/8gpu/a04m310/frontier_2pt_production_a04m310_direction_x (12-07, scratchpad only)/2pt_coulomb_boosted_sepq_3072srcs_frontier_final_32gcd_a04m310.py (md5 fdfcb90d) with the case Equal_energy_perp_q (lines marked Equal_energy_perp_q) and the setup import.

--- setup: header of frontier/old_production_code/8gpu/a04m310/frontier_2pt_production_a04m310_unknownstream_direction_x/setup_2pt_production_a04m310_unknownstream_frontier.py (md5 ff2c6a04) ---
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

--- job script: header of frontier/old_production_code/8gpu/a04m310/frontier_2pt_production_a04m310_unknownstream_direction_x/2pt_production_a04m310_unknownstream_frontier.sh ---
# PRODUCTION on Frontier, a04m310, direction x, many cfgs at once: 4 nodes per cfg, each run 32 ranks on the 32 GCDs of its 4 nodes (grid
# [1, 1, 1, 32]), one srun per cfg inside the Slurm job. Renamed copy of a09m310/frontier_2pt_production_a09m310_stream_d_direction_x/
# 2pt_coulomb_boosted_sepq_3072srcs_frontier_final_8gcd_flux.sh (md5 53c51455, the script of the a09 x production); changed (marked PRODUCTION):
# no Flux (a run on more than one node was never tried under Flux): each cfg is started with the srun line of the 4-node tests (job 6097266) in
# the background, as the Frontier guide shows for up to 100 simultaneous sruns; -N, -J, the file, log and run-folder names, these comments, and a
# stop when the job has room for more cfgs than there are runs.
# The code is the decided setting (job 6097266): second multigrid setup pass + nt_chunk 2, no GPU-aware MPI, 59.05 s per source.
# The job measures cfg_list[ICFG_START], ..., cfg_list[ICFG_START + nodes / 4 - 1] of the setup (the complete gauge files on Orion, in order).
# The node count must be a multiple of 4; at most 400 nodes (100 cfgs, the guide's limit for simultaneous sruns).
# TIME: one t_src = 128 sources = about 2.1 h; a run saves after every t_src and a later job skips the saved ones. A job start costs about
# 35 min (read, Coulomb gauge fixing, HYP, multigrid setup). One cfg = 24 t_src = about 203.5 node-hours, so a cfg needs several jobs:
#   12 h jobs (184 nodes or more = 46 cfgs or more):  5 t_src per job  ->  5 jobs per batch of cfgs (A to E; the last one has 4 t_src left: -t 09:30:00)
#   24 h jobs (-p extended, at most 64 nodes = 16 cfgs, one running job per user): 11 t_src per job -> 3 jobs
#   a 6 h job (92-183 nodes) gets 2 t_src, a 2 h job (91 nodes or fewer) not even one: do not use them for production.
#   job A:  BOOST_DIRECTION=x ICFG_START=0 sbatch -N <4 x cfgs> 2pt_production_a04m310_unknownstream_frontier.sh
#   job B:  BOOST_DIRECTION=x ICFG_START=0 sbatch -N <4 x cfgs> --dependency=afterany:<job A id> 2pt_production_a04m310_unknownstream_frontier.sh      (and so on)
# STEP_TIME (srun's format, e.g. STEP_TIME=11:30:00) is a time limit for each cfg's run: a stuck run is killed at that time instead of keeping
# the other nodes waiting (charged) until the job limit; its saved t_src stay on disk for a later job.
# Every job runs in its own folder runs/a04m310_unknownstream_frontier_direction_x_srun_<jobid>, on copies of the python files; the folder also keeps this sbatch script
# and one log per cfg (srun_logs/).
# Only x is accepted (current_dir of the setup ends in _direction_x). Output: current_dir a04m310_final_production_3072src_unknownstream_frontier_direction_x;
# folder and file names start with a04m310_unknownstream_frontier_m<mass> (smear_tag of the setup) and carry _direction_x.
# NOT FINAL in the setup: the smearings (a09's scaled in fm). The mass is the tuned -0.0358 (2026-12-08, Frontier pion scan).
# Slurm opens the -o/-e files before this script starts: run "mkdir -p logs" in the submit directory before the first sbatch.
# PRODUCTION (2026-12-08): job script of frontier/a04m310/frontier_2pt_production_a04m310_unknownstream_direction_x: one srun per cfg, 4 nodes each. Copy of frontier/final_production_frontier/8gpu/a04m310/frontier_2pt_production_a04m310_direction_x (12-07, scratchpad only)/2pt_coulomb_boosted_sepq_3072srcs_frontier_final_32gcd_a04m310_srun.sh (md5 454a2d5a);
# changed (lines marked PRODUCTION 2026-12-08): the file names, -J, the log and run-folder names, the tools copy pt2_comm_tools_Equal_energy_perp_q.py,
# and the direction: only BOOST_DIRECTION=x (comments above updated to this folder on 2026-12-08).

--- tools: header of tools/pt2_comm_tools_pairs.py (the checked scratch version of tools/final_production_tools/pt2_comm_tools_pair.py) ---
#PAIRS (2026-12-18): renamed copy of tools/pt2_comm_tools_Equal_energy_perp_q.py (md5 830382e3). Every case is a list of (p_f, p_i) pairs (self.pairs):
#__init__ and make_run_parameters hold the pairs instead of the q lists, and the three container methods make one container per case in a loop
#(axis pair instead of q, pz). Lines marked PAIRS 2026-12-18. Nothing else changed.
#Equal_energy_perp_q (2026-12-08): renamed copy of tools/pt2_comm_tools.py (md5 8d7ff619) with the new 2pt case Equal_energy_perp_q added next to asy_non0xi:
#q_Equal_energy_perp_q_list in __init__ and make_run_parameters, pion_Equal_energy_perp_q and proton_Equal_energy_perp_q_dirac in the three container methods (lines marked Equal_energy_perp_q).
#Nothing else changed. The original file stays as it is: the running and finished jobs use it.

--- README.txt of frontier/old_production_code/8gpu/a04m310/frontier_2pt_production_a04m310_unknownstream_direction_x ---
frontier_2pt_production_a04m310_unknownstream_direction_x (written 2026-12-08): 2pt production of a04m310 unknownstream on frontier, boost direction x only.

THE CODE
    setting   the Frontier a04 setting decided 2026-12-07 = the code of job 6097266 (second pass + nt_chunk 2): 4 nodes (32 GCDs) per cfg, one srun per cfg. Mass -0.0358: tuned on the Frontier pion scan (2026-12-08; it replaced the test value -0.022); c_SW 1.03144 from the HYP plaquette (the scan gives 1.031446)
    base      frontier/final_production_frontier/8gpu/a04m310/frontier_2pt_production_a04m310_direction_x (12-07, scratchpad only)
    new       the 2pt case Equal_energy_perp_q: q = (+-1, +-1, 0), p_f = (qx, 0, pz), p_i = p_f - q = (0, -qy, pz): E_f = E_i, xi = 0, t = -q_T^2
              (lines marked Equal_energy_perp_q in the main and the setup; tools/pt2_comm_tools_Equal_energy_perp_q.py = tools/pt2_comm_tools.py + the case)
    names     ensemble, stream, cluster and direction in every output folder and file name (setup: cluster, stream, smear_tag, current_dir)
    direction the job script accepts only BOOST_DIRECTION=x; the main is the same file in the x, y and z folders
    gauge: as the base folder
Everything else (physics, solver, MPI layout, job layout) is the base's. Delta and Frontier folders of one ensemble and stream give a cfg
the same sources and differ only in the MPI layout, nt_chunk / methods, paths and job scripts: do not measure one cfg on both clusters.

RUN (from this folder)
    C=/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/.cache
    mkdir -p $C/quda_a04m310_final_32gcd
    cp -n $C/quda_a04m310_32gpu_4node_nu_post_nt_chunk_test/tunecache.tsv $C/quda_a04m310_final_32gcd/
    mkdir -p logs && BOOST_DIRECTION=x ICFG_START=0 sbatch -N $((4 * N)) 2pt_production_a04m310_unknownstream_frontier.sh      (N cfgs, 4 nodes each; see the base README for the 12 h chain)

CHECKED WITHOUT A GPU (2026-12-08)
    Built by a script with asserted replacements from the base files. Against the base: the main differs in the setup import, the tools
    import and the Equal_energy_perp_q lines; the setup in the tools import, the case lines, cluster/stream/smear_tag/current_dir; the job script in
    the names, -J, the log and run-folder names, the tools path and the direction guard. Every delta_params value equals the base's.
    CPU mock (numpy stand-ins for cupy and PyQUDA, 4^3 x 8 lattice, one spatial source): the real main writes 28 files per 2 cfgs, no NaN,
    and Equal_energy_perp_q[q, pz] = exp(-i 2pi/L q.x_src) * plain[p_f] to 3e-16 for pion and proton (q -> -q fails, as it must); the two-source run
    equals the mean of the one-source runs exactly. The Delta job scripts with stub commands: the srun line, run folder and direction guard.
NOT CHECKED: anything on a GPU; the new case has never run on a cluster.

FILES (md5, first 8 characters)
    54ddb7ff  2pt_production_a04m310_unknownstream_frontier.py
    db360783  2pt_production_a04m310_unknownstream_frontier.sh
    86169bf4  coulomb_smearing_boost_direction.py
    ff2c6a04  setup_2pt_production_a04m310_unknownstream_frontier.py
