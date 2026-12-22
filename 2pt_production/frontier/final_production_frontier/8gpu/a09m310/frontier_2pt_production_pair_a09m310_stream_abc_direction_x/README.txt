frontier_2pt_production_pair_a09m310_stream_abc_direction_x (written 2026-12-21): 2pt production with (p_f, p_i) pairs,
a09m310 streams a, b and c in ONE folder, boost direction x only, on Frontier. Built from frontier_2pt_production_pair_a09m310_stream_e_direction_x (same main, same physics).

WHAT DIFFERS FROM THE STREAM E FOLDER (2026-12-21, user: "one code to run the first 200 cfgs in folder a,b,c and then the next 200 ...")
    setup   the stream comes from the environment, STREAM=a, b or c (set by the job script for every cfg); from it: stream = stream<s> (output names),
            gauge_file_prefix = /lustre/orion/lgt132/world-shared/DATA/MILC/a09m310/gauge_<s>_coulomb/l3296f211b630m0074m037m440<s>, and the cfg
            numbering for make_sources: a cfg_first 200, cfg_step 5; b and c cfg_first 6, cfg_step 6 (Frontier listing 2026-12-21: a 200..1565 step 5,
            b 12..2406 and c 6..1998 step 6). cfg_list = every complete gauge-fixed file of the stream (size check), sorted; a cfg the gauge fixing
            held back, a partial copy and a .tmp file are not listed; a stream without a _coulomb folder has no cfgs.
    job     one list over the streams: every gauge-fixed cfg of a, then of b, then of c (all_cfgs.txt in the run folder: stream, position in that
            stream's cfg_list, cfg, file). A job takes -N cfgs from list position ICFG_START, one Flux run per node; each run gets STREAM and
            --icfg = its position in its stream's list. Flux logs flux_logs/stream<s>_icfg<i>_cfg<N>.log. The tuning cache is read with STREAM=a
            (the same for every stream).
    main    unchanged apart from the setup import.
    output  per stream, as for d and e: /lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/a09m310_final_production_pair_3072src_stream<a|b|c>_frontier_direction_x
            (cfg numbers repeat across streams, so the streams never share a folder; the stream is in every file name).

RUN (from this folder)
    mkdir -p logs && BOOST_DIRECTION=x ICFG_START=0 sbatch --time=12:00:00 -N 200 2pt_production_pair_a09m310_streamabc_frontier.sh
    then ICFG_START=200, 400, ... : 200 cfgs per job through a, then b, then c. Each job prints how many gauge-fixed cfgs each stream has; the list
    grows while gauge fixing goes on, so start a job only when the gauge fixing has finished the positions it will take (a is first).

CHECKED WITHOUT A GPU (2026-12-21, scratchpad abc/)
    Built by build_abc.py from the stream e folder, every replacement asserted; bash -n and py_compile.
    Mock of the job script (fake srun and flux, stubs with a dummy gauge and random reproducible propagators, 14^3 x 6, 2 sources per cfg) with
    gauge-fixed files a 200, 205; b 6; c 6, 12 and a .tmp file: the list was a 200, a 205, b 6, c 6, c 12 (the .tmp file not listed); a 3-node job
    from ICFG_START=1 ran a 205, b 6, c 6, each read its own stream's file and wrote 14 h5 files into its own stream folder; the sources follow
    each stream's numbering (a 205 = index 1: t_src shifted by 5, x, y, z by 3; b 6 and c 6 = index 0). Pair and mem-optimized z folders mocked.

NOT CHECKED
    anything on a GPU; the six folders on Frontier; Flux with STREAM per run; write permission of the gauge_<s>_coulomb folders (gauge fixing).

NU_POST [8, 4, 8] (2026-12-22, user)
    The main sets nu_post [8, 4, 8, 8, 8] after make_dirac (the block of the Frontier a06 mains) and logs MULTIGRID PARAMS. Frontier test
    6211900 (cfg 204, stream e, 16 sources): median solves 14.85 -> 12.69 s per source (-14.5 %), GCR iterations 14.5 -> 13.0, the same
    memory, the 11576 correlators equal to 1.4e-6 (solver precision). Output names and everything else unchanged.
    Main before: md5 e8db5d8f.

GAUGE FIXING AGAIN IN THE JOB (2026-12-22, user: for safety)
    After reading the gauge-fixed file the main runs gauge.fixingOVR once more with the gauge_fix_* values of the setup (the field starts at
    theta ~1e-12, so QUDA stops after a few hundred steps at most), then the theta check and the 2e-6 cut, then HYP. This replaces
    "instead of calling gauge.fixingOVR" of the GAUGE FIXED OFFLINE note; gauge_fix_note says so in the output.
    Before: main md5 84b6e526, setup md5 d21c20c2.

GAUGE FORMAT SWITCH (2026-12-22, user)
    gauge_format in the setup chooses the gauge-fixed file. Both kinds are in <ensemble>/gauge_<stream>_coulomb and hold the links before HYP.
        "nersc"   <name>_nersc.<cfg>: fixed with GLU on Riker, double precision, theta ~1e-15 or smaller (io.readNERSCGauge). The value now.
        "milc"    <name>.<cfg>: fixed with PyQUDA's fixingOVR on Frontier, single precision (io.readMILCGauge). As before the switch.
    The files are made by 2pt_production/riker/gauge_fixing/riker_gauge_fix_glu (GLU) and by
    2pt_production/frontier/gauge_fixing_frontier/frontier_gauge_fix (PyQUDA). The rest of the job is the same for both.
    The gauge_fixing and gauge_file attributes of every .h5 file say which one was read; the output names do not. The two fields are different
    Gribov copies: do not change gauge_format for a cfg that has saved parts, or its source times would come from two different fields.
    Before: main md5 58dbd987, setup md5 a15bb9f7.

FILES (md5, first 8 characters; in brackets the stream e file it was made from)
    a29e7e05  2pt_production_pair_a09m310_streamabc_frontier.py   (553369e4)
    ef335344  2pt_production_pair_a09m310_streamabc_frontier.sh   (8a4ab542)
    86169bf4  coulomb_smearing_boost_direction.py   (86169bf4)
    05e4b6b2  setup_2pt_production_pair_a09m310_streamabc_frontier.py   (b67d1da0)

HISTORY: README.txt of the stream e folder, frontier/final_production_frontier/8gpu/a09m310/frontier_2pt_production_pair_a09m310_stream_e_direction_x

frontier_2pt_production_pair_a09m310_stream_e_direction_x (written 2026-12-18): 2pt production with (p_f, p_i) pairs, a09m310 stream e, boost direction x only, on frontier.

THE CODE
    main      2pt_production_pair_a09m310_streame_frontier.py: the a09 production code, in the pair version
    setup     setup_2pt_production_pair_a09m310_streame_frontier.py
    job       2pt_production_pair_a09m310_streame_frontier.sh
    smearing  coulomb_smearing_boost_direction.py: byte copy of the base's
    tools     2pt_production/tools/final_production_tools/pt2_comm_tools_pair.py (md5 03b5a15b), copied into the run folder by the job script
    base      frontier/old_production_code/8gpu/a09m310/frontier_2pt_production_a09m310_stream_e_direction_y (its direction y; this folder is direction x: current_dir, the job script's direction guard and names)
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
    all at pion -t 3.15-4.25 GeV^2; the 275 momenta of pf_plain_list are unchanged. Setup before the cut: md5 aaef069b.
    asy_0xi and asy_non0xi hold both p_i = (0,0,pz) and the swapped p_f = (0,0,pz); a pair is saved once per case.

OUTPUT
    folder  /lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/a09m310_final_production_pair_3072src_streame_frontier_direction_x
    files   <particle>_<smear_tag>_direction_x_GEVP_sepq_pair_<case>_phyp_fb_tsep20_cfg<cfg>.h5, one per case and particle (14 per cfg)
    inside  one group per pair, pf_<x>_<y>_<z>_pi_<x>_<y>_<z>, with pt2_forward and pt2_backward of shape (smear_sink, smear_source, gamma_sink,
            gamma_source, [dirac_sink, dirac_source,] t_src, tsep); pf_list and pi_list give the pairs in order; the notes are file attributes
    size    about 24.2 GB per cfg (2570 pairs; 27.2 GB with the 2894 pairs before 2026-12-21) (24 t_src x tsep 20, pion + proton); the base wrote about 5.9 GB per cfg (624 entries)

RUN (from this folder)
    mkdir -p logs && BOOST_DIRECTION=x ICFG_START=0 sbatch --time=12:00:00 -N <cfgs> 2pt_production_pair_a09m310_streame_frontier.sh      (a second job with --dependency=afterany:<first job id> finishes the cfgs)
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
    still fit. Packer and storage check of this layout: tools/final_production_tools/package_2pt_production_pair.py and tools/final_production_tools/check_2pt_storage_pair.py (tested on
    the CPU mock output: the packs equal the old packer's for the old series, and the pair groups for the new ones).

GAUGE FIXED OFFLINE (2026-12-21, user)
    The main reads the Coulomb-gauge-fixed MILC file of /lustre/orion/lgt132/world-shared/DATA/MILC/<ensemble>/gauge_<stream>_coulomb instead of calling
    gauge.fixingOVR. The files are made on Frontier by 2pt_production/frontier/gauge_fixing_frontier/frontier_gauge_fix at the gauge_fix_*
    values of this setup. A cfg without a fixed file (held back by the gauge fixing) is skipped; a cfg whose
    field as read has theta > 2e-6 is skipped as before. Setup: the gauge path and gauge_fix_note. Before this change: main md5
    b6027308, setup md5 2b13a0af.

FILES (md5, first 8 characters)
    553369e4  2pt_production_pair_a09m310_streame_frontier.py
    8a4ab542  2pt_production_pair_a09m310_streame_frontier.sh
    86169bf4  coulomb_smearing_boost_direction.py
    b67d1da0  setup_2pt_production_pair_a09m310_streame_frontier.py

HISTORY: the comments of the earlier versions, moved out of the code on 2026-12-18. The line markers PRODUCTION 2026-12-08, NODE TEST,
SOLVER TEST, CACHE TEST, LEVEL TEST, NU_POST, NOCHECK, SOURCES 2026-12-08, Equal_energy_perp_q (2026-12-08) and DELTA PRODUCTION were removed
from the remaining comments; the explanations after them stay in the code.

--- main: comment block of frontier/old_production_code/8gpu/a09m310/frontier_2pt_production_a09m310_stream_e_direction_y/2pt_production_a09m310_streame_frontier.py (md5 03520fd3) ---
#Final run: 2pt (pion + proton) in the sepq kinematics with the two tuned smearings of smear_list ([4.5, 2.25, 0.8] and [1.5, 1.5, 0]) and three
#gammas. Every source smearing is inverted once and its solutions are sink smeared with every entry of smear_list, so the files hold the full
#(2 smearings x 3 gammas) = 6 x 6 matrix for the GEVP. The Delta copy of 2pt_coulomb_boosted_sepq_1024srcs_delta_streame_test.py with the setup
#sepq_2pt_setup_delta_final_streame.py; the only change in this file is the gauge-fixing check, which skips a cfg instead of stopping the job.
#
#Direction version (smear_v1_directionxyz): --boost_direction x, y or z (default z) is the lattice axis of the boost. Every place that depends on it
#is marked DIRECTION and is an "if boost_direction ==". With z this file does what the script of smear_v1_running/delta_stream_e_running does.
#Frontier copy (a09m310/frontier_2pt_production_a09m310_stream_e_direction_x) of delta/final_decision_for_production_delta/smear_v1_directionxyz/2pt_coulomb_boosted_sepq_3072srcs_delta_final_streame.py:
#the only change in this file is the setup import, sepq_2pt_setup_frontier_final_8gcd_a09m310_streame.py (the a09m310 stream-e setup: 8 GCDs [1,1,1,8], Orion directories).


#PRODUCTION (2026-12-08): main of the new production folders of a09m310 streame on frontier (the same file in the x, y and z folders). Copy of
#frontier/final_production_frontier/8gpu/a09m310/frontier_2pt_production_a09m310_stream_e_direction_x/2pt_coulomb_boosted_sepq_3072srcs_frontier_final_8gcd_a09m310_streame.py (md5 37f4e00d) with the case Equal_energy_perp_q (lines marked Equal_energy_perp_q) and the setup import.

--- setup: header of frontier/old_production_code/8gpu/a09m310/frontier_2pt_production_a09m310_stream_e_direction_y/setup_2pt_production_a09m310_streame_frontier.py (md5 a307f42a) ---
#PRODUCTION (2026-12-08): setup of frontier/a09m310/frontier_2pt_production_a09m310_stream_e_direction_y. Copy of frontier/final_production_frontier/8gpu/a09m310/frontier_2pt_production_a09m310_stream_e_direction_x/sepq_2pt_setup_frontier_final_8gcd_a09m310_streame.py (md5 f7df0642).
#Changed (marked PRODUCTION 2026-12-08 or Equal_energy_perp_q): the case Equal_energy_perp_q, cluster + stream + direction in the output names, direction y. Every physics and solver value is the base's.
#Frontier final run on a09m310 stream e, 8 GCDs per run (2pt_coulomb_boosted_sepq_3072srcs_frontier_final_8gcd_a09m310_streame.py): the setup of the Delta final run
#(delta/final_decision_for_production_delta/smear_v1/sepq_2pt_setup_delta_final.py) as it is, except the GPU grid (the 8 GCDs of one node instead of 4 A100s)
#and the directories. The parameter object keeps Delta's name, delta_params, and Delta's 800 cfg numbers (204, 210, ..., 4998).

--- job script: header of frontier/old_production_code/8gpu/a09m310/frontier_2pt_production_a09m310_stream_e_direction_y/2pt_production_a09m310_streame_frontier.sh ---
# Final run on Frontier, a09m310 stream e, direction y, many nodes at once: one cfg per node, each run the same 8-rank run as 2pt_coulomb_boosted_sepq_3072srcs_frontier_final_8gcd.sh
# (same python files, --n 1), launched through Flux inside the Slurm job instead of one srun per node: the Frontier guide does not recommend more than
# ~100 simultaneous sruns (each one talks to the shared Slurm controller) and recommends Flux for this ("Ensemble Jobs" -> "Flux in a Slurm allocation").
# The job measures cfg_list[ICFG_START], ..., cfg_list[ICFG_START + nodes - 1]; a cfg whose gauge file is missing is skipped (its node stays idle).
# One cfg takes about 18.2 h (21.3 s per source, tol 1e-10 test), longer than the 12-h limit of 184+ node jobs, so each batch of cfgs takes two jobs:
#   job A:  ICFG_START=0 sbatch <this file>                                                          (12 h: about 15 of the 24 t_src per cfg)
#   job B:  ICFG_START=0 STEP_TIME=8.5h sbatch -t 09:00:00 --dependency=afterany:<job A id> <this file>   (skips the saved t_src, finishes, merges the .h5)
# STEP_TIME is a time limit for each cfg's run: a stuck run is killed at that time instead of keeping the 199 finished nodes waiting (charged) until the
# job limit; its saved t_src stay on disk for a later job. Next batches: ICFG_START=200, 400, 600.
# Test first:  ICFG_START=0 sbatch -N 2 -t 02:00:00 <this file>      (cfgs 204, 210: Flux starts both runs, about 1-2 t_src each are saved)
# Every job runs in its own folder runs/a09m310_streame_frontier_direction_y_flux_<jobid>, on copies of the python files; the folder also keeps this sbatch script, the Flux
# submit script and one log per cfg (flux_logs/).
# Direction: the code takes the boost axis from BOOST_DIRECTION; this folder is the y production (current_dir ends in _direction_y): only y is accepted:
#     BOOST_DIRECTION=y ICFG_START=0 sbatch 2pt_production_a09m310_streame_frontier.sh
# Each direction (x, y, z) has its own folder (..._direction_x, _direction_y, _direction_z): the same main, its own current_dir, RUNDIR and direction check.
# Output: current_dir a09m310_final_production_3072src_streame_frontier_direction_y of the setup; folder and file names start with a09m310_streame_frontier (smear_tag of the setup) and carry _direction_y.
# PRODUCTION (2026-12-08): job script of frontier/a09m310/frontier_2pt_production_a09m310_stream_e_direction_y: Flux, one cfg per node. Copy of frontier/final_production_frontier/8gpu/a09m310/frontier_2pt_production_a09m310_stream_e_direction_x/2pt_coulomb_boosted_sepq_3072srcs_frontier_final_8gcd_flux.sh (md5 8e3aaf70);
# changed (lines marked PRODUCTION 2026-12-08): the file names, -J, the log and run-folder names, the tools copy pt2_comm_tools_Equal_energy_perp_q.py,
# and the direction: only BOOST_DIRECTION=y (comments above updated to this folder on 2026-12-08).

--- tools: header of tools/pt2_comm_tools_pairs.py (the checked scratch version of tools/final_production_tools/pt2_comm_tools_pair.py) ---
#PAIRS (2026-12-18): renamed copy of tools/pt2_comm_tools_Equal_energy_perp_q.py (md5 830382e3). Every case is a list of (p_f, p_i) pairs (self.pairs):
#__init__ and make_run_parameters hold the pairs instead of the q lists, and the three container methods make one container per case in a loop
#(axis pair instead of q, pz). Lines marked PAIRS 2026-12-18. Nothing else changed.
#Equal_energy_perp_q (2026-12-08): renamed copy of tools/pt2_comm_tools.py (md5 8d7ff619) with the new 2pt case Equal_energy_perp_q added next to asy_non0xi:
#q_Equal_energy_perp_q_list in __init__ and make_run_parameters, pion_Equal_energy_perp_q and proton_Equal_energy_perp_q_dirac in the three container methods (lines marked Equal_energy_perp_q).
#Nothing else changed. The original file stays as it is: the running and finished jobs use it.

--- README.txt of frontier/old_production_code/8gpu/a09m310/frontier_2pt_production_a09m310_stream_e_direction_y ---
frontier_2pt_production_a09m310_stream_e_direction_y (written 2026-12-08): 2pt production of a09m310 streame on frontier, boost direction y only.

THE CODE
    setting   the a09 Frontier x production code (a09m310/frontier_2pt_production_a09m310_stream_e_direction_x): one node (8 GCDs, grid [1, 1, 1, 8]) per cfg through Flux
    base      frontier/final_production_frontier/8gpu/a09m310/frontier_2pt_production_a09m310_stream_e_direction_x
    new       the 2pt case Equal_energy_perp_q: q = (+-1, +-1, 0), p_f = (qx, 0, pz), p_i = p_f - q = (0, -qy, pz): E_f = E_i, xi = 0, t = -q_T^2
              (lines marked Equal_energy_perp_q in the main and the setup; tools/pt2_comm_tools_Equal_energy_perp_q.py = tools/pt2_comm_tools.py + the case)
    names     ensemble, stream, cluster and direction in every output folder and file name (setup: cluster, stream, smear_tag, current_dir)
    direction the job script accepts only BOOST_DIRECTION=y; the main is the same file in the x, y and z folders
    gauge: as the base folder
Everything else (physics, solver, MPI layout, job layout) is the base's. Delta and Frontier folders of one ensemble and stream give a cfg
the same sources and differ only in the MPI layout, nt_chunk / methods, paths and job scripts: do not measure one cfg on both clusters.

RUN (from this folder)
    mkdir -p logs && BOOST_DIRECTION=y ICFG_START=0 sbatch -N <cfgs> 2pt_production_a09m310_streame_frontier.sh      (one cfg per node; 12 h jobs need 184 nodes or more, see the base README)

CHECKED WITHOUT A GPU (2026-12-08)
    Built by a script with asserted replacements from the base files. Against the base: the main differs in the setup import, the tools
    import and the Equal_energy_perp_q lines; the setup in the tools import, the case lines, cluster/stream/smear_tag/current_dir; the job script in
    the names, -J, the log and run-folder names, the tools path and the direction guard. Every delta_params value equals the base's.
    CPU mock (numpy stand-ins for cupy and PyQUDA, 4^3 x 8 lattice, one spatial source): the real main writes 28 files per 2 cfgs, no NaN,
    and Equal_energy_perp_q[q, pz] = exp(-i 2pi/L q.x_src) * plain[p_f] to 3e-16 for pion and proton (q -> -q fails, as it must); the two-source run
    equals the mean of the one-source runs exactly. The Delta job scripts with stub commands: the srun line, run folder and direction guard.
NOT CHECKED: anything on a GPU; the new case has never run on a cluster.

FILES (md5, first 8 characters)
    03520fd3  2pt_production_a09m310_streame_frontier.py
    5ee3febf  2pt_production_a09m310_streame_frontier.sh
    86169bf4  coulomb_smearing_boost_direction.py
    a307f42a  setup_2pt_production_a09m310_streame_frontier.py
