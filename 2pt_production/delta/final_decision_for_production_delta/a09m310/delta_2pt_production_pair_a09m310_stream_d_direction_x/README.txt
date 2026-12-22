delta_2pt_production_pair_a09m310_stream_d_direction_x (written 2026-12-18): 2pt production with (p_f, p_i) pairs, a09m310 stream d, boost direction x only, on delta.

THE CODE
    main      2pt_production_pair_a09m310_streamd_delta.py: the a09 production code, in the pair version
    setup     setup_2pt_production_pair_a09m310_streamd_delta.py
    job       2pt_production_pair_a09m310_streamd_delta.sh
    smearing  coulomb_smearing_boost_direction.py: byte copy of the base's
    tools     2pt_production/tools/final_production_tools/pt2_comm_tools_pair.py (md5 03b5a15b), copied into the run folder by the job script
    base      delta/old_production_code/a09m310/delta_2pt_production_a09m310_stream_d_direction_x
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
    all at pion -t 3.15-4.25 GeV^2; the 275 momenta of pf_plain_list are unchanged. Setup before the cut: md5 5f6f4784.
    asy_0xi and asy_non0xi hold both p_i = (0,0,pz) and the swapped p_f = (0,0,pz); a pair is saved once per case.

OUTPUT
    folder  /work/hdd/biqz/sliu54/2pt_production/a09m310_final_production_pair_3072src_streamd_delta_direction_x
    files   <particle>_<smear_tag>_direction_x_GEVP_sepq_pair_<case>_phyp_fb_tsep20_cfg<cfg>.h5, one per case and particle (14 per cfg)
    inside  one group per pair, pf_<x>_<y>_<z>_pi_<x>_<y>_<z>, with pt2_forward and pt2_backward of shape (smear_sink, smear_source, gamma_sink,
            gamma_source, [dirac_sink, dirac_source,] t_src, tsep); pf_list and pi_list give the pairs in order; the notes are file attributes
    size    about 24.2 GB per cfg (2570 pairs; 27.2 GB with the 2894 pairs before 2026-12-21) (24 t_src x tsep 20, pion + proton); the base wrote about 5.9 GB per cfg (624 entries)

RUN (from this folder)
    mkdir -p logs && BOOST_DIRECTION=x sbatch --time=35:00:00 --array=0-798:3 2pt_production_pair_a09m310_streamd_delta.sh      (first test: --array=0)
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
    The main reads the Coulomb-gauge-fixed MILC file of /work/hdd/biqz/MILC/<ensemble>/gauge_<stream>_coulomb instead of calling
    gauge.fixingOVR. The files are made on Frontier by 2pt_production/frontier/gauge_fixing_frontier/frontier_gauge_fix at the gauge_fix_*
    values of this setup and copied to Delta. A cfg without a fixed file (held back by the gauge fixing) is skipped; a cfg whose
    field as read has theta > 2e-6 is skipped as before. Setup: the gauge path and gauge_fix_note. Before this change: main md5
    bcbc8b72, setup md5 d0d446c5.

GAUGE FIXING AGAIN IN THE JOB (2026-12-22, user: for safety)
    After reading the gauge-fixed file the main runs gauge.fixingOVR once more with the gauge_fix_* values of the setup (the field starts at
    theta ~1e-12, so QUDA stops after a few hundred steps at most), then the theta check and the 2e-6 cut, then HYP. This replaces
    "instead of calling gauge.fixingOVR" of the GAUGE FIXED OFFLINE note; gauge_fix_note says so in the output.
    Before: main md5 af58b04f, setup md5 e6ded3ce.

GAUGE FORMAT SWITCH (2026-12-22, user)
    gauge_format in the setup chooses the gauge-fixed file. Both kinds are in <ensemble>/gauge_<stream>_coulomb and hold the links before HYP.
        "nersc"   <name>_nersc.<cfg>: fixed with GLU on Riker, double precision, theta ~1e-15 or smaller (io.readNERSCGauge). The value now.
        "milc"    <name>.<cfg>: fixed with PyQUDA's fixingOVR on Frontier, single precision (io.readMILCGauge). As before the switch.
    The files are made by 2pt_production/riker/gauge_fixing/riker_gauge_fix_glu (GLU) and by
    2pt_production/frontier/gauge_fixing_frontier/frontier_gauge_fix (PyQUDA). The rest of the job is the same for both.
    The gauge_fixing and gauge_file attributes of every .h5 file say which one was read; the output names do not. The two fields are different
    Gribov copies: do not change gauge_format for a cfg that has saved parts, or its source times would come from two different fields.
    Before: main md5 a25d8076, setup md5 049848d9.

FILES (md5, first 8 characters)
    d5a3f415  2pt_production_pair_a09m310_streamd_delta.py
    813249f5  2pt_production_pair_a09m310_streamd_delta.sh
    86169bf4  coulomb_smearing_boost_direction.py
    23da51a0  setup_2pt_production_pair_a09m310_streamd_delta.py

HISTORY: the comments of the earlier versions, moved out of the code on 2026-12-18. The line markers PRODUCTION 2026-12-08, NODE TEST,
SOLVER TEST, CACHE TEST, LEVEL TEST, NU_POST, NOCHECK, SOURCES 2026-12-08, Equal_energy_perp_q (2026-12-08) and DELTA PRODUCTION were removed
from the remaining comments; the explanations after them stay in the code.

--- main: comment block of delta/old_production_code/a09m310/delta_2pt_production_a09m310_stream_d_direction_x/2pt_production_a09m310_streamd_delta.py (md5 6699e8cd) ---
#Final run: 2pt (pion + proton) in the sepq kinematics with the two tuned smearings of smear_list ([4.5, 2.25, 0.8] and [1.5, 1.5, 0]) and three
#gammas. Every source smearing is inverted once and its solutions are sink smeared with every entry of smear_list, so the files hold the full
#(2 smearings x 3 gammas) = 6 x 6 matrix for the GEVP. The Delta copy of 2pt_coulomb_boosted_sepq_1024srcs_delta_streame_test.py with the setup
#sepq_2pt_setup_delta_final_streame.py; the only change in this file is the gauge-fixing check, which skips a cfg instead of stopping the job.
#
#Direction version (a09m310/delta_2pt_production_a09m310_stream_e_direction_x: the copy of a09m310/smear_v1_directionxyz whose only change is the
#setup import, sepq_2pt_setup_delta_final_a09m310_streame.py): --boost_direction x, y or z (default z) is the lattice axis of the boost. Every place that depends on it
#is marked DIRECTION and is an "if boost_direction ==". With z this file does what the script of smear_v1_running/delta_stream_e_running does.


#PRODUCTION (2026-12-08): main of the new production folders of a09m310 streamd on delta (the same file in the x, y and z folders). Copy of
#delta/final_decision_for_production_delta/a09m310/delta_2pt_production_a09m310_stream_e_direction_x/2pt_coulomb_boosted_sepq_3072srcs_delta_final_a09m310_streame.py (md5 93906d35) with the case Equal_energy_perp_q (lines marked Equal_energy_perp_q) and the setup import.

--- setup: header of delta/old_production_code/a09m310/delta_2pt_production_a09m310_stream_d_direction_x/setup_2pt_production_a09m310_streamd_delta.py (md5 8cce0d50) ---
#PRODUCTION (2026-12-08): setup of delta/a09m310/delta_2pt_production_a09m310_stream_d_direction_x. Copy of delta/final_decision_for_production_delta/a09m310/delta_2pt_production_a09m310_stream_e_direction_x/sepq_2pt_setup_delta_final_a09m310_streame.py (md5 0278408b).
#Changed (marked PRODUCTION 2026-12-08 or Equal_energy_perp_q): the case Equal_energy_perp_q, cluster + stream + direction in the output names, stream d (gauge files), direction x. Every physics and solver value is the base's.
#Delta final run on a09m310 stream d, direction x: 800 cfgs (204, 210, ..., 4998) with the 24t x 4x x 4y x 8z = 3072 sources per cfg, the two smearings chosen by the
#smearing tuning (runs 1-4, smear _tuning/), each with its own boost (see smear_list), and three gammas (G5, G5G4, G3G5): the 2 x 3 = 6 interpolators
#of the GEVP. Source and sink smearings run over both entries of smear_list, so the files hold the full 6 x 6 matrix.
#Based on sepq_2pt_setup_delta_classused_streame_test_200cfg.py: differs in the source grid, the smearings, the gauge-fixing steps and the output folder.

--- job script: header of delta/old_production_code/a09m310/delta_2pt_production_a09m310_stream_d_direction_x/2pt_production_a09m310_streamd_delta.sh ---
# Final run: 800 stream-d cfgs (204, 210, ..., 4998) with the 24t x 4x x 4y x 8z = 3072 sources per cfg, the two tuned smearings [4.5, 2.25, 0.8]
# and [1.5, 1.5, 0] at source and sink (the full 2 x 2 smearing matrix) and three gammas: the 6 x 6 GEVP matrix. 2pt (pion + proton), sepq kinematics,
# Coulomb-gauge boosted smearing, 4 A100-40GB GPUs on one Delta gpuA100x4 node, grid [1,1,1,4].
# Array task i measures cfg_list[i], cfg_list[i+1], cfg_list[i+2] (--n 3): 267 tasks for the 800 cfgs, the last one has 2 cfgs.
# Direction: the code takes the boost axis from BOOST_DIRECTION; this folder is the x production (current_dir ends in _direction_x): only x is accepted:
#     BOOST_DIRECTION=x sbatch 2pt_production_a09m310_streamd_delta.sh        first test, one task:  BOOST_DIRECTION=x sbatch --array=0 ...
# Each direction (x, y, z) has its own folder (..._direction_x, _direction_y, _direction_z): the same main, its own current_dir, RUNDIR and direction check.
# Output: current_dir a09m310_final_production_3072src_streamd_delta_direction_x of the setup; folder and file names start with a09m310_streamd_delta (smear_tag of the setup) and carry _direction_x.
# Time (from the tuning and stream-e test timings): about 13 s per source (2 x 3.8 s inversions, 4 x (0.17 s sink smearing + 1.06 s contraction),
# 0.6 s phases), so about 11.4 h per cfg and 34 h per task. Output about 5.6 GB per cfg (0.23 GB per t_src), about 4.5 TB for the 800 cfgs.
# Every task runs in its own folder testruns/a09m310_streamd_delta_direction_x_<jobid>_<task>, on copies of the python files; the folder also keeps this sbatch script.
# A task killed at the time limit can be resubmitted (sbatch --array=<task> ...): the per-t_src parts already on disk are skipped.
# Slurm opens the -o/-e files before this script starts: run "mkdir -p logs" in the submit directory before the first sbatch.
# PRODUCTION (2026-12-08): job script of delta/a09m310/delta_2pt_production_a09m310_stream_d_direction_x: job array, 3 cfgs per task on one gpuA100x4 node. Copy of delta/final_decision_for_production_delta/a09m310/delta_2pt_production_a09m310_stream_e_direction_x/2pt_coulomb_boosted_sepq_3072srcs_delta_final.sh (md5 678ebda9);
# changed (lines marked PRODUCTION 2026-12-08): the file names, -J, the log and run-folder names, the tools copy pt2_comm_tools_Equal_energy_perp_q.py,
# and the direction: only BOOST_DIRECTION=x (comments above updated to this folder on 2026-12-08).

--- tools: header of tools/pt2_comm_tools_pairs.py (the checked scratch version of tools/final_production_tools/pt2_comm_tools_pair.py) ---
#PAIRS (2026-12-18): renamed copy of tools/pt2_comm_tools_Equal_energy_perp_q.py (md5 830382e3). Every case is a list of (p_f, p_i) pairs (self.pairs):
#__init__ and make_run_parameters hold the pairs instead of the q lists, and the three container methods make one container per case in a loop
#(axis pair instead of q, pz). Lines marked PAIRS 2026-12-18. Nothing else changed.
#Equal_energy_perp_q (2026-12-08): renamed copy of tools/pt2_comm_tools.py (md5 8d7ff619) with the new 2pt case Equal_energy_perp_q added next to asy_non0xi:
#q_Equal_energy_perp_q_list in __init__ and make_run_parameters, pion_Equal_energy_perp_q and proton_Equal_energy_perp_q_dirac in the three container methods (lines marked Equal_energy_perp_q).
#Nothing else changed. The original file stays as it is: the running and finished jobs use it.

--- README.txt of delta/old_production_code/a09m310/delta_2pt_production_a09m310_stream_d_direction_x ---
delta_2pt_production_a09m310_stream_d_direction_x (written 2026-12-08): 2pt production of a09m310 streamd on delta, boost direction x only.

THE CODE
    setting   the a09 Delta production code (a09m310/delta_2pt_production_a09m310_stream_e_direction_x): 1 gpuA100x4 node per task, grid [1, 1, 1, 4], 3 cfgs per array task
    base      delta/final_decision_for_production_delta/a09m310/delta_2pt_production_a09m310_stream_e_direction_x
    new       the 2pt case Equal_energy_perp_q: q = (+-1, +-1, 0), p_f = (qx, 0, pz), p_i = p_f - q = (0, -qy, pz): E_f = E_i, xi = 0, t = -q_T^2
              (lines marked Equal_energy_perp_q in the main and the setup; tools/pt2_comm_tools_Equal_energy_perp_q.py = tools/pt2_comm_tools.py + the case)
    names     ensemble, stream, cluster and direction in every output folder and file name (setup: cluster, stream, smear_tag, current_dir)
    direction the job script accepts only BOOST_DIRECTION=x; the main is the same file in the x, y and z folders
    gauge: /work/hdd/biqz/MILC/l3296f211b630m0074m037m440d (Delta had 200 stream-d files on 2026-12-08; which ones decides the array range)
Everything else (physics, solver, MPI layout, job layout) is the base's. Delta and Frontier folders of one ensemble and stream give a cfg
the same sources and differ only in the MPI layout, nt_chunk / methods, paths and job scripts: do not measure one cfg on both clusters.

RUN (from this folder)
    mkdir -p logs && BOOST_DIRECTION=x sbatch --array=<first>-<last>:3 2pt_production_a09m310_streamd_delta.sh      (task i measures cfg_list[i], [i+1], [i+2] of the fixed 800-cfg list 204 .. 4998)
    the script header still has the base's --array=0-798:3: always give --array on the command line

CHECKED WITHOUT A GPU (2026-12-08)
    Built by a script with asserted replacements from the base files. Against the base: the main differs in the setup import, the tools
    import and the Equal_energy_perp_q lines; the setup in the tools import, the case lines, cluster/stream/smear_tag/current_dir and the stream-d gauge and cfg list; the job script in
    the names, -J, the log and run-folder names, the tools path and the direction guard. Every delta_params value equals the base's.
    CPU mock (numpy stand-ins for cupy and PyQUDA, 4^3 x 8 lattice, one spatial source): the real main writes 28 files per 2 cfgs, no NaN,
    and Equal_energy_perp_q[q, pz] = exp(-i 2pi/L q.x_src) * plain[p_f] to 3e-16 for pion and proton (q -> -q fails, as it must); the two-source run
    equals the mean of the one-source runs exactly. The Delta job scripts with stub commands: the srun line, run folder and direction guard.
NOT CHECKED: anything on a GPU; the new case has never run on a cluster.

FILES (md5, first 8 characters)
    6699e8cd  2pt_production_a09m310_streamd_delta.py
    459a701c  2pt_production_a09m310_streamd_delta.sh
    86169bf4  coulomb_smearing_boost_direction.py
    8cce0d50  setup_2pt_production_a09m310_streamd_delta.py
