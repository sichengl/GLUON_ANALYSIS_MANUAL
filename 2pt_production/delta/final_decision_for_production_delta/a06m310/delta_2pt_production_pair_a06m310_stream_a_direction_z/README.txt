delta_2pt_production_pair_a06m310_stream_a_direction_z (written 2026-12-18): 2pt production with (p_f, p_i) pairs, a06m310 stream a, boost direction z only, on delta.

THE CODE
    main      2pt_production_pair_a06m310_streama_delta.py: the Delta a06 production code (make_dirac_nocheck, nu_post [8, 4, 8], second multigrid setup pass, host parking, cache switch), in the pair version
    setup     setup_2pt_production_pair_a06m310_streama_delta.py
    job       2pt_production_pair_a06m310_streama_delta.sh
    smearing  coulomb_smearing_boost_direction_tchunk.py: byte copy of the base's
    tools     2pt_production/tools/final_production_tools/pt2_comm_tools_pair.py (md5 03b5a15b), copied into the run folder by the job script
    base      delta/old_production_code/a06m310/delta_2pt_production_a06m310_stream_a_direction_z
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
    all at pion -t 3.15-4.25 GeV^2; the 275 momenta of pf_plain_list are unchanged. Setup before the cut: md5 9e94e9e9.
    asy_0xi and asy_non0xi hold both p_i = (0,0,pz) and the swapped p_f = (0,0,pz); a pair is saved once per case.

OUTPUT
    folder  /work/hdd/biqz/sliu54/2pt_production/a06m310_final_production_pair_972src_streama_delta_direction_z
    files   <particle>_<smear_tag>_direction_z_GEVP_sepq_pair_<case>_phyp_fb_tsep30_cfg<cfg>.h5, one per case and particle (14 per cfg)
    inside  one group per pair, pf_<x>_<y>_<z>_pi_<x>_<y>_<z>, with pt2_forward and pt2_backward of shape (smear_sink, smear_source, gamma_sink,
            gamma_source, [dirac_sink, dirac_source,] t_src, tsep); pf_list and pi_list give the pairs in order; the notes are file attributes
    size    about 54.3 GB per cfg (2570 pairs; 61.2 GB with the 2894 pairs before 2026-12-21) (36 t_src x tsep 30, pion + proton); the base wrote about 13.2 GB per cfg (624 entries)

RUN (from this folder)
    mkdir -p logs && BOOST_DIRECTION=z sbatch --time=12:00:00 --array=<first>-<last> 2pt_production_pair_a06m310_streama_delta.sh      (first test: --array=0)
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
    The main reads the Coulomb-gauge-fixed MILC file of /work/hdd/biqz/MILC/<ensemble>/gauge_<stream>_coulomb instead of calling
    gauge.fixingOVR. The files are made on Frontier by 2pt_production/frontier/gauge_fixing_frontier/frontier_gauge_fix at the gauge_fix_*
    values of this setup and copied to Delta. A cfg without a fixed file (held back by the gauge fixing) is skipped; a cfg whose
    field as read has theta > 2e-6 is skipped as before. Setup: the gauge path and gauge_fix_note. Before this change: main md5
    d12e7534, setup md5 eff91e35.

GAUGE FIXING AGAIN IN THE JOB (2026-12-22, user: for safety)
    After reading the gauge-fixed file the main runs gauge.fixingOVR once more with the gauge_fix_* values of the setup (the field starts at
    theta ~1e-12, so QUDA stops after a few hundred steps at most), then the theta check and the 2e-6 cut, then HYP. This replaces
    "instead of calling gauge.fixingOVR" of the GAUGE FIXED OFFLINE note; gauge_fix_note says so in the output.
    Before: main md5 fb945fea, setup md5 0f4064b4.

GAUGE FORMAT SWITCH (2026-12-22, user)
    gauge_format in the setup chooses the gauge-fixed file. Both kinds are in <ensemble>/gauge_<stream>_coulomb and hold the links before HYP.
        "nersc"   <name>_nersc.<cfg>: fixed with GLU on Riker, double precision, theta ~1e-15 or smaller (io.readNERSCGauge). The value now.
        "milc"    <name>.<cfg>: fixed with PyQUDA's fixingOVR on Frontier, single precision (io.readMILCGauge). As before the switch.
    The files are made by 2pt_production/riker/gauge_fixing/riker_gauge_fix_glu (GLU) and by
    2pt_production/frontier/gauge_fixing_frontier/frontier_gauge_fix (PyQUDA). The rest of the job is the same for both.
    The gauge_fixing and gauge_file attributes of every .h5 file say which one was read; the output names do not. The two fields are different
    Gribov copies: do not change gauge_format for a cfg that has saved parts, or its source times would come from two different fields.
    Before: main md5 e9ba8f83, setup md5 3d165bee.

FILES (md5, first 8 characters)
    f787f1bb  2pt_production_pair_a06m310_streama_delta.py
    ba3eb3d7  2pt_production_pair_a06m310_streama_delta.sh
    a3b0880b  coulomb_smearing_boost_direction_tchunk.py
    425478d1  setup_2pt_production_pair_a06m310_streama_delta.py

HISTORY: the comments of the earlier versions, moved out of the code on 2026-12-18. The line markers PRODUCTION 2026-12-08, NODE TEST,
SOLVER TEST, CACHE TEST, LEVEL TEST, NU_POST, NOCHECK, SOURCES 2026-12-08, Equal_energy_perp_q (2026-12-08) and DELTA PRODUCTION were removed
from the remaining comments; the explanations after them stay in the code.

--- main: comment block of delta/old_production_code/a06m310/delta_2pt_production_a06m310_stream_a_direction_z/2pt_production_a06m310_streama_delta.py (md5 7afe8253) ---
#NODE TEST (hostpark) copy of a09m310/delta_2pt_production_a09m310_stream_e_direction_x/2pt_coulomb_boosted_sepq_3072srcs_delta_final_a09m310_streame.py
#(md5 93906d35) for the a06m310 / a04m310 node tests: lean, plus every solved propagator waits in host memory until its sink smearing, which then works in place on a GPU copy.
#Every changed line is marked NODE TEST; the physics (smearings, gammas, momenta, contractions, files) is the production's.
#NOCHECK (2026-11-29): the Dirac operator comes from make_dirac_nocheck, without QUDA's multigrid self-test (it aborted a06 cfg 1026); marked NOCHECK.
#SOLVER TEST (2026-12-03), method_2_second_setup_pass: renamed copy of a06m310/2node_gpuA100x4/method_3_hostpark/2pt_coulomb_boosted_sepq_delta_a06m310_streama_hostpark.py
#(md5 11a98a3b) for the multigrid setup test (../README.txt). As method_1_reference, plus ONE change of what is computed: the gauge field is loaded
#a second time, which makes QUDA run a second pass of the multigrid setup (see LOAD GAUGE). Every changed line is marked SOLVER TEST.
#COMBINED TEST (2026-12-05): renamed copy of ../multigrid_setup_test_2node_gpuA100x4/method_2_second_setup_pass/2pt_coulomb_boosted_sepq_delta_a06m310_streama_hostpark_second_setup_pass.py
#(md5 bc6d6981, job 24901487) with the CACHE TEST lines of ../cache_switch_test_2node_gpuA100x4/2pt_coulomb_boosted_sepq_delta_a06m310_streama_hostpark_cache_switch.py
#(md5 156709b4, job 24979198) added unchanged: the second multigrid setup pass AND the cache switch, together for the first time. Nothing that
#is computed changes with the cache switch, so the output should equal 24901487's bit for bit. Changed: the setup import, these lines, CACHE TEST lines.
#PRODUCTION (2026-12-08): renamed copy of a06m310/second_pass_cache_switch_test_2node_gpuA100x4/
#2pt_coulomb_boosted_sepq_delta_a06m310_streama_hostpark_second_pass_cache_switch.py (md5 e02653d5, job 25015660), the setting decided for the
#Delta a06 production: second pass of the multigrid setup + cache switch, no nu_post. The only changed line is the setup import; the timer and
#memory log lines of the tests stay as they ran.
#NU_POST (2026-12-08, user: "let's use nu_post for the delta a06 production too"): the six lines of job 25038828 after make_dirac_nocheck and
#the MULTIGRID PARAMS log line, copied unchanged from a06m310/techniques_together_test_2node_gpuA100x4/method_1_cache_switch_nu_post/
#2pt_coulomb_boosted_sepq_delta_a06m310_streama_hostpark_second_pass_cache_switch_nu_post_8_4_8.py (md5 37bbfbb7): 4 smoothing sweeps on the
#middle multigrid level instead of 8 (the Frontier a06 production has the same lines). Marked NU_POST. The setting is now that of job 25038828:
#second multigrid setup pass + cache switch + nu_post [8, 4, 8] (31.61 s per source; 2pt = 25015660's within solver precision, 4.0e-8).
#
#Final run: 2pt (pion + proton) in the sepq kinematics with the two tuned smearings of smear_list ([4.5, 2.25, 0.8] and [1.5, 1.5, 0]) and three
#gammas. Every source smearing is inverted once and its solutions are sink smeared with every entry of smear_list, so the files hold the full
#(2 smearings x 3 gammas) = 6 x 6 matrix for the GEVP. The Delta copy of 2pt_coulomb_boosted_sepq_1024srcs_delta_streame_test.py with the setup
#sepq_2pt_setup_delta_final_streame.py; the only change in this file is the gauge-fixing check, which skips a cfg instead of stopping the job.
#
#Direction version (a09m310/delta_2pt_production_a09m310_stream_e_direction_x: the copy of a09m310/smear_v1_directionxyz whose only change is the
#setup import, sepq_2pt_setup_delta_final_a09m310_streame.py): --boost_direction x, y or z (default z) is the lattice axis of the boost. Every place that depends on it
#is marked DIRECTION and is an "if boost_direction ==". With z this file does what the script of smear_v1_running/delta_stream_e_running does.


#PRODUCTION (2026-12-08): main of the new production folders of a06m310 streama on delta (the same file in the x, y and z folders). Copy of
#delta/final_decision_for_production_delta/a06m310/delta_2pt_production_a06m310_stream_a_direction_x/2pt_coulomb_boosted_sepq_3072srcs_delta_final_a06m310_streama.py (md5 ed1dbda5) with the case Equal_energy_perp_q (lines marked Equal_energy_perp_q) and the setup import.

--- setup: header of delta/old_production_code/a06m310/delta_2pt_production_a06m310_stream_a_direction_z/setup_2pt_production_a06m310_streama_delta.py (md5 1d1f5e1f) ---
#PRODUCTION (2026-12-08): setup of delta/a06m310/delta_2pt_production_a06m310_stream_a_direction_z. Copy of delta/final_decision_for_production_delta/a06m310/delta_2pt_production_a06m310_stream_a_direction_x/sepq_2pt_setup_delta_final_a06m310_streama.py (md5 e94493fe).
#Changed (marked PRODUCTION 2026-12-08 or Equal_energy_perp_q): the case Equal_energy_perp_q, cluster + stream + direction in the output names, direction z. Every physics and solver value is the base's.
#SOURCES (2026-12-08, decided): 36 t_src x 3 x x 3 y x 3 z = 972 sources per cfg and direction (t step 4, x/y/z step 16) instead of
#24 x 4 x 4 x 8 = 3072; the output folder says 972src. Lines marked SOURCES. Delta and Frontier keep the same sources for a cfg.
#NODE TEST setup for a06m310 (l48144f211b672m0048m024m286a, 48^3 x 144) on 2 Delta gpuA100x4 node(s), 8 GPUs along t (18 time slices each), folder a06m310/delta_2pt_production_a06m310_stream_a_direction_z.
#PRODUCTION (2026-12-08): renamed copy of a06m310/second_pass_cache_switch_test_2node_gpuA100x4/
#sepq_2pt_setup_delta_a06m310_streama_second_pass_cache_switch_test.py (md5 1e4c2d0b, job 25015660), the setting decided for the Delta a06
#production. Changed (marked PRODUCTION): the sources (3072 per cfg instead of 24, the layout of the Frontier a06 production), the output names,
#the output folder and the tuning cache. Every other value is that of job 25015660: grid, mass, c_SW, multigrid blocks, mrhs 1, tolerance 1e-8,
#gauge fixing 80000 steps, nt_chunk 1, smearings, tsep_max 30, cfgs (the complete gauge files with number >= 1002).
#NU_POST (2026-12-08): the main now also sets nu_post [8, 4, 8] (job 25038828, whose setup has the same values as 25015660's); nothing in this file changed.
#COMBINED TEST (2026-12-05): copy of ../multigrid_setup_test_2node_gpuA100x4/method_2_second_setup_pass/sepq_2pt_setup_delta_a06m310_streama_multigrid_setup_test.py
#(md5 83386156, job 24901487); changed (marked COMBINED TEST): smear_tag, current_dir and quda_resource_path. Every delta_params value is 24901487's.
#SOLVER TEST (2026-12-03): renamed copy of a06m310/2node_gpuA100x4/method_3_hostpark/sepq_2pt_setup_delta_a06m310_streama.py (md5 5d22a9e3) for the
#multigrid setup test (../README.txt). Changed (marked SOLVER TEST): gauge fixing 80000 steps, the test and method name in the output names, the output
#folder and the tuning cache. Lattice, cfgs, the 24 sources, smearings, solver values and multigrid blocks are those of the validated test (job 24807018).
#Copy of a09m310/delta_2pt_production_a09m310_stream_e_direction_x/sepq_2pt_setup_delta_final_a09m310_streame.py (md5 fd51fd80): the same 2pt
#(pion + proton, sepq kinematics, two smearings, three gammas, 99 sink momenta); every changed value is marked NODE TEST. Choices still to be
#confirmed for the production: the smearing widths (a09's in fm, scale 1.5 = a09/a06 (0.0871/0.0582)), tsep_max (a09's 20 in fm), the source grid
#(this test: 24 sources per cfg; production: 3072 on a09's spacing in fm) and, for a04, the mass and c_SW.

--- job script: header of delta/old_production_code/a06m310/delta_2pt_production_a06m310_stream_a_direction_z/2pt_production_a06m310_streama_delta.sh ---
# PRODUCTION (2026-12-08): the Delta 2pt production of a06m310 (l48144f211b672m0048m024m286a, 48^3 x 144) stream a, direction z, with the
# setting decided 2026-12-08: the code of job 25038828 (a06m310/techniques_together_test_2node_gpuA100x4/method_1_cache_switch_nu_post: second
# multigrid setup pass + cache switch + nu_post [8, 4, 8]; until the NU_POST change of 2026-12-08 the code of job 25015660, the same without
# nu_post). Its job script differs from 25015660's only in names and a QUDA profile variable of the test. Renamed copy of that folder's 2pt_delta_a06m310_second_pass_cache_switch_test.sh (md5 d9408e29); changed (marked
# PRODUCTION): --time, -J, the log, file and run-folder names, these comments, and the array lines (one cfg per array task). Nodes, ranks, CPU
# binding, QUDA variables and the srun line (--kill-on-bad-exit=1, --n 1) are those of 25015660.
# 2 gpuA100x4 nodes per cfg, 4 ranks per node, grid [1, 1, 1, 8] (18 local time slices), hostpark code, mrhs 1, nt_chunk 1, 972 sources per cfg (36 t_src x 3 x 3 x 3; SOURCES 2026-12-08).
# Array task i measures cfg_list[i] of the setup = the i-th complete gauge file l48144f211b672m0048m024m286a.<N> with N >= 1002, in order:
#     mkdir -p logs && BOOST_DIRECTION=z sbatch --array=0-9 2pt_production_a06m310_streama_delta.sh
#     one task alone: sbatch --array=3 ...      at most K tasks (2 K nodes) at a time: --array=0-99%K
# TIME (job 25038828: 31.61 s per source; SOURCES 2026-12-08: 972 per cfg): one t_src = 27 sources = about 14 min; one cfg = 36 t_src = about 8.5 h,
# plus about 25 min at the start (read, Coulomb gauge fixing ~19 min, HYP, two multigrid setup passes) and a few minutes of saves = about 9.0 h
# = about 72 GPU hours (2 nodes x 4 GPUs). --time 12 h leaves ~33 %.
# A task stopped at the time limit continues from its saved t_src when its index is submitted again (sbatch --array=<i> ...).
# Output: current_dir a06m310_final_production_972src_streama_delta_direction_z of the setup (/work/hdd); folder and file names start with a06m310_streama_delta
# (smear_tag of the setup) and carry _direction_z.
# Every task runs in its own folder testruns/a06m310_streama_delta_direction_z_<jobid>_<task>, on copies of the python files; the folder also keeps this sbatch script.
# Slurm opens the -o/-e files before this script starts: run "mkdir -p logs" in the submit directory before the first sbatch.
# PRODUCTION (2026-12-08): job script of delta/a06m310/delta_2pt_production_a06m310_stream_a_direction_z: job array, one cfg per task on 2 gpuA100x4 nodes. Copy of delta/final_decision_for_production_delta/a06m310/delta_2pt_production_a06m310_stream_a_direction_x/2pt_coulomb_boosted_sepq_3072srcs_delta_final_a06m310_streama.sh (md5 335c350d);
# changed (lines marked PRODUCTION 2026-12-08): the file names, -J, the log and run-folder names, the tools copy pt2_comm_tools_Equal_energy_perp_q.py,
# and the direction: only BOOST_DIRECTION=z (comments above updated to this folder on 2026-12-08).

--- tools: header of tools/pt2_comm_tools_pairs.py (the checked scratch version of tools/final_production_tools/pt2_comm_tools_pair.py) ---
#PAIRS (2026-12-18): renamed copy of tools/pt2_comm_tools_Equal_energy_perp_q.py (md5 830382e3). Every case is a list of (p_f, p_i) pairs (self.pairs):
#__init__ and make_run_parameters hold the pairs instead of the q lists, and the three container methods make one container per case in a loop
#(axis pair instead of q, pz). Lines marked PAIRS 2026-12-18. Nothing else changed.
#Equal_energy_perp_q (2026-12-08): renamed copy of tools/pt2_comm_tools.py (md5 8d7ff619) with the new 2pt case Equal_energy_perp_q added next to asy_non0xi:
#q_Equal_energy_perp_q_list in __init__ and make_run_parameters, pion_Equal_energy_perp_q and proton_Equal_energy_perp_q_dirac in the three container methods (lines marked Equal_energy_perp_q).
#Nothing else changed. The original file stays as it is: the running and finished jobs use it.

--- README.txt of delta/old_production_code/a06m310/delta_2pt_production_a06m310_stream_a_direction_z ---
delta_2pt_production_a06m310_stream_a_direction_z (written 2026-12-08): 2pt production of a06m310 streama on delta, boost direction z only.

THE CODE
    setting   the Delta a06 setting decided 2026-12-08 = the code of job 25038828 (second multigrid setup pass + cache switch + nu_post [8, 4, 8]; NU_POST change of 2026-12-08, before: job 25015660 without nu_post): 2 gpuA100x4 nodes per cfg, grid [1, 1, 1, 8], hostpark, mrhs 1, nt_chunk 1, one cfg per array task
    base      delta/final_decision_for_production_delta/a06m310/delta_2pt_production_a06m310_stream_a_direction_x
    new       the 2pt case Equal_energy_perp_q: q = (+-1, +-1, 0), p_f = (qx, 0, pz), p_i = p_f - q = (0, -qy, pz): E_f = E_i, xi = 0, t = -q_T^2
              (lines marked Equal_energy_perp_q in the main and the setup; tools/pt2_comm_tools_Equal_energy_perp_q.py = tools/pt2_comm_tools.py + the case)
    names     ensemble, stream, cluster and direction in every output folder and file name (setup: cluster, stream, smear_tag, current_dir)
    sources   36 t_src x 3 x x 3 y x 3 z = 972 per cfg and direction (decided 2026-12-08; was 24 x 4 x 4 x 8 = 3072), the same on Delta and Frontier
    direction the job script accepts only BOOST_DIRECTION=z; the main is the same file in the x, y and z folders
    gauge: as the base folder
Everything else (physics, solver, MPI layout, job layout) is the base's. Delta and Frontier folders of one ensemble and stream give a cfg
the same sources and differ only in the MPI layout, nt_chunk / methods, paths and job scripts: do not measure one cfg on both clusters.

RUN (from this folder)
    mkdir -p /u/sliu54/QUDA_resources/.cache/quda_a06m310_final_8gpu_2node_gpuA100x4
    cp -n /u/sliu54/QUDA_resources/.cache/quda_a06m310_8gpu_2node_gpuA100x4_techniques_together_test_method_1_cache_switch_nu_post/tunecache.tsv /u/sliu54/QUDA_resources/.cache/quda_a06m310_final_8gpu_2node_gpuA100x4/
    mkdir -p logs && BOOST_DIRECTION=z sbatch --array=<first>-<last> 2pt_production_a06m310_streama_delta.sh      (task i measures cfg_list[i]: the complete gauge files >= 1002, in order)

CHECKED WITHOUT A GPU (2026-12-08)
    Built by a script with asserted replacements from the base files. Against the base: the main differs in the setup import, the tools
    import and the Equal_energy_perp_q lines; the setup in the tools import, the case lines, cluster/stream/smear_tag/current_dir; the job script in
    the names, -J, the log and run-folder names, the tools path and the direction guard. Every delta_params value equals the base's.
    CPU mock (numpy stand-ins for cupy and PyQUDA, 4^3 x 8 lattice, one spatial source): the real main writes 28 files per 2 cfgs, no NaN,
    and Equal_energy_perp_q[q, pz] = exp(-i 2pi/L q.x_src) * plain[p_f] to 3e-16 for pion and proton (q -> -q fails, as it must); the two-source run
    equals the mean of the one-source runs exactly. The Delta job scripts with stub commands: the srun line, run folder and direction guard.
    NU_POST (2026-12-08): the main = the 2026-12-08 main + the six nu_post lines and the MULTIGRID PARAMS line of job 25038828, code unchanged
    (only the marker); the job script and setup changed in comments only. CPU mock of the new main: runs, logs nu_post [8, 4, 8, 8, 8].
    On a GPU (job 25038828, cfg 1002, 24 sources): 864 solves 0 bad, 2pt vs 24901487 4.02e-8 (rel 1.3e-6), 31.61 s per source.
NOT CHECKED: anything on a GPU with this file; the new case has never run on a cluster; nu_post on Delta only on cfg 1002.

FILES (md5, first 8 characters)
    7afe8253  2pt_production_a06m310_streama_delta.py
    a6194f1a  2pt_production_a06m310_streama_delta.sh
    a3b0880b  coulomb_smearing_boost_direction_tchunk.py
    1d1f5e1f  setup_2pt_production_a06m310_streama_delta.py
