delta_2pt_production_pair_mem_optimized_a06m310_stream_a_direction_x (written 2026-12-21): memory-optimized 2pt production with (p_f, p_i) pairs, a06m310, boost direction x only, on delta.

THE CODE
    main      2pt_production_pair_mem_optimized_a06m310_streama_delta.py: the base main with the memory changes below (every changed line is marked MEMORY or SPEED)
    setup     setup_2pt_production_pair_a06m310_streama_delta.py: byte copy of the base's (the same parameters, output folder and tuning cache)
    job       2pt_production_pair_mem_optimized_a06m310_streama_delta.sh: the base's job script with new names only (-J, log names, run folder, SCRIPT, SUBMIT and the comment lines)
    smearing  coulomb_smearing_boost_direction_tchunk.py: byte copy of the base's
    tools     2pt_production/tools/pt2_comm_tools_pair.py (md5 03b5a15b), unchanged, copied into the run folder by the job script
    base      delta/final_decision_for_production_delta/a06m310/delta_2pt_production_pair_a06m310_stream_a_direction_x (main md5 2f9926c8)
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
                 Main before this change: md5 50e1c70e (this version of the z mains, with the setup import changed, is what the GPU tests Delta 25542918-20 and Frontier 6211639 run).
              5. (2026-12-21, user) no fb_dic: each forward or backward part is saved straight from corr_slab[..., t_index] (the same .npy
                 bytes), and the merge takes the dataset shape from corr_dic. Saves host memory of rank 0: fb_dic held both directions of
                 every case, 1.70 GB here (tsep 30, 2894 pairs). GPU memory unchanged.
              6. (2026-12-21, user) the gamma factors of every interpolator are made once, after the DIRECTION line that makes G2G5:
                 sink_factors = (C Gamma, G5 Gamma) and source_factors = (Gamma_bar G5, -Gamma_bar C); the sink and source loops read them
                 (for i_gamma_sink, (CG_sink, G5G_sink) ...; for i_gamma_source, (GbarG5, CG_source) ...). Bitwise unchanged.
                 Main before changes 5 and 6: md5 5e313422.
    unchanged physics, solver, sources, smearings, gammas, tsep, MPI and job layout, output folder, file names and file contents (to rounding)

GPU MEMORY THAT DEPENDS ON THE MOMENTA (delta, 8 GPUs, 18 local time slices = 1.99 M sites per GPU, nt_chunk 1, 275 momenta, 2894 pairs)
                                                              base        this code
    sink phases, during the solves and contractions           8.76 GB     0.35 GB   (base: 275 x 16 B per site; this: 11 x 16 B per site + two 1-d tables)
    second copy while the base made them (.conj())            8.76 GB    -
    one time chunk of the phases, copied by the einsum         0.49 GB    -        (likely; this: the phase_x chunk, 0.019 GB)
    open spins copied for every pair (pion + proton)           0.23 GB    -
    containers corr_dic (unchanged)                           0.51 GB     0.51 GB   (17 x 36 x pairs x Lt_local x 16 B)
    The phase tables grow with the number of values per axis, not with the number of momenta: 9 x 9 x 15 momenta would take
    0.48 GB here. What still grows with more pairs is corr_dic (and the host-side files): about 0.18 GB per 1000 pairs per GPU.

OUTPUT
    the base's: current_dir of the setup, the same file names. A cfg whose .h5 files the base already wrote is skipped (and the reverse);
    do not run the base and this code on the same cfg at the same time.

RUN (from this folder)
    mkdir -p logs && BOOST_DIRECTION=x sbatch --time=12:00:00 --array=<first>-<last> 2pt_production_pair_mem_optimized_a06m310_streama_delta.sh      (first test: --array=0)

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
    ed79223e  2pt_production_pair_mem_optimized_a06m310_streama_delta.py
    b0720df6  2pt_production_pair_mem_optimized_a06m310_streama_delta.sh
    a3b0880b  coulomb_smearing_boost_direction_tchunk.py
    be5a2318  setup_2pt_production_pair_a06m310_streama_delta.py

HISTORY: README.txt of the base folder, delta/final_decision_for_production_delta/a06m310/delta_2pt_production_pair_a06m310_stream_a_direction_x

delta_2pt_production_pair_a06m310_stream_a_direction_x (written 2026-12-18): 2pt production with (p_f, p_i) pairs, a06m310 stream a, boost direction x only, on delta.

THE CODE
    main      2pt_production_pair_a06m310_streama_delta.py: the Delta a06 production code (make_dirac_nocheck, nu_post [8, 4, 8], second multigrid setup pass, host parking, cache switch), in the pair version
    setup     setup_2pt_production_pair_a06m310_streama_delta.py
    job       2pt_production_pair_a06m310_streama_delta.sh
    smearing  coulomb_smearing_boost_direction_tchunk.py: byte copy of the base's
    tools     2pt_production/tools/pt2_comm_tools_pair.py (md5 03b5a15b), copied into the run folder by the job script
    base      delta/old_production_code/a06m310/delta_2pt_production_a06m310_stream_a_direction_x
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
    folder  /work/hdd/biqz/sliu54/2pt_production/a06m310_final_production_pair_972src_streama_delta_direction_x
    files   <particle>_<smear_tag>_direction_x_GEVP_sepq_pair_<case>_phyp_fb_tsep30_cfg<cfg>.h5, one per case and particle (14 per cfg)
    inside  one group per pair, pf_<x>_<y>_<z>_pi_<x>_<y>_<z>, with pt2_forward and pt2_backward of shape (smear_sink, smear_source, gamma_sink,
            gamma_source, [dirac_sink, dirac_source,] t_src, tsep); pf_list and pi_list give the pairs in order; the notes are file attributes
    size    about 61.2 GB per cfg (36 t_src x tsep 30, pion + proton); the base wrote about 13.2 GB per cfg (624 entries)

RUN (from this folder)
    mkdir -p logs && BOOST_DIRECTION=x sbatch --time=12:00:00 --array=<first>-<last> 2pt_production_pair_a06m310_streama_delta.sh      (first test: --array=0)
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
    2f9926c8  2pt_production_pair_a06m310_streama_delta.py
    a0d1cbc1  2pt_production_pair_a06m310_streama_delta.sh
    a3b0880b  coulomb_smearing_boost_direction_tchunk.py
    be5a2318  setup_2pt_production_pair_a06m310_streama_delta.py

HISTORY: the comments of the earlier versions, moved out of the code on 2026-12-18. The line markers PRODUCTION 2026-12-08, NODE TEST,
SOLVER TEST, CACHE TEST, LEVEL TEST, NU_POST, NOCHECK, SOURCES 2026-12-08, Equal_energy_perp_q (2026-12-08) and DELTA PRODUCTION were removed
from the remaining comments; the explanations after them stay in the code.

--- main: comment block of delta/old_production_code/a06m310/delta_2pt_production_a06m310_stream_a_direction_x/2pt_production_a06m310_streama_delta.py (md5 7afe8253) ---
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

--- setup: header of delta/old_production_code/a06m310/delta_2pt_production_a06m310_stream_a_direction_x/setup_2pt_production_a06m310_streama_delta.py (md5 17fb26b3) ---
#PRODUCTION (2026-12-08): setup of delta/a06m310/delta_2pt_production_a06m310_stream_a_direction_x. Copy of delta/final_decision_for_production_delta/a06m310/delta_2pt_production_a06m310_stream_a_direction_x/sepq_2pt_setup_delta_final_a06m310_streama.py (md5 e94493fe).
#Changed (marked PRODUCTION 2026-12-08 or Equal_energy_perp_q): the case Equal_energy_perp_q, cluster + stream + direction in the output names, direction x. Every physics and solver value is the base's.
#SOURCES (2026-12-08, decided): 36 t_src x 3 x x 3 y x 3 z = 972 sources per cfg and direction (t step 4, x/y/z step 16) instead of
#24 x 4 x 4 x 8 = 3072; the output folder says 972src. Lines marked SOURCES. Delta and Frontier keep the same sources for a cfg.
#NODE TEST setup for a06m310 (l48144f211b672m0048m024m286a, 48^3 x 144) on 2 Delta gpuA100x4 node(s), 8 GPUs along t (18 time slices each), folder a06m310/delta_2pt_production_a06m310_stream_a_direction_x.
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

--- job script: header of delta/old_production_code/a06m310/delta_2pt_production_a06m310_stream_a_direction_x/2pt_production_a06m310_streama_delta.sh ---
# PRODUCTION (2026-12-08): the Delta 2pt production of a06m310 (l48144f211b672m0048m024m286a, 48^3 x 144) stream a, direction x, with the
# setting decided 2026-12-08: the code of job 25038828 (a06m310/techniques_together_test_2node_gpuA100x4/method_1_cache_switch_nu_post: second
# multigrid setup pass + cache switch + nu_post [8, 4, 8]; until the NU_POST change of 2026-12-08 the code of job 25015660, the same without
# nu_post). Its job script differs from 25015660's only in names and a QUDA profile variable of the test. Renamed copy of that folder's 2pt_delta_a06m310_second_pass_cache_switch_test.sh (md5 d9408e29); changed (marked
# PRODUCTION): --time, -J, the log, file and run-folder names, these comments, and the array lines (one cfg per array task). Nodes, ranks, CPU
# binding, QUDA variables and the srun line (--kill-on-bad-exit=1, --n 1) are those of 25015660.
# 2 gpuA100x4 nodes per cfg, 4 ranks per node, grid [1, 1, 1, 8] (18 local time slices), hostpark code, mrhs 1, nt_chunk 1, 972 sources per cfg (36 t_src x 3 x 3 x 3; SOURCES 2026-12-08).
# Array task i measures cfg_list[i] of the setup = the i-th complete gauge file l48144f211b672m0048m024m286a.<N> with N >= 1002, in order:
#     mkdir -p logs && BOOST_DIRECTION=x sbatch --array=0-9 2pt_production_a06m310_streama_delta.sh
#     one task alone: sbatch --array=3 ...      at most K tasks (2 K nodes) at a time: --array=0-99%K
# TIME (job 25038828: 31.61 s per source; SOURCES 2026-12-08: 972 per cfg): one t_src = 27 sources = about 14 min; one cfg = 36 t_src = about 8.5 h,
# plus about 25 min at the start (read, Coulomb gauge fixing ~19 min, HYP, two multigrid setup passes) and a few minutes of saves = about 9.0 h
# = about 72 GPU hours (2 nodes x 4 GPUs). --time 12 h leaves ~33 %.
# A task stopped at the time limit continues from its saved t_src when its index is submitted again (sbatch --array=<i> ...).
# Output: current_dir a06m310_final_production_972src_streama_delta_direction_x of the setup (/work/hdd); folder and file names start with a06m310_streama_delta
# (smear_tag of the setup) and carry _direction_x.
# Every task runs in its own folder testruns/a06m310_streama_delta_direction_x_<jobid>_<task>, on copies of the python files; the folder also keeps this sbatch script.
# Slurm opens the -o/-e files before this script starts: run "mkdir -p logs" in the submit directory before the first sbatch.
# PRODUCTION (2026-12-08): job script of delta/a06m310/delta_2pt_production_a06m310_stream_a_direction_x: job array, one cfg per task on 2 gpuA100x4 nodes. Copy of delta/final_decision_for_production_delta/a06m310/delta_2pt_production_a06m310_stream_a_direction_x/2pt_coulomb_boosted_sepq_3072srcs_delta_final_a06m310_streama.sh (md5 335c350d);
# changed (lines marked PRODUCTION 2026-12-08): the file names, -J, the log and run-folder names, the tools copy pt2_comm_tools_Equal_energy_perp_q.py,
# and the direction: only BOOST_DIRECTION=x (comments above updated to this folder on 2026-12-08).

--- tools: header of tools/pt2_comm_tools_pairs.py (the checked scratch version of tools/pt2_comm_tools_pair.py) ---
#PAIRS (2026-12-18): renamed copy of tools/pt2_comm_tools_Equal_energy_perp_q.py (md5 830382e3). Every case is a list of (p_f, p_i) pairs (self.pairs):
#__init__ and make_run_parameters hold the pairs instead of the q lists, and the three container methods make one container per case in a loop
#(axis pair instead of q, pz). Lines marked PAIRS 2026-12-18. Nothing else changed.
#Equal_energy_perp_q (2026-12-08): renamed copy of tools/pt2_comm_tools.py (md5 8d7ff619) with the new 2pt case Equal_energy_perp_q added next to asy_non0xi:
#q_Equal_energy_perp_q_list in __init__ and make_run_parameters, pion_Equal_energy_perp_q and proton_Equal_energy_perp_q_dirac in the three container methods (lines marked Equal_energy_perp_q).
#Nothing else changed. The original file stays as it is: the running and finished jobs use it.

--- README.txt of delta/old_production_code/a06m310/delta_2pt_production_a06m310_stream_a_direction_x ---
delta_2pt_production_a06m310_stream_a_direction_x (written 2026-12-08): 2pt production of a06m310 streama on delta, boost direction x only.

THE CODE
    setting   the Delta a06 setting decided 2026-12-08 = the code of job 25038828 (second multigrid setup pass + cache switch + nu_post [8, 4, 8]; NU_POST change of 2026-12-08, before: job 25015660 without nu_post): 2 gpuA100x4 nodes per cfg, grid [1, 1, 1, 8], hostpark, mrhs 1, nt_chunk 1, one cfg per array task
    base      delta/final_decision_for_production_delta/a06m310/delta_2pt_production_a06m310_stream_a_direction_x
    new       the 2pt case Equal_energy_perp_q: q = (+-1, +-1, 0), p_f = (qx, 0, pz), p_i = p_f - q = (0, -qy, pz): E_f = E_i, xi = 0, t = -q_T^2
              (lines marked Equal_energy_perp_q in the main and the setup; tools/pt2_comm_tools_Equal_energy_perp_q.py = tools/pt2_comm_tools.py + the case)
    names     ensemble, stream, cluster and direction in every output folder and file name (setup: cluster, stream, smear_tag, current_dir)
    sources   36 t_src x 3 x x 3 y x 3 z = 972 per cfg and direction (decided 2026-12-08; was 24 x 4 x 4 x 8 = 3072), the same on Delta and Frontier
    direction the job script accepts only BOOST_DIRECTION=x; the main is the same file in the x, y and z folders
    gauge: as the base folder
Everything else (physics, solver, MPI layout, job layout) is the base's. Delta and Frontier folders of one ensemble and stream give a cfg
the same sources and differ only in the MPI layout, nt_chunk / methods, paths and job scripts: do not measure one cfg on both clusters.

RUN (from this folder)
    mkdir -p /u/sliu54/QUDA_resources/.cache/quda_a06m310_final_8gpu_2node_gpuA100x4
    cp -n /u/sliu54/QUDA_resources/.cache/quda_a06m310_8gpu_2node_gpuA100x4_techniques_together_test_method_1_cache_switch_nu_post/tunecache.tsv /u/sliu54/QUDA_resources/.cache/quda_a06m310_final_8gpu_2node_gpuA100x4/
    mkdir -p logs && BOOST_DIRECTION=x sbatch --array=<first>-<last> 2pt_production_a06m310_streama_delta.sh      (task i measures cfg_list[i]: the complete gauge files >= 1002, in order)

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
    b2f4a50e  2pt_production_a06m310_streama_delta.sh
    a3b0880b  coulomb_smearing_boost_direction_tchunk.py
    17fb26b3  setup_2pt_production_a06m310_streama_delta.py
