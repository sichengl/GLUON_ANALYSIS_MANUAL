fermilab_2pt_production_pair_a09m310_stream_e_direction_x (written 2026-12-18): 2pt production with (p_f, p_i) pairs, a09m310 stream e, boost direction x only, on fermilab.

THE CODE
    main      2pt_production_pair_a09m310_streame_fermilab.py: the a09 production code, in the pair version
    setup     setup_2pt_production_pair_a09m310_streame_fermilab.py
    job       2pt_production_pair_a09m310_streame_fermilab.sh
    smearing  coulomb_smearing_boost_direction.py: byte copy of the base's
    tools     2pt_production/tools/final_production_tools/pt2_comm_tools_pair.py (md5 03b5a15b), copied into the run folder by the job script
    base      main and setup: delta/old_production_code/a09m310/delta_2pt_production_a09m310_stream_e_direction_y (the Delta a09 stream-e code; this folder: Fermilab paths, cluster fermilab, direction x); job script: fermilab/old_production_code/fermilab_directionxyz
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
    all at pion -t 3.15-4.25 GeV^2; the 275 momenta of pf_plain_list are unchanged. Setup before the cut: md5 7d5128bb.
    asy_0xi and asy_non0xi hold both p_i = (0,0,pz) and the swapped p_f = (0,0,pz); a pair is saved once per case.

OUTPUT
    folder  /lustre2/gluonp0/sliu1/2pt_production/a09m310_final_production_pair_3072src_streame_fermilab_direction_x
    files   <particle>_<smear_tag>_direction_x_GEVP_sepq_pair_<case>_phyp_fb_tsep20_cfg<cfg>.h5, one per case and particle (14 per cfg)
    inside  one group per pair, pf_<x>_<y>_<z>_pi_<x>_<y>_<z>, with pt2_forward and pt2_backward of shape (smear_sink, smear_source, gamma_sink,
            gamma_source, [dirac_sink, dirac_source,] t_src, tsep); pf_list and pi_list give the pairs in order; the notes are file attributes
    size    about 24.2 GB per cfg (2570 pairs; 27.2 GB with the 2894 pairs before 2026-12-21) (24 t_src x tsep 20, pion + proton); the base wrote about 5.9 GB per cfg (624 entries)

RUN (from this folder)
    mkdir -p logs && sbatch --time=14:00:00 --array=0-799 2pt_production_pair_a09m310_streame_fermilab.sh      (first test: --array=0)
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

FILES (md5, first 8 characters)
    a6f7fa33  2pt_production_pair_a09m310_streame_fermilab.py
    0f8f9b96  2pt_production_pair_a09m310_streame_fermilab.sh
    86169bf4  coulomb_smearing_boost_direction.py
    e9e8d137  setup_2pt_production_pair_a09m310_streame_fermilab.py

HISTORY: the comments of the earlier versions, moved out of the code on 2026-12-18. The line markers PRODUCTION 2026-12-08, NODE TEST,
SOLVER TEST, CACHE TEST, LEVEL TEST, NU_POST, NOCHECK, SOURCES 2026-12-08, Equal_energy_perp_q (2026-12-08) and DELTA PRODUCTION were removed
from the remaining comments; the explanations after them stay in the code.

--- main: comment block of delta/old_production_code/a09m310/delta_2pt_production_a09m310_stream_e_direction_y/2pt_production_a09m310_streame_delta.py (md5 a3379a66) ---
#Final run: 2pt (pion + proton) in the sepq kinematics with the two tuned smearings of smear_list ([4.5, 2.25, 0.8] and [1.5, 1.5, 0]) and three
#gammas. Every source smearing is inverted once and its solutions are sink smeared with every entry of smear_list, so the files hold the full
#(2 smearings x 3 gammas) = 6 x 6 matrix for the GEVP. The Delta copy of 2pt_coulomb_boosted_sepq_1024srcs_delta_streame_test.py with the setup
#sepq_2pt_setup_delta_final_streame.py; the only change in this file is the gauge-fixing check, which skips a cfg instead of stopping the job.
#
#Direction version (a09m310/delta_2pt_production_a09m310_stream_e_direction_x: the copy of a09m310/smear_v1_directionxyz whose only change is the
#setup import, sepq_2pt_setup_delta_final_a09m310_streame.py): --boost_direction x, y or z (default z) is the lattice axis of the boost. Every place that depends on it
#is marked DIRECTION and is an "if boost_direction ==". With z this file does what the script of smear_v1_running/delta_stream_e_running does.


#PRODUCTION (2026-12-08): main of the new production folders of a09m310 streame on delta (the same file in the x, y and z folders). Copy of
#delta/final_decision_for_production_delta/a09m310/delta_2pt_production_a09m310_stream_e_direction_x/2pt_coulomb_boosted_sepq_3072srcs_delta_final_a09m310_streame.py (md5 93906d35) with the case Equal_energy_perp_q (lines marked Equal_energy_perp_q) and the setup import.

--- setup: header of delta/old_production_code/a09m310/delta_2pt_production_a09m310_stream_e_direction_y/setup_2pt_production_a09m310_streame_delta.py (md5 3a876f34) ---
#PRODUCTION (2026-12-08): setup of delta/a09m310/delta_2pt_production_a09m310_stream_e_direction_y. Copy of delta/final_decision_for_production_delta/a09m310/delta_2pt_production_a09m310_stream_e_direction_x/sepq_2pt_setup_delta_final_a09m310_streame.py (md5 0278408b).
#Changed (marked PRODUCTION 2026-12-08 or Equal_energy_perp_q): the case Equal_energy_perp_q, cluster + stream + direction in the output names, direction y. Every physics and solver value is the base's.
#Delta final run on a09m310 stream e, direction y: 800 cfgs (204, 210, ..., 4998) with the 24t x 4x x 4y x 8z = 3072 sources per cfg, the two smearings chosen by the
#smearing tuning (runs 1-4, smear _tuning/), each with its own boost (see smear_list), and three gammas (G5, G5G4, G3G5): the 2 x 3 = 6 interpolators
#of the GEVP. Source and sink smearings run over both entries of smear_list, so the files hold the full 6 x 6 matrix.
#Based on sepq_2pt_setup_delta_classused_streame_test_200cfg.py: differs in the source grid, the smearings, the gauge-fixing steps and the output folder.

--- job script: header of fermilab/old_production_code/fermilab_directionxyz/2pt_coulomb_boosted_sepq_3072srcs_fermilab_final.sh ---
(the Fermilab job script fermilab/old_production_code/fermilab_directionxyz/2pt_coulomb_boosted_sepq_3072srcs_fermilab_final.sh, made per direction)
# Final run on Fermilab, direction version (fermilab_directionxyz): the Delta direction job
# (delta/final_decision_for_production_delta/smear_v1_directionxyz/2pt_coulomb_boosted_sepq_3072srcs_delta_final.sh) with the Fermilab header,
# environment and launcher of fermilab_smear_3072cfgs/2pt_coulomb_boosted_sepq_3072srcs_fermilab_final.sh. The stream is set in the setup (stream e now,
# 800 cfgs 204, 210, ..., 4998; for another stream change the lines marked STREAM there). 24t x 4x x 4y x 8z = 3072 sources per cfg, the two tuned
# smearings [4.5, 2.25, 0.8] and [1.5, 1.5, 0] at source and sink (the full 2 x 2 smearing matrix) and three gammas: the 6 x 6 GEVP matrix.
# 2pt (pion + proton), sepq kinematics, Coulomb-gauge boosted smearing, 4 GPUs on one lq2_gpu node, grid [1,1,1,4].
# The lattice axis of the boost comes from BOOST_DIRECTION (x, y or z; z if it is not set):
#     sbatch --export=ALL,BOOST_DIRECTION=x --array=0 2pt_coulomb_boosted_sepq_3072srcs_fermilab_final.sh
# Each direction writes to its own folder inside current_dir of the setup: ..._smear_direction_x_GEVP_..., ..._smear_direction_y_GEVP_..., ..._smear_direction_z_GEVP_...
# Array task i measures cfg_list[i] (--n 1): one cfg per task. A task whose gauge file is missing stops at the check below.
# Time: Fermilab measured 9.94 s per source on cfg 204 at tol 1e-10, about 8.5 h per cfg; 14 h leaves margin (lq2_gpu accepts 18 h and refuses 27 h).
# Output about 5.6 GB per cfg (0.23 GB per t_src), 0.56 TB per 100 cfgs and direction.
# Every task runs in its own folder testruns/final_<jobid>_<task>, on copies of the python files; the folder also keeps this sbatch script.
# A task killed at the time limit can be resubmitted (sbatch --array=<task> ...): the per-t_src parts already on disk are skipped.
# Slurm opens the -o/-e files before this script starts: run "mkdir -p logs" in the submit directory before the first sbatch.

--- tools: header of tools/pt2_comm_tools_pairs.py (the checked scratch version of tools/final_production_tools/pt2_comm_tools_pair.py) ---
#PAIRS (2026-12-18): renamed copy of tools/pt2_comm_tools_Equal_energy_perp_q.py (md5 830382e3). Every case is a list of (p_f, p_i) pairs (self.pairs):
#__init__ and make_run_parameters hold the pairs instead of the q lists, and the three container methods make one container per case in a loop
#(axis pair instead of q, pz). Lines marked PAIRS 2026-12-18. Nothing else changed.
#Equal_energy_perp_q (2026-12-08): renamed copy of tools/pt2_comm_tools.py (md5 8d7ff619) with the new 2pt case Equal_energy_perp_q added next to asy_non0xi:
#q_Equal_energy_perp_q_list in __init__ and make_run_parameters, pion_Equal_energy_perp_q and proton_Equal_energy_perp_q_dirac in the three container methods (lines marked Equal_energy_perp_q).
#Nothing else changed. The original file stays as it is: the running and finished jobs use it.
