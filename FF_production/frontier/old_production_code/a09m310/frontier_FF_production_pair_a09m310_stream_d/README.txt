frontier_FF_production_pair_a09m310_stream_d (written 2026-12-18): the gluon operator F W F with the q list of the pair-layout 2pt, a09m310 streamd, on frontier,
any boost direction (BOOST_DIRECTION at submission; the direction is in the output folder and file names).

THE CODE
    FF        FF_covshift_pair_a09m310_streamd_frontier.py: the FF production code of FF_production/frontier/a09m310/frontier_FF_production_a09m310_stream_d_direction_x with ONE q list of all 133 q = p_f - p_i of
              the pair-layout 2pt (labels as seen from the boost direction, q = 0 first), one phase array and one container (corr) instead
              of the symmetric and asymmetric lists, the contraction with named indices, and 'pair' in the output names. The calculation at
              every smearing level and Wilson line is the base's.
    job       FF_covshift_pair_a09m310_streamd_frontier.sh: the base's job script; BOOST_DIRECTION (x, y or z) and SMEAR (hyp or flow) are both required
    packer    packFF_pair_a09m310_streamd_frontier.py and packFF_pair_a09m310_streamd_riker.sh: one file per q of --q (default the five q of the earlier packs), read from qlist and corr;
              the packed files have the layout and names of the earlier FF packs
    base      FF_production/frontier/a09m310/frontier_FF_production_a09m310_stream_d_direction_x (main b6e5f499, job 997303ff, packer 624cf4d0)

THE q LIST (133, units of 2pi/L)
    |qx|, |qy| <= 2 at qz = 0, +-1, +-2 (125 q); (+-3,+-1), (+-1,+-3) at qz = 0 (8).
    The same set as the q of all pairs of the 2pt pair setups (checked); closed under q -> -q; it holds the 31 q of the earlier FF files.
    2026-12-21 (user): cut from 173 to 133 q with the 2pt pair list (pion -t <= 3 GeV^2, GPD_kinematics.pdf): removed (+-4,0), (0,+-4),
    (+-4,+-2), (+-2,+-4) at qz = 0, +-2 (36) and (+-3,+-3) at qz = 0 (4), the q of the removed 2pt pairs only. The first 125 q keep their
    order and index. Before the cut: FF main md5 dc9ec1d9.

OUTPUT
    folder  /lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/FF_production/FF_data/a09m310_streamd_pair_direction_{boost_direction}
    files   FF_a09m310_streamd_opp_pair_<hyp0-15_w0-15 | flow0-40_w0-9>_direction_<d>_cfg<cfg>.h5: corr (cfg, munu, rhosig, level, w, q, t) and qlist
    size    about 1.88 GB per cfg for hyp and 3.01 GB for flow (133 q; 2.45 and 3.92 GB with the 173 q before 2026-12-21): 1.5 TB and 2.4 TB for 800 cfgs of one direction
    packs   /lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/FF_production/a09m310_FF_pair_byq_streamd_direction_{boost_direction}: FF_a09m310_streamd_<smear>0-<n>_w0-<n>_direction_<d>_q<qx>_<qy>_<qz>_ncfg<n>.h5

RUN (from this folder)
    mkdir -p logs && BOOST_DIRECTION=z SMEAR=hyp sbatch --time=02:00:00 FF_covshift_pair_a09m310_streamd_frontier.sh      (Flux, one cfg block per GCD)
    first test: NCFG=1 FIRST_RUN=0 LAST_RUN=0 BOOST_DIRECTION=z SMEAR=hyp sbatch --time=02:00:00 -N 1 FF_covshift_pair_a09m310_streamd_frontier.sh
    pack (on Riker): mkdir -p logs && BOOST_DIRECTION=z SMEAR=hyp sbatch --time=02:00:00 packFF_pair_a09m310_streamd_riker.sh --q 0,0,0 2,2,2

CHECKED WITHOUT A GPU (2026-12-18)
    Built by a script from the base files, every replacement asserted (scratchpad ffpair/build_ff.py, build_ff2.py). CPU mock (numpy stand-ins
    for cupy and PyQUDA, 14^3 x 4 lattice, random reproducible links, 3 smearing levels and 3 Wilson lines, 2 cfgs), HYP along z and flow along x:
    - this code equals the base code bit for bit at all 31 q of the base (128 file x q);
    - the packer's files of the five earlier q equal the earlier packer's (50 datasets), and its files of new q (4,2,2), (-3,1,0) equal corr.

NOT CHECKED
    anything on a GPU: memory (the phases of the 133 q take about 6.7 GB on the one GPU; 8.7 GB with 173 q, 1.6 GB with the earlier 31 q) and time (the q sums cost about
    4.3 times the earlier 31 q; 5.4 with 173 q); the walltime and cfgs per task of the job script are the base's.

FILES (md5, first 8 characters)
    624e4672  FF_covshift_pair_a09m310_streamd_frontier.py
    255a1882  FF_covshift_pair_a09m310_streamd_frontier.sh
    886b05d1  packFF_pair_a09m310_streamd_frontier.py
    812a139e  packFF_pair_a09m310_streamd_riker.sh

HISTORY: the comments of the earlier versions, moved out of the code on 2026-12-18.

--- FF: header of FF_production/frontier/a09m310/frontier_FF_production_a09m310_stream_d_direction_x/FF_covshift_boost_direction_frontier_a09m310_streamd.py ---
#a09m310 stream d, direction x production (a09m310/frontier_FF_production_a09m310_stream_d_direction_x): copy of a09m310/FF_directionxyz/FF_covshift_boost_direction_frontier_streamd.py, only this line, out_dir and the file name differ.
#Frontier version: FF_production/delta/FF_covshift_boost_direction_delta_streame.py with only this header and the paths changed. One run uses one GCD.
#F_munu F_rhosigma correlator with a Wilson line along x, y or z, with HYP smearing or Wilson flow. Both are chosen on the command line:
#    python3 FF_covshift_boost_direction_frontier_a09m310_streamd.py --config '{"cfg_n": 204, "num_cfg": 1}' --smear hyp  --boost_direction x
#    python3 FF_covshift_boost_direction_frontier_a09m310_streamd.py --config '{"cfg_n": 204, "num_cfg": 1}' --smear flow --boost_direction x
#Job script: FF_covshift_boost_direction_frontier_streamd.sh
#Merged from FF_covshift_oddeven_trimag_negative_direction_hyp.py and FF_covshift_oddeven_trimag_negative_direction_flow.py.
#The calculation at each smearing level is the block of those two files, unchanged.
#

--- job script: header of FF_production/frontier/a09m310/frontier_FF_production_a09m310_stream_d_direction_x/FF_covshift_boost_direction_frontier_streamd.sh ---
# a09m310 stream d, direction x production (a09m310/frontier_FF_production_a09m310_stream_d_direction_x): copy of a09m310/FF_directionxyz/FF_covshift_boost_direction_frontier_streamd.sh with the x-only check, SCRIPT, RUNDIR, the job name and comments changed.
# FF (FF_covshift_boost_direction_frontier_streame.py) for the 800 stream-e cfgs (204, 210, ..., 4998) on Frontier: one GCD (64 GB) per run, 8 runs per node.
# The Frontier copy of FF_production/delta/FF_covshift_boost_direction_delta.sh. On Delta every array task is one run on one A100; Frontier gives whole
# nodes only, so here one Slurm job holds all the runs and Flux puts them on the GCDs (one Flux job per run), as in the stream-d 2pt job
# 2pt_production/frontier/final_production_frontier/8gpu/frontier_stream_d/2pt_coulomb_boosted_sepq_3072srcs_frontier_final_8gcd_flux.sh
# (the Frontier guide does not recommend more than ~100 simultaneous sruns and recommends Flux for many small runs).
# The smearing comes from SMEAR (required); BOOST_DIRECTION is x in this folder (unset means x, anything else is refused):
#     SMEAR            hyp or flow      (hyp: 16 levels, lines 0..15;  flow: 41 levels of 10 steps of 0.01, lines 0..9)
#     BOOST_DIRECTION  x only here      (lattice axis of the Wilson line)
# Run k does NCFG consecutive cfgs, starting at cfg 204 + 6 * NCFG * k (run k = array task k of the Delta script with the same NCFG).
# The job does the runs FIRST_RUN .. LAST_RUN, by default all of them (0 .. 799 / NCFG). Flux starts one run per GCD and the next one when a GCD is
# free, so the runs need not fit on the nodes at once. With NCFG = 5 (the default): 160 runs, all at once on -N 20 (the default).
#
# First test, one cfg (204):  NCFG=1 FIRST_RUN=0 LAST_RUN=0 SMEAR=hyp sbatch -N 1 FF_covshift_boost_direction_frontier_streamd.sh
# then compare with the old FF (compare_FF_with_old_frontier_streame.py), read the time per smearing level in the run's log
# (runs/a09m310_streamd_direction_x_<hyp|flow>_flux_<jobid>/flux_logs/run0_cfg204.log, "SHIFT #204: ... secs"), choose NCFG, -N and -t, and submit the rest:
#                             SMEAR=hyp sbatch FF_covshift_boost_direction_frontier_streamd.sh
# Time limits: batch partition 2 h for 1-91 nodes, 6 h for 92-183, 12 h for 184+; extended partition (-p extended) 1-64 nodes, 24 h.
# NCFG = 5 in 2 h is a guess (Delta A100: about 25 s per HYP level, 16 levels, so about 7 min per cfg; a GCD is not measured).
# A cfg is saved when it is done, so a run killed at the time limit loses only the cfg it is on.
# A cfg is NOT skipped if its file exists: a run that is submitted again computes all its cfgs again.
# Output: one file per cfg, FF_a09m310_streamd_opp_symmetric_asymmetric_<hyp0-15_w0-15 | flow0-40_w0-9>_direction_x_cfg<cfg>.h5, in out_dir of the python script (FF_data/a09m310_streamd_direction_x).
# About 0.45 GB per cfg for hyp and 0.73 GB for flow: 360 GB and 580 GB for 800 cfgs of one direction.
# Every job runs in its own folder runs/a09m310_streamd_direction_x_<hyp|flow>_flux_<jobid>, on a copy of the python script; the folder also keeps this sbatch script, the Flux submit
# script and one log per run (flux_logs/). Submit from the folder that holds the python script.

--- packer: header of FF_production/frontier/a09m310/frontier_FF_production_a09m310_stream_d_direction_x/packFF_byq_frontier_a09m310_streamd.py ---
#Packs the gluon FF of the per-cfg files of FF_covshift_boost_direction_frontier_streame.py per momentum transfer q, for the local analysis with the per-q 2pt of
#delta_package_byq_opt.py or its Frontier and Fermilab copies: one file per q with a cfg axis, the operator on all Lt time slices (no roll to any source).
#ONE packer for HYP and flow and for the three directions; both are chosen on the command line:
#    python3 packFF_byq_frontier_streame.py --smear hyp --boost_direction x
#The Frontier copy of FF_production/delta/packFF_byq_delta_streame.py: only this header and FF_DIR, SAVE_DIR changed. Every place that depends on the direction is marked DIRECTION, on the smearing SMEAR.
#The values are stored as they are on disk: volume sum with exp(+i 2pi/Ls q.x) at the start point x of the Wilson line, which runs from x to x - w
#along the boost direction. No centering phase is applied. Pair FF(q) with the 2pt of the same q and the same boost direction.
#q_pack_list is the same for every direction: the q of the files are labels as seen from the boost direction, (a, b, c) with c along the boost.
#All cfgs whose per-cfg file exists are packed; the number is in the file names (ncfg).
#Run it on Frontier, CPU only.
#STREAM D copy of packFF_byq_frontier_streame.py: only this line, FF_DIR (streamd_direction_<x|y|z>), SAVE_DIR (FF_byq_streamd), the stream in the file names (FF_streamd_) and the cfg_all comment differ.
#a09m310 stream d, direction x production (a09m310/frontier_FF_production_a09m310_stream_d_direction_x): copy of a09m310/FF_directionxyz/packFF_byq_frontier_streamd.py; FF_DIR, SAVE_DIR, the per-cfg and packed names and --boost_direction (x only) differ.

--- packer job script: header of FF_production/frontier/a09m310/frontier_FF_production_a09m310_stream_d_direction_x/packFF_byq_frontier_streamd.sh ---
(the earlier Frontier FF packer ran on a Frontier node: packFF_byq_frontier_streamd.sh)
#STREAM D copy of packFF_byq_frontier_streame.sh: only this line, the job name, the log names and the python file differ.
#Packs every cfg that has an FF file with packFF_byq_frontier_streamd.py (one reader, little memory) on one Frontier node; the GPUs are not used.
#The smearing and the direction come from two variables, both required.
#The Frontier copy of FF_production/delta/packFF_byq_delta.sh: the Frontier header and environment. Submit from this folder:
#    SMEAR=hyp sbatch packFF_byq_frontier_streamd.sh          (SMEAR hyp or flow; x only in this folder)
