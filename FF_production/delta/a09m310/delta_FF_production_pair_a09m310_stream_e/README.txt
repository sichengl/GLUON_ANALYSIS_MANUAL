delta_FF_production_pair_a09m310_stream_e (written 2026-12-18): the gluon operator F W F with the q list of the pair-layout 2pt, a09m310 streame, on delta,
any boost direction (BOOST_DIRECTION at submission; the direction is in the output folder and file names).

THE CODE
    FF        FF_covshift_pair_a09m310_streame_delta.py: the FF production code of FF_production/delta/a09m310/delta_FF_production_a09m310_stream_e_direction_x with ONE q list of all 133 q = p_f - p_i of
              the pair-layout 2pt (labels as seen from the boost direction, q = 0 first), one phase array and one container (corr) instead
              of the symmetric and asymmetric lists, the contraction with named indices, and 'pair' in the output names. The calculation at
              every smearing level and Wilson line is the base's.
    job       FF_covshift_pair_a09m310_streame_delta.sh: the base's job script; BOOST_DIRECTION (x, y or z) and SMEAR (hyp or flow) are both required
    packer    packFF_pair_a09m310_streame_delta.py and packFF_pair_a09m310_streame_delta.sh: one file per q of --q (default the five q of the earlier packs), read from qlist and corr;
              the packed files have the layout and names of the earlier FF packs
    base      FF_production/delta/a09m310/delta_FF_production_a09m310_stream_e_direction_x (main 43d0d19b, job 944b6494, packer 5e646f45)

THE q LIST (133, units of 2pi/L)
    |qx|, |qy| <= 2 at qz = 0, +-1, +-2 (125 q); (+-3,+-1), (+-1,+-3) at qz = 0 (8).
    The same set as the q of all pairs of the 2pt pair setups (checked); closed under q -> -q; it holds the 31 q of the earlier FF files.
    2026-12-21 (user): cut from 173 to 133 q with the 2pt pair list (pion -t <= 3 GeV^2, GPD_kinematics.pdf): removed (+-4,0), (0,+-4),
    (+-4,+-2), (+-2,+-4) at qz = 0, +-2 (36) and (+-3,+-3) at qz = 0 (4), the q of the removed 2pt pairs only. The first 125 q keep their
    order and index. Before the cut: FF main md5 b55f91b7.

OUTPUT
    folder  /work/hdd/biqz/sliu54/FF_production/FF_data/a09m310_streame_pair_direction_{boost_direction}
    files   FF_a09m310_streame_opp_pair_<hyp0-15_w0-15 | flow0-40_w0-9>_direction_<d>_cfg<cfg>.h5: corr (cfg, munu, rhosig, level, w, q, t) and qlist
    size    about 1.88 GB per cfg for hyp and 3.01 GB for flow (133 q; 2.45 and 3.92 GB with the 173 q before 2026-12-21): 1.5 TB and 2.4 TB for 800 cfgs of one direction
    packs   /work/hdd/biqz/sliu54/FF_production/a09m310_FF_pair_byq_streame_direction_{boost_direction}: FF_a09m310_streame_<smear>0-<n>_w0-<n>_direction_<d>_q<qx>_<qy>_<qz>_ncfg<n>.h5

RUN (from this folder)
    mkdir -p logs && sbatch --time=06:00:00 --export=ALL,SMEAR=hyp,BOOST_DIRECTION=z FF_covshift_pair_a09m310_streame_delta.sh
    first test: sbatch --time=06:00:00 --export=ALL,NCFG=1,SMEAR=hyp,BOOST_DIRECTION=z --array=0 FF_covshift_pair_a09m310_streame_delta.sh
    pack: sbatch --time=02:00:00 --export=ALL,SMEAR=hyp,BOOST_DIRECTION=z packFF_pair_a09m310_streame_delta.sh --q 0,0,0 2,2,2

CHECKED WITHOUT A GPU (2026-12-18)
    Built by a script from the base files, every replacement asserted (scratchpad ffpair/build_ff.py, build_ff2.py). CPU mock (numpy stand-ins
    for cupy and PyQUDA, 14^3 x 4 lattice, random reproducible links, 3 smearing levels and 3 Wilson lines, 2 cfgs), HYP along z and flow along x:
    - this code equals the base code bit for bit at all 31 q of the base (128 file x q);
    - the packer's files of the five earlier q equal the earlier packer's (50 datasets), and its files of new q (4,2,2), (-3,1,0) equal corr.

NOT CHECKED
    anything on a GPU: memory (the phases of the 133 q take about 6.7 GB on the one GPU; 8.7 GB with 173 q, 1.6 GB with the earlier 31 q) and time (the q sums cost about
    4.3 times the earlier 31 q; 5.4 with 173 q); the walltime and cfgs per task of the job script are the base's.

FILES (md5, first 8 characters)
    9e31527f  FF_covshift_pair_a09m310_streame_delta.py
    e2ededcd  FF_covshift_pair_a09m310_streame_delta.sh
    470ef6ab  packFF_pair_a09m310_streame_delta.py
    4d34530b  packFF_pair_a09m310_streame_delta.sh

HISTORY: the comments of the earlier versions, moved out of the code on 2026-12-18.

--- FF: header of FF_production/delta/a09m310/delta_FF_production_a09m310_stream_e_direction_x/FF_covshift_boost_direction_delta_a09m310_streame.py ---
#a09m310 stream e, direction x production (a09m310/delta_FF_production_a09m310_stream_e_direction_x): copy of a09m310/FF_directionxyz/FF_covshift_boost_direction_delta_streame.py, only this line, out_dir and the file name differ.
#Delta version. F_munu F_rhosigma correlator with a Wilson line along x, y or z, with HYP smearing or Wilson flow. Both are chosen on the command line:
#    python FF_covshift_boost_direction_delta_a09m310_streame.py --config '{"cfg_n": 204, "num_cfg": 1}' --smear hyp  --boost_direction x
#    python FF_covshift_boost_direction_delta_a09m310_streame.py --config '{"cfg_n": 204, "num_cfg": 1}' --smear flow --boost_direction x
#Job script: FF_covshift_boost_direction_delta.sh
#Merged from FF_covshift_oddeven_trimag_negative_direction_hyp.py and FF_covshift_oddeven_trimag_negative_direction_flow.py.
#The calculation at each smearing level is the block of those two files, unchanged.
#

--- job script: header of FF_production/delta/a09m310/delta_FF_production_a09m310_stream_e_direction_x/FF_covshift_boost_direction_delta.sh ---
# a09m310 stream e, direction x production (a09m310/delta_FF_production_a09m310_stream_e_direction_x): copy of a09m310/FF_directionxyz/FF_covshift_boost_direction_delta.sh with the x-only check, SCRIPT, the job name and comments changed.
# FF (FF_covshift_boost_direction_delta_a09m310_streame.py) for the 800 stream-e cfgs (204, 210, ..., 4998) on Delta: one A100 GPU per array task.
# The smearing comes from SMEAR (required); BOOST_DIRECTION is x in this folder (unset means x, anything else is refused):
#     SMEAR            hyp or flow      (hyp: 16 levels, lines 0..15;  flow: 41 levels of 10 steps of 0.01, lines 0..9)
#     BOOST_DIRECTION  x only here      (lattice axis of the Wilson line)
# Array task k does NCFG consecutive cfgs, starting at cfg 204 + 6 * NCFG * k. With NCFG = 10 (the default) the tasks 0-79 cover 204 .. 4998.
# --array must match NCFG: the last task with cfgs is 799 / NCFG (a task without cfgs exits at once).
#
# First test, one cfg (204):    NCFG=1 SMEAR=hyp sbatch --array=0 FF_covshift_boost_direction_delta.sh
# then read the time per smearing level in the log ("SHIFT #204: ... secs"), set --time, and submit the rest:
#                               SMEAR=hyp sbatch FF_covshift_boost_direction_delta.sh
# The 6 h limit is a guess for 10 cfgs (the old script took about 6 min per cfg for hyp on a Fermilab A100; not measured on Delta).
# A cfg is NOT skipped if its file exists: a task that is submitted again computes all its cfgs again.
# Output: one file per cfg, FF_a09m310_streame_opp_symmetric_asymmetric_<hyp0-15_w0-15 | flow0-40_w0-9>_direction_x_cfg<cfg>.h5, in out_dir of the python script (FF_data/a09m310_streame_direction_x).
# About 0.45 GB per cfg for hyp and 0.73 GB for flow: 360 GB and 580 GB for 800 cfgs of one direction. Run "quota" first.
# Submit from the folder that holds the python script. Slurm opens the -o/-e files before this script starts: run "mkdir -p logs" first.

--- packer: header of FF_production/delta/a09m310/delta_FF_production_a09m310_stream_e_direction_x/packFF_byq_delta_a09m310_streame.py ---
#Packs the gluon FF of the per-cfg files of FF_covshift_boost_direction_delta_streame.py per momentum transfer q, for the local analysis with the per-q 2pt of
#delta_package_byq_opt.py: one file per q with a cfg axis, the operator on all Lt time slices (no roll to any source).
#ONE packer for HYP and flow and for the three directions; both are chosen on the command line:
#    python3 packFF_byq_delta_streame.py --smear hyp --boost_direction x
#The Delta copy of 3pt_production_simple/packFF_byq.py. Every place that depends on the direction is marked DIRECTION, on the smearing SMEAR.
#The values are stored as they are on disk: volume sum with exp(+i 2pi/Ls q.x) at the start point x of the Wilson line, which runs from x to x - w
#along the boost direction. No centering phase is applied. Pair FF(q) with the 2pt of the same q and the same boost direction.
#q_pack_list is the same for every direction: the q of the files are labels as seen from the boost direction, (a, b, c) with c along the boost.
#All cfgs whose per-cfg file exists are packed; the number is in the file names (ncfg).
#Run it on Delta, CPU only.
#a09m310 stream e, direction x production (a09m310/delta_FF_production_a09m310_stream_e_direction_x): copy of a09m310/FF_directionxyz/packFF_byq_delta_streame.py; FF_DIR, SAVE_DIR, the per-cfg and packed names and --boost_direction (x only) differ.

--- packer job script: header of FF_production/delta/a09m310/delta_FF_production_a09m310_stream_e_direction_x/packFF_byq_delta.sh ---
#Packs every cfg that has an FF file with packFF_byq_delta_streame.py (one reader, little memory) on one GPU share of a gpuA40x4 node; the GPU is not used,
#it is requested only because the account is a GPU allocation. The smearing and the direction come from two variables, both required.
#Submit from this folder:
#    SMEAR=hyp sbatch packFF_byq_delta.sh          (SMEAR hyp or flow; x only in this folder)
