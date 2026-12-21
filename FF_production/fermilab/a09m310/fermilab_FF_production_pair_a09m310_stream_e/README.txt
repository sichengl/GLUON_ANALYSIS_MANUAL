fermilab_FF_production_pair_a09m310_stream_e (written 2026-12-18): the gluon operator F W F with the q list of the pair-layout 2pt, a09m310 streame, on fermilab,
any boost direction (BOOST_DIRECTION at submission; the direction is in the output folder and file names).

THE CODE
    FF        FF_covshift_pair_a09m310_streame_fermilab.py: the FF production code of FF_production/fermilab with ONE q list of all 133 q = p_f - p_i of
              the pair-layout 2pt (labels as seen from the boost direction, q = 0 first), one phase array and one container (corr) instead
              of the symmetric and asymmetric lists, the contraction with named indices, and 'pair' in the output names. The calculation at
              every smearing level and Wilson line is the base's.
    job       FF_covshift_pair_a09m310_streame_fermilab.sh: the base's job script; BOOST_DIRECTION (x, y or z) and SMEAR (hyp or flow) are both required
    packer    packFF_pair_a09m310_streame_fermilab.py and packFF_pair_a09m310_streame_fermilab.sh: one file per q of --q (default the five q of the earlier packs), read from qlist and corr;
              the packed files have the layout and names of the earlier FF packs
    base      FF_production/fermilab (main 734a8d84, job eaabcdce, packer 8165e8ab)

THE q LIST (133, units of 2pi/L)
    |qx|, |qy| <= 2 at qz = 0, +-1, +-2 (125 q); (+-3,+-1), (+-1,+-3) at qz = 0 (8).
    The same set as the q of all pairs of the 2pt pair setups (checked); closed under q -> -q; it holds the 31 q of the earlier FF files.
    2026-12-21 (user): cut from 173 to 133 q with the 2pt pair list (pion -t <= 3 GeV^2, GPD_kinematics.pdf): removed (+-4,0), (0,+-4),
    (+-4,+-2), (+-2,+-4) at qz = 0, +-2 (36) and (+-3,+-3) at qz = 0 (4), the q of the removed 2pt pairs only. The first 125 q keep their
    order and index. Before the cut: FF main md5 52fbb2a3.

OUTPUT
    folder  /lustre2/gluonp0/sliu1/FF_production/FF_data/a09m310_streame_pair_direction_{boost_direction}
    files   FF_a09m310_streame_opp_pair_<hyp0-15_w0-15 | flow0-40_w0-9>_direction_<d>_cfg<cfg>.h5: corr (cfg, munu, rhosig, level, w, q, t) and qlist
    size    about 1.88 GB per cfg for hyp and 3.01 GB for flow (133 q; 2.45 and 3.92 GB with the 173 q before 2026-12-21): 1.5 TB and 2.4 TB for 800 cfgs of one direction
    packs   /lustre2/gluonp0/sliu1/FF_production/a09m310_FF_pair_byq_streame_direction_{boost_direction}: FF_a09m310_streame_<smear>0-<n>_w0-<n>_direction_<d>_q<qx>_<qy>_<qz>_ncfg<n>.h5

RUN (from this folder)
    mkdir -p logs && sbatch --time=06:00:00 --export=ALL,SMEAR=hyp,BOOST_DIRECTION=z FF_covshift_pair_a09m310_streame_fermilab.sh
    first test: sbatch --time=06:00:00 --export=ALL,NCFG=1,SMEAR=hyp,BOOST_DIRECTION=z --array=0 FF_covshift_pair_a09m310_streame_fermilab.sh
    pack: sbatch --time=02:00:00 --export=ALL,SMEAR=hyp,BOOST_DIRECTION=z packFF_pair_a09m310_streame_fermilab.sh --q 0,0,0 2,2,2

CHECKED WITHOUT A GPU (2026-12-18)
    Built by a script from the base files, every replacement asserted (scratchpad ffpair/build_ff.py, build_ff2.py). CPU mock (numpy stand-ins
    for cupy and PyQUDA, 14^3 x 4 lattice, random reproducible links, 3 smearing levels and 3 Wilson lines, 2 cfgs), HYP along z and flow along x:
    - this code equals the base code bit for bit at all 31 q of the base (128 file x q);
    - the packer's files of the five earlier q equal the earlier packer's (50 datasets), and its files of new q (4,2,2), (-3,1,0) equal corr.

NOT CHECKED
    anything on a GPU: memory (the phases of the 133 q take about 6.7 GB on the one GPU; 8.7 GB with 173 q, 1.6 GB with the earlier 31 q) and time (the q sums cost about
    4.3 times the earlier 31 q; 5.4 with 173 q); the walltime and cfgs per task of the job script are the base's.

FILES (md5, first 8 characters)
    ed36bb3b  FF_covshift_pair_a09m310_streame_fermilab.py
    33b177a4  FF_covshift_pair_a09m310_streame_fermilab.sh
    10ceb788  packFF_pair_a09m310_streame_fermilab.py
    458d0789  packFF_pair_a09m310_streame_fermilab.sh

HISTORY: the comments of the earlier versions, moved out of the code on 2026-12-18.

--- FF: header of FF_production/fermilab/FF_covshift_boost_direction_fermilab_streame.py ---
#Fermilab version: FF_production/delta/FF_covshift_boost_direction_delta_streame.py with only this header and the paths changed.
#F_munu F_rhosigma correlator with a Wilson line along x, y or z, with HYP smearing or Wilson flow. Both are chosen on the command line:
#    python3 FF_covshift_boost_direction_fermilab_streame.py --config '{"cfg_n": 204, "num_cfg": 1}' --smear hyp  --boost_direction x
#    python3 FF_covshift_boost_direction_fermilab_streame.py --config '{"cfg_n": 204, "num_cfg": 1}' --smear flow --boost_direction z
#Job script: FF_covshift_boost_direction_fermilab.sh
#Merged from FF_covshift_oddeven_trimag_negative_direction_hyp.py and FF_covshift_oddeven_trimag_negative_direction_flow.py.
#The calculation at each smearing level is the block of those two files, unchanged.
#

--- job script: header of FF_production/fermilab/FF_covshift_boost_direction_fermilab.sh ---
# FF (FF_covshift_boost_direction_fermilab_streame.py) for the 800 stream-e cfgs (204, 210, ..., 4998) on Fermilab: one A100 (80 GB) of an lq2_gpu node per
# array task. The Fermilab copy of FF_production/delta/FF_covshift_boost_direction_delta.sh: the Fermilab header, environment and launcher (mpirun).
# The smearing and the direction come from two variables, both required:
#     SMEAR            hyp or flow      (hyp: 16 levels, lines 0..15;  flow: 41 levels of 10 steps of 0.01, lines 0..9)
#     BOOST_DIRECTION  x, y or z        (lattice axis of the Wilson line)
# Array task k does NCFG consecutive cfgs, starting at cfg 204 + 6 * NCFG * k. With NCFG = 10 (the default) the tasks 0-79 cover 204 .. 4998.
# --array must match NCFG: the last task with cfgs is 799 / NCFG (a task without cfgs exits at once).
#
# First test, one cfg (204):    sbatch --export=ALL,NCFG=1,SMEAR=hyp,BOOST_DIRECTION=z --array=0 FF_covshift_boost_direction_fermilab.sh
# then read the time per smearing level in the log ("SHIFT #204: ... secs"), set --time, and submit the rest:
#                               sbatch --export=ALL,SMEAR=hyp,BOOST_DIRECTION=x FF_covshift_boost_direction_fermilab.sh
# The 6 h limit is a guess for 10 cfgs (the old script took about 6 min per cfg for hyp on a Fermilab A100; flow not measured).
# A cfg is NOT skipped if its file exists: a task that is submitted again computes all its cfgs again.
# Output: one file per cfg, FF_opp_symmetric_asymmetric_<hyp0-15_w0-15 | flow0-40_w0-9>_boost<x|y|z>_cfg<cfg>.h5, in out_dir of the python script.
# About 0.45 GB per cfg for hyp and 0.73 GB for flow: 360 GB and 580 GB for 800 cfgs of one direction. Check "lfs quota -g gluonp0 /lustre2" first.
# The gauge files are the stream-e copies in /lustre2/gluonp0/sliu1/MILC (gauge_prefix of the python script): a task whose file is missing fails.
# Submit from the folder that holds the python script. Slurm opens the -o/-e files before this script starts: run "mkdir -p logs" first.

--- packer: header of FF_production/fermilab/packFF_byq_fermilab_streame.py ---
#Packs the gluon FF of the per-cfg files of FF_covshift_boost_direction_fermilab_streame.py per momentum transfer q, for the local analysis with the per-q 2pt of
#fermilab_package_byq_opt.py (the Fermilab copy of delta_package_byq_opt.py): one file per q with a cfg axis, the operator on all Lt time slices (no roll to any source).
#ONE packer for HYP and flow and for the three directions; both are chosen on the command line:
#    python3 packFF_byq_fermilab_streame.py --smear hyp --boost_direction x
#The Fermilab copy of FF_production/delta/packFF_byq_delta_streame.py: only this header and FF_DIR, SAVE_DIR changed. Every place that depends on the direction is marked DIRECTION, on the smearing SMEAR.
#The values are stored as they are on disk: volume sum with exp(+i 2pi/Ls q.x) at the start point x of the Wilson line, which runs from x to x - w
#along the boost direction. No centering phase is applied. Pair FF(q) with the 2pt of the same q and the same boost direction.
#q_pack_list is the same for every direction: the q of the files are labels as seen from the boost direction, (a, b, c) with c along the boost.
#All cfgs whose per-cfg file exists are packed; the number is in the file names (ncfg).
#Run it on Fermilab, CPU only.

--- packer job script: header of FF_production/fermilab/packFF_byq_fermilab.sh ---
#Packs every cfg that has an FF file with packFF_byq_fermilab_streame.py (one reader, little memory) on one GPU share of an lq2_gpu node; the GPU is not used,
#it is requested only because lq2_gpu is a GPU partition. The smearing and the direction come from two variables, both required.
#The Fermilab copy of FF_production/delta/packFF_byq_delta.sh: the Fermilab header and environment. Submit from this folder:
#    sbatch --export=ALL,SMEAR=hyp,BOOST_DIRECTION=x packFF_byq_fermilab.sh          (SMEAR hyp or flow; BOOST_DIRECTION x, y or z)
