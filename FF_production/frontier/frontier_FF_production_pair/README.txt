frontier_FF_production_pair (written 2026-12-21): the gluon operator F W F with the q list of the pair-layout 2pt, on Frontier, ONE code for every
ensemble, stream and boost direction. The gauge input is a Coulomb-gauge-fixed file of gauge_<stream>_coulomb (GLU or PyQUDA, see THE GAUGE FILES).

THE CODE
    FF        FF_covshift_pair_frontier.py: arguments --ensemble --stream --smear --boost_direction --icfg --n
    setup     setup_FF_pair_frontier.py: lattice, MPI grid and streams of every ensemble, folders, file names, cfg_list(ensemble, stream)
    job       FF_covshift_pair_frontier.sh: ENSEMBLE, STREAM, SMEAR, BOOST_DIRECTION and ICFG_START are all required; environment and srun workers
              as in 2pt_production/frontier/gauge_fixing_frontier (own PyQUDA build, $HOME/sw/pyquda-own/env.sh)
    packer    packFF_pair_frontier.py and packFF_pair_riker.sh (runs on Riker): one file per q of q_list (top of the packer), of --q, or of every q (--q all),
              with the smearing levels of level_list (top of the packer: hyp 4-8, flow 10-40 in steps of 5), of --levels, or every level (--levels all)
    base      ../old_production_code/a09m310/frontier_FF_production_pair_a09m310_stream_e (main 02c3fbae). The calculation at every smearing level
              and Wilson line is the base's. Changed: ensemble and stream are arguments, the gauge input, the time split over GCDs, one cfg in
              memory at a time, finished cfgs are skipped, files are written as .tmp and renamed.

ENSEMBLES AND STREAMS
    a09m310   32^3 x 96    streams a, b, c, d, e     8 GCDs, 1 node per cfg
    a06m310   48^3 x 144   stream a                  8 GCDs, 1 node per cfg
    a04m310   64^3 x 192   stream unknownstream     16 GCDs, 2 nodes per cfg
    All ensembles use the same levels in lattice units: hyp 0-15 steps with w = 0-15, flow time 0-4.0 a^2 in steps of 0.1 with w = 0-9. These are
    the a09 values; the same numbers are shorter in fm on a06 and a04.

THE GAUGE FILES
    gauge_format in the setup chooses the file, as in the 2pt setups (2026-12-22, user); both are in <ensemble>/gauge_<stream>_coulomb:
        "nersc"   <name>_nersc.<cfg>, fixed with GLU, double precision (2pt_production/riker/gauge_fixing/riker_gauge_fix_glu). The value now.
        "milc"    <name>.<cfg>, fixed with PyQUDA, single precision (2pt_production/frontier/gauge_fixing_frontier)
    The operator is gauge invariant, so both files and the raw file give the same numbers up to the rounding of the files.

    ICFG_START counts in the list of complete raw files of gauge_<stream>, as in the gauge-fixing job. A cfg without a fixed file is skipped with
    a line in the log. The raw folder must stay in place, because the list is made from it (the packer uses it too).

THE SMEARING LEVELS (2026-12-22)
    level_list and w_list in the setup are the levels and Wilson-line lengths that are computed and saved. Now: all of them, as before. With the levels
    the packer keeps, {"hyp": [4, 5, 6, 7, 8], "flow": [10, 15, 20, 25, 30, 35, 40]} and w 0-9, a cfg of a09m310 takes 0.88 GB per direction instead of
    4.90 GB (hyp + flow). Other levels then need a new FF run. The levels are in the file names (hyp4-8_w0-9), so the two never mix.

THE q LIST (133, units of 2pi/L, labels as seen from the boost direction, q = 0 first)
    |qx|, |qy| <= 2 at qz = 0, +-1, +-2 (125 q); (+-3,+-1), (+-1,+-3) at qz = 0 (8): the q of all pairs of the 2pt pair setups.

OUTPUT (under /lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/FF_production)
    files   FF_data/<ensemble>_stream<stream>_pair_direction_<d>/FF_<ensemble>_stream<stream>_opp_pair_<hyp0-15_w0-15 | flow0-40_w0-9>_direction_<d>_cfg<cfg>.h5
            corr (cfg, munu, rhosig, level, w, q, t) and qlist. For a04m310 the tag is a04m310_unknownstream.
    size    per cfg, hyp / flow: a09m310 1.88 / 3.01 GB, a06m310 2.8 / 4.5 GB, a04m310 3.8 / 6.0 GB
    packs   <ensemble>_FF_pair_byq_stream<stream>_direction_<d>/

RUN (from this folder)
    first test, one cfg:
        mkdir -p logs && ENSEMBLE=a09m310 STREAM=e BOOST_DIRECTION=z SMEAR=hyp ICFG_START=0 CFGS_PER_WORKER=1 sbatch --time=02:00:00 -N 1 FF_covshift_pair_frontier.sh
    a04m310 needs an even -N. The next job starts at ICFG_START + workers x CFGS_PER_WORKER.
    pack (on Riker):
        mkdir -p logs && ENSEMBLE=a09m310 STREAM=e BOOST_DIRECTION=z SMEAR=hyp sbatch --time=02:00:00 packFF_pair_riker.sh --q 0,0,0 -2,0,0 2,-1,-2
        without --q: the q_list at the top of packFF_pair_frontier.py; --q all: every q of the files
        without --levels: the level_list there; --levels 0 4 8: these levels; --levels all: every level of the files (hyp 0-15, flow 0-40)
        The levels are in the file names (hyp4-8, flow10-40step5) and in the datasets hyp_list / flow_list: find a level by its value there,
        not by its position. The a09m310 names equal those of the earlier direction-x packs: keep the two in different folders.

CHECKED WITHOUT A GPU (2026-12-21)
    CPU mock (numpy stand-ins for cupy and PyQUDA, 4^3 x 8 lattice, random links, all smearing levels and Wilson lines, 2 cfgs), hyp along z and x,
    flow along y. This code read a gauge-transformed copy of the field that the base code read:
    - corr equals the base's at all 133 q to 4e-14 (largest value 22), with 1 rank and with the time axis split over 2 ranks;
    - a06m310, a04m310 and a09m310 stream b find their files and names and give the same numbers on the small lattice;
    - finished cfgs and cfgs without a fixed file are skipped; the packs of all 133 q equal corr.
    Packer with --levels (Python 3.9, random files with 8 q, all three ensembles): the default levels, single, uneven and all levels equal corr;
    with levels 0-8 (hyp) and 0-40 (flow) the packs equal those of the packer before --levels; wrong levels are refused before anything is written.
    The job script was run with stand-ins for srun and scontrol: nodes, ranks and cfg ranges of every worker.

CHECKED WITHOUT A GPU (2026-12-22, gauge_format and level_list)
    The same mock, hyp along z and x, flow along y, 1 and 2 ranks: with "milc" the output is bitwise that of the code before; with "nersc" (another gauge
    of the same field) it agrees to 3e-14; a run with the packer's levels equals these levels of the full run bitwise and gives the same packs; a cfg
    without a file of the chosen format is skipped. The call of io.readNERSCGauge is that of the 2pt.

NOT CHECKED
    anything on a GPU: QUDA's HYP, flow and loops with the time axis split over GCDs, memory, time (CFGS_PER_WORKER=5 is a guess) and this
    environment for FF. The first test should compare one a09m310 stream e cfg with its earlier FF file, at the q that both have.

FILES (md5, first 8 characters)
    dac52c12  FF_covshift_pair_frontier.py
    4ce7a460  packFF_pair_frontier.py
    5cb821f1  setup_FF_pair_frontier.py
    b2b8aff1  FF_covshift_pair_frontier.sh
    2ac059b9  packFF_pair_riker.sh
