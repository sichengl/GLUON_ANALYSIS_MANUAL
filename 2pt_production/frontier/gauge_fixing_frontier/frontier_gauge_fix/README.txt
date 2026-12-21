frontier_gauge_fix (written 2026-12-21): offline Coulomb gauge fixing on Frontier, one code for a09m310, a06m310 and a04m310.

WHAT
    Reads the raw MILC gauge files of one stream of one ensemble from /lustre/orion/lgt132/world-shared/DATA/MILC/<ensemble>/gauge_<stream>,
    fixes each to Coulomb gauge with PyQUDA's gauge.fixingOVR at the 2pt production settings, and writes the fixed field as a MILC file (the same
    format and file name as the raw file, single precision) to <ensemble>/gauge_<stream>_coulomb. The Frontier 2pt can then read the fixed file
    instead of fixing the gauge in every job.

THE CODE
    main      gauge_fix_frontier.py --ensemble <a09m310|a06m310|a04m310> --stream <s> --icfg <i> --n <n>: per cfg: read (io.readMILCGauge,
              checksum, reunitarize 1e-6, as the 2pt), gauge.fixingOVR, theta (coulomb_gauge_theta, the 2pt's function), write (io.writeMILCGauge)
              under <name>.tmp_<job id>, read the temporary file back as the 2pt reads it and check it, then rename it to the final name.
              One line per cfg in the record file.
    setup     setup_gauge_fix_frontier.py: the fixingOVR values, theta_max, read_back_max (the same for every ensemble), the ensemble table
              (lattice, MPI grid, streams and file names), the folders, cfg_list(ensemble, stream) = every complete raw file of the stream
              (size = MILC single precision + 96-byte header), sorted
    job       gauge_fix_frontier.sh: ENSEMBLE, STREAM and ICFG_START required. One worker per NODES_PER_WORKER nodes (set per ensemble), all at
              the same time (srun -w, -t STEP_TIME); worker w fixes CFGS_PER_WORKER cfgs from position ICFG_START + w * CFGS_PER_WORKER of
              cfg_list(ENSEMBLE, STREAM); own PyQUDA environment ($HOME/sw/pyquda-own/env.sh), QUDA variables as the 2pt production
    theta     coulomb_smearing_boost_direction.py: byte copy of the 2pt production's (only coulomb_gauge_theta is used)

THE ENSEMBLES
    ensemble  lattice       grid            nodes/worker  cfgs/worker  time per cfg (80000 steps)                       streams (file name before .<cfg>)
    a09m310   32^3 x 96     [1, 1, 1, 8]    1             20           about 4 min (2.9 ms per step on 8 GCDs, measured)  a b c d e (l3296f211b630m0074m037m440<s>)
    a06m310   48^3 x 144    [1, 1, 1, 8]    1             6            about 13 min (estimate: a09 x volume ratio 3.4)    a (l48144f211b672m0048m024m286a)
    a04m310   64^3 x 192    [1, 1, 1, 16]   2             2            about 33 min (estimate: 613 s / 25000 steps, 2 nodes)  unknownstream (l64192f211b700m00316m0158m188)
    a04m310 uses the 2pt production's stream name, so its folders are gauge_unknownstream and gauge_unknownstream_coulomb; a new stream or a
    different folder name is one entry in the "streams" table of the setup. Fixed file size = raw file size: a09 1.2 GB, a06 6.1 GB, a04 14.5 GB.

SETTINGS (the 2pt production values)
    fixingOVR(gauge_dir=3, Nsteps=80000, verbose_interval=500, relax_boost=1.7, tolerance=1e-12, reunit_interval=10, stopWtheta=1)
    theta_max = 2e-6: a cfg is written only if theta <= theta_max (the 2pt production skips cfgs above it)
    read_back_max = 1e-6: largest allowed |read back - field in memory| of a link entry (single precision rounding is ~6e-8)

OUTPUT
    fixed files   /lustre/orion/lgt132/world-shared/DATA/MILC/<ensemble>/gauge_<stream>_coulomb/<file name>.<cfg>
    records       /lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/gauge_fix_records/<ensemble>/gauge_fix_<stream>.txt, one line per cfg:
                  SKIP   its fixed file exists (a file under the final name is always complete and checked, so a job can be resubmitted)
                  HELD   theta > theta_max after the fixing: no file
                  BAD    the temporary file read back differs from the field in memory (> read_back_max) or its theta > theta_max: kept as <name>.bad_<job id>
                  FIXED  published; the line gives theta, the theta read back, max |diff|, the plaquette before and after (gauge invariant) and times
                  If the reader itself stops with an error (checksum, reunitarization), all ranks of that worker abort and only <name>.tmp_<job id> is
                  left; a worker killed by its time limit also leaves only a .tmp file. Delete .tmp_* files of finished jobs; the next run redoes them.
    logs          logs/gauge_fix_frontier_<job>.out (the job), logs/gauge_fix_<ensemble>_stream<stream>_<job>_w<worker>.out (each worker, with
                  QUDA's theta every 500 steps); runs/gauge_fix_<ensemble>_stream<stream>_<job>/ (copies of what ran)
    caches        2pt_production/.cache/quda_gauge_fix_<ensemble>_<8|16>gcd (QUDA tuning), cupy_cache/<job>, tmp/<job> in the scratch area

RUN (from this folder)
    mkdir -p logs && ENSEMBLE=a09m310 STREAM=e ICFG_START=0 sbatch --time=02:00:00 -N 10 gauge_fix_frontier.sh
    -N 10 covers 200 cfgs for a09m310, 60 for a06m310, 10 for a04m310 (5 workers of 2 nodes); the next job starts at ICFG_START + that number.
    Set CFGS_PER_WORKER=... or STEP_TIME=... at submission to change them.

CHECKED WITHOUT A GPU (2026-12-21, scratchpad gfix/)
    Mock on the Mac: real PyQUDA readers and writers (pyquda_io MILC) and the real coulomb_gauge_theta, one rank per worker, 4^3 x 8 lattice,
    fake srun and scontrol; each raw file is a random gauge transformation of a field in exact Coulomb gauge, and the fixingOVR stand-in undoes it.
    - all three ensembles through this one job script: every cfg FIXED; a04m310 ran two workers of two nodes each.
    - the link data of every fixed file equals that of the earlier three separate codes (frontier_gauge_fix_<ensemble>) on the same raw
      files; only the MILC header (it holds the write time) differs.
    - a09m310: HELD 216 (stand-in left unfixed), BAD 228 (write changed one link by an SU(3) rotation: max |diff| 1e-2, kept as .bad);
      resubmission: SKIP 204, 210, 222, FIXED 216 and 228. a06m310: a non-unitary write made the reader stop: that worker aborted with only
      210.tmp left, the other worker went on. The incomplete raw file 234 was never listed.
    - --stream e with --ensemble a06m310: refused by argparse; no ENSEMBLE or ENSEMBLE=a12m310: refused by the job script.
    - independent check of every published file (pyquda_io reader, numpy theta): equal to the exact Coulomb-gauge field to <= 6.2e-8,
      theta ~1e-14, file size = raw file size.

NOT CHECKED
    anything on Frontier: QUDA's fixingOVR on real fields, MPI over 8 or 16 GCDs, the times per cfg (a06 and a04 are estimates), concurrent srun
    workers, the write permission in world-shared, the own PyQUDA environment with this code.

FILES (md5, first 8 characters)
    f6b4790f  gauge_fix_frontier.py
    b71b1890  setup_gauge_fix_frontier.py
    d74f5a93  gauge_fix_frontier.sh
    86169bf4  coulomb_smearing_boost_direction.py
