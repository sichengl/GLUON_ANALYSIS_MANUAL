frontier_gauge_fix_a06m310 (written 2026-12-21): offline Coulomb gauge fixing of a06m310 (48^3 x 144) on Frontier.

WHAT
    Reads the raw MILC gauge files of a stream from /lustre/orion/lgt132/world-shared/DATA/MILC/a06m310/gauge_<stream>, fixes each to Coulomb gauge
    with PyQUDA's gauge.fixingOVR at the 2pt production settings, and writes the fixed field as a MILC file (the same format and file name as the
    raw file, single precision) to gauge_<stream>_coulomb. The Frontier 2pt can then read the fixed file instead of fixing the gauge in every job.
    Streams: a (file names l48144f211b672m0048m024m286a.<cfg>); add a stream to the ensemble table of the setup.

THE CODE
    main      gauge_fix_a06m310_frontier.py: per cfg: read (io.readMILCGauge, checksum, reunitarize 1e-6, as the 2pt), gauge.fixingOVR, theta
              (coulomb_gauge_theta, the 2pt's function), write (io.writeMILCGauge) under <name>.tmp_<job id>, read the temporary file back as the
              2pt reads it and check it, then rename it to the final name. One line per cfg in the record file.
    setup     setup_gauge_fix_a06m310_frontier.py: lattice, MPI grid [1, 1, 1, 8], the fixingOVR values, theta_max, read_back_max, folders,
              cfg_list(stream) = every complete raw file of the stream (size = MILC single precision + 96-byte header), sorted
    job       gauge_fix_a06m310_frontier.sh: one worker per 1 node(s), all workers at the same time (srun -w, -t STEP_TIME); worker w fixes
              CFGS_PER_WORKER cfgs from position ICFG_START + w * CFGS_PER_WORKER of cfg_list(STREAM); own PyQUDA environment
              ($HOME/sw/pyquda-own/env.sh), QUDA variables as the 2pt production
    theta     coulomb_smearing_boost_direction.py: byte copy of the 2pt production's (only coulomb_gauge_theta is used)

SETTINGS (the 2pt production values)
    fixingOVR(gauge_dir=3, Nsteps=80000, verbose_interval=500, relax_boost=1.7, tolerance=1e-12, reunit_interval=10, stopWtheta=1)
    theta_max = 2e-6: a cfg is written only if theta <= theta_max (the 2pt production skips cfgs above it)
    read_back_max = 1e-6: largest allowed |read back - field in memory| of a link entry (single precision rounding is ~6e-8)

WHAT HAPPENS TO A CFG (record file /lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/gauge_fix_records/a06m310/gauge_fix_<stream>.txt)
    SKIP   its fixed file exists: a file under the final name is always complete and checked, so a job can be resubmitted over the same range
    HELD   theta > theta_max after the fixing: no file; the record line gives theta
    BAD    the temporary file read back differs from the field in memory (> read_back_max) or its theta > theta_max: kept as <name>.bad_<job id>
    FIXED  the file is published; the line gives theta, the theta read back, max |diff|, the plaquette before and after (gauge invariant) and times
    If the reader itself stops with an error (checksum, reunitarization), all ranks of that worker abort and only <name>.tmp_<job id> is left.
    A worker killed by its time limit also leaves only a .tmp file. Delete .tmp_* files of finished jobs; the next run redoes those cfgs.

RUN (from this folder)
    mkdir -p logs && STREAM=a ICFG_START=0 sbatch --time=02:00:00 -N 10 gauge_fix_a06m310_frontier.sh
    about 13 min per cfg at 80000 steps (estimate: the a09 time x the volume ratio 3.4; not measured): CFGS_PER_WORKER defaults to 6, so -N 10 covers 60 cfgs; the next job starts at ICFG_START + that number.
    Set CFGS_PER_WORKER=... or STEP_TIME=... at submission to change them. Logs: logs/gauge_fix_a06m310_frontier_<job>.out (the job) and
    logs/gauge_fix_a06m310_stream<stream>_<job>_w<worker>.out (each worker, with QUDA's theta every 500 steps).
    Fixed file size = raw file size (about 6.1 GB per cfg).

CHECKED WITHOUT A GPU (2026-12-21, scratchpad gfix/)
    Mock on the Mac: real PyQUDA readers and writers (pyquda_io MILC) and the real coulomb_gauge_theta, one rank per worker, 4^3 x 8 lattice,
    fake srun and scontrol; each raw file is a random gauge transformation of a field in exact Coulomb gauge, and the fixingOVR stand-in undoes it.
    - a09m310 stream e: FIXED 204, 210, 222; HELD 216 (stand-in left unfixed); BAD 228 (write changed one link by an SU(3) rotation: caught by
      max |diff| 1e-2 and kept as .bad); the incomplete raw file 234 not listed; resubmission: SKIP 204, 210, 222, FIXED 216 and 228.
    - a06m310 stream a: a non-unitary write of 216 made the reader stop: that worker aborted, only 216.tmp was left, the other worker went on;
      resubmission fixed 216 and skipped the rest.
    - a04m310: two workers on two nodes each (srun -w node0,node1 and node2,node3), all FIXED.
    - Independent check of every published file (pyquda_io reader, numpy theta): equal to the exact Coulomb-gauge field to <= 6.2e-8,
      theta ~1e-14, file size = raw file size.

NOT CHECKED
    anything on Frontier: QUDA's fixingOVR on real fields, MPI over 8 or 16 GCDs, the times per cfg (a06 and a04 are estimates), concurrent srun
    workers, the write permission in world-shared, the own PyQUDA environment with this code.

FILES (md5, first 8 characters)
    8c886d55  gauge_fix_a06m310_frontier.py
    17721fd4  setup_gauge_fix_a06m310_frontier.py
    1b44d23c  gauge_fix_a06m310_frontier.sh
    86169bf4  coulomb_smearing_boost_direction.py
