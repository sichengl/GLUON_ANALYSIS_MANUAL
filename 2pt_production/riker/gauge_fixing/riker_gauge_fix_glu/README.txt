riker_gauge_fix_glu (written 2026-12-22): offline Coulomb gauge fixing with GLU on Riker, one code for a09m310, a06m310 and a04m310.

WHAT
    Reads the raw MILC gauge files of one stream from /lustre/orion/lgt132/world-shared/DATA/MILC/<ensemble>/gauge_<stream>, fixes each to
    Coulomb gauge with GLU (github.com/RJHudspith/GLU, commit c159bbf, double precision, Fourier accelerated conjugate gradient) and writes
    the fixed field to <ensemble>/gauge_<stream>_coulomb, the folder of the PyQUDA code (frontier/gauge_fixing_frontier/frontier_gauge_fix):
        <name>.<cfg>         MILC, single precision, fixed with PyQUDA's fixingOVR    (gauge_format = "milc" in the 2pt setups)
        <name>_nersc.<cfg>   NERSC, double precision, fixed with GLU (this code)      (gauge_format = "nersc" in the 2pt setups)
    The two names never collide, so both kinds can be in the folder. The links are those before HYP.

THE CODE
    main      gauge_fix_glu_riker.py: per cfg read the raw file (as the 2pt reads it), run GLU, check GLU's log and file, rename
    setup     setup_gauge_fix_glu_riker.py: GLU's values, the limits of the checks, the ensemble table, folders and file names
    job       gauge_fix_glu_riker.sh: ENSEMBLE, STREAM, ICFG_START and NCFG required; 8 ranks per node, one GLU with 16 threads per rank
    GLU       $HOME/software/GLU/riker/ready/bin/GLU (built before; its sha256 is checked), numpy from $HOME/riker_pack_venv

SETTINGS (those of the Riker batches 240061, 240615 and 241107)
    GFTYPE COULOMB, ACCURACY 14 (every time slice to 1e-14), MAX_ITERS 10000, GF_TUNE 0.08, no random start, SEED = cfg
    GLU reads the raw single precision links itself. Batches 240615 and 241107 used a patched GLU that first made the links exactly SU(3)
    (row projection); this code uses the unpatched GLU of batch 240061.

CHECKS BEFORE A FILE GETS ITS FINAL NAME
    raw file: MILC checksum, links within 1e-6 of SU(3)
    GLU log: every time slice "Stopped by convergence" at <= 1e-14
    fixed file: NERSC checksum, theta of the worst time slice <= 1e-12 (the theta of the 2pt), |plaquette fixed - raw| <= 1e-7, SU(3) to 1e-10
    A failed cfg gets a FAILED line, keeps its .tmp_<job> file and GLU log, and does not stop the others. The job then ends with exit code 1.

OUTPUT
    fixed files   see WHAT. Size per cfg: a09m310 1.8 GB, a06m310 9.2 GB, a04m310 29 GB (twice the MILC file)
    records       <scratch>/gauge_fix_records/<ensemble>/gauge_fix_glu_<stream>.txt, one line per cfg (FIXED or FAILED)
    GLU logs      <scratch>/gauge_fix_glu_work/<ensemble>/stream<stream>/<job>/cfg<cfg>/ (coulomb.in, glu.log)
    job logs      logs/gauge_fix_glu_riker_<job>.out and .err; runs/gauge_fix_glu_<ensemble>_stream<stream>_<job>/ (copies of what ran, cfgs.txt)
    <scratch> = /lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL. Delete .tmp_* files of finished jobs by hand.

RUN (on riker.olcf.ornl.gov, from this folder; not from a Frontier shell)
    what is done and what is left (login node):
        env -u PYTHONPATH $HOME/riker_pack_venv/bin/python gauge_fix_glu_riker.py --ensemble a09m310 --stream e --list
    first test, 8 cfgs:
        mkdir -p logs && ENSEMBLE=a09m310 STREAM=e ICFG_START=0 NCFG=8 sbatch --time=00:30:00 gauge_fix_glu_riker.sh
    a whole stream on one node (finished cfgs are left out, so the same command continues a stopped job):
        mkdir -p logs && ENSEMBLE=a09m310 STREAM=e ICFG_START=0 NCFG=all sbatch --time=06:00:00 gauge_fix_glu_riker.sh
    Do not run two jobs on the same cfgs at the same time.

TIME
    a09m310: 50 cfgs took 781 s on one node (batch 240061), so about 3.5 hours and 3.5 node-hours for 800 cfgs.
    a06m310, a04m310: never run with GLU. One run of 1-2 cfgs first, with a long --time; the limits glu_timeout in the setup are guesses.

CHECKED WITHOUT RIKER (2026-12-22, Mac)
    This job script and main with the real GLU (Mac build of the same commit), 8 ranks through a stand-in for srun, lattices 4^3 x 8, 6^3 x 12 and
    8^3 x 16 in place of the three ensembles, synthetic raw files of both byte orders:
    - 14 files fixed, theta 2.2e-15 to 2.5e-15; PyQUDA's own NERSC reader accepts them with its checksum, link trace and plaquette checks on;
      the production coulomb_gauge_theta gives the same theta; plaquettes and Polyakov loops at every site equal the raw ones to 1.7e-7
    - refused or marked FAILED as they should: damaged raw file, raw file still being copied, slice without convergence, GLU over its time
      limit, changed GLU binary, Frontier shell, missing or wrong arguments. Resubmission does only what is left. A PyQUDA file stays untouched.

NOT CHECKED
    this folder on Riker: write permission from Riker compute nodes in gauge_<stream>_coulomb, the time on a full node, a06m310 and a04m310.

FILES (md5, first 8 characters)
    a2d31189  gauge_fix_glu_riker.py
    28d57ae5  setup_gauge_fix_glu_riker.py
    b9dae91e  gauge_fix_glu_riker.sh
