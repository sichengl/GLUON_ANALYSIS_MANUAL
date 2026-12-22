riker_gauge_fix_glu (written 2026-12-22, projection to SU(3) added the same day): offline Coulomb gauge fixing with GLU on Riker, one code for a09m310, a06m310 and a04m310.

WHAT
    Reads the raw MILC gauge files of one stream from /lustre/orion/lgt132/world-shared/DATA/MILC/<ensemble>/gauge_<stream>, fixes each to
    Coulomb gauge with GLU (github.com/RJHudspith/GLU, commit c159bbf, double precision, Fourier accelerated conjugate gradient) and writes
    the fixed field to <ensemble>/gauge_<stream>_coulomb, the folder of the PyQUDA code (frontier/gauge_fixing_frontier/frontier_gauge_fix):
        <name>.<cfg>         MILC, single precision, fixed with PyQUDA's fixingOVR    (gauge_format = "milc" in the 2pt setups)
        <name>_nersc.<cfg>   NERSC, double precision, fixed with GLU (this code)      (gauge_format = "nersc" in the 2pt setups)
    The two names never collide, so both kinds can be in the folder. The links are those before HYP.

PROJECTION TO SU(3) BEFORE THE GAUGE FIXING: SWITCH project_su3 IN THE SETUP (2026-12-22, user)
    project_su3 = True (default) projects, project_su3 = False does not. Use one setting for all streams of an ensemble. The file names are the same for
    both, so the job (and --list) stops if the output folder has files made with the other setting: remove those first.
    The raw files are single precision, so their links are SU(3) only to about 1e-7. The first version of this code (Riker jobs 243196-243200) let GLU read
    them itself; GLU made the links SU(3) only after the gauge fixing. project_su3 = False still does this. With True this code reads the raw file, projects every link to SU(3) with the operations of
    PyQUDA's reader (row 1 normalized, row 2 made orthogonal and normalized, row 3 from rows 1 and 2) and writes the result to projected.nersc in the
    work folder. GLU reads that file bit for bit and fixes it. This is what the patched GLU of batches 240615 and 241107 did; no patched GLU is needed.
    Effect: the links move by at most about 1e-7 and the plaquette of every site is the one of the 2pt's reader to about 1e-15 (before: 9e-8). On some time slices
    GLU then ends in another Gribov copy (cfg 210 of a09m310 stream e: 11 of 96), so files of the two versions must not be mixed.
    The label in the header of the fixed file tells the setting: ENSEMBLE_LABEL = <ensemble>_<stream>_<cfg>_projected, without _projected for False.

THE CODE
    main      gauge_fix_glu_riker.py: per cfg read the raw file and project it (as the 2pt reads it), run GLU on the projected links, check GLU's log and file, rename
    setup     setup_gauge_fix_glu_riker.py: GLU's values, the limits of the checks, the ensemble table, folders and file names
    job       gauge_fix_glu_riker.sh: ENSEMBLE, STREAM, ICFG_START and NCFG required; 8 ranks per node, one GLU with 16 threads per rank
    GLU       $HOME/software/GLU/riker/ready/bin/GLU (built before; its sha256 is checked), numpy from $HOME/riker_pack_venv

SETTINGS (those of the Riker batches 240061, 240615 and 241107)
    GFTYPE COULOMB, ACCURACY 14 (every time slice to 1e-14), MAX_ITERS 10000, GF_TUNE 0.08, no random start, SEED = cfg
    GLU reads the projected links in double precision (HEADER = NERSC in its input card), or the raw file (HEADER = MILC) with project_su3 = False. The GLU program is the unpatched one of batch 240061.

CHECKS BEFORE A FILE GETS ITS FINAL NAME
    raw file: MILC checksum, links within 1e-6 of SU(3)
    projected links: GLU finds the checksum, plaquette and link trace that this code wrote
    GLU log: every time slice "Stopped by convergence" at <= 1e-14
    fixed file: NERSC checksum, theta of the worst time slice <= 1e-12 (the theta of the 2pt), |plaquette fixed - raw| <= 1e-7, SU(3) to 1e-10
    A failed cfg gets a FAILED line, keeps its .tmp_<job> file and GLU log, and does not stop the others. The job then ends with exit code 1.

OUTPUT
    fixed files   see WHAT. Size per cfg: a09m310 1.8 GB, a06m310 9.2 GB, a04m310 29 GB (twice the MILC file)
    records       <scratch>/gauge_fix_records/<ensemble>/gauge_fix_glu_<stream>.txt, one line per cfg (FIXED or FAILED)
    GLU logs      <scratch>/gauge_fix_glu_work/<ensemble>/stream<stream>/<job>/cfg<cfg>/ (coulomb.in, glu.log)
    with project_su3 = True projected.nersc in the same folder while GLU runs (a09m310 1.8 GB per cfg); removed when the cfg is finished, kept if it failed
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
        Writing and reading the projected links comes on top (not measured yet).
    a06m310, a04m310: never run with GLU. One run of 1-2 cfgs first, with a long --time; the limits glu_timeout in the setup are guesses.

CHECKED WITHOUT RIKER (2026-12-22, Mac)
    This job script and main with the real GLU (Mac build of the same commit), 8 ranks through a stand-in for srun, lattices 4^3 x 8, 6^3 x 16 (first version 6^3 x 12) and
    8^3 x 16 in place of the three ensembles, synthetic raw files of both byte orders:
    - 14 files fixed, theta 1.0e-16 to 2.0e-16; the links equal those of the patched GLU of batch 240615 (row mode, built from the same source) bit for bit, 14 of 14;
      with project_su3 = False those of its control mode (raw links) bit for bit, 14 of 14; the switch changed on a folder with files: the job stops
    - the projected links equal PyQUDA's io.readMILCGauge(checksum=True, reunitarize_sigma=1e-6) bit for bit (also on 32^3 x 16)
    - PyQUDA's own NERSC reader accepts the files with its checksum, link trace and plaquette checks on; the production coulomb_gauge_theta gives the same
      theta; plaquettes and Polyakov loops at every site equal the raw ones to 6e-15
    - a projected.nersc damaged before GLU reads it: FAILED, as it should
    - with the first version, unchanged code: refused or marked FAILED as they should: damaged raw file, raw file still being copied, slice without convergence, GLU over its time
      limit, changed GLU binary, Frontier shell, missing or wrong arguments. Resubmission does only what is left. A PyQUDA file stays untouched.

NOT CHECKED
    this version on Riker. First check there: cfg 210 of a09m310 stream e must have CHECKSUM = f22a1d14, the file of batch 240615 (row).
    a06m310 and a04m310 at their real size.

FILES (md5, first 8 characters)
    27bc11d3  gauge_fix_glu_riker.py
    3f1d057a  setup_gauge_fix_glu_riker.py
    b9dae91e  gauge_fix_glu_riker.sh
