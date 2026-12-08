a04m310 pion mass tuning with a NEW MULTIGRID SETUP FOR EVERY CFG ("FRESH MG", written 2026-12-05). The earlier files of this folder are unchanged.

WHY
All six mass jobs of the first scan (24900323-28) finished their first cfg and died at the second: on the second dirac.loadGauge PyQUDA refreshes the
previous cfg's multigrid (updateMultigridQuda) instead of building a new one, and that refresh diverged on every rank ("MG level 1 (GPU): ERROR:
Solver appears to have diverged for n = 0"; also once in the 12-node 2pt test 24715818). The first cfg of a job, with a new setup, never failed.

WHAT CHANGED
    pion_point_delta_a04m310_freshmg.py   renamed copy of pion_point_delta_a04m310.py (md5 3942d40d) + one line before dirac.loadGauge(gauge):
                                              dirac.multigrid.destroy()
                                          (PyQUDA 0.10.54, dirac/general.py: destroy() frees the multigrid and sets it to None, so the following
                                          loadGauge calls newMultigridQuda, as on the first cfg). Header lines added. Marked FRESH MG.
    pion_point_delta_a04m310_freshmg.sh   renamed copy of pion_point_delta_a04m310.sh (md5 5a91c812): SCRIPT and SUBMIT names, header. Marked FRESH MG.
Same setup (setup_pion_mass_tuning_delta_a04m310.py), same output folders and file names: the cfgs already saved (cfg 1002 at every mass, also
1008 at -0.022) are skipped. The fit script (fit_pion_mass_delta_a04m310.py) is unchanged; with MASSES_IN_CHIRAL_FIT = None it fits the masses
complete on the most cfgs.

MASSES
First look from cfg 1002 alone (2026-12-05, t_src jackknife, not a result): a M_pi = 0.150 / 0.131 / 0.109 / 0.097 / 0.090 / 0.083 at
m = -0.022 / -0.026 / -0.030 / -0.032 / -0.033 / -0.034; a straight line in (a M_pi)^2 gives m_crit ~ -0.0392 and a M_pi = 0.068 at m ~ -0.0357,
lighter than every mass run so far. So this scan runs -0.032, -0.033, -0.034, -0.035, -0.036, -0.037 (three on each side of the target) on all
10 cfgs. -0.022, -0.026, -0.030 keep what they have. -0.038 is left out (a M_pi ~ 0.04, M_pi L ~ 2.5, close to m_crit).

RUN (on Delta, from this folder; the submit block of 2026-12-05 does this)
    1. test, two cfgs in one job at a new mass: MASS=-0.036 NCFG=2 sbatch --parsable --time=00:40:00 pion_point_delta_a04m310_freshmg.sh
       cfg 1002 gets the first setup, cfg 1008 the destroy + new setup that failed before as a refresh.
    2. the scan, held until the test ends without an error (--dependency=afterok):
       for MASS in -0.032 -0.033 -0.034 -0.035 -0.036 -0.037; do MASS=$MASS sbatch --dependency=afterok:<test job> pion_point_delta_a04m310_freshmg.sh; done
       If the test fails, these six stay pending with "DependencyNeverSatisfied": scancel them.

COST (estimate)
Test: ~12 minutes on 12 nodes = ~10 charged h. Scan: ~5-7 minutes per cfg (more solver iterations at the lighter masses: max 10 at -0.022,
13 at -0.034 on cfg 1002), 9 or 10 cfgs per mass, 48 GPUs: ~250-350 charged h for the six. Each job has the 3 h limit of the job script.

READ (from this folder)
    sacct -X -j <jobs> -o JobID,State,ExitCode,Elapsed
    grep -E "READ GAUGE|END CFG|SKIP CFG" logs/pion_a04m310_<job>.out        every cfg reaches END CFG; no "diverged" / "ERROR"
    python3 ../../../../tools/check_solver_convergence.py logs/pion_a04m310_<job>.out      bad solves 0, maxiter hits 0
    ls /work/hdd/biqz/sliu54/2pt_production/a04m310_valence_tuning/pion_a04m310_point_m-0.03*_csw1.03144/cfg*/ | ...   8 npz per cfg
    python3 fit_pion_mass_delta_a04m310.py      the pion mass per bare mass, the chiral fit and the bare mass at a M_pi = 0.068

CHECKED WITHOUT A GPU (2026-12-05)
    diff against the old files: only the lines above. PyQUDA 0.10.54's own Multigrid class and loadMultigrid run with the QUDA calls recorded:
    old loop cfg 1002 new, 1008 update, 1014 update; FRESH MG loop 1002 new, 1008 destroy + new, 1014 destroy + new. Job script with stub
    commands: srun -N 12 -n 48 ... pion_point_delta_a04m310_freshmg.py --icfg 0 --n 2 (NCFG=2) or --n 10; run folder holds the new script, the
    setup, pt2_comm_tools.py, the job script and the log links; an empty MASS is refused. The chained submit line with stub sbatch: the test
    first, then six jobs with --dependency=afterok:<test>.
NOT CHECKED: anything on a GPU (that is what the test job is for).
