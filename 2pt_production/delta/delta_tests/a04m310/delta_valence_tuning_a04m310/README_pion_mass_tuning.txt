a04m310 bare light mass tuning on Delta (Sergey's plan): the pion mass at several bare masses near the chiral limit, then a fit of
(a M_pi)^2 = A (m - B) and the bare mass at which a M_pi = 0.068, the sea pion of the ensemble in lattice units
(MILC arXiv:1712.09262: 315 MeV at a = 0.04259 fm).

Files (written 2026-12-01; the plaquette files of this folder are unchanged):
  setup_pion_mass_tuning_delta_a04m310.py  12 gpuA100x4 nodes, grid [1,1,1,48], c_SW 1.03144, 10 cfgs (1002-1056), 32 point sources per cfg,
                                           the bare mass from the environment (MASS), output /work/hdd/biqz/sliu54/2pt_production/a04m310_valence_tuning
  pion_point_delta_a04m310.py              the pion 2pt with point sources: copy of the Frontier a06 script (header, setup import, make_dirac_nocheck)
  pion_point_delta_a04m310.sh              the job: one bare mass per job, all 10 cfgs, 3 h limit
  fit_pion_mass_delta_a04m310.py           the pion mass per bare mass and the chiral fit (numpy; matplotlib for the plots)

1. One job per bare mass, from this folder (Sergey's three first; more points below and around the target are cheap to add):
       mkdir -p logs
       for MASS in -0.020 -0.022 -0.024 -0.028 -0.032 -0.036; do MASS=$MASS sbatch pion_point_delta_a04m310.sh; done
   Each job: about 1 h on 12 nodes (48 charged h per hour). A job stopped at its time limit continues when submitted again with the same MASS.
   A first test with one cfg:  MASS=-0.022 NCFG=1 sbatch --time=00:40:00 pion_point_delta_a04m310.sh
2. Check every solve converged (no multigrid self-test in these runs):
       python3 ../../../../tools/check_solver_convergence.py logs/pion_a04m310_<jobid>.out
3. Fit (on Delta, or on the laptop with --data/--out after copying the pion_a04m310_point_m* folders):
       python3 fit_pion_mass_delta_a04m310.py
   It prints a M_pi per mass, A, B = m_crit and the bare mass at the target (linear, and quadratic as a check with 4+ masses), and writes
   meff_*.png, chiral_fit_*.png and summary_*.txt to --out. If it says the result is an extrapolation, add a mass on the other side of it.
   The fit window (25-80) and the target are set at the top of the script.
