a04m310 pion mass tuning on Frontier (written 2026-12-08). Folder frontier/frontier_tests/8gpu/a04m310/frontier_pion_mass_tuning_a04m310.

WHY
The Delta scan (delta/delta_tests/a04m310/delta_valence_tuning_a04m310) lost most cfgs: on Delta (12 nodes, 4 local time slices) every multigrid
setup after the first one in a process could diverge ("MG level 1 (GPU): ERROR: Solver appears to have diverged"). Here every srun runs ONE cfg,
so every cfg gets the first setup of its own process, on the Frontier a04 layout (4 nodes, 32 GCDs, 6 local time slices), where the second setup
pass of the 2pt production worked.

WHAT RUNS (every changed line is marked FRONTIER a04)
    pion_point_frontier_a04m310.py              = delta .../pion_point_delta_a04m310_freshmg.py (md5 423dfeb2) + header + setup import
    setup_pion_mass_tuning_frontier_a04m310.py  = delta .../setup_pion_mass_tuning_delta_a04m310.py (md5 a0210fa7) with grid [1,1,1,32],
                                                  multigrid [[4,4,4,3],[2,2,2,1]] (job 6097266), the Orion gauge folder, output folder and tuning cache.
                                                  Sources, c_SW 1.03144, HYP, the 10 cfgs (1002 .. 1056) and MASS are the Delta file's: a cfg gets
                                                  the same 32 point sources and the same file names as on Delta.
    pion_point_frontier_a04m310_srun.sh         = the Frontier a04 production srun script (md5 454a2d5a): one srun per cfg on 4 nodes, side by
                                                  side; MASS required, no boost direction, no smearing file, --n 1.
    fit_pion_mass_delta_a04m310.py              byte copy of the Delta fit script (md5 be3abe2f); run it with --data and --out (below).
Output: /lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/a04m310_valence_tuning/pion_a04m310_point_m<MASS, 4 decimals>_csw1.03144/cfg<N>/ (8 npz per cfg, one per t_src).

RUN (on Frontier, from this folder)
    C=/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/.cache
    mkdir -p $C/quda_a04m310_32gpu_4node_pion_mass_tuning logs
    cp -n $C/quda_a04m310_32gpu_4node_nu_post_nt_chunk_test/tunecache.tsv $C/quda_a04m310_32gpu_4node_pion_mass_tuning/
    1. test, one cfg (cfg 1002 at -0.033; Delta has it with the same sources):
           MASS=-0.033 ICFG_START=0 sbatch -N 4 -t 00:30:00 pion_point_frontier_a04m310_srun.sh
    2. the scan, one job per mass, 10 cfgs side by side on 40 nodes:
           for M in -0.032 -0.033 -0.034 -0.035 -0.036 -0.037; do MASS=$M ICFG_START=0 sbatch -N 40 pion_point_frontier_a04m310_srun.sh; done
       A job finds the t_src already on disk and skips them (the test's cfg 1002 at -0.033 too).
    3. the fit (login node):
           python3 fit_pion_mass_delta_a04m310.py --data /lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/a04m310_valence_tuning --out /lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/a04m310_valence_tuning/fit

READ
    logs/pion_a04m310_srun_<job>.out             one line per cfg with its exit code (0 = finished)
    runs/pion_a04m310_m<MASS>_srun_<job>/srun_logs/icfg<i>_cfg<N>.log     one log per cfg: READ GAUGE, END CFG, no "diverged" / "ERROR"
    python3 ../../../../../tools/check_solver_convergence.py runs/*/srun_logs/*.log      bad solves 0, maxiter hits 0
    Compare the test with Delta: the npz of cfg 1002 at -0.033 (Delta: /work/hdd/biqz/sliu54/2pt_production/a04m310_valence_tuning/...) should agree
    to about 1e-7 (same sources, solver tolerance 1e-8, different MPI layout and multigrid blocks).

COST (estimate, not measured): 32 sources x 12 columns per cfg, about 15-20 min per cfg with the start, so a 40-node job about 20-25 min and
the six masses about 80 node-hours (at most 240 with the 1 h limit).

CHECKED WITHOUT A GPU (2026-12-08)
    Built by a script with asserted replacements. Setups (MASS=-0.033, sparse fake gauge files of the real size, 10 cfgs): only grid_size and
    multigrid differ from the Delta setup; the same cfg list, the same sources for all 10 positions, the same output names. The Frontier and the
    Delta pion script on numpy stand-ins for cupy and PyQUDA (4^3 x 8, 2 t_src x 4 spatial sources, positions 0 and 3): every npz bit for bit
    equal, and C equal to a direct sum of |S|^2 over the stand-in propagators to 2e-15. The job script with a stand-in srun: -N 4 runs icfg 0,
    -N 40 runs icfg 0..9 (cfgs 1002..1056), ICFG_START=8 -N 8 runs icfg 8, 9; each srun -N 4 -n 32 ... --kill-on-bad-exit=1 [-t STEP_TIME]
    pion_point_frontier_a04m310.py --icfg i --n 1; refused: no MASS, no ICFG_START, -N 6, -N 44 (idle nodes); the run folder holds the scripts.
NOT CHECKED: anything on a GPU. This pion script has never run on Frontier.
tools/pt2_comm_tools.py 8d7ff619 (with make_dirac_nocheck) must be on Frontier in 2pt_production/tools.

FILES (md5, first 8 characters)
    be3abe2f  fit_pion_mass_delta_a04m310.py
    d7c34072  pion_point_frontier_a04m310.py
    92475e3d  pion_point_frontier_a04m310_srun.sh
    ea0a0aa6  setup_pion_mass_tuning_frontier_a04m310.py
