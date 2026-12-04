a04m310 smearing tuning on 12 Delta gpuA100x4 nodes (written 2026-12-03)

WHAT
The 2pt (pion + proton, three gammas, 99 sink momenta, the six sepq kinematic cases) with eight smearings: the two production smearings, one
neighbour on each side of each, and two extras. Every source smearing is solved once and sink smeared with all eight, so each file holds the full
8 x 8 source x sink matrix. Same eight rows as the a06 tuning (a06m310/smearing_and_pion_mass_tuning_2node_gpuA100x4), scaled to a04.
Code: the 12-node hostpark test a04m310/12node_gpuA100x4/method_3_hostpark (job 24715817, bit for bit equal to the production code on the same
grid). Only the setup and the job script change (marked SMEAR TUNE / SAFETY); the main differs from that test only in the setup import and is the
same code as the a06 tuning main apart from its import (that one ran the eight smearings on a06 cfg 1002: job 24844095, 0 bad solves, 12 files).

SMEARINGS [rho_T, rho_z, mom_frac] (a04 = a09 x 2: box 64 x ~0.042 = 2.69 fm vs 32 x 0.0871 = 2.79 fm, so mom_frac and the boost carry over within 4%)
    0  [2.5,  2.5,  0  ]   unboosted, narrow                      a09 [1.25, 1.25, 0]
    1  [3.0,  3.0,  0  ]   unboosted, production pz 0-1           a09 [1.5, 1.5, 0]
    2  [3.5,  3.5,  0  ]   unboosted, wide                        a09 [1.75, 1.75, 0]
    3  [7.5,  3.75, 0.8]   boosted, narrow                        a09 [3.75, 1.875, 0.8]
    4  [9.0,  4.5,  0.8]   boosted, production pz >= 2            a09 [4.5, 2.25, 0.8]
    5  [10.5, 5.25, 0.8]   boosted, wide                          a09 [5.25, 2.625, 0.8]
    6  [9.0,  4.5,  0.7]   extra: production widths, mom_frac 0.7  a09 [4.5, 2.25, 0.7]
    7  [6.0,  6.0,  0  ]   extra: unboosted, proton's low-pz pick  a09 [3, 3, 0]

MASS AND c_SW
The bare light mass is NOT in the setup: the job script needs MASS=<m> (refused without it) and the setup reads it, so the run waits for the
a04 mass scan (delta_valence_tuning_a04m310, fit_pion_mass_delta_a04m310.py). The mass is in every folder and file name (..._smeartune_m-0.0330_...),
so runs at two masses never mix. c_SW 1.03144 (10-cfg plaquette job 24848836: 1.031446), the value of the mass scan.

RUN
Sources: 32 per cfg = 2 t_src (0, 96) x 2 x 2 x 4 spatial (the 4 along lattice x, the boost axis), moved by 5 (t) and 3 (space) from cfg to cfg.
Cfgs: every complete gauge file from 1002 on Delta: 1002 ... 1056 (10, 1044 included). Gauge fixing 80000 steps. Grid [1, 1, 1, 48], mrhs 1,
nt_chunk 1, no multigrid self-test. tsep_max 42 (a09's 20 in fm, as the node tests).
Cost (estimate from the 12-node tests at m = -0.022: 6.14 s per solve, ~2.6 s per source x sink pair; lighter masses solve slower):
12 solves + 64 pairs = about 240-310 s per source, plus up to ~45 min of gauge fixing -> about 3.0-3.7 h per cfg on 12 nodes
= 145-180 GPU-hours (charged hours) per cfg, about 1,450-1,800 for the 10 cfgs. Up to four cfgs per 20 h job.
Output: about 7.8 GB per t_src, 15.7 GB per cfg, about 157 GB for 10 cfgs in
/work/hdd/biqz/sliu54/2pt_production/a04m310_smearing_tuning/12node_gpuA100x4_hostpark/
Longest output file name 222 characters (limit 255).
GPU memory: the eight-smearing correlator arrays are about 0.4 GB per GPU here (4 local time slices); the 2-smearing hostpark test used 17.8 GB
after the solves. Check "AFTER INVERT" and "END CFG ... GPU used" in the first log.

HOW TO RUN (on Delta, from this folder; <m> = the tuned bare mass, e.g. -0.0330, the same in every job)
    mkdir -p logs
    MASS=<m> NCFG=1 ICFG=0 BOOST_DIRECTION=x sbatch --time=05:00:00 2pt_delta_a04m310_12node_gpuA100x4_smeartune.sh       (one-cfg test: cfg 1002)
    for I in 0 4 8; do MASS=<m> ICFG=$I BOOST_DIRECTION=x sbatch 2pt_delta_a04m310_12node_gpuA100x4_smeartune.sh; done   (4 + 4 + 2 cfgs)
The ICFG=0 job skips cfg 1002 if the test saved it. A job stopped at the time limit continues from the saved t_src when submitted again with the
same ICFG and MASS.

CHECKS AFTER THE RUN
    python3 ../../../../tools/check_solver_convergence.py logs/*.out     (from this folder: 2pt_production/tools is four levels up)
Every saved cfg must show "finished" in some log.

FILES (md5)
    b5ddd61b  2pt_coulomb_boosted_sepq_delta_a04m310_hostpark_smeartune.py   main (copy of the 12-node hostpark main ff5bf525, setup import changed)
    0ad10ba4  sepq_2pt_setup_delta_a04m310_smeartune.py                       setup (copy of f0ba2538, SMEAR TUNE lines)
    a5d5b90d  2pt_delta_a04m310_12node_gpuA100x4_smeartune.sh                 job script (copy of a110644d: time, name, MASS, NCFG, names, COMM path, SAFETY lines)
    a3b0880b  coulomb_smearing_boost_direction_tchunk.py                      smearing module, unchanged
    tools/pt2_comm_tools.py (8d7ff619, with make_dirac_nocheck) must be on Delta in 2pt_production/tools.
