a06m310 pion mass and smearing tuning on 2 Delta gpuA100x4 nodes (written 2026-12-01)

WHAT
The 2pt (pion + proton, three gammas, 99 sink momenta, the six sepq kinematic cases) with eight smearings: the two production smearings, one
neighbour on each side of each, and two extras. Every source smearing is solved once and sink smeared with all eight, so each file holds the full
8 x 8 source x sink matrix.
Code: the 2-node hostpark test a06m310/2node_gpuA100x4/method_3_hostpark (job 24807018, SAME as the 8-GPU-node references, differences at most
9.1e-6 of the gauge noise). Only the setup changes (marked SMEAR TUNE); the main differs from that test only in the setup import.

SMEARINGS [rho_T, rho_z, mom_frac] (a06 = a09 x 1.5: same physical box 48 x 0.0582 = 32 x 0.0871 fm, so mom_frac and the boost carry over)
    0  [1.875, 1.875,  0  ]   unboosted, narrow                      a09 [1.25, 1.25, 0]
    1  [2.25,  2.25,   0  ]   unboosted, production pz 0-1           a09 [1.5, 1.5, 0]
    2  [2.625, 2.625,  0  ]   unboosted, wide                        a09 [1.75, 1.75, 0]
    3  [5.625, 2.8125, 0.8]   boosted, narrow                        a09 [3.75, 1.875, 0.8]
    4  [6.75,  3.375,  0.8]   boosted, production pz >= 2            a09 [4.5, 2.25, 0.8]
    5  [7.875, 3.9375, 0.8]   boosted, wide                          a09 [5.25, 2.625, 0.8]
    6  [6.75,  3.375,  0.7]   extra: production widths, mom_frac 0.7  a09 [4.5, 2.25, 0.7] (quieter at pz <= 2 on a09)
    7  [4.5,   4.5,    0  ]   extra: unboosted, proton's low-pz pick  a09 [3, 3, 0]
Pion mass: from the unboosted smearings at p = 0 (PNDME a06m310: aM_pi about 0.094 at mass -0.0398, c_SW 1.03493, the values of this setup).

RUN
Sources: 32 per cfg = 2 t_src (0, 72) x 2 x 2 x 4 spatial (the 4 along lattice x, the boost axis), moved by 5 (t) and 5 (space) from cfg to cfg.
Cfgs: the 40 complete gauge files from 1002 (1002 ... 1272). Delta has 1002-1062 (10); 1068-1272 (30) must be copied from Frontier first.
1002/1008 and 1026/1032 are the same field (kept, with different sources). Gauge fixing 80000 steps. Grid [1, 1, 1, 8], mrhs 1, nt_chunk 1, no MG self-test.
Cost (from the measured 2-node numbers: 7.45 s per solve, 3.94 s per source x sink pair): 12 solves + 64 pairs = about 342 s per source,
at most about 3.4 h per cfg, 4 cfgs per 16 h job, 10 jobs, about 1090 charged hours in all (8 charged hours per wall hour).
Output: about 5.6 GB per t_src, 11.2 GB per cfg, 448 GB for 40 cfgs in
/work/hdd/biqz/sliu54/2pt_production/a06m310_streama_smearing_tuning/2node_gpuA100x4_hostpark/
The longest output file name is 247 characters (limit 255): a ninth smearing would need a shorter tag in the setup.
GPU memory: the hostpark code keeps one smearing's arrays on the GPU at a time; the eight-smearing correlator arrays add about 1.7 GB per GPU
to what the 2-smearing test used. Check "AFTER INVERT" and "END CFG ... GPU used" in the first job's log.

HOW TO RUN (on Delta, from this folder, after the 30 gauge files have arrived: the setup stops while a file is still incomplete)
    mkdir -p logs
    NCFG=1 ICFG=0 BOOST_DIRECTION=x sbatch --time=04:30:00 2pt_delta_a06m310_2node_gpuA100x4_smeartune.sh       (one-cfg test: cfg 1002 only)
    for I in 0 4 8 12 16 20 24 28 32 36; do ICFG=$I BOOST_DIRECTION=x sbatch 2pt_delta_a06m310_2node_gpuA100x4_smeartune.sh; done
A job stopped at the time limit continues from the saved t_src when submitted again with the same ICFG.

CHECKS AFTER THE RUN
    python3 ../../../../tools/check_solver_convergence.py logs/*.out     (from this folder: 2pt_production/tools is four levels up)
Every saved cfg must show "finished" in some log (on 2026-12-01 two node-test .out logs lost their lines while the jobs went on).

FILES (md5)
    01e40334  2pt_coulomb_boosted_sepq_delta_a06m310_streama_hostpark_smeartune.py   main (copy of the hostpark main 11a98a3b, setup import changed)
    1db2f849  sepq_2pt_setup_delta_a06m310_streama_smeartune.py                       setup (copy of 5d22a9e3, SMEAR TUNE lines)
    e0db550c  2pt_delta_a06m310_2node_gpuA100x4_smeartune.sh                          job script (copy of 46f4b798: time, NCFG (--n, default 4), names, COMM path)
    a3b0880b  coulomb_smearing_boost_direction_tchunk.py                              smearing module, unchanged
    tools/pt2_comm_tools.py (8d7ff619, with make_dirac_nocheck) must be on Delta in 2pt_production/tools.
