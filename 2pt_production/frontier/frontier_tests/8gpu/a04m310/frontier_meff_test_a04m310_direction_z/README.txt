frontier_meff_test_a04m310_direction_z (written 2026-12-15): a short 2pt run of a04m310 at the CURRENT a04 settings, for effective-mass plots.

WHAT
    The a04 z production code (frontier/final_production_frontier/8gpu/a04m310/frontier_2pt_production_a04m310_unknownstream_direction_z) with
    32 sources per cfg instead of 3072: 4 t_src (step 48) x 2 x 2 x 2 spatial (step 32), for every cfg a subset of the production's sources.
    Mass -0.0358, c_SW 1.03144, smearings [9, 4.5, 0.8] + [3, 3, 0], gammas G5, G5G4, G3G5, tsep_max 42, second multigrid setup pass, nt_chunk 2,
    gauge fixing 80000 steps, tolerance 1e-8: all the production's. Pion + proton, all 7 cases (the m_eff plots use the forward files).
    Output: /lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/a04m310_meff_test_32src_unknownstream_frontier_direction_z/
            a04m310_unknownstream_frontier_m-0.0358_coulomb_rho9z4p5-rho3_frac0p8-0_smear_direction_z_GEVP_sepq_32src_phyp_fb_tsep42/cfg<N>/
    Tuning cache: the production's (quda_a04m310_final_32gcd), seeded from job 6097266 as in the production README.
    This is also the first GPU run of the a04 production main (Equal_energy_perp_q case, -0.0358).

FILES (md5, first 8 characters)
    4710d93e  2pt_meff_test_a04m310_frontier.py         = production main 54ddb7ff, only the setup import changed (+ 3 header lines)
    c48da33d  setup_2pt_meff_test_a04m310_frontier.py   = production setup b97d3f33, only t/x/y/z_base and current_dir changed (+ header)
    b688b424  2pt_meff_test_a04m310_frontier.sh         = production job script 9b41bf79: -t 02:00:00, -N 40, -J a04_meff_z, names, TIME comments
    86169bf4  coulomb_smearing_boost_direction.py       byte copy
    needs 2pt_production/tools/pt2_comm_tools_Equal_energy_perp_q.py (830382e3)

RUN (from this folder, Frontier)
    C=/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/.cache
    mkdir -p $C/quda_a04m310_final_32gcd
    cp -n $C/quda_a04m310_32gpu_4node_nu_post_nt_chunk_test/tunecache.tsv $C/quda_a04m310_final_32gcd/
    mkdir -p logs && BOOST_DIRECTION=z ICFG_START=0 sbatch 2pt_meff_test_a04m310_frontier.sh        (40 nodes = 10 cfgs, 4 nodes each, 2 h limit)
    Expected ~70-80 min per cfg (all side by side), ~50 node-h in all.

CHECKED WITHOUT A GPU (2026-12-15)
    Setup on sparse gauge files: every delta_params value equals the production's except t/x/y/z_base; module values differ only in current_dir,
    n_spatial_src and source_note; 32 distinct sources per cfg, all among the production's of the same cfg. Main: AST identical to the production
    main apart from the setup name. Job script with stub srun: 10 sruns (-N 4 -n 32 ... --icfg i --n 1 --boost_direction z), run folder with the
    copies, refusals (no ICFG_START, direction x, 42 nodes, 44 nodes = more room than cfgs).
NOT CHECKED: anything on a GPU.
