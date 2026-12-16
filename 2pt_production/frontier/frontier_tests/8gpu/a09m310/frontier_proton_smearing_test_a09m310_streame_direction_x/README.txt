frontier_proton_smearing_test_a09m310_streame_direction_x (written 2026-12-15): proton smearing scan on a09m310, Frontier.

WHY
    Pick smearings for the proton 2pt: more ground-state overlap and less noise at low pz (unboosted) and high pz (boosted). The production pair is
    the pion's pick; on a09 (2026-10) and a06 (2026-12-06) the proton kept improving up to the widest smearing tried, so the proton optimum was never
    bracketed. The a09 and a06 tests use the same physical smearings (same box 2.79 fm, same mom_max 6: widths x 1.5 on a06, same mom_frac).

SMEARINGS [rho_T, rho_z, mom_frac] (quark boost k = mom_frac x 6 in units of 2 pi / L, along the boost axis x)
    0  [4.5, 2.25, 0.8]       rho4p5z2p25k4p8      production, boosted (pz >= 2): reference
    1  [1.5, 1.5, 0.0]        rho1p5               production, unboosted (pz 0-1): reference
    2  [3.0, 3.0, 0.0]        rho3                 unboosted: the proton pick of the 2026-10 Delta tuning (its widest unboosted); = a06's 12-06 best [4.5,4.5,0] in fm
    3  [4.5, 4.5, 0.0]        rho4p5               unboosted, wider
    4  [6.0, 6.0, 0.0]        rho6                 unboosted, widest: brackets the low-pz proton optimum ([5,5,0]: proton dE(4) -53e-3 at pz 0, 2026-10-26)
    5  [6.0, 3.0, 0.8]        rho6z3k4p8           boosted, wider ([6,3,0.8]: proton dE(4) -28..-13e-3 at every pz, 2026-10-26)
    6  [7.5, 3.75, 0.8]       rho7p5z3p75k4p8      boosted, widest: brackets the high-pz proton optimum
    7  [6.0, 3.0, 0.5]        rho6z3k3             boost scan at the row-5 widths: k 3 (a proton quark carries about pz/3)
    8  [6.0, 3.0, 0.65]       rho6z3k3p9           boost scan at the row-5 widths: k 3.9
    9  [6.0, 3.0, 1.0]        rho6z3k6             boost scan at the row-5 widths: k 6 (the proton boost identity breaks from mom_frac ~1.2)

WHAT
    The a09 stream-e x production code (frontier/final_production_frontier/8gpu/a09m310/frontier_2pt_production_a09m310_stream_e_direction_x:
    1 node = 8 GCDs per cfg, mass -0.05138, mrhs 12, gauge fixing 80000 steps, tsep_max 20) with ten smearings instead of two.
    Sources: 32 per cfg = 2 t_src (0, 48) x 2 x 2 x 4 (step 16, 16, 8; the 4 along the boost axis), all of them on the production grid,
    so rows 0-1 can be compared with the x production files of the same cfgs: close, not bitwise (the x production of 2026-11-26
    ran 25000 gauge-fixing steps, job 6005279; this test runs the setup's 80000).
    Cfgs: the first 80 of the stream-e list (204, 210, ..., 678), one node each (a missing gauge file leaves its node idle).
    Output: /lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/a09m310_proton_smearing_test_32src_streame_frontier_direction_x/
            a09m310_streame_frontier_proton_smear_test_10smear_direction_x_GEVP_sepq_32src_phyp_fb_tsep20/cfg<N>/ (12 .h5 per cfg)

COST
    Per source 16 propagators x 5.1 s + 100 source x sink pairs x 0.68 s = ~150 s (from job 6005279: 3 x 5.1 + 4 x 0.68 = 18.0 s, measured
    18.1); 32 sources = ~80 min + ~12 min start = ~1.5 h per cfg -> one 2 h batch job of 80 nodes (<= 91 nodes: 2 h bin), <= 160 node-h.
    Disk: ~5.4 GB per t_src (x 25 of the production's 0.22) -> ~11 GB per cfg, ~870 GB for 80 cfgs. GPU: production peak 14.1 GB of 64.

FILES (md5, first 8 characters)
    3102396f  2pt_proton_smearing_test_a09m310_streame_frontier.py
    c71d6f64  2pt_proton_smearing_test_a09m310_streame_frontier.sh
    86169bf4  coulomb_smearing_boost_direction.py
    6ba0bab6  setup_2pt_proton_smearing_test_a09m310_streame_frontier.py
    base (production, unchanged apart from the lines marked PROTON SMEAR TEST):
    37f4e00d main, 74c53a38 setup, feaf8495 job script of the a09 stream-e x production

RUN (from this folder, Frontier)
    mkdir -p logs && BOOST_DIRECTION=x ICFG_START=0 sbatch 2pt_proton_smearing_test_a09m310_streame_frontier.sh
    needs ../../../../../tools/pt2_comm_tools.py (Orion's copy is the 2026-10-22 version, md5 4bfe10b0: differs from the laptop's only in comments)
    tuning cache: the production's .cache/quda_final_8gcd (exists)

CHECKED WITHOUT A GPU (2026-12-15, scratchpad proton_smear_test/mock)
    setup vs production setup: only smear_list, k_list, t/x/y/z_base differ (module values: smear_names, smear_tag, frac_str, current_dir,
    n_spatial_src, source_note); rows 0-1 = the production pair; 32 distinct sources per cfg; all inside the production sources (80 cfgs);
    main: AST identical to the production main apart from the setup name; longest file name ~148 of 255 characters;
    job script with stub flux/srun: 80 nodes -> 79 runs when one gauge file is missing (its node idle), missing ICFG_START and BOOST_DIRECTION=z refused.
NOT CHECKED: anything on a GPU (memory with ten smearings, time per source), the extended partition with Flux.

ANALYSIS PLAN (after the run, on the packed forward q = 0 data; proton first, the pion read along)
    Overlap: shared-energy two-state fits over all ten smearings per pz and diquark (CG5, CG5G4, CG1G5 for x), E0 and E1 shared, one amplitude
    pair per smearing -> excited-state fraction of C(t) at t = 4, 6, 9 lattice units in a09 fm (a06: t x 1.5) for every smearing.
    Noise: relative error of C(t) at equal contamination (the t where each smearing reaches the production smearing's fraction), and at fixed t.
    Checks: m_eff "steps ahead" as on 2026-12-06; rows 0-1 against the production data of the same cfgs and sources.
    Then the 2 smearings x 3 gammas GEVP of the best pairs against the production pair (the analysis uses that basis).
