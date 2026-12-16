frontier_proton_smearing_test_a06m310_streama_direction_x (written 2026-12-15): proton smearing scan on a06m310, Frontier.

WHY
    Pick smearings for the proton 2pt: more ground-state overlap and less noise at low pz (unboosted) and high pz (boosted). The production pair is
    the pion's pick; on a09 (2026-10) and a06 (2026-12-06) the proton kept improving up to the widest smearing tried, so the proton optimum was never
    bracketed. The a09 and a06 tests use the same physical smearings (same box 2.79 fm, same mom_max 6: widths x 1.5 on a06, same mom_frac).

SMEARINGS [rho_T, rho_z, mom_frac] (quark boost k = mom_frac x 6 in units of 2 pi / L, along the boost axis x)
    0  [6.75, 3.375, 0.8]     rho6p75z3p375k4p8    production, boosted (pz >= 2): reference (a09 [4.5,2.25,0.8] in fm)
    1  [2.25, 2.25, 0.0]      rho2p25              production, unboosted (pz 0-1): reference (a09 [1.5,1.5,0])
    2  [4.5, 4.5, 0.0]        rho4p5               unboosted: the proton's best of the 2026-12-06 a06 tuning (a09 [3,3,0])
    3  [6.75, 6.75, 0.0]      rho6p75              unboosted, wider (a09 [4.5,4.5,0])
    4  [9.0, 9.0, 0.0]        rho9                 unboosted, widest: brackets the low-pz proton optimum (a09 [6,6,0])
    5  [9.0, 4.5, 0.8]        rho9z4p5k4p8         boosted, wider (a09 [6,3,0.8]); on 12-06 the widest tried, [7.875,3.9375,0.8], was still the best
    6  [11.25, 5.625, 0.8]    rho11p25z5p625k4p8   boosted, widest: brackets the high-pz proton optimum (a09 [7.5,3.75,0.8])
    7  [9.0, 4.5, 0.5]        rho9z4p5k3           boost scan at the row-5 widths: k 3 (a09 [6,3,0.5])
    8  [9.0, 4.5, 0.65]       rho9z4p5k3p9         boost scan at the row-5 widths: k 3.9 (a09 [6,3,0.65])
    9  [9.0, 4.5, 1.0]        rho9z4p5k6           boost scan at the row-5 widths: k 6 (a09 [6,3,1.0])

WHAT
    The a06 x production code for Frontier (frontier/final_production_frontier/8gpu/a06m310/frontier_2pt_production_a06m310_stream_a_direction_x,
    the setting of job 6099220: second multigrid setup pass, nu_post [8, 4, 8], nt_chunk 4; 1 node = 8 GCDs per cfg, mass -0.0398,
    tsep_max 30) with ten smearings instead of two.
    Sources: 32 per cfg = 2 t_src (0, 72) x 2 x 2 x 4 (step 24, 24, 12; the 4 along the boost axis) = the sources of the 2026-12-06 Delta
    a06 smearing tuning (x run, 80000 gauge-fixing steps), so rows 0, 1 and 2 must agree with that run's [6.75,3.375,0.8], [2.25,2.25,0],
    [4.5,4.5,0] on its cfgs to solver precision (Delta vs Frontier, a09: ~1e-9).
    Cfgs: the first 64 complete gauge files >= 1002 on Orion (the setup's list), one node each.
    Output: /lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/a06m310_proton_smearing_test_32src_streama_frontier_direction_x/
            a06m310_streama_frontier_proton_smear_test_10smear_direction_x_GEVP_sepq_32src_phyp_fb_tsep30/cfg<N>/

COST
    Per source 16 propagators x 16.3 s + 100 source x sink pairs x 3.35 s = ~600 s (job 6099220: 3 x 16.3 + 4 x 3.35 = 62.3 s, measured
    62.5); 32 sources = ~5.3 h + ~15 min start + saving = ~5.7 h per cfg -> extended partition (<= 64 nodes, 24 h, one running job per
    user), -t 08:00:00, 64 nodes, ~370 node-h. Disk: ~8.8 GB per t_src (Delta tuning, 8 smearings: 5.6) -> ~18 GB per cfg, ~1.1 TB.
    GPU: production END CFG 49.7 GB of 64; the correlator arrays grow with the square of the smearings (+~2.5 GB).

FILES (md5, first 8 characters)
    94eb0667  2pt_proton_smearing_test_a06m310_streama_frontier.py
    5a70f5db  2pt_proton_smearing_test_a06m310_streama_frontier.sh
    86169bf4  coulomb_smearing_boost_direction.py
    7702aee3  setup_2pt_proton_smearing_test_a06m310_streama_frontier.py
    base (production, unchanged apart from the lines marked PROTON SMEAR TEST):
    d5f18a27 main, 5d3165c1 setup, 581f9b35 job script of the a06 stream-a x production folder for Frontier

RUN (from this folder, Frontier)
    C=/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/.cache
    mkdir -p $C/quda_a06m310_final_8gcd
    cp -n $C/quda_a06m310_8gpu_1node_techniques_together_test_method_1_nu_post_nt_chunk_4/tunecache.tsv $C/quda_a06m310_final_8gcd/
    mkdir -p logs && BOOST_DIRECTION=x ICFG_START=0 sbatch 2pt_proton_smearing_test_a06m310_streama_frontier.sh
    needs ../../../../../tools/pt2_comm_tools_Equal_energy_perp_q.py (830382e3, on Orion: checked 2026-12-15)

CHECKED WITHOUT A GPU (2026-12-15, scratchpad proton_smear_test/mock)
    setup vs production setup: only smear_list, k_list, t/x/y/z_base differ (module values: smear_names, smear_tag, frac_str, current_dir,
    n_spatial_src, source_note); rows 0-1 = the production pair; 32 distinct sources per cfg; = the Delta tuning's sources on its 10 cfgs;
    main: AST identical to the production main apart from the setup name; longest file name ~148 of 255 characters;
    job script with stub flux/srun: 64 nodes -> 64 runs; fewer runs than nodes stops the job, missing ICFG_START and BOOST_DIRECTION=z refused.
NOT CHECKED: anything on a GPU (memory with ten smearings, time per source), the extended partition with Flux.

ANALYSIS PLAN (after the run, on the packed forward q = 0 data; proton first, the pion read along)
    Overlap: shared-energy two-state fits over all ten smearings per pz and diquark (CG5, CG5G4, CG1G5 for x), E0 and E1 shared, one amplitude
    pair per smearing -> excited-state fraction of C(t) at t = 4, 6, 9 lattice units in a09 fm (a06: t x 1.5) for every smearing.
    Noise: relative error of C(t) at equal contamination (the t where each smearing reaches the production smearing's fraction), and at fixed t.
    Checks: m_eff "steps ahead" as on 2026-12-06; rows 0-1 against the production data of the same cfgs and sources.
    Then the 2 smearings x 3 gammas GEVP of the best pairs against the production pair (the analysis uses that basis).
