delta_meff_test_a04m310_direction_z (written 2026-12-15): the Delta twin of the Frontier a04 test frontier_meff_test_a04m310_direction_z (job 6186641).

WHAT
    The Delta a04 z production code (delta/final_decision_for_production_delta/a04m310/delta_2pt_production_a04m310_unknownstream_direction_z:
    12 gpuA100x4 nodes, grid [1,1,1,48], blocks [[4,4,4,2],[2,2,2,1]], mrhs 1, nt_chunk 1, no second setup pass, one cfg per array task)
    with 32 sources per cfg instead of 3072: 4 t_src (step 48) x 2 x 2 x 2 (step 32).
    The same 10 cfgs (1002-1056) and the SAME 32 sources per cfg as the Frontier test, so the two clusters can be compared (timing at the tuned
    mass; 2pt should agree to solver precision). Mass -0.0358, c_SW 1.03144, smearings [9, 4.5, 0.8] + [3, 3, 0], gauge fixing 80000 steps.
    Output: /work/hdd/biqz/sliu54/2pt_production/a04m310_meff_test_32src_unknownstream_delta_direction_z/
            a04m310_unknownstream_delta_m-0.0358_coulomb_rho9z4p5-rho3_frac0p8-0_smear_direction_z_GEVP_sepq_32src_phyp_fb_tsep42/cfg<N>/
    Tuning cache: the Delta a04 production's (quda_a04m310_final_48gpu_12node_gpuA100x4), seeded from job 24715815 as in the production README.

FILES (md5, first 8 characters)
    3eb372c2  2pt_meff_test_a04m310_delta.py          = Delta production main af562300, only the setup import changed (+ 3 header lines)
    c0bb557a  setup_2pt_meff_test_a04m310_delta.py    = Delta production setup b904ba46, only t/x/y/z_base and current_dir changed (+ header)
    fc67ffb0  2pt_meff_test_a04m310_delta.sh          = Delta production job script 1b975aa0: --time 02:00:00, -J a04_meff_d, names, TIME comments
    86169bf4  coulomb_smearing_boost_direction.py     byte copy
    needs 2pt_production/tools/pt2_comm_tools_Equal_energy_perp_q.py (830382e3, on Delta since 2026-12-08)

RUN (from this folder, Delta)
    C=/u/sliu54/QUDA_resources/.cache
    mkdir -p $C/quda_a04m310_final_48gpu_12node_gpuA100x4
    cp -n $C/quda_a04m310_48gpu_12node_gpuA100x4/tunecache.tsv $C/quda_a04m310_final_48gpu_12node_gpuA100x4/
    mkdir -p logs && BOOST_DIRECTION=z sbatch --array=0-9 --exclude=gpua068,gpua084 2pt_meff_test_a04m310_delta.sh
    ~65-70 min per task (gauge fixing ~45 min of it); ~580 charged GPU h for the 10 tasks (at most 960 if every task ran the full 2 h).

CHECKED WITHOUT A GPU (2026-12-15)
    Setup on sparse gauge files: vs the Delta production setup only t/x/y/z_base differ (module values: current_dir, n_spatial_src,
    source_note); vs the Frontier test setup only grid_size, multigrid, nt_chunk, cluster, current_dir, cache, smear_tag; the same cfg list and
    the same 32 sources for all 10 cfgs. Main: AST identical to the production main apart from the setup name. Job script with stubs: task 3 ->
    cfg 1020, srun -N 12 -n 48 ... --icfg 3 --n 1 --boost_direction z; non-array submission and direction x refused.
NOT CHECKED: anything on a GPU.
