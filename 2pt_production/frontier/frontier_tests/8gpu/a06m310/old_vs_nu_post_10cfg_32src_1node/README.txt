a06m310 on 1 Frontier node: the old production code against the nu_post code, 10 cfgs with 32 sources each (written 2026-12-06).
No earlier file is changed.

QUESTION
On one cfg with 24 sources (cfg 1002) the nu_post code was 18 % faster per source than the old production code, with the same 2pt.
Does that hold over 10 cfgs, and do the 2pt of the two codes agree on all of them?

THE TWO METHODS (every changed line is marked TEN CFG TEST)
    method_1_old_production_code   the code of a06m310/1node/method_1_mrhs1 (job 6015480): one pass of the multigrid setup, PyQUDA's 8 smoothing
                                   sweeps on every multigrid level.
    method_2_nu_post_8_4_8         the code of a06m310/multigrid_middle_level_test_1node/method_1_nu_post_8_4_8 (job 6092745): the old code plus
                                   a second pass of the multigrid setup and 4 smoothing sweeps on the middle level (nu_post [8, 4, 8]).
Both mains are the earlier files with only the setup import changed. The two setups are the same except the names: the same cfgs, sources,
gauge fixing (80000 steps), solver tolerance 1e-8, grid, blocks, mrhs 1, nt_chunk 1.

WHAT RUNS
    cfgs       the first ten of the setup's list, cfg_list[0] .. cfg_list[9]: the complete gauge files <ensemble>.<N> on Orion with N >= 1002, in
               order (1002, 1008, 1014, ... if no file is missing). On Delta the files 1002 and 1008 hold the same gauge field, and so do 1026 and
               1032; if that is so here too, two of the ten cfgs repeat a field (with shifted sources). It does not matter for this comparison.
    sources    32 per cfg: 2 t_src x 2 x 2 x 4 spatial positions, the layout of the a06 smearing tuning on Delta (two setup lines:
               t_base step 72, z_base step 12). The files are saved after every t_src (16 sources).
    jobs       ONE cfg per job (the Frontier limit for 1 node is 2 h, and a cfg takes about an hour), chosen by ICFG = 0 .. 9. So every job
               builds its multigrid setup from the start, as the Frontier production does with one cfg per node.

TIME AND COST (estimates from the 24-source jobs)
    old production code   gauge fixing about 12 min, setup about 5 min, 32 sources x about 84 s = 45 min: about 62 min per cfg
    nu_post code          gauge fixing about 12 min, setup about 5.5 min, 32 sources x about 69 s = 37 min: about 55 min per cfg
20 jobs of 1 node: about 20 node-hours; at most 40 if every job ran to the 2 h limit.

HOW TO RUN (on Frontier, from this folder)
    ls /lustre/orion/lgt132/world-shared/DATA/MILC/a06m310/l48144f211b672m0048m024m286a | head -n 12        the gauge files: at least ten are needed
    C=/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/.cache
    T=old_vs_nu_post_10cfg_32src
    mkdir -p $C/quda_a06m310_8gpu_1node_${T}_method_1_old_production_code $C/quda_a06m310_8gpu_1node_${T}_method_2_nu_post_8_4_8
    cp -n $C/quda_a06m310_8gpu_1node_method_1_mrhs1/tunecache.tsv $C/quda_a06m310_8gpu_1node_${T}_method_1_old_production_code/
    cp -n $C/quda_a06m310_8gpu_1node_multigrid_middle_level_test/tunecache.tsv $C/quda_a06m310_8gpu_1node_${T}_method_2_nu_post_8_4_8/
    for m in method_1_old_production_code method_2_nu_post_8_4_8; do
        (cd $m && mkdir -p logs && for i in 0 1 2 3 4 5 6 7 8 9; do ICFG=$i BOOST_DIRECTION=x sbatch 2pt_frontier_a06m310_${T}_$m.sh; done)
    done
Each method has its own tuning cache, started from the cache of the job its code comes from (the same grid and code), so the jobs do not
tune again. A job stopped at the time limit continues from its saved t_src when the same line is submitted again (one cfg:
ICFG=3 BOOST_DIRECTION=x sbatch <job script>, from the method folder).

HOW TO COMPARE (from this folder, after the jobs)
    python3 read_old_vs_nu_post_10cfg_32src_logs.py                                 per log the numbers; at the end per cfg the old code and the
                                                                                    nu_post code with the change, and the mean over the cfgs
    python3 ../../../../../tools/check_solver_convergence.py method_*/logs/*.out    every solve reached the requested residual (bad solves 0)
    ( . /ccs/home/syritsyn/build/frontier/pyquda-2025/env.sh; python3 compare_methods_old_vs_nu_post_10cfg_32src.py )      the 2pt, all cfgs together
1. The 2pt: every file of the old code against the same file of the nu_post code. Expected: whole arrays about 1e-9 to 1e-7 (both codes solve
   to 1e-8), noise per (momentum, tsep) below about 1e-4 (on cfg 1002 it was 3.1e-8 and 2.3e-6). "files not there yet" must be 0 when all
   20 jobs have finished. 1e-4 or larger in the whole-array number, or noise of 1e-3 or more, is a real difference.
2. The speed, in the SUMMARY of the read script: seconds per column solve and seconds per source, per cfg and as the mean over the cfgs.
   On cfg 1002 with 24 sources: old code 14.69 iterations, 1.807 s per column solve, 83.8 s per source; nu_post code 12.05, 1.348, 68.7
   (-25 % per column solve, -18 % per source). The seconds of the gauge fixing are the same work in both codes: a check of the node speed.
3. If a cfg has a log of one method only, it is listed with "no log with solves" for the other and left out of the mean.

WHAT WAS CHECKED WITHOUT A GPU (2026-12-06)
    The files are made by a script with asserted replacements (every replaced text found exactly once) from the two folders named above.
    diff against them shows only the two source lines, the names, the header comments and, in the old job script, --n 1 instead of --n 5.
    The two new setups equal each other in every value except the names. Mock checks: both setups import on sparse fake gauge files and equal
    their base setups except the source lines and names: 32 sources (16 per t_src), cfg_list[0..9] = the first ten files, cfg_list[3] = 1020,
    80000 gauge-fixing steps, mrhs 1, tolerance 1e-8; the job scripts with stub commands for ICFG=3 (run folder with the copies and log links,
    srun line with --icfg 3 --n 1); the read script on fake logs with planted numbers (per-cfg changes and the mean come out as planted; a cfg
    with two logs keeps the later one; a log without solves is left out); the compare script on fake outputs of two cfgs (1e-8 and 3e-8 are
    reported, a planted 1e-3 is found, a missing file is counted).
NOT CHECKED: anything on a GPU; which gauge files are on Orion (the ls line above shows them); that 10 jobs of one method starting together
share one tuning cache without trouble (the production runs did the same through Flux).

BASE FILES (repo, md5 first 8 characters)
    a06m310/1node/method_1_mrhs1: main 78471337, setup ffcd5fd1, job 487b8e21, smearing 86169bf4 (byte copy)
    a06m310/multigrid_middle_level_test_1node/method_1_nu_post_8_4_8: main 62aa8a3a, setup c41a173d, job e6ad29b4, smearing 86169bf4 (byte copy)
    a06m310/multigrid_middle_level_test_1node: read script b1995757, compare script 691a7871
tools/pt2_comm_tools.py 8d7ff619 (with make_dirac_nocheck) must be on Frontier in 2pt_production/tools.

FILES (md5, first 8 characters)
    06948b8c  compare_methods_old_vs_nu_post_10cfg_32src.py
    5f249730  method_1_old_production_code/2pt_coulomb_boosted_sepq_frontier_a06m310_streama_asis_old_vs_nu_post_10cfg_32src.py
    200cc3ae  method_1_old_production_code/2pt_frontier_a06m310_old_vs_nu_post_10cfg_32src_method_1_old_production_code.sh
    86169bf4  method_1_old_production_code/coulomb_smearing_boost_direction.py
    e01efc69  method_1_old_production_code/sepq_2pt_setup_frontier_a06m310_streama_old_vs_nu_post_10cfg_32src.py
    2699b88a  method_2_nu_post_8_4_8/2pt_coulomb_boosted_sepq_frontier_a06m310_streama_second_setup_pass_nu_post_8_4_8_old_vs_nu_post_10cfg_32src.py
    93bb0ed6  method_2_nu_post_8_4_8/2pt_frontier_a06m310_old_vs_nu_post_10cfg_32src_method_2_nu_post_8_4_8.sh
    86169bf4  method_2_nu_post_8_4_8/coulomb_smearing_boost_direction.py
    abff0297  method_2_nu_post_8_4_8/sepq_2pt_setup_frontier_a06m310_streama_old_vs_nu_post_10cfg_32src.py
    d520a223  read_old_vs_nu_post_10cfg_32src_logs.py
