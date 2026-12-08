a06m310 on 1 Frontier node: every technique that helped, together in one job (written 2026-12-06). No earlier file is changed.

QUESTION
The techniques were measured in separate jobs so far (cfg 1002, 24 sources, 1 node, seconds per source):
    old production code                                 83.8      job 6015480
    + second pass of the multigrid setup                75.61     job 6092744
    + nu_post [8, 4, 8] (4 sweeps on the middle level)  68.74     job 6092745   (10 cfgs with 32 sources: 68.91 against 86.07 of the old code)
    second pass + nt_chunk 4 (no nu_post)               69.73     job 6096869   (contraction section 4.36 -> 2.78 s)
    second pass + GPU-aware MPI (no nu_post)            74.26     job 6096870   (-2.5 % per column solve)
    second pass + blocks 6 x 6 x 6 x 3 (no nu_post)     70.67     job 6092746
What does one job with all of them take? Expected for method 1: about 63 s per source (68.74 - 5.9).

THE THREE METHODS (every changed line is marked TOGETHER TEST)
All three: the nu_post code (second setup pass + nu_post [8, 4, 8]; the main of job 6092745 with only the setup import changed, the same
file in the three folders) and nt_chunk 4 in the setup. The same cfg 1002, 24 sources, gauge fixing 80000 steps, tolerance 1e-8, mrhs 1.
    method_1_nu_post_nt_chunk_4                 nothing else. The setting I expect to go into the production.
    method_2_nu_post_nt_chunk_4_gpu_aware_mpi   + GPU-aware MPI: three export lines in the job script (those of job 6096870).
    method_3_nu_post_nt_chunk_4_block_6_6_6_3   + first multigrid blocks 6 x 6 x 6 x 3 instead of 4 x 4 x 4 x 3 (one setup line, as in job 6092746).
                                                nu_post and these blocks both change the middle level, so their gains need not add: the
                                                blocks alone took more iterations (17.07 against 12.99) at a lower cost each. Open result.
Reference for the 2pt and the timing: job 6092745 (method_1_nu_post_8_4_8 of ../multigrid_middle_level_test_1node), the same code with nt_chunk 1.

TIME AND COST
Per job: gauge fixing about 12 min, setup about 6 min, 24 sources x about 63 s = 25 min: about 45 min on 1 node.
3 jobs: about 2.3 node-hours; 6 if every job ran to the 2 h limit.

HOW TO RUN (on Frontier, from this folder)
    C=/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/.cache
    T=quda_a06m310_8gpu_1node_techniques_together_test
    mkdir -p $C/${T}_method_1_nu_post_nt_chunk_4 $C/${T}_method_2_nu_post_nt_chunk_4_gpu_aware_mpi $C/${T}_method_3_nu_post_nt_chunk_4_block_6_6_6_3
    cp -n $C/quda_a06m310_8gpu_1node_multigrid_middle_level_test/tunecache.tsv $C/${T}_method_1_nu_post_nt_chunk_4/
    cp -n $C/quda_a06m310_8gpu_1node_node_settings_test_method_2_gpu_aware_mpi/tunecache.tsv $C/${T}_method_2_nu_post_nt_chunk_4_gpu_aware_mpi/
    cp -n $C/quda_a06m310_8gpu_1node_multigrid_middle_level_test/tunecache.tsv $C/${T}_method_3_nu_post_nt_chunk_4_block_6_6_6_3/
    for m in method_*; do (cd $m && mkdir -p logs && BOOST_DIRECTION=x sbatch 2pt_frontier_a06m310_techniques_together_test_$m.sh); done
Each method has its own tuning cache, started from the cache of a job with the same halo method and lattice sizes, so the jobs do not tune again.

HOW TO READ IT (from this folder, after the jobs)
    python3 read_techniques_together_test_logs.py                                  the numbers of every log (the reference first) and a summary
    python3 ../../../../../tools/check_solver_convergence.py method_*/logs/*.out   every solve reached the requested residual (bad solves 0)
    ( . /ccs/home/syritsyn/build/frontier/pyquda-2025/env.sh; python3 compare_methods_techniques_together_test.py )      the 2pt against job 6092745
    for m in method_*; do echo $m; cat $m/runs/*/gpu_mem.csv | awk -F, '{if ($2 > p) p = $2} END {printf "    highest GPU memory %.1f GB\n", p / 1e9}'; done
1. Correct first:
       every solve converged (read script: "solves above the requested residual 0"; check script: bad solves 0);
       the 2pt agree with the reference (compare script): methods 1 and 2 bit for bit identical or about 1e-9 to 1e-7,
       method 3 (another multigrid, tolerance 1e-8) about 1e-9 to 1e-7, noise per (momentum, tsep) below about 1e-4. The reference folder
       also holds cfg 1014 (job 6096884), which this test does not run: every line says "12 files not there yet". That is not a missing result.
       1e-4 or larger in the whole-array number, or noise of 1e-3 or more, is a real difference. For a GPU-aware MPI method that means a wrong
       halo: the method is out, whatever its speed;
       the line "QUDA_ENABLE_GDR=1 MPICH_GPU_SUPPORT_ENABLED=1 ..." and QUDA's "Enabling GPU-Direct RDMA access" are in the logs of the
       GPU-aware MPI methods, "=not set" and "Disabling GPU-Direct RDMA access" in the others.
2. The speed, in the SUMMARY of the read script (the changes are against job 6092745; the second "reference" line is its cfg 1014 run):
       method 1   seconds per source: the number for the production estimate (x 3072 sources / 3600 = node-hours per cfg).
                  Expected about 63; seconds per column solve as the reference (1.348), contraction section about 2.8 s instead of 4.4.
       method 2   seconds per column solve against method 1. Down by 5 % or more: GPU-aware MPI goes into the production. Between about 2 % and
                  5 %: your call. Below 2 %: drop. The seconds of the gauge fixing must not be much higher than the reference's (716 s).
       method 3   seconds per column solve against method 1, by the same rule. More iterations are expected; what counts is the time. The
                  first source includes the tuning of kernels for the new lattice sizes if they are not in the copied cache (the medians
                  leave the first source out).
3. The highest GPU memory (the for line) must stay well below 68.7 GB.

IF A JOB STOPS OR HANGS
    a GPU-aware MPI method stops in the first seconds with an MPI message (GTL, GPU support): the lines of the .err log say why.
    a GPU-aware MPI method writes no new log line for more than 10 minutes: a hang. The gauge fixing writes a line every 500 steps (every few
        seconds), the solves a line per column. scancel the job; where the log stops (gauge fixing, multigrid setup, first solve) is the result.
        Slow is not hung: lines that keep coming, only further apart, mean the job is running.
    cupy "OutOfMemoryError" in a contraction, or a QUDA "Failed to allocate" message in a solve after the first source: nt_chunk 4 does not fit;
        the "AFTER INVERT" and "GPU used" lines before it show how much was in use. If the job then writes nothing more, scancel it.
    A job stopped at the time limit keeps the t_src it has saved (8 sources each); the read script works on a log that is not complete.

WHAT WAS CHECKED WITHOUT A GPU (2026-12-06)
    The files are made by a script with asserted replacements (every replaced text found exactly once) from the files of job 6092745.
    Against them: the main differs in the setup import only; the setups in nt_chunk (and the blocks in method 3), the names, the output folder
    and the tuning cache; the job scripts in the names, the log lines and, in method 2, the three export lines. Mock checks: the setups import
    on sparse fake gauge files (cfg 1002, 24 sources, 80000 steps, mrhs 1, tolerance 1e-8; pieces 4, 4, 4, 4, 2; coarse extents even; no two
    methods share a tag, an output folder or a cache); the contraction loop of the main with numpy gives the same numbers for nt_chunk 1 and 4;
    the job scripts with stub commands (run folder, srun line, variables); the read script on fake logs and the compare script on fake outputs
    with planted numbers.
NOT CHECKED: anything on a GPU. nu_post together with the 6 x 6 x 6 x 3 blocks has never run.

BASE FILES (repo, md5 first 8 characters)
    a06m310/multigrid_middle_level_test_1node/method_1_nu_post_8_4_8: main 62aa8a3a, setup c41a173d, job e6ad29b4, smearing 86169bf4 (byte copy)
    a06m310/node_settings_test_1node: read script 10566150, compare script 7f9c42cc, read_quda_profile.py 4ecc98bd (byte copy)
tools/pt2_comm_tools.py 8d7ff619 (with make_dirac_nocheck) must be on Frontier in 2pt_production/tools.

FILES (md5, first 8 characters)
    54f0e301  compare_methods_techniques_together_test.py
    6071a009  method_1_nu_post_nt_chunk_4/2pt_coulomb_boosted_sepq_frontier_a06m310_streama_second_setup_pass_nu_post_8_4_8_techniques_together_test.py
    cd1eb14d  method_1_nu_post_nt_chunk_4/2pt_frontier_a06m310_techniques_together_test_method_1_nu_post_nt_chunk_4.sh
    86169bf4  method_1_nu_post_nt_chunk_4/coulomb_smearing_boost_direction.py
    0620538d  method_1_nu_post_nt_chunk_4/sepq_2pt_setup_frontier_a06m310_streama_techniques_together_test.py
    6071a009  method_2_nu_post_nt_chunk_4_gpu_aware_mpi/2pt_coulomb_boosted_sepq_frontier_a06m310_streama_second_setup_pass_nu_post_8_4_8_techniques_together_test.py
    61f8b60e  method_2_nu_post_nt_chunk_4_gpu_aware_mpi/2pt_frontier_a06m310_techniques_together_test_method_2_nu_post_nt_chunk_4_gpu_aware_mpi.sh
    86169bf4  method_2_nu_post_nt_chunk_4_gpu_aware_mpi/coulomb_smearing_boost_direction.py
    190c6b0b  method_2_nu_post_nt_chunk_4_gpu_aware_mpi/sepq_2pt_setup_frontier_a06m310_streama_techniques_together_test.py
    6071a009  method_3_nu_post_nt_chunk_4_block_6_6_6_3/2pt_coulomb_boosted_sepq_frontier_a06m310_streama_second_setup_pass_nu_post_8_4_8_techniques_together_test.py
    2da2438c  method_3_nu_post_nt_chunk_4_block_6_6_6_3/2pt_frontier_a06m310_techniques_together_test_method_3_nu_post_nt_chunk_4_block_6_6_6_3.sh
    86169bf4  method_3_nu_post_nt_chunk_4_block_6_6_6_3/coulomb_smearing_boost_direction.py
    e3103c1f  method_3_nu_post_nt_chunk_4_block_6_6_6_3/sepq_2pt_setup_frontier_a06m310_streama_techniques_together_test.py
    4ecc98bd  read_quda_profile.py
    a7454ec8  read_techniques_together_test_logs.py
