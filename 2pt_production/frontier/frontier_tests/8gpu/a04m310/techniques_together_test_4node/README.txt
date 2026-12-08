a04m310 on 4 Frontier nodes: every technique that helped, together, and two open ones (written 2026-12-06). No earlier file is changed.

QUESTION
Measured so far (cfg 1002, 24 sources, 4 nodes, seconds per source; mass -0.022, c_SW 1.03144):
    old production code                                 80.77     job 6092660
    + second pass of the multigrid setup                62.18     job 6092661
    + nt_chunk 2                                        59.05     job 6097266   (contraction section 3.76 -> 2.96 s; the same 2pt bit for bit)
    second pass + nu_post [8, 4, 8]                     61.82     job 6097265   (-1.0 % per column solve: no gain on a04, not used here)
So second pass + nt_chunk 2 already is "everything that helped" on a04. Two things are open, and this test runs them:
    nt_chunk 3       on a06, nt_chunk 4 took the contraction section from 4.36 to 2.78 s (a factor 1.57); nt_chunk 2 on a04 gave 1.27.
    GPU-aware MPI    tested on one a06 node only (-2.5 % per column solve). On 4 nodes part of the halos go from node to node.

THE THREE METHODS (every changed line is marked TOGETHER TEST)
All three: the code of job 6097266 (second setup pass; the main with only the setup import changed, the same file in the three folders).
The same cfg 1002, 24 sources, gauge fixing 80000 steps, tolerance 1e-8, mrhs 1, grid and multigrid blocks.
    method_1_nt_chunk_3                 nt_chunk 3 in the setup: the contraction takes 3 of the 6 local time slices at a time (pieces 3, 3).
    method_2_nt_chunk_2_gpu_aware_mpi   nt_chunk 2 as job 6097266, + GPU-aware MPI: three export lines in the job script (those of the a06 job 6096870).
    method_3_nt_chunk_3_gpu_aware_mpi   both: the setting with everything.
Reference for the 2pt and the timing: job 6097266 (method_2_nt_chunk_2 of ../nu_post_nt_chunk_test_4node).
Memory: the highest sampled GPU memory was 58.1 GB with nt_chunk 1 and 57.3 GB with nt_chunk 2 (limit 68.7 GB), so the contraction did not
set the peak. One more time slice in a piece is about 6.8 GB of work arrays; whether nt_chunk 3 moves the peak is what method 1 shows.

TIME AND COST
Per job: gauge fixing about 29 min, setup about 5 min, 24 sources x about 58 s = 23 min: about 58 min on 4 nodes = about 4 node-hours.
3 jobs: about 12 node-hours; 24 if every job ran to the 2 h limit.

HOW TO RUN (on Frontier, from this folder)
    C=/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/.cache
    T=quda_a04m310_32gpu_4node_techniques_together_test
    for m in method_*; do mkdir -p $C/${T}_$m && cp -n $C/quda_a04m310_32gpu_4node_nu_post_nt_chunk_test/tunecache.tsv $C/${T}_$m/; done
    for m in method_*; do (cd $m && mkdir -p logs && BOOST_DIRECTION=x sbatch 2pt_frontier_a04m310_techniques_together_test_$m.sh); done
Each method has its own tuning cache, started from the cache of job 6097266. The GPU-aware MPI methods time the new halo methods in their
first solves (the medians of the read script leave the first source out).

HOW TO READ IT (from this folder, after the jobs)
    python3 read_techniques_together_test_logs.py                                  the numbers of every log (the reference first) and a summary
    python3 ../../../../../tools/check_solver_convergence.py method_*/logs/*.out   every solve reached the requested residual (bad solves 0)
    ( . /ccs/home/syritsyn/build/frontier/pyquda-2025/env.sh; python3 compare_methods_techniques_together_test.py )      the 2pt against job 6097266
    for m in ../nu_post_nt_chunk_test_4node/method_2_nt_chunk_2 method_*; do echo $m; cat $m/runs/*/gpu_mem.csv | awk -F, '{if ($2 > p) p = $2} END {printf "    highest GPU memory %.1f GB\n", p / 1e9}'; done
1. Correct first:
       every solve converged (read script: "solves above the requested residual 0"; check script: bad solves 0);
       the 2pt agree with the reference (compare script): bit for bit identical in all three methods, or about 1e-9 to 1e-7,
       noise per (momentum, tsep) below about 1e-4.
       1e-4 or larger in the whole-array number, or noise of 1e-3 or more, is a real difference. For a GPU-aware MPI method that means a wrong
       halo: the method is out, whatever its speed;
       the line "QUDA_ENABLE_GDR=1 MPICH_GPU_SUPPORT_ENABLED=1 ..." and QUDA's "Enabling GPU-Direct RDMA access" are in the logs of the
       GPU-aware MPI methods, "=not set" and "Disabling GPU-Direct RDMA access" in the others.
2. The speed, in the SUMMARY of the read script (the changes are against job 6097266: 10.97 iterations, 1.251 s per column solve, 59.05 s per
   source, gauge fixing 1758.5 s, contraction section 2.96 s):
       method 1   seconds per contraction section (last column) and seconds per source. Any clear drop with the same 2pt is a gain, IF the
                  highest GPU memory (the for line; gpu_mem.csv has the 8 GPUs of the first node) stays well below 68.7 GB.
       method 2   seconds per column solve. Down by 5 % or more: GPU-aware MPI goes into the a04 production. Between about 2 % and 5 %: your
                  call. Below 2 %: drop. The iterations must be the reference's (the halo method does not change the numbers).
                  seconds of the gauge fixing: it always uses the GPU path when GPU-aware MPI is on. If it is much higher than 1758 s, the
                  solves must pay for it: it runs once per cfg and job start, and 29 minutes more on 4 nodes are paid back by 0.57 s per
                  source over the 3072 sources of a cfg.
       method 3   seconds per source: the setting with everything. It should be method 2's with method 1's gain in the contraction.

IF A JOB STOPS OR HANGS
    a GPU-aware MPI method stops in the first seconds with an MPI message (GTL, GPU support): the lines of the .err log say why.
    a GPU-aware MPI method writes no new log line for more than 10 minutes: a hang. The gauge fixing writes a line every 500 steps (every few
        seconds), the solves a line per column. scancel the job; where the log stops (gauge fixing, multigrid setup, first solve) is the result.
        Slow is not hung: lines that keep coming, only further apart, mean the job is running.
    cupy "OutOfMemoryError" in a contraction, or a QUDA "Failed to allocate" message in a solve after the first source: nt_chunk 3 does not fit;
        the "AFTER INVERT" and "GPU used" lines before it show how much was in use. If the job then writes nothing more, scancel it.
    A job stopped at the time limit keeps the t_src it has saved (8 sources each); the read script works on a log that is not complete.

WHAT WAS CHECKED WITHOUT A GPU (2026-12-06)
    The files are made by a script with asserted replacements (every replaced text found exactly once) from the files of job 6097266.
    Against them: the main differs in the setup import only; the setups in nt_chunk (methods 1 and 3), the names, the output folder and the
    tuning cache; the job scripts in the names, the log lines and, in methods 2 and 3, the three export lines. Mock checks: the setups import
    on sparse fake gauge files (cfg 1002, 24 sources, 80000 steps, mass -0.022, c_SW 1.03144, mrhs 1, tolerance 1e-8; pieces 3, 3 or 2, 2, 2;
    no two methods share a tag, an output folder or a cache); the contraction loop of the main with numpy gives the same numbers for
    nt_chunk 1, 2 and 3; the job scripts with stub commands (run folder, srun line with 4 nodes and 32 ranks, variables); the read script on
    fake logs and the compare script on fake outputs with planted numbers.
NOT CHECKED: anything on a GPU. GPU-aware MPI has never run on more than one node with this build (in the first Frontier tests it hung at
times, with other settings); the GPU memory of nt_chunk 3.

BASE FILES (repo, md5 first 8 characters)
    a04m310/nu_post_nt_chunk_test_4node/method_2_nt_chunk_2: main 6e29d91f, setup 042324e9, job 8033f913, smearing 86169bf4 (byte copy)
    a04m310/nu_post_nt_chunk_test_4node: read script be09f453, compare script 9d98df76, read_quda_profile.py 4ecc98bd (byte copy)
tools/pt2_comm_tools.py 8d7ff619 (with make_dirac_nocheck) must be on Frontier in 2pt_production/tools.

FILES (md5, first 8 characters)
    58d2913e  compare_methods_techniques_together_test.py
    45c58fdf  method_1_nt_chunk_3/2pt_coulomb_boosted_sepq_frontier_a04m310_asis_second_setup_pass_techniques_together_test.py
    a26f85d4  method_1_nt_chunk_3/2pt_frontier_a04m310_techniques_together_test_method_1_nt_chunk_3.sh
    86169bf4  method_1_nt_chunk_3/coulomb_smearing_boost_direction.py
    5d4cbca4  method_1_nt_chunk_3/sepq_2pt_setup_frontier_a04m310_techniques_together_test.py
    45c58fdf  method_2_nt_chunk_2_gpu_aware_mpi/2pt_coulomb_boosted_sepq_frontier_a04m310_asis_second_setup_pass_techniques_together_test.py
    dcd2884e  method_2_nt_chunk_2_gpu_aware_mpi/2pt_frontier_a04m310_techniques_together_test_method_2_nt_chunk_2_gpu_aware_mpi.sh
    86169bf4  method_2_nt_chunk_2_gpu_aware_mpi/coulomb_smearing_boost_direction.py
    f0d20f3d  method_2_nt_chunk_2_gpu_aware_mpi/sepq_2pt_setup_frontier_a04m310_techniques_together_test.py
    45c58fdf  method_3_nt_chunk_3_gpu_aware_mpi/2pt_coulomb_boosted_sepq_frontier_a04m310_asis_second_setup_pass_techniques_together_test.py
    357bbcec  method_3_nt_chunk_3_gpu_aware_mpi/2pt_frontier_a04m310_techniques_together_test_method_3_nt_chunk_3_gpu_aware_mpi.sh
    86169bf4  method_3_nt_chunk_3_gpu_aware_mpi/coulomb_smearing_boost_direction.py
    69b56bba  method_3_nt_chunk_3_gpu_aware_mpi/sepq_2pt_setup_frontier_a04m310_techniques_together_test.py
    4ecc98bd  read_quda_profile.py
    3dd77254  read_techniques_together_test_logs.py
