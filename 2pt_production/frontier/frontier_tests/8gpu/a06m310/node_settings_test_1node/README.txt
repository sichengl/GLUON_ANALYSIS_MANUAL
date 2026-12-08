a06m310 node settings test on 1 Frontier node (written 2026-12-06). No earlier file is changed.

QUESTION
Two settings of the Frontier a06m310 run were carried over from Delta or switched off long ago and never measured on this lattice:
    nt_chunk 1          the contraction takes ONE local time slice at a time. That value was chosen for Delta's 40 GB GPUs; a Frontier GPU has
                        64 GB (rocm-smi shows 68.7e9 bytes). In the a06 node test on 3 Frontier nodes a contraction section took 1.45 s with
                        nt_chunk 1 against 0.96 s with nt_chunk 4.
    GPU-aware MPI off   every halo is copied from the GPU to host memory, sent, and copied back to the GPU. The Frontier user guide calls
                        GPU-aware MPI "highly recommended"; it was switched off here because it hung in the first Frontier tests, with
                        settings that were not recorded. A column solve on this 8-GPU grid took 1.77 s against 0.566 s on Delta.
Does either setting make the run faster with the same 2pt numbers?

THE REFERENCE (not run again)
method_0_reference of the multigrid middle level test (../multigrid_middle_level_test_1node, job 6092744): the same main, cfg 1002, 24 sources,
80000 gauge-fixing steps, second multigrid setup pass, nt_chunk 1, GPU-aware MPI off. The read and compare scripts take its log and its output
from that test's folders. What the node test (job 6015480, one setup pass) gives as a guide: 83.8 s per source, of which the contraction
17.5 s (4 sections of about 4.4 s) and the 36 column solves about 55 to 65 s; gauge fixing about 12 minutes.

THE THREE METHODS (one job each: everything as in the reference except the one change; every changed line is marked SETTINGS TEST)
    method_1_nt_chunk_4            one line of the setup: nt_chunk 4 instead of 1. The contraction then takes 4 of the 18 local time slices at
                                   a time (pieces of 4, 4, 4, 4, 2). The numbers are the same sums; only the size of the pieces differs.
                                   Needs more GPU memory during the contraction: about 2.9 GB per time slice in work, so about 9 GB more.
    method_2_gpu_aware_mpi         three export lines of the job script, the ones of the Frontier user guide:
                                       QUDA_ENABLE_GDR=1               QUDA hands MPI the halo while it is still in GPU memory
                                       MPICH_GPU_SUPPORT_ENABLED=1     Cray MPICH accepts GPU buffers (the GTL library is already loaded by LD_PRELOAD)
                                       HSA_ENABLE_IPC_MODE_LEGACY=1    the GPU-to-GPU copy mechanism this Cray MPICH supports (also the default)
                                   QUDA_ENABLE_P2P stays 0. For the Dirac operator QUDA times every halo method in the first solves and keeps
                                   the fastest, and the host-memory methods stay in the list, so the solves should not get slower. The gauge
                                   fixing has no such choice: with QUDA_ENABLE_GDR=1 it always uses the GPU path.
    method_3_gpu_aware_mpi_no_ipc  method 2 plus MPICH_GPU_IPC_ENABLED=0: MPI does not copy directly from one GPU to another GPU of the node; it
                                   goes through host memory inside MPI. The guide says this is slower. It is here to tell where a failure of
                                   method 2 comes from: if method 2 hangs or gives wrong numbers and method 3 does not, the direct GPU-to-GPU
                                   copy is the cause (QUDA's own GPU-to-GPU copy, QUDA_ENABLE_P2P, gives silent halo errors on Frontier).
The main is the reference's main with only the setup import changed (the same file in the three folders). Every job script also writes the
loaded modules and the MPI / GPU variables of the job into the .out log (between "SETTINGS TEST environment:" and "... end"): what the
environment file env.sh sets was never recorded.

WHAT TO EXPECT
    method 1    contraction section about 4.4 -> about 2.9 s (if the factor 1.5 of the 3-node test holds), so about 6 s of about 80 s per
                source. GPU memory about 9 GB above the reference during the contraction.
    method 2    not known. On one node all 8 GPUs exchange inside the node, so everything rests on the direct GPU-to-GPU copy of MPI.
                On Delta the same QUDA switch made the gauge fixing about 3 times slower (job 24982648), and the job never reached a solve.
                If that happens here the gauge fixing takes about 36 instead of 12 minutes, which still fits the 2 h limit.
    method 3    slower than method 2 if method 2 works.

COST
Per job 1 node, at most 2 h: about 1 node-hour for method 1, up to 2 for methods 2 and 3. Three jobs: at most 6 node-hours.

HOW TO RUN (on Frontier, from this folder)
    C=/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/.cache
    for m in method_1_nt_chunk_4 method_2_gpu_aware_mpi method_3_gpu_aware_mpi_no_ipc; do
        mkdir -p $C/quda_a06m310_8gpu_1node_node_settings_test_$m
        cp -n $C/quda_a06m310_8gpu_1node_multigrid_middle_level_test/tunecache.tsv $C/quda_a06m310_8gpu_1node_node_settings_test_$m/
        (cd $m && mkdir -p logs && BOOST_DIRECTION=x sbatch 2pt_frontier_a06m310_node_settings_test_$m.sh)
    done
Every method has its own tuning cache, because the halo method QUDA keeps depends on the MPI settings. The cp line starts each from the cache
of the multigrid middle level test (the same grid, code and setup); QUDA keeps the halo choice under a key that names the allowed methods, so
methods 2 and 3 tune that choice anew. If the file is not there, the jobs tune everything from the start (several minutes more in the first
source). The three jobs can run at the same time.

HOW TO READ IT (from this folder, after the jobs)
    python3 read_node_settings_test_logs.py                                        the numbers of every log (the reference first) and a summary
    python3 ../../../../../tools/check_solver_convergence.py method_*/logs/*.out   every solve reached the requested residual (bad solves 0)
    . /ccs/home/syritsyn/build/frontier/pyquda-2025/env.sh; python3 compare_methods_node_settings_test.py      the 2pt of every method against the reference
    for m in ../multigrid_middle_level_test_1node/method_0_reference method_*; do echo $m; cat $m/runs/*/gpu_mem.csv | awk -F, '{if ($2 > p) p = $2} END {printf "    highest GPU memory %.1f GB\n", p / 1e9}'; done
    python3 read_quda_profile.py /lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/.cache/quda_a06m310_8gpu_1node_node_settings_test_method_*/profile_method_*_0_async.tsv
1. Correct first:
       every solve converged (read script: "solves above the requested residual 0"; check script: bad solves 0);
       the 2pt agree with the reference: whole arrays about 1e-9 to 1e-7 (the solver tolerance is 1e-8; every job tunes its own kernels, so
       two runs of the same code differ by this much too), noise per (momentum, tsep) below about 1e-4. For methods 2 and 3 a larger
       difference means a wrong halo: the method is out, whatever its speed;
       the line "QUDA_ENABLE_GDR=1 MPICH_GPU_SUPPORT_ENABLED=1 ..." and QUDA's "Enabling GPU-Direct RDMA access" are in the logs of methods
       2 and 3; "=not set" and "Disabling GPU-Direct RDMA access" in method 1 (if the environment block of method 1 already shows
       MPICH_GPU_SUPPORT_ENABLED=1, env.sh sets it, and methods 2 and 3 differ from the reference by the other lines only).
2. method 1, in the SUMMARY of the read script, last column (seconds per contraction section) and seconds per source:
       any clear drop with the same 2pt is a gain at no cost in node-hours, IF the memory fits: the highest GPU memory (the awk line above)
       must stay well below 68.7 GB; expect about 9 GB above the reference. Then nt_chunk 4 goes into the Frontier a06 setup.
       a04 on 4 nodes has 6 local time slices of 64^3 (about 6.8 GB in work per slice): its value needs its own check, not this one.
3. methods 2 and 3, in the SUMMARY:
       seconds per column solve        the number that counts. Down by 5 % or more with correct 2pt: worth taking into production.
                                       Between about 2 % and 5 %: your call. Below 2 %: drop.
       seconds of the gauge fixing     if it is much higher than the reference's (as on Delta), the solves must pay for it. The gauge
                                       fixing runs once per cfg and job start; a cfg has 3072 sources in production, so 24 minutes more
                                       gauge fixing is paid back by 0.5 s per source.
       iterations per column solve     must be the same as the reference's within the usual scatter (the halo method does not change the numbers).
4. The profile reader shows the seconds per lattice size (multigrid level) of each job, QUDA's estimate. The files are written only when a
   job ends normally.

IF A JOB STOPS OR HANGS
    methods 2 and 3, stop in the first seconds with an MPI message (GTL, GPU support): GPU-aware MPI cannot be switched on for this python
        build by environment variables alone. The lines of the .err log say why.
    methods 2 and 3, no new log line for more than 10 minutes: a hang. The gauge fixing writes a line every 500 steps (every few seconds), the
        solves a line per column. scancel the job; where the log stops (gauge fixing, multigrid setup, first solve) is the result.
        Slow is not hung: lines that keep coming, only further apart, mean the job is running.
    method 1, cupy "OutOfMemoryError" in the first contraction: nt_chunk 4 does not fit next to QUDA's memory; the "AFTER INVERT" line
        before it shows how much was in use.
    A job stopped at the time limit keeps the t_src it has saved (8 sources each); the read script works on a log that is not complete.

WHAT WAS CHECKED WITHOUT A GPU (2026-12-06)
    The files are made by a script with asserted replacements (every replaced text found exactly once) from the files of
    ../multigrid_middle_level_test_1node/method_0_reference (submitted as job 6092744). diff against them shows only the lines marked
    SETTINGS TEST, the names and the header comments; the main differs in the setup import and three comment lines.
    QUDA source (develop): QUDA_ENABLE_GDR=1 adds the GPU-buffer halo methods to the ones tuned for the fine and the coarse Dirac operators
    (lib/dslash_policy.hpp, lib/dslash_coarse_launch.hpp); the host-memory methods stay in the list; the list is part of the tuning-cache key.
    With QUDA_ENABLE_P2P=0 set, QUDA's own GPU-to-GPU copy stays off (include/communicator_quda.h). The gauge-field halo exchange of the
    gauge fixing uses the GPU path whenever QUDA_ENABLE_GDR=1 (lib/gauge_field.cpp, lib/gauge_fix_ovr.cu).
    Frontier user guide, section GPU-Aware MPI (read through a fetch summary on 2026-12-06): the three variables of method 2;
    HSA_ENABLE_IPC_MODE_LEGACY is 1 by default; MPICH_GPU_IPC_ENABLED is 1 by default when MPICH_GPU_SUPPORT_ENABLED=1, and switching it off
    "is known to noticeably impact intra-node MPI performance"; cray-mpich 8.1.31 lists ROCm 6.2.4 as compatible (6.2.0 officially supported).
    Mock checks: the setups import on sparse fake gauge files and equal the reference setup except the names (and nt_chunk in method 1):
    cfg 1002, 24 sources, 80000 gauge-fixing steps, mrhs 1, tolerance 1e-8, blocks unchanged; the contraction lines of the main, run with
    numpy on a small random lattice piece of 18 time slices, give identical results with nt_chunk 1, 4 and 18; the job scripts with stub
    commands (run folder with the copies and log links, srun line with --icfg 0 --n 1, the GPU-aware variables only in methods 2 and 3 and
    MPICH_GPU_IPC_ENABLED=0 only in method 3, the profile name per method and job, BOOST_DIRECTION=z refused); the read script on fake logs
    with planted numbers (with and without the reference log, a log without solves); the compare script on fake outputs (a planted 1e-3 is
    found, a missing file is counted, a copy gives 0).
NOT CHECKED: anything on a GPU; whether Frontier's QUDA build (mid-2025) has the same halo-method list as the develop source read here;
whether the python build accepts MPICH_GPU_SUPPORT_ENABLED=1; whether nt_chunk 4 fits the GPU memory (estimate only); that job 6092744
finished (the compare script needs its output; the read script only loses the "change" column without its log).

BASE FILES (repo, md5 first 8 characters): a06m310/multigrid_middle_level_test_1node/method_0_reference: main 038d73a0, setup 2860de7b,
job a1eae855, smearing 86169bf4 (byte copy); read script b1995757, compare script 691a7871, profile reader 4ecc98bd (byte copy).
tools/pt2_comm_tools.py 8d7ff619 (with make_dirac_nocheck) must be on Frontier in 2pt_production/tools.

FILES (md5, first 8 characters)
    7f9c42cc  compare_methods_node_settings_test.py
    12b33145  method_1_nt_chunk_4/2pt_coulomb_boosted_sepq_frontier_a06m310_streama_second_setup_pass_node_settings_test.py
    7f2ac074  method_1_nt_chunk_4/2pt_frontier_a06m310_node_settings_test_method_1_nt_chunk_4.sh
    86169bf4  method_1_nt_chunk_4/coulomb_smearing_boost_direction.py
    299e8b67  method_1_nt_chunk_4/sepq_2pt_setup_frontier_a06m310_streama_node_settings_test.py
    12b33145  method_2_gpu_aware_mpi/2pt_coulomb_boosted_sepq_frontier_a06m310_streama_second_setup_pass_node_settings_test.py
    df79d1a0  method_2_gpu_aware_mpi/2pt_frontier_a06m310_node_settings_test_method_2_gpu_aware_mpi.sh
    86169bf4  method_2_gpu_aware_mpi/coulomb_smearing_boost_direction.py
    a27ebd96  method_2_gpu_aware_mpi/sepq_2pt_setup_frontier_a06m310_streama_node_settings_test.py
    12b33145  method_3_gpu_aware_mpi_no_ipc/2pt_coulomb_boosted_sepq_frontier_a06m310_streama_second_setup_pass_node_settings_test.py
    f8cfcea8  method_3_gpu_aware_mpi_no_ipc/2pt_frontier_a06m310_node_settings_test_method_3_gpu_aware_mpi_no_ipc.sh
    86169bf4  method_3_gpu_aware_mpi_no_ipc/coulomb_smearing_boost_direction.py
    4c97d9b6  method_3_gpu_aware_mpi_no_ipc/sepq_2pt_setup_frontier_a06m310_streama_node_settings_test.py
    10566150  read_node_settings_test_logs.py
    4ecc98bd  read_quda_profile.py
