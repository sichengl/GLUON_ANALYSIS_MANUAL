a04m310 on 4 Frontier nodes: nu_post [8, 4, 8] and nt_chunk 2, each on top of the second multigrid setup pass (written 2026-12-06).
No earlier file is changed.

WHY
On a06 (1 Frontier node, cfg 1002) 4 smoothing sweeps on the middle multigrid level instead of 8 cut the time of a column solve by 12.6 % with
the same 2pt (job 6092745 against 6092744). a04 has never run with it. Its middle level has 16 x 16 x 16 x 2 sites per GPU and blocks of
4 x 4 x 4 x 3 fine sites, a weaker reduction than on a06, so the middle level should carry at least as large a share of the solver time.
All a04 timings are at the test mass m = -0.022; the tuned mass will be lighter and every setting slower, but the comparison between settings
should carry over.
The second method tests a Frontier-only setting: nt_chunk 1 (the contraction takes ONE local time slice at a time) was chosen for Delta's 40 GB
GPUs; a Frontier GPU has 64 GB. On a06 a contraction section took 1.45 s with nt_chunk 1 against 0.96 s with nt_chunk 4 (3 Frontier nodes).

THE REFERENCE (not run again)
method_2_second_setup_pass of the a04 multigrid setup test (../multigrid_setup_test_4node, job 6092661): the production code with a second pass
of the multigrid setup, cfg 1002, 24 sources, 80000 gauge-fixing steps, m -0.022, c_SW 1.03144, nt_chunk 1. The read and compare scripts take its
log and output from that test's folders. I have NOT seen its result: if that job failed at the second setup pass (QUDA "Solver appears to have
diverged"), both jobs of this folder fail in the same place, about 35 minutes in, and should not be submitted.

THE TWO METHODS (one job each: everything as in the reference except the one change; every changed line is marked NU POST TEST)
    method_1_nu_post_8_4_8    4 smoothing sweeps on the middle level instead of 8; the fine grid keeps 8 (three lines after make_dirac_nocheck in
                              the main, the ones of the a06 job 6092745). No extra GPU memory.
    method_2_nt_chunk_2       one line of the setup: nt_chunk 2 instead of 1. The contraction takes 2 of the 6 local time slices at a time.
                              The numbers are the same sums. Needs about 7 GB more GPU memory during the contraction (about 6.8 GB of work
                              arrays per 64^3 time slice).
Both mains also write one log line with the multigrid values, and both job scripts name QUDA's profile files per method and job (the base
script gave a full path there, so no profile was written).

COST
Per job 4 nodes for about 70 minutes (gauge fixing 80000 steps about 32 minutes, setup, 24 sources of about 60 s) = about 5 node-hours; the two
jobs about 10, at most 16 (2 h limit).

HOW TO RUN (on Frontier, from this folder)
    sacct -j 6092661 -X --format=JobID,JobName%12,State,Elapsed          the reference must be COMPLETED
    C=/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/.cache
    mkdir -p $C/quda_a04m310_32gpu_4node_nu_post_nt_chunk_test
    cp -n $C/quda_a04m310_32gpu_4node_multigrid_setup_test/tunecache.tsv $C/quda_a04m310_32gpu_4node_nu_post_nt_chunk_test/
    for m in method_1_nu_post_8_4_8 method_2_nt_chunk_2; do (cd $m && mkdir -p logs && BOOST_DIRECTION=x sbatch 2pt_frontier_a04m310_nu_post_nt_chunk_test_$m.sh); done
The cp line starts the tuning cache from the one of the reference's test (the same grid and code).

HOW TO READ IT (from this folder, after the jobs)
    python3 read_nu_post_nt_chunk_test_logs.py                                     the numbers of every log (the reference first) and a summary
    python3 ../../../../../tools/check_solver_convergence.py method_*/logs/*.out   every solve reached the requested residual (bad solves 0)
    ( . /ccs/home/syritsyn/build/frontier/pyquda-2025/env.sh; python3 compare_methods_nu_post_nt_chunk_test.py )      the 2pt against the reference
    for m in ../multigrid_setup_test_4node/method_2_second_setup_pass method_*; do echo $m; cat $m/runs/*/gpu_mem.csv | awk -F, '{if ($2 > p) p = $2} END {printf "    highest GPU memory %.1f GB\n", p / 1e9}'; done
    python3 read_quda_profile.py /lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/.cache/quda_a04m310_32gpu_4node_nu_post_nt_chunk_test/profile_method_*_0_async.tsv
1. Correct first: every solve converged; the 2pt agree with the reference (whole arrays about 1e-9 to 1e-7, noise per (momentum, tsep) below
   about 1e-4); the "MULTIGRID PARAMS" line shows nu_post [8, 4, 8, 8, 8] in method 1 and [8, 8, 8, 8, 8] in method 2.
2. method 1, in the SUMMARY: seconds per column solve against the reference. Down by 5 % or more: it goes into the a04 code. Between about 2 %
   and 5 %: your call. Below 2 %: drop. The iterations per column solve should be about those of the reference.
3. method 2, in the SUMMARY: seconds per contraction section (last column) and seconds per source. Any clear drop with the same 2pt is a gain,
   IF the highest GPU memory (the awk line; gpu_mem.csv has the 8 GPUs of the first node) stays well below 68.7 GB.
4. The profile reader shows the seconds per lattice size of each job (QUDA's estimate): 32x64x64x6 is the fine grid, 8x16x16x2 the middle level,
   4x8x8x2 the coarsest. This is the first a04 profile; the reference job wrote none.

WHAT WAS CHECKED WITHOUT A GPU (2026-12-06)
    The files are made by a script with asserted replacements (every replaced text found exactly once) from
    a04m310/multigrid_setup_test_4node/method_2_second_setup_pass. diff against it shows only the lines marked NU POST TEST, the names and the
    header comments. Mock checks: both setups import on sparse fake gauge files and equal the reference setup except the names (and nt_chunk in
    method 2): cfg 1002, 24 sources, 80000 steps, m -0.022, c_SW 1.03144, mrhs 1, tolerance 1e-8, grid [1, 1, 1, 32], blocks unchanged, middle
    level 16 x 16 x 16 x 2; the nu_post lines on a stand-in object give [8, 4, 8, 8, 8]; the contraction lines of the main, run with numpy on a
    small random lattice piece, give identical results for different piece sizes; the job scripts with stub commands (srun -N 4 -n 32, --icfg 0
    --n 1, run folder with the copies, profile name per method and job); the read script on fake logs with planted numbers; the compare script
    on fake outputs (2e-8 is reported, a planted 1e-3 is found).
NOT CHECKED: anything on a GPU; the result of the reference job 6092661; whether nt_chunk 2 fits the GPU memory (estimate only).

BASE FILES (repo, md5 first 8 characters): a04m310/multigrid_setup_test_4node/method_2_second_setup_pass: main dfef03d2, setup df4160b4,
job c174f3d8, smearing 86169bf4 (byte copy); read script from a06m310/node_settings_test_1node (10566150), compare script from
a06m310/multigrid_middle_level_test_1node (691a7871), profile reader 4ecc98bd (byte copy).
tools/pt2_comm_tools.py 8d7ff619 (with make_dirac_nocheck) must be on Frontier in 2pt_production/tools.

FILES (md5, first 8 characters)
    9d98df76  compare_methods_nu_post_nt_chunk_test.py
    102a5453  method_1_nu_post_8_4_8/2pt_coulomb_boosted_sepq_frontier_a04m310_asis_second_setup_pass_nu_post_8_4_8.py
    0e0b9f5f  method_1_nu_post_8_4_8/2pt_frontier_a04m310_nu_post_nt_chunk_test_method_1_nu_post_8_4_8.sh
    86169bf4  method_1_nu_post_8_4_8/coulomb_smearing_boost_direction.py
    07495a63  method_1_nu_post_8_4_8/sepq_2pt_setup_frontier_a04m310_nu_post_nt_chunk_test.py
    6e29d91f  method_2_nt_chunk_2/2pt_coulomb_boosted_sepq_frontier_a04m310_asis_second_setup_pass_nt_chunk_2.py
    8033f913  method_2_nt_chunk_2/2pt_frontier_a04m310_nu_post_nt_chunk_test_method_2_nt_chunk_2.sh
    86169bf4  method_2_nt_chunk_2/coulomb_smearing_boost_direction.py
    042324e9  method_2_nt_chunk_2/sepq_2pt_setup_frontier_a04m310_nu_post_nt_chunk_test.py
    be09f453  read_nu_post_nt_chunk_test_logs.py
    4ecc98bd  read_quda_profile.py
