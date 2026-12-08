a06m310 stream a on Delta: 2pt production folder, direction x (written 2026-12-08). No earlier file is changed.

THE SETTING (decided 2026-12-08: the code of job 25015660, a06m310/second_pass_cache_switch_test_2node_gpuA100x4)
    2 gpuA100x4 nodes per cfg, 4 ranks per node, grid [1, 1, 1, 8] (18 time slices per GPU), hostpark code
    second pass of the multigrid setup + cache switch (CUDA cache preference 0 for sink smearing and contraction); no nu_post
    mrhs 1, nt_chunk 1, multigrid blocks [[4, 4, 4, 3], [2, 2, 2, 3]], solver tolerance 1e-8, Coulomb gauge fixing 80000 steps
    mass -0.0398, c_SW 1.03493, smearings [6.75, 3.375, 0.8] and [2.25, 2.25, 0], tsep_max 30
    measured on cfg 1002 with 24 sources: 32.91 s per source, 864 solves all converged; 2pt bit for bit identical to job 24901487

WHAT IS NEW AGAINST THE TEST (every changed line is marked PRODUCTION)
    sources   3072 per cfg = 24 t_src x 4 x 4 x 8 spatial positions (t step 6, x and y step 12, z step 6; the test had 24 sources):
              the a09 production layout with the same spacings in fm, and the same as the Frontier a06 production folder
              (frontier/final_production_frontier/8gpu/a06m310/frontier_2pt_production_a06m310_stream_a_direction_x)
    names     smear_tag a06m310_streama_coulomb_...; output folder /work/hdd/biqz/sliu54/2pt_production/a06m310_final_production_3072src_streama_direction_x
    cache     one QUDA tuning cache for all tasks: /u/sliu54/QUDA_resources/.cache/quda_a06m310_final_8gpu_2node_gpuA100x4
    job       an array job, one cfg per task (task i measures cfg_list[i]), --time 32:00:00, -J pt2_a06_a_x; it stops at once if it is not
              submitted as an array
The main differs from 25015660's in the setup import only; the smearing file is a byte copy.

THE CFGS
cfg_list = the complete gauge files /work/hdd/biqz/MILC/l48144f211b672m0048m024m286a/l48144f211b672m0048m024m286a.<N> with N >= 1002, in order.
At the last count (2026-12-01) Delta had 10: 1002, 1008, 1014, 1020, 1026, 1032, 1038, 1050, 1056, 1062 (no 1044), so --array=0-9 for now.
More cfgs need their gauge files copied first. Rules:
    - The setup stops if any file in the gauge folder is not complete (4,586,471,520 bytes): a task that starts while a copy is running fails at once
      (before srun, nothing charged but the task is gone: submit its index again after the copy).
    - The array index is the position in that list. A file added with a number BELOW the last one moves the later cfgs to other indices: a pending
      task then measures a different cfg than planned (finished cfgs are skipped, so nothing is overwritten, but cfgs can be missed). Add files
      only above the last number while tasks are pending, or wait until the array is done.
    - The sources of a cfg depend on its number only ((N - 1002) / 6 steps of temporal_shift 5 and spatial_shift 5), not on its index.
    - Delta and Frontier give a cfg the SAME sources and the SAME file names: do not measure the same cfg on both clusters.
    - 1002 and 1008, and 1026 and 1032, are the same gauge field up to rounding (as the a09 repeats); every file in the list is measured.

TIME AND COST PER CFG
    one source 32.91 s; one t_src = 128 sources = about 70 min; one cfg = 24 t_src = about 28.1 h
    start of a task: read, Coulomb gauge fixing (about 19 min), HYP, two multigrid setup passes (about 1.5 min): about 25 min
    one cfg = about 28.5 h on 2 nodes = about 57 node-hours = about 228 charged hours (8 GPUs x 1.0)
    --time 32:00:00 leaves about 12 %. A task stopped at the time limit keeps every saved t_src: submit its index again (--array=<i>).
    Output: about 8.4 GB per cfg (my estimate: a09's 0.23 GB per t_src x 30 / 20 time slices); check with du after the first cfg.

HOW TO RUN (on Delta, from this folder)
    mkdir -p /u/sliu54/QUDA_resources/.cache/quda_a06m310_final_8gpu_2node_gpuA100x4 logs
    cp -n /u/sliu54/QUDA_resources/.cache/quda_a06m310_8gpu_2node_gpuA100x4_second_pass_cache_switch_test/tunecache.tsv /u/sliu54/QUDA_resources/.cache/quda_a06m310_final_8gpu_2node_gpuA100x4/
The cp line starts the tuning cache from the one of job 25015660, so the tasks do not tune (and do not all write the cache at once).
    J=2pt_coulomb_boosted_sepq_3072srcs_delta_final_a06m310_streama.sh
    the first cfg alone:      BOOST_DIRECTION=x sbatch --array=0 $J
    the others:               BOOST_DIRECTION=x sbatch --array=1-9 $J          (at most K tasks = 2 K nodes at a time: --array=1-9%K)
    one cfg again:            BOOST_DIRECTION=x sbatch --array=<i> $J
    keep nodes away:          sbatch --exclude=gpua068,gpua084 ...             (on 2026-12-06 a job on these two failed in the second setup pass)

WHAT TO LOOK AT
    logs/pt2_a06m310_streama_x_<jobid>_<task>.out and .err; the run folder /projects/biqz/sliu54/2pt_production/testruns/a06m310_streama_direction_x_<jobid>_<task>
    after about 1.5 h, the first cfg: grep -E "CACHE PREFERENCE|COULOMB GAUGE FIXING:|SECOND MULTIGRID SETUP PASS|SAVE T_SRC" logs/pt2_a06m310_streama_x_<jobid>_0.out
        CACHE PREFERENCE left by QUDA: 2; theta below 2e-6 (else the cfg is skipped: SKIP CFG); the second pass about 11.6 s; the first SAVE T_SRC
        about 1.6 h after the start
    python3 ../../../../tools/check_solver_convergence.py logs/pt2_a06m310_streama_x_<jobid>_*.out       every solve reached the requested residual
    a cfg is finished when its folder under the output folder holds 12 .h5 files and no parts/
    A failure in the multigrid setup ("MG level 1 (GPU): ERROR: Solver appears to have diverged") ends the task at once (--kill-on-bad-exit=1) and
    costs only its start (about 25 min x 8 GPUs): submit the index again, if needed with --exclude=<its nodes>.

WHAT WAS CHECKED WITHOUT A GPU (2026-12-08)
    The files are made by a script with asserted replacements (every replaced text found exactly once). Against their base files: the main differs
    in the setup import only; the setup in the four source lines, smear_tag, current_dir and quda_resource_path (every delta_params value other
    than the four source bases is 25015660's); the smearing file is a byte copy. The setup imported on sparse fake gauge files (the 10 Delta cfgs
    and a cfg 900): cfg_list 1002 .. 1062 without 1044 and 900; 24 t_src x 128 = 3072 sources, all distinct and inside the lattice for cfgs 1002,
    1008, 1032 (direction x); the same sources, smear_tag and cfg_list as the Frontier a06 production setup; a half-copied gauge file stops the
    import. The main compiles. The job script with stub srun / nvidia-smi / python (the setup lines with the real python): task 0 and task 7 run
    srun -N 2 -n 8 --kill-on-bad-exit=1 ... --icfg <task> --n 1 --boost_direction x with the cfgs 1002 and 1050, P2P 3, memory pool 0, tuning 1 and
    the production cache; the run folder holds the main, setup, smearing, pt2_comm_tools.py, the job script and the two log links; task 10 (past
    the list) stops with "missing gauge file"; no array id and BOOST_DIRECTION=z are refused.
NOT CHECKED: anything on a GPU. The 3072-source layout has never run on a06 (the code ran 24 and 32 sources per cfg).

BASE FILES (repo, md5 first 8 characters)
    a06m310/second_pass_cache_switch_test_2node_gpuA100x4: main e02653d5, setup 1e4c2d0b, job d9408e29, smearing a3b0880b (byte copy)
tools/pt2_comm_tools.py 8d7ff619 (with make_dirac_nocheck) must be on Delta in 2pt_production/tools (it is).

FILES (md5, first 8 characters)
    ed1dbda5  2pt_coulomb_boosted_sepq_3072srcs_delta_final_a06m310_streama.py
    335c350d  2pt_coulomb_boosted_sepq_3072srcs_delta_final_a06m310_streama.sh
    a3b0880b  coulomb_smearing_boost_direction_tchunk.py
    e94493fe  sepq_2pt_setup_delta_final_a06m310_streama.py
