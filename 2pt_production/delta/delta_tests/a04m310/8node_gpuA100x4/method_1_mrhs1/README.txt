a04m310 PRODUCTION CODE on 8 Delta gpuA100x4 nodes (32 A100-40GB, 6 time slices each). Written 2026-12-05 ("8NODE PRODUCTION CODE TEST").

QUESTION
Does the a04 production code (method_1_mrhs1: every propagator kept on the GPU) fit in 32 GPUs, and how many seconds per source does it take there?
Known: the hostpark code ran on these 8 nodes (job 24883190, ../method_3_hostpark: 41.44 s per source, GPU peak 37,381 MiB of 40,960 MiB,
20.8 GB after the solves); the production code ran on 12 nodes (job 24715815: 24.5 s per source, 27.2 GB after the solves, of which 9.6 GB are
the propagators it keeps on the GPU).

ESTIMATE BEFORE THE RUN (not measured)
After the solves: QUDA ~20.8 GB (as in 24883190) + the kept propagators 9.6 GB x 1.5 (1.5 times more sites per GPU) = ~35 GB.
Sink smearing and contraction added ~11 GB of working memory in 24883190, so the peak would be ~46 GB against 42.9 GB (40,960 MiB) per A100:
most likely out of memory at the first sink smearing or contraction of the first source, about 50 minutes after the start (gauge fixing with
80000 steps takes ~46 minutes on 32 GPUs). The ~11 GB is the uncertain part, so it could fit.
If it fits: about 35-37 s per source (12-node speed per GPU), (3072 x s + ~3150 s) / 3600 x 32 = roughly 985-1050 charged h per production cfg,
against ~1045 for the 12-node production code and ~1160 for 8-node hostpark (all at mass -0.022).

FILES (everything else as in ../method_3_hostpark, so the output can be compared with 24883190 number for number)
    2pt_coulomb_boosted_sepq_delta_a04m310_asis.py     byte copy of ../../12node_gpuA100x4/method_1_mrhs1 (md5 c5594dd3): the production code
    coulomb_smearing_boost_direction.py                byte copy of ../../12node_gpuA100x4/method_1_mrhs1 (md5 86169bf4): the production smearing
    sepq_2pt_setup_delta_a04m310.py                    copy of ../method_3_hostpark (md5 10535f5c); changed: header, smear_tag, current_dir.
                                                       Same cfg 1002, 24 sources, mass -0.022, c_SW 1.03144, gauge fixing 80000 steps, grid [1,1,1,32],
                                                       multigrid [[4,4,4,3],[2,2,2,1]], mrhs 1, nt_chunk 1, and the SAME tuning cache
                                                       quda_a04m310_32gpu_8node_gpuA100x4 (as the four 12-node methods shared one)
    2pt_delta_a04m310_8node_gpuA100x4_method_1_mrhs1.sh   copy of ../method_3_hostpark (md5 f63c91c4); changed: SCRIPT, SMEAR, names, --time 01:30:00
                                                       (ulimit -c 0 and srun --kill-on-bad-exit=1 kept)
Changed lines are marked 8NODE PRODUCTION CODE TEST. Output: /work/hdd/biqz/sliu54/2pt_production/a04m310_node_test/8node_gpuA100x4_method_1_mrhs1.

COST
At most 8 nodes x 1.5 h = 48 charged h; ~27 charged h if it stops out of memory after ~50 minutes.

RUN (on Delta, from this folder)
    mkdir -p logs && BOOST_DIRECTION=x sbatch 2pt_delta_a04m310_8node_gpuA100x4_method_1_mrhs1.sh

READ (from this folder, after the job; L = logs/pt2_a04m310_8node_gpuA100x4_method_1_mrhs1_<jobid>)
    fits?    no "out of memory" / "Failed to allocate" / Traceback in $L.out and $L.err; "SAVE T_SRC" lines (8 sources each);
             peak of testruns/pt2_a04m310_8node_gpuA100x4_method_1_mrhs1_<jobid>/gpu_mem_<jobid>.csv below 40960 MiB; "AFTER INVERT" (estimate ~35 GB)
    speed    median "UNTIL CONTRACTION" seconds per source, first source left out
    solver   python3 ../../../../../tools/check_solver_convergence.py $L.out
    numbers  against 24883190 (same grid, solver and tuning cache): IDENTICAL expected (as the Frontier cross-check methods), SAME ~1e-15 also fine.
             Compare only these two runs (the compare script reads every folder it finds):
                 mkdir -p ~/cmp_a04_8node/a04m310_node_test
                 ln -sfn /work/hdd/biqz/sliu54/2pt_production/a04m310_node_test/8node_gpuA100x4_method_3_hostpark ~/cmp_a04_8node/a04m310_node_test/
                 ln -sfn /work/hdd/biqz/sliu54/2pt_production/a04m310_node_test/8node_gpuA100x4_method_1_mrhs1 ~/cmp_a04_8node/a04m310_node_test/
                 cd ../../.. && source ~/env_pyquda.sh && python compare_node_tests_delta.py --ens a04m310 --ref 8node_gpuA100x4_method_3_hostpark --base $HOME/cmp_a04_8node

CHECKED WITHOUT A GPU (2026-12-05)
    diff against the source files: only the lines listed above. Both setups imported on sparse fake gauge files of the right size: every
    delta_params value equal to ../method_3_hostpark; only smear_tag and current_dir differ; cfg 1002 first. Job script with stub srun / python /
    nvidia-smi: srun -N 8 -n 32 --kill-on-bad-exit=1 ... the _asis main --icfg 0 --n 1 --boost_direction x; run folder holds the _asis main, the
    setup, coulomb_smearing_boost_direction.py, pt2_comm_tools.py, the job script and the log links; BOOST_DIRECTION=z refused.
NOT CHECKED: anything on a GPU.
