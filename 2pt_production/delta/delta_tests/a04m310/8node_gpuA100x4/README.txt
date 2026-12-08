a04m310 (l64192f211b700m00316m0158m188, 64^3 x 192) on 8 Delta gpuA100x4 nodes (4 A100-40GB per node): 32 GPUs along t, 6 time slices each
Written 2026-12-02 ("32GPU TEST").

Question: does the a04 2pt fit in 32 A100-40GB GPUs, and how many seconds per source does it take there?
On 12 gpuA100x4 nodes (48 GPUs) it runs; 8 nodes are charged 32 h per wall hour instead of 48.

folder               code       copied from
method_3_hostpark    hostpark   ../12node_gpuA100x4/method_3_hostpark
  main and smearing module: byte copies (the main differs from the a06 hostpark main, which ran on Delta in 24807018, only in the setup import)
  setup: grid [1, 1, 1, 32], multigrid [[4, 4, 4, 3], [2, 2, 2, 1]] (the Frontier a04 4node blocks on the same grid), c_SW 1.03144,
         gauge fixing 80000 steps, names, output folder, own tuning cache quda_a04m310_32gpu_8node_gpuA100x4; mass -0.022 kept (tuned mass not known yet)
  job script: 8 nodes, --time 02:00:00, --n 1 (cfg 1002 only: the test only asks whether it runs; a production cfg takes ~34 h on 32 GPUs,
              so a production job holds one cfg and never changes cfg), ulimit -c 0, srun --kill-on-bad-exit=1, names
Only hostpark is tested: the production code already used 27.2 GB after the solves on 48 GPUs (12-node method_1), ~40 GB scaled to 32 GPUs.
The run cannot be compared number for number with the 12-node runs: those used gauge fixing 25000 steps and c_SW 1.029.

Submit (from method_3_hostpark):
    mkdir -p logs && BOOST_DIRECTION=x sbatch 2pt_delta_a04m310_8node_gpuA100x4_method_3_hostpark.sh
Cost: at most 8 nodes x 2 h = 16 node-h = 64 charged h. Expected: ~1.5 h (gauge fixing 80000 steps up to ~1 h on 32 GPUs, multigrid setup
with tuning ~15-20 min, 24 sources x ~40 s); a time-limit stop after the first SAVE T_SRC still answers the question.

Read after the job (logs/pt2_a04m310_8node_gpuA100x4_method_3_hostpark_<jobid>.out/.err, run folder testruns/..._<jobid>/gpu_mem_<jobid>.csv):
    fits?        no "out of memory" / "Failed to allocate" / Traceback in .out or .err; cfg 1002 reaches its first SAVE T_SRC (8 sources);
                 peak of the csv (4 GPUs of the first node) below 40960 MiB; "AFTER INVERT" and "END CFG" GPU used
    speed        median "UNTIL CONTRACTION" seconds per source, first source of each cfg left out
    gauge fixing "COULOMB GAUGE FIXING: ... secs, theta ..." per cfg (first a04 numbers at 80000 steps), no "SKIP CFG"
    solver       python ../../../../../tools/check_solver_convergence.py logs/pt2_a04m310_8node_gpuA100x4_method_3_hostpark_<jobid>.out
Decision: production cfg (3072 sources) costs (3072 x s/src + start-up) / 3600 x 32 charged h on 8 x4 nodes.
    12 x4 production code: 1020 h/cfg (24.5 s/src), 12 x4 hostpark: 1194 h/cfg (28.9 s/src), both at 25000 steps.
    -> 8 x4 hostpark is cheaper than the 12-node production code below ~36 s/source, ties the 12-node hostpark at ~43 s/source.
