delta_2pt_production_a04m310_unknownstream_direction_x (written 2026-12-08): 2pt production of a04m310 (no stream letter: unknownstream) on delta, boost direction x only.

THE CODE
    setting   decided 2026-12-08 for Delta a04 = the code of job 24715815 (a04m310/12node_gpuA100x4/method_1_mrhs1): 12 gpuA100x4 nodes per cfg,
              grid [1, 1, 1, 48], multigrid blocks [[4, 4, 4, 2], [2, 2, 2, 1]], mrhs 1, nt_chunk 1, NO second multigrid setup pass, NO nu_post,
              NO cache switch, one cfg per array task (--n 1)
    why       on Delta a04 the first multigrid setup of a process has never failed; later setups in the same process (refresh for the next cfg,
              second setup pass, destroy + new) diverged often, most at light masses. One cfg per task = one setup per process. Never raise --n.
    main      delta/delta_tests/a04m310/12node_gpuA100x4/method_1_mrhs1/2pt_coulomb_boosted_sepq_delta_a04m310_asis.py (md5 c5594dd3) + the case
              Equal_energy_perp_q (lines marked Equal_energy_perp_q) + the setup import; the same file in the x, y and z folders. Against the
              Frontier a04 production main it lacks only the second setup pass and its log lines.
    setup     the Frontier a04 production setup of the same direction, changed only in the GPU grid, multigrid blocks, nt_chunk (1), Delta gauge
              folder, output root, tuning cache and cluster: a cfg has the same physics, sources (3072) and file names (apart from the cluster)
              on both clusters. Against the setup of job 24715815: c_SW 1.03144 (measured; the test had 1.029) and the 3072 production sources.
    job       the Delta a06 production array script of the same direction resized: 12 nodes, --mem 208G (the a04 12-node tests), --time 40 h,
              names; same srun line (--kill-on-bad-exit=1, --n 1), environment and QUDA variables. The direction guard accepts only x.
    names     a04m310_unknownstream_delta_m<mass>_... with _direction_x; current_dir /work/hdd/biqz/sliu54/2pt_production/a04m310_final_production_3072src_unknownstream_delta_direction_x
    NOT FINAL the smearings are a09's scaled in fm (the mass is the tuned -0.0358 of 2026-12-08, Frontier pion scan; it replaced the test value -0.022),
              as in the Frontier a04 production. Delta and Frontier give a cfg the same sources: never measure one cfg on both clusters.
    gauge     /work/hdd/biqz/MILC/l64192f211b700m00316m0158m188 (10 files 1002 .. 1056 on 2026-12-08). The cfg list is read from this folder when a
              task starts: upload every gauge file before submitting, add none while tasks run.
    time      job 24715815 (mass -0.022): 24.5 s per source -> about 21.8 h and 1045 charged h per cfg; the tuned (lighter) mass: about 26-28 h,
              1250-1350 charged h.

RUN (from this folder)
    mkdir -p /u/sliu54/QUDA_resources/.cache/quda_a04m310_final_48gpu_12node_gpuA100x4
    cp -n /u/sliu54/QUDA_resources/.cache/quda_a04m310_48gpu_12node_gpuA100x4/tunecache.tsv /u/sliu54/QUDA_resources/.cache/quda_a04m310_final_48gpu_12node_gpuA100x4/
    mkdir -p logs && BOOST_DIRECTION=x sbatch --array=<first>-<last> 2pt_production_a04m310_unknownstream_delta.sh      (task i measures cfg_list[i]: the complete gauge files >= 1002, in order)

CHECKED WITHOUT A GPU (2026-12-08)
    Built by a script with asserted replacements. Code lines: main = c5594dd3 + the case + setup import; job script = the Delta a06 production
    script apart from names and the smearing file. Setup values: Delta vs Frontier a04 production differ only in grid_size, multigrid, nt_chunk,
    cluster, current_dir, gauge folder, tuning cache and smear_tag (x, y, z); same 10 cfgs and 3072 sources.
    CPU mock (numpy stand-ins for cupy and PyQUDA, 4^3 x 8 lattice, 2 cfgs, one spatial source) in x, y and z: 28 files, no NaN,
    Equal_energy_perp_q = exp(-i 2pi/L q.x_src) * plain[p_f] to 3e-16 (asy_0xi control the same, q -> -q fails with 2.0).
    Job script with stub commands: srun -N 12 -n 48 --kill-on-bad-exit=1 ... --icfg <task> --n 1 --boost_direction x; other directions and
    non-array submissions refused.
ON A GPU: the code of job 24715815 (cfg 1002, 24 sources, c_SW 1.029, 25000 gauge-fixing steps) and the first multigrid setup of every Delta a04
    job so far. NOT CHECKED: this folder itself, 3072 sources on Delta, the tuned mass.

FILES (md5, first 8 characters)
    af562300  2pt_production_a04m310_unknownstream_delta.py
    f56e21a2  2pt_production_a04m310_unknownstream_delta.sh
    86169bf4  coulomb_smearing_boost_direction.py
    e2516efd  setup_2pt_production_a04m310_unknownstream_delta.py
