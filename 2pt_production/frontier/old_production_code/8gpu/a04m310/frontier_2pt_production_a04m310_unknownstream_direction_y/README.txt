frontier_2pt_production_a04m310_unknownstream_direction_y (written 2026-12-08): 2pt production of a04m310 unknownstream on frontier, boost direction y only.

THE CODE
    setting   the Frontier a04 setting decided 2026-12-07 = the code of job 6097266 (second pass + nt_chunk 2): 4 nodes (32 GCDs) per cfg, one srun per cfg. Mass -0.0358: tuned on the Frontier pion scan (2026-12-08; it replaced the test value -0.022); c_SW 1.03144 from the HYP plaquette (the scan gives 1.031446)
    base      frontier/final_production_frontier/8gpu/a04m310/frontier_2pt_production_a04m310_direction_x (12-07, scratchpad only)
    new       the 2pt case Equal_energy_perp_q: q = (+-1, +-1, 0), p_f = (qx, 0, pz), p_i = p_f - q = (0, -qy, pz): E_f = E_i, xi = 0, t = -q_T^2
              (lines marked Equal_energy_perp_q in the main and the setup; tools/pt2_comm_tools_Equal_energy_perp_q.py = tools/pt2_comm_tools.py + the case)
    names     ensemble, stream, cluster and direction in every output folder and file name (setup: cluster, stream, smear_tag, current_dir)
    direction the job script accepts only BOOST_DIRECTION=y; the main is the same file in the x, y and z folders
    gauge: as the base folder
Everything else (physics, solver, MPI layout, job layout) is the base's. Delta and Frontier folders of one ensemble and stream give a cfg
the same sources and differ only in the MPI layout, nt_chunk / methods, paths and job scripts: do not measure one cfg on both clusters.

RUN (from this folder)
    C=/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/.cache
    mkdir -p $C/quda_a04m310_final_32gcd
    cp -n $C/quda_a04m310_32gpu_4node_nu_post_nt_chunk_test/tunecache.tsv $C/quda_a04m310_final_32gcd/
    mkdir -p logs && BOOST_DIRECTION=y ICFG_START=0 sbatch -N $((4 * N)) 2pt_production_a04m310_unknownstream_frontier.sh      (N cfgs, 4 nodes each; see the base README for the 12 h chain)

CHECKED WITHOUT A GPU (2026-12-08)
    Built by a script with asserted replacements from the base files. Against the base: the main differs in the setup import, the tools
    import and the Equal_energy_perp_q lines; the setup in the tools import, the case lines, cluster/stream/smear_tag/current_dir; the job script in
    the names, -J, the log and run-folder names, the tools path and the direction guard. Every delta_params value equals the base's.
    CPU mock (numpy stand-ins for cupy and PyQUDA, 4^3 x 8 lattice, one spatial source): the real main writes 28 files per 2 cfgs, no NaN,
    and Equal_energy_perp_q[q, pz] = exp(-i 2pi/L q.x_src) * plain[p_f] to 3e-16 for pion and proton (q -> -q fails, as it must); the two-source run
    equals the mean of the one-source runs exactly. The Delta job scripts with stub commands: the srun line, run folder and direction guard.
NOT CHECKED: anything on a GPU; the new case has never run on a cluster.

FILES (md5, first 8 characters)
    54ddb7ff  2pt_production_a04m310_unknownstream_frontier.py
    e1865046  2pt_production_a04m310_unknownstream_frontier.sh
    86169bf4  coulomb_smearing_boost_direction.py
    6ea13e89  setup_2pt_production_a04m310_unknownstream_frontier.py
