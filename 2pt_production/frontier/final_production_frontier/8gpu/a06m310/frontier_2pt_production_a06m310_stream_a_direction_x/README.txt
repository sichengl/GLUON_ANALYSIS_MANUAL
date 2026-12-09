frontier_2pt_production_a06m310_stream_a_direction_x (written 2026-12-08): 2pt production of a06m310 streama on frontier, boost direction x only.

THE CODE
    setting   the Frontier a06 setting decided 2026-12-06 = the code of job 6099220 (second pass + nu_post [8,4,8] + nt_chunk 4): one node (8 GCDs) per cfg through Flux
    base      frontier/final_production_frontier/8gpu/a06m310/frontier_2pt_production_a06m310_stream_a_direction_x (12-07, scratchpad only)
    new       the 2pt case Equal_energy_perp_q: q = (+-1, +-1, 0), p_f = (qx, 0, pz), p_i = p_f - q = (0, -qy, pz): E_f = E_i, xi = 0, t = -q_T^2
              (lines marked Equal_energy_perp_q in the main and the setup; tools/pt2_comm_tools_Equal_energy_perp_q.py = tools/pt2_comm_tools.py + the case)
    names     ensemble, stream, cluster and direction in every output folder and file name (setup: cluster, stream, smear_tag, current_dir)
    sources   36 t_src x 3 x x 3 y x 3 z = 972 per cfg and direction (decided 2026-12-08; was 24 x 4 x 4 x 8 = 3072), the same on Delta and Frontier
    direction the job script accepts only BOOST_DIRECTION=x; the main is the same file in the x, y and z folders
    gauge: as the base folder
Everything else (physics, solver, MPI layout, job layout) is the base's. Delta and Frontier folders of one ensemble and stream give a cfg
the same sources and differ only in the MPI layout, nt_chunk / methods, paths and job scripts: do not measure one cfg on both clusters.

RUN (from this folder)
    C=/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/.cache
    mkdir -p $C/quda_a06m310_final_8gcd
    cp -n $C/quda_a06m310_8gpu_1node_techniques_together_test_method_1_nu_post_nt_chunk_4/tunecache.tsv $C/quda_a06m310_final_8gcd/
    mkdir -p logs && BOOST_DIRECTION=x ICFG_START=0 sbatch -N <cfgs> 2pt_production_a06m310_streama_frontier.sh      (one cfg per node; 12 h jobs need 184 nodes or more, see the base README)

CHECKED WITHOUT A GPU (2026-12-08)
    Built by a script with asserted replacements from the base files. Against the base: the main differs in the setup import, the tools
    import and the Equal_energy_perp_q lines; the setup in the tools import, the case lines, cluster/stream/smear_tag/current_dir; the job script in
    the names, -J, the log and run-folder names, the tools path and the direction guard. Every delta_params value equals the base's.
    CPU mock (numpy stand-ins for cupy and PyQUDA, 4^3 x 8 lattice, one spatial source): the real main writes 28 files per 2 cfgs, no NaN,
    and Equal_energy_perp_q[q, pz] = exp(-i 2pi/L q.x_src) * plain[p_f] to 3e-16 for pion and proton (q -> -q fails, as it must); the two-source run
    equals the mean of the one-source runs exactly. The Delta job scripts with stub commands: the srun line, run folder and direction guard.
NOT CHECKED: anything on a GPU; the new case has never run on a cluster.

FILES (md5, first 8 characters)
    d5f18a27  2pt_production_a06m310_streama_frontier.py
    581f9b35  2pt_production_a06m310_streama_frontier.sh
    86169bf4  coulomb_smearing_boost_direction.py
    5d3165c1  setup_2pt_production_a06m310_streama_frontier.py
