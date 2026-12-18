delta_2pt_production_a06m310_stream_a_direction_z (written 2026-12-08): 2pt production of a06m310 streama on delta, boost direction z only.

THE CODE
    setting   the Delta a06 setting decided 2026-12-08 = the code of job 25038828 (second multigrid setup pass + cache switch + nu_post [8, 4, 8]; NU_POST change of 2026-12-08, before: job 25015660 without nu_post): 2 gpuA100x4 nodes per cfg, grid [1, 1, 1, 8], hostpark, mrhs 1, nt_chunk 1, one cfg per array task
    base      delta/final_decision_for_production_delta/a06m310/delta_2pt_production_a06m310_stream_a_direction_x
    new       the 2pt case Equal_energy_perp_q: q = (+-1, +-1, 0), p_f = (qx, 0, pz), p_i = p_f - q = (0, -qy, pz): E_f = E_i, xi = 0, t = -q_T^2
              (lines marked Equal_energy_perp_q in the main and the setup; tools/pt2_comm_tools_Equal_energy_perp_q.py = tools/pt2_comm_tools.py + the case)
    names     ensemble, stream, cluster and direction in every output folder and file name (setup: cluster, stream, smear_tag, current_dir)
    sources   36 t_src x 3 x x 3 y x 3 z = 972 per cfg and direction (decided 2026-12-08; was 24 x 4 x 4 x 8 = 3072), the same on Delta and Frontier
    direction the job script accepts only BOOST_DIRECTION=z; the main is the same file in the x, y and z folders
    gauge: as the base folder
Everything else (physics, solver, MPI layout, job layout) is the base's. Delta and Frontier folders of one ensemble and stream give a cfg
the same sources and differ only in the MPI layout, nt_chunk / methods, paths and job scripts: do not measure one cfg on both clusters.

RUN (from this folder)
    mkdir -p /u/sliu54/QUDA_resources/.cache/quda_a06m310_final_8gpu_2node_gpuA100x4
    cp -n /u/sliu54/QUDA_resources/.cache/quda_a06m310_8gpu_2node_gpuA100x4_techniques_together_test_method_1_cache_switch_nu_post/tunecache.tsv /u/sliu54/QUDA_resources/.cache/quda_a06m310_final_8gpu_2node_gpuA100x4/
    mkdir -p logs && BOOST_DIRECTION=z sbatch --array=<first>-<last> 2pt_production_a06m310_streama_delta.sh      (task i measures cfg_list[i]: the complete gauge files >= 1002, in order)

CHECKED WITHOUT A GPU (2026-12-08)
    Built by a script with asserted replacements from the base files. Against the base: the main differs in the setup import, the tools
    import and the Equal_energy_perp_q lines; the setup in the tools import, the case lines, cluster/stream/smear_tag/current_dir; the job script in
    the names, -J, the log and run-folder names, the tools path and the direction guard. Every delta_params value equals the base's.
    CPU mock (numpy stand-ins for cupy and PyQUDA, 4^3 x 8 lattice, one spatial source): the real main writes 28 files per 2 cfgs, no NaN,
    and Equal_energy_perp_q[q, pz] = exp(-i 2pi/L q.x_src) * plain[p_f] to 3e-16 for pion and proton (q -> -q fails, as it must); the two-source run
    equals the mean of the one-source runs exactly. The Delta job scripts with stub commands: the srun line, run folder and direction guard.
    NU_POST (2026-12-08): the main = the 2026-12-08 main + the six nu_post lines and the MULTIGRID PARAMS line of job 25038828, code unchanged
    (only the marker); the job script and setup changed in comments only. CPU mock of the new main: runs, logs nu_post [8, 4, 8, 8, 8].
    On a GPU (job 25038828, cfg 1002, 24 sources): 864 solves 0 bad, 2pt vs 24901487 4.02e-8 (rel 1.3e-6), 31.61 s per source.
NOT CHECKED: anything on a GPU with this file; the new case has never run on a cluster; nu_post on Delta only on cfg 1002.

FILES (md5, first 8 characters)
    7afe8253  2pt_production_a06m310_streama_delta.py
    a6194f1a  2pt_production_a06m310_streama_delta.sh
    a3b0880b  coulomb_smearing_boost_direction_tchunk.py
    1d1f5e1f  setup_2pt_production_a06m310_streama_delta.py
