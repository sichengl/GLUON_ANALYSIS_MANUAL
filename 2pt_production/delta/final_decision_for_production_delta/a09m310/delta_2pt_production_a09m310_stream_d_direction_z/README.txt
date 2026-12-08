delta_2pt_production_a09m310_stream_d_direction_z (written 2026-12-08): 2pt production of a09m310 streamd on delta, boost direction z only.

THE CODE
    setting   the a09 Delta production code (a09m310/delta_2pt_production_a09m310_stream_e_direction_x): 1 gpuA100x4 node per task, grid [1, 1, 1, 4], 3 cfgs per array task
    base      delta/final_decision_for_production_delta/a09m310/delta_2pt_production_a09m310_stream_e_direction_x
    new       the 2pt case Equal_energy_perp_q: q = (+-1, +-1, 0), p_f = (qx, 0, pz), p_i = p_f - q = (0, -qy, pz): E_f = E_i, xi = 0, t = -q_T^2
              (lines marked Equal_energy_perp_q in the main and the setup; tools/pt2_comm_tools_Equal_energy_perp_q.py = tools/pt2_comm_tools.py + the case)
    names     ensemble, stream, cluster and direction in every output folder and file name (setup: cluster, stream, smear_tag, current_dir)
    direction the job script accepts only BOOST_DIRECTION=z; the main is the same file in the x, y and z folders
    gauge: /work/hdd/biqz/MILC/l3296f211b630m0074m037m440d (Delta had 200 stream-d files on 2026-12-08; which ones decides the array range)
Everything else (physics, solver, MPI layout, job layout) is the base's. Delta and Frontier folders of one ensemble and stream give a cfg
the same sources and differ only in the MPI layout, nt_chunk / methods, paths and job scripts: do not measure one cfg on both clusters.

RUN (from this folder)
    mkdir -p logs && BOOST_DIRECTION=z sbatch --array=<first>-<last>:3 2pt_production_a09m310_streamd_delta.sh      (task i measures cfg_list[i], [i+1], [i+2] of the fixed 800-cfg list 204 .. 4998)
    the script header still has the base's --array=0-798:3: always give --array on the command line

CHECKED WITHOUT A GPU (2026-12-08)
    Built by a script with asserted replacements from the base files. Against the base: the main differs in the setup import, the tools
    import and the Equal_energy_perp_q lines; the setup in the tools import, the case lines, cluster/stream/smear_tag/current_dir and the stream-d gauge and cfg list; the job script in
    the names, -J, the log and run-folder names, the tools path and the direction guard. Every delta_params value equals the base's.
    CPU mock (numpy stand-ins for cupy and PyQUDA, 4^3 x 8 lattice, one spatial source): the real main writes 28 files per 2 cfgs, no NaN,
    and Equal_energy_perp_q[q, pz] = exp(-i 2pi/L q.x_src) * plain[p_f] to 3e-16 for pion and proton (q -> -q fails, as it must); the two-source run
    equals the mean of the one-source runs exactly. The Delta job scripts with stub commands: the srun line, run folder and direction guard.
NOT CHECKED: anything on a GPU; the new case has never run on a cluster.

FILES (md5, first 8 characters)
    6699e8cd  2pt_production_a09m310_streamd_delta.py
    980d9f4d  2pt_production_a09m310_streamd_delta.sh
    86169bf4  coulomb_smearing_boost_direction.py
    638bf6cc  setup_2pt_production_a09m310_streamd_delta.py
