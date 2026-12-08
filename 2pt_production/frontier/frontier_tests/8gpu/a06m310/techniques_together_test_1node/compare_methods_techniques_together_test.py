#a06m310 techniques together test on 1 Frontier node: the methods ran the same cfg and sources on the same GPU grid as the reference
#(method_1_nu_post_8_4_8 of the multigrid middle level test: second setup pass + nu_post [8, 4, 8], nt_chunk 1; job 6092745 on cfg 1002).
#Methods 1 and 2 differ from it in nt_chunk (4) and in the way MPI moves the halo (method 2); method 3 also has other multigrid blocks.
#Every output file of the reference is compared with the same file of each method: the .h5 files of finished cfgs (datasets pt2_forward,
#pt2_backward) and the parts/*.npy of the t_src saved so far.
#PARAM TEST (2026-12-04): renamed copy of ../mrhs_test_2node_gpuA100x4/compare_mrhs_test.py (md5 b9aa8d94): the check per (momentum, tsep).
#LEVEL TEST (2026-12-05): renamed copy of a06m310/multigrid_param_test_2node_gpuA100x4/compare_methods_multigrid_param_test.py (md5 770281ef):
#only these comment lines and the folder and name lines below differ.
#TOGETHER TEST (2026-12-06): renamed copy of ../node_settings_test_1node/compare_methods_node_settings_test.py (md5 7f9c42cc):
#only these comment lines and the folder and name lines below differ.
#Read only. Run on Frontier after the jobs (. /ccs/home/syritsyn/build/frontier/pyquda-2025/env.sh first):  python3 compare_methods_techniques_together_test.py
#Printed per method: files compared, how many are bit for bit identical, the largest max|a - b| / max|a| over the files (a = reference), and
#over the .h5 files per (momentum, tsep): rel = max|a - b| / max|a| and noise = max|a - b| / largest spread of the t_src values.
#Expected: methods 1 and 2 bit for bit identical or about 1e-9 to 1e-7; method 3 (another multigrid, tolerance 1e-8) about 1e-9 to 1e-7, noise
#below about 1e-4. The reference folder also holds cfg 1014 (job 6096884), which this test does not run: its 12 files are counted as
#"files not there yet" in every line. That is not a missing result.
#1e-4 or larger in the whole-array number, or noise of 1e-3 or more, is a real difference; for a GPU-aware MPI method that would be a wrong halo.
import os
import numpy as np
import h5py

#the test, node count and method part of every folder and file name of a run, and its output folder (current_dir of its setup)
ref = "multigrid_middle_level_test_1node_method_1_nu_post_8_4_8"      # the reference: jobs 6092745 (cfg 1002) and 6096884 (cfg 1014) of the multigrid middle level test
ref_dir = "/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/a06m310_streama_multigrid_middle_level_test/1node_method_1_nu_post_8_4_8"
others = {"techniques_together_test_1node_method_1_nu_post_nt_chunk_4": "/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/a06m310_streama_techniques_together_test/1node_method_1_nu_post_nt_chunk_4",
          "techniques_together_test_1node_method_2_nu_post_nt_chunk_4_gpu_aware_mpi": "/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/a06m310_streama_techniques_together_test/1node_method_2_nu_post_nt_chunk_4_gpu_aware_mpi",
          "techniques_together_test_1node_method_3_nu_post_nt_chunk_4_block_6_6_6_3": "/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/a06m310_streama_techniques_together_test/1node_method_3_nu_post_nt_chunk_4_block_6_6_6_3"}

ref_files = sorted(os.path.relpath(os.path.join(root, name), ref_dir)
                   for root, dirs, names in os.walk(ref_dir) for name in names if name.endswith((".h5", ".npy")))
print(f"{ref}: {len(ref_files)} files (.h5 and parts/*.npy) in {ref_dir}")

for method, method_dir in others.items():
    n_compared, n_identical, n_missing = 0, 0, 0
    worst, worst_file = 0.0, None
    worst_rel, worst_noise = 0.0, 0.0                    # PARAM TEST: .h5 files, per (momentum, tsep)
    for rel in ref_files:
        other = os.path.join(method_dir, rel.replace(ref, method))      # the test and method name is in every folder and file name
        if not os.path.exists(other):
            n_missing += 1
            continue
        if rel.endswith(".npy"):
            pairs = [(np.load(os.path.join(ref_dir, rel)), np.load(other))]
        else:
            with h5py.File(os.path.join(ref_dir, rel), "r") as fa, h5py.File(other, "r") as fb:
                pairs = [(fa[name][()], fb[name][()]) for name in ["pt2_forward", "pt2_backward"]]
        for a, b in pairs:
            assert a.shape == b.shape, (rel, a.shape, b.shape)
            n_compared += 1
            n_identical += int(np.array_equal(a, b))
            rel_diff = np.abs(a - b).max() / np.abs(a).max()
            if rel_diff > worst:
                worst, worst_file = rel_diff, rel
            if rel.endswith(".h5"):                         # PARAM TEST: a and b are (..., t_src, q, momentum, tsep)
                other_axes = tuple(range(a.ndim - 2))      # PARAM TEST: every axis but momentum and tsep
                diff = np.abs(a - b).max(axis=other_axes)      # PARAM TEST: (momentum, tsep)
                size = np.abs(a).max(axis=other_axes)          # PARAM TEST: (momentum, tsep)
                spread = a.std(axis=-4).max(axis=tuple(range(a.ndim - 3)))      # PARAM TEST: spread over t_src, (momentum, tsep)
                worst_rel = max(worst_rel, (diff / size).max())          # PARAM TEST
                worst_noise = max(worst_noise, (diff / spread).max())    # PARAM TEST
    print(f"{method}: {n_compared} arrays compared, {n_identical} bit for bit identical, {n_missing} files not there yet, "
          f"largest max|a - b| / max|a| = {worst:.2e}" + (f" in {worst_file}" if worst_file else ""))
    print(f"    per (momentum, tsep) in the .h5 files: worst rel {worst_rel:.1e}, worst noise {worst_noise:.1e}")      # PARAM TEST
