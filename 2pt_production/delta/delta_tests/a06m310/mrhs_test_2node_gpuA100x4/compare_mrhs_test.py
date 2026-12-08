#mrhs test of a06m310 on 2 gpuA100x4 nodes: mrhs_2 and mrhs_3 ran the same cfg and sources on the same 8-GPU grid with the same setup as
#method_1_reference of the multigrid setup test (mrhs 1); only the number of columns per QUDA solve differs, so the propagators agree to the
#solver tolerance (1e-8), not bit for bit. Every output file of method_1_reference is compared with the same file of mrhs_2 and mrhs_3: the .h5
#files of finished cfgs (datasets pt2_forward, pt2_backward) and the parts/*.npy of the t_src saved so far.
#MRHS TEST (2026-12-03): renamed copy of ../multigrid_setup_test_2node_gpuA100x4/compare_methods_multigrid_setup_test.py (md5 f1834b9c): only these
#comment lines, the folder and name lines below and the line that builds the other file's name changed (the reference is in another test's folder).
#Read only. Run on Delta after the jobs (source ~/env_pyquda.sh first):  python compare_mrhs_test.py
#Printed per mrhs: files compared, how many are bit for bit identical, and the largest max|a - b| / max|a| over the files (a = method_1_reference).
#Expected: about 1e-9 to 1e-7, as between the node tests with different solver settings. 1e-4 or larger is a real difference.
import os
import numpy as np
import h5py

#the test, node count and method part of every folder and file name of a run, and its output folder (current_dir of its setup)
ref = "multigrid_setup_test_2node_gpuA100x4_method_1_reference"      # mrhs 1
ref_dir = "/work/hdd/biqz/sliu54/2pt_production/a06m310_streama_multigrid_setup_test/2node_gpuA100x4_method_1_reference"
others = {"mrhs_test_2node_gpuA100x4_mrhs_2": "/work/hdd/biqz/sliu54/2pt_production/a06m310_streama_mrhs_test/2node_gpuA100x4_mrhs_2",
          "mrhs_test_2node_gpuA100x4_mrhs_3": "/work/hdd/biqz/sliu54/2pt_production/a06m310_streama_mrhs_test/2node_gpuA100x4_mrhs_3"}

ref_files = sorted(os.path.relpath(os.path.join(root, name), ref_dir)
                   for root, dirs, names in os.walk(ref_dir) for name in names if name.endswith((".h5", ".npy")))
print(f"{ref}: {len(ref_files)} files (.h5 and parts/*.npy) in {ref_dir}")

for method, method_dir in others.items():
    n_compared, n_identical, n_missing = 0, 0, 0
    worst, worst_file = 0.0, None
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
    print(f"{method}: {n_compared} arrays compared, {n_identical} bit for bit identical, {n_missing} files not there yet, "
          f"largest max|a - b| / max|a| = {worst:.2e}" + (f" in {worst_file}" if worst_file else ""))
