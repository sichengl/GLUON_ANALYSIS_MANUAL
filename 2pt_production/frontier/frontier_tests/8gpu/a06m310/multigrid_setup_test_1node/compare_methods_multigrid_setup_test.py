#FRONTIER MG TEST (2026-12-05): renamed copy of delta/final_decision_for_production_delta/a06m310/multigrid_setup_test_2node_gpuA100x4/compare_methods_multigrid_setup_test.py
#(md5 f1834b9c) for a06m310 on Frontier: only these lines and base, others, label changed. Run on Frontier after the jobs:
#    . /ccs/home/syritsyn/build/frontier/pyquda-2025/env.sh && python3 compare_methods_multigrid_setup_test.py
#Its comments below are the Delta test's:
#Multigrid setup test of a06m310 on 2 gpuA100x4 nodes: the three methods ran the same cfg and sources on the same 8-GPU grid with the same setup
#and the same QUDA tuning cache; only the multigrid setup differs, so the propagators agree to the solver tolerance (1e-8), not bit for bit.
#Every output file of method_1_reference is compared with the same file of the other two methods: the .h5 files of finished cfgs (datasets
#pt2_forward, pt2_backward) and the parts/*.npy of the t_src saved so far.
#Renamed copy of a04m310/12node_gpuA100x4/compare_methods_12node_gpuA100x4.py (md5 1bab75f0): only these comment lines and base, ref, others, label changed.
#Read only. Run on Delta after the jobs (source ~/env_pyquda.sh first):  python compare_methods_multigrid_setup_test.py
#Printed per method: files compared, how many are bit for bit identical, and the largest max|a - b| / max|a| over the files (a = method_1).
#Expected: about 1e-9 to 1e-7, as between the node tests with different solver settings. 1e-4 or larger is a real difference.
import os
import numpy as np
import h5py

base = "/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/a06m310_streama_multigrid_setup_test"      # FRONTIER MG TEST
ref = "method_1_reference"
others = ["method_2_second_setup_pass"]      # FRONTIER MG TEST
label = "1node"      # FRONTIER MG TEST

ref_dir = f"{base}/{label}_{ref}"
ref_files = sorted(os.path.relpath(os.path.join(root, name), ref_dir)
                   for root, dirs, names in os.walk(ref_dir) for name in names if name.endswith((".h5", ".npy")))
print(f"{ref}: {len(ref_files)} files (.h5 and parts/*.npy) in {ref_dir}")

for method in others:
    n_compared, n_identical, n_missing = 0, 0, 0
    worst, worst_file = 0.0, None
    for rel in ref_files:
        other = os.path.join(f"{base}/{label}_{method}", rel.replace(f"{label}_{ref}", f"{label}_{method}"))      # the method name is in every folder and file name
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
