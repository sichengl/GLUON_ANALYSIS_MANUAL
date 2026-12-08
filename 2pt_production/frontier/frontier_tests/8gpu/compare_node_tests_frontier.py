#Compares the 2pt of the a06m310 / a04m310 node tests (every node count and method) with one reference run of the same ensemble.
#All node tests measure the same cfgs (from 1002 on) with the same 24 sources and the same physics; they differ only in the code variant (asis, lean,
#hostpark, hostpark_phases), mrhs, nt_chunk, the GPU grid and the machine. Run on a Frontier login node (it only reads):
#Frontier copy of delta/final_decision_for_production_delta/compare_node_tests_delta.py: only the default --base (Orion) and the examples differ.
#    . /ccs/home/syritsyn/build/frontier/pyquda-2025/env.sh
#    python3 compare_node_tests_frontier.py --ens a06m310                              every a06 run against 3node_method_2_mrhs1
#    python3 compare_node_tests_frontier.py --ens a04m310                              every a04 run against 4node_method_1_mrhs1
#    python3 compare_node_tests_frontier.py --ens a06m310 --ref 2node_crosscheck_method_1_mrhs1     the same-grid cross-check: its 3 other methods should be IDENTICAL
#    python3 compare_node_tests_frontier.py --ens a06m310 --ref 1node_method_2_lean --ref_base <folder with a copy of the Delta a06m310_streama_node_test>
#                                                                                       another machine as reference (same folder names on both)
#For every run folder and every cfg and t_src that both the run and the reference have saved (the .h5 of a finished cfg or the parts of an unfinished
#one), it compares pt2_forward and pt2_backward of the 12 files. Printed per run: the cfgs and t_src compared, how many arrays are equal bit for bit,
#the largest relative difference of one number |new - ref| / |ref|, the largest max|new - ref| / max|ref| of one array, and in how many arrays the
#exact zeros sit elsewhere. Verdict per run: IDENTICAL (every array bit for bit), SAME (every array within --threshold, 1e-6, of the reference in
#max|new - ref| / max|ref|), DIFFERENT otherwise.
#What to expect: the same grid with the same QUDA tuning cache (the cross-check folders 12node_gpuA100x4 here, 2node_crosscheck on Frontier) gives
#IDENTICAL or ~1e-15 (the lean FFT runs per time slice). Another grid, mrhs or machine changes the solver, the gauge fixing and the sums: ~1e-9 to
#1e-7 at solver tolerance 1e-8. Anything near 1e-3 or larger is a real difference.
import argparse
import glob
import os
import re
import sys

import h5py
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--ens", type=str, required=True, choices=["a06m310", "a04m310"])
parser.add_argument("--ref", type=str, default=None)                     # run folder of the reference; default 3node_method_2_mrhs1 (a06), 4node_method_1_mrhs1 (a04)
parser.add_argument("--base", type=str, default="/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production")      # folder that holds <ens>_node_test (the current_dir of the setups without the last two levels)
parser.add_argument("--ref_base", type=str, default=None)                # the same for the reference, if it is another copy (another machine)
parser.add_argument("--threshold", type=float, default=1e-6)
args = parser.parse_args()

prefix = {"a06m310": "a06m310_streama", "a04m310": "a04m310"}[args.ens]      # start of smear_tag and of the output folder of the ensemble
ref = args.ref or {"a06m310": "3node_method_2_mrhs1", "a04m310": "4node_method_1_mrhs1"}[args.ens]
run_base = f"{args.base}/{prefix}_node_test"
ref_base = f"{args.ref_base or args.base}/{prefix}_node_test"
runs = sorted(d for d in os.listdir(run_base) if os.path.isdir(f"{run_base}/{d}") and not (ref_base == run_base and d == ref))
ref_gevp = glob.glob(f"{ref_base}/{ref}/{prefix}_nodetest_{ref}_coulomb_*_GEVP_sepq_*")
assert len(ref_gevp) == 1, f"expected one output folder of the reference {ref} in {ref_base}/{ref}, found {ref_gevp}"
ref_gevp = ref_gevp[0]
print(f"reference: {ref_gevp}")
print(f"runs:      {run_base}/<run> ({len(runs)}: {' '.join(runs)})\n")

#every saved (cfg, file, pt2, t_src index) of the reference: a finished cfg has 12 .h5 files, an unfinished one its parts
ref_slabs = []                                       # (cfg folder name, file name without the run label and .h5, pt2, t_idx)
for cfg_dir in sorted(glob.glob(f"{ref_gevp}/cfg*")):
    cfg_name = os.path.basename(cfg_dir)
    for h5_file in sorted(glob.glob(f"{cfg_dir}/*.h5")):
        with h5py.File(h5_file, "r") as f:
            for pt2 in ["pt2_forward", "pt2_backward"]:
                for t_idx in range(f[pt2].shape[-4]):                    # (..., t_src, q, p, tsep)
                    ref_slabs.append((cfg_name, os.path.basename(h5_file)[:-3], pt2, t_idx))
    for part in sorted(glob.glob(f"{cfg_dir}/parts/*.npy")):
        stem, t_idx, pt2 = re.match(r"(.*)_t(\d+)_(pt2_forward|pt2_backward)\.npy$", os.path.basename(part)).groups()
        ref_slabs.append((cfg_name, stem, pt2, int(t_idx)))
assert ref_slabs, f"the reference {ref} has saved nothing yet"

failed = False
for run in runs:
    n, n_bitwise, n_zero_moved, max_rel, max_arr, seen = 0, 0, 0, 0.0, 0.0, set()
    for cfg_name, stem, pt2, t_idx in ref_slabs:
        #the reference array: its .h5 slab or its part
        ref_h5 = f"{ref_gevp}/{cfg_name}/{stem}.h5"
        if os.path.exists(ref_h5):
            with h5py.File(ref_h5, "r") as f:
                old = f[pt2][..., t_idx, :, :, :]
        else:
            old = np.load(f"{ref_gevp}/{cfg_name}/parts/{stem}_t{t_idx}_{pt2}.npy")
        #the same array of this run: the names carry the run label after "_nodetest_"
        run_gevp = f"{run_base}/{run}/" + os.path.basename(ref_gevp).replace(f"_nodetest_{ref}_", f"_nodetest_{run}_", 1)
        run_stem = stem.replace(f"_nodetest_{ref}_", f"_nodetest_{run}_", 1)
        run_h5 = f"{run_gevp}/{cfg_name}/{run_stem}.h5"
        run_part = f"{run_gevp}/{cfg_name}/parts/{run_stem}_t{t_idx}_{pt2}.npy"
        if os.path.exists(run_h5):
            with h5py.File(run_h5, "r") as f:
                new = f[pt2][..., t_idx, :, :, :]
        elif os.path.exists(run_part):
            new = np.load(run_part)
        else:
            continue                                                   # not saved by this run (yet)
        assert new.shape == old.shape, f"{run} {cfg_name} {run_stem} {pt2} t{t_idx}: shapes {new.shape} and {old.shape}"
        assert np.isfinite(new).all() and np.isfinite(old).all(), f"{run} {cfg_name} {run_stem} {pt2} t{t_idx}: a number is not finite"
        n += 1
        n_bitwise += int(np.array_equal(new, old))
        n_zero_moved += int(not np.array_equal(new == 0, old == 0))
        nonzero = old != 0
        max_rel = max(max_rel, float((abs(new - old)[nonzero] / abs(old)[nonzero]).max()))
        max_arr = max(max_arr, float(abs(new - old).max() / abs(old).max()))
        seen.add((cfg_name, t_idx))
    if n == 0:
        print(f"{run:40s} nothing saved in common with the reference yet")
        continue
    cfgs = sorted({c for c, _ in seen})
    verdict = "IDENTICAL" if n_bitwise == n else ("SAME" if max_arr < args.threshold else "DIFFERENT")
    failed = failed or verdict == "DIFFERENT"
    print(f"{run:40s} {len(cfgs)} cfgs ({' '.join(c[3:] for c in cfgs)}), {len(seen)} t_src, {n} arrays: bit for bit {n_bitwise}/{n}, "
          f"max |new-ref|/|ref| {max_rel:.1e}, max array |new-ref|/max|ref| {max_arr:.1e}, zeros moved in {n_zero_moved}  -> {verdict}")
sys.exit(1 if failed else 0)
