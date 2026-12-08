a06m310 SAME-GRID CROSS-CHECK on 2 Frontier nodes (12 GCDs, 6 per node, grid [1, 1, 1, 12], 12 local time slices)

Purpose: show on Frontier (ROCm cupy, hipFFT) that the memory-saving code variants give the same numbers as the production code. The four methods run
the same cfgs (from 1002 on) and 24 sources on the same grid with the same setup (mrhs 1, nt_chunk 1, multigrid [[4, 4, 4, 3], [2, 2, 2, 2]]) and ONE
shared QUDA tuning cache (.cache/quda_a06m310_12gpu_2node_crosscheck), so only the code differs. The Delta counterpart is
delta/final_decision_for_production_delta/a04m310/12node_gpuA100x4 (a04m310, CUDA); a06m310 is used here because its gauge files are on Orion.

folder                      code             copied from (byte for byte, except method_4's setup import)
method_1_mrhs1              asis (production) ../2node/method_1_mrhs1
method_2_lean               lean             ../2node/method_2_lean
method_3_hostpark           hostpark         ../1node/method_3_hostpark
method_4_hostpark_phases    hostpark_phases  ../../a04m310/2node/method_2_hostpark_phases, with the a06m310 setup import
The setups are ../2node/method_1_mrhs1's with this folder's name in smear_tag and current_dir and the shared tuning cache; the job scripts are
../2node/method_1_mrhs1's with the names, SCRIPT and SMEAR of each method. Expected peak (Delta model) ~28 GB per GCD for the production code: 64 GB here.

Submit (from this folder): method_1 first, the other three after it ends, so that they reuse its tuning cache instead of tuning again:
    M1=$(cd method_1_mrhs1 && mkdir -p logs && BOOST_DIRECTION=x sbatch --parsable 2pt_frontier_a06m310_2node_crosscheck_method_1_mrhs1.sh); echo $M1
    for m in method_2_lean method_3_hostpark method_4_hostpark_phases; do (cd $m && mkdir -p logs && BOOST_DIRECTION=x sbatch --parsable --dependency=afterany:$M1 2pt_frontier_a06m310_2node_crosscheck_$m.sh); done
Compare (after the jobs, read only), from 8gpu/:
    python3 compare_node_tests_frontier.py --ens a06m310 --ref 2node_crosscheck_method_1_mrhs1
    Expected for the other three 2node_crosscheck runs: IDENTICAL, or ~1e-15 (the sink-smearing FFT runs per time slice in lean and after).
    The other a06 runs (other grids) appear in the same table at solver level (~1e-9 to 1e-7).
Cost: 4 jobs x 2 nodes x at most 2 h = 16 node-hours.
