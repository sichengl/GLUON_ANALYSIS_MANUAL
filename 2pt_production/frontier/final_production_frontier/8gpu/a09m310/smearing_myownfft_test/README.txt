Frontier test of 2pt_production/tools/coulomb_smearing_myownfft.py (Coulomb-gauge boosted smearing with our own FFT steps, any process grid) against
the production smearing (../frontier_2pt_production_a09m310_stream_e_direction_x/coulomb_smearing_boost_direction.py).
Separate from ../smearing_pyqudafft_test (the test of coulomb_smearing_pyqudafft.py): the files there are not changed. The job script and the compare
script here are copies of the ones there, for the myownfft smearing only. The Delta twin of this folder is
delta/final_decision_for_production_delta/a09m310/smearing_myownfft_test.

No code is copied into this folder. test_2pt_myownfft_frontier.sh runs the production files of ../frontier_2pt_production_a09m310_stream_e_direction_x
on 5 cfgs (cfg_list[413..417] = stream e cfgs 2682 .. 2706, direction x) with 24 sources per cfg (3 t_src x 2 x 2 x 2), and changes only the copies in
its run folder: the main script imports coulomb_smearing_myownfft; the setup writes to
/lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/test_smearing_myownfft/grid<GRID>_myownfft and has the 24-source grid; with
GRID also another grid_size and tuning cache.
    sbatch test_2pt_myownfft_frontier.sh                        grid [1, 1, 1, 8], production tuning cache quda_final_8gcd: expected IDENTICAL
    GRID=1,1,2,4 sbatch test_2pt_myownfft_frontier.sh           z split, own tuning cache: expected SAME (1e-9 to 1e-7, the solver runs on another grid)
The reference is the production-smearing run that ../smearing_pyqudafft_test/test_2pt_pyqudafft_frontier.sh made with SMEARING=production (job
6015478): /lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/test_smearing_pyqudafft/grid1118_production. No new production
run is needed.
2 h limit (Frontier, 1 node); a job stopped there continues from its saved t_src when submitted again (same command). Then, on a login node:
    python3 compare_2pt_myownfft_with_production_frontier.py                                (grid1118_myownfft against grid1118_production)
    python3 compare_2pt_myownfft_with_production_frontier.py --test /lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/test_smearing_myownfft/grid1124_myownfft

What coulomb_smearing_myownfft.py does and what was checked on the Mac (2026-11-29): see the Delta README. Here also: stub runs of this job script
(default, GRID=1,1,2,4, the refused cases) and a run of the compare script on mock data pass.
Not checked: cupy on the GPUs (ROCm here), the time per source. The job stops early if Sergey's PyQUDA build has no redistribute /
redistribute_reverse in pyquda_utils/fft.py or no field shift.
