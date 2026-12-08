Frontier test of 2pt_production/tools/coulomb_smearing_pyqudafft.py (Coulomb-gauge boosted smearing with PyQUDA's distributed FFT, any process grid)
against the production smearing (../frontier_2pt_production_a09m310_stream_e_direction_x/coulomb_smearing_boost_direction.py).
FRONTIER copy of delta/final_decision_for_production_delta/a09m310/smearing_pyqudafft_test (the same test: 5 cfgs, 24 sources, both smearings).

No code is copied into this folder. test_2pt_pyqudafft_frontier.sh runs the production files of ../frontier_2pt_production_a09m310_stream_e_direction_x
on 5 cfgs (cfg_list[413..417] = stream e cfgs 2682 .. 2706, direction x) with 24 sources per cfg (3 t_src x 2 x 2 x 2), and changes only the copies in
its run folder: the setup writes to /lustre/orion/lgt132/scratch/sicheng/GLUON_ANALYSIS_MANUAL/2pt_production/test_smearing_pyqudafft/grid<GRID>_<SMEARING>
and has the 24-source grid; with SMEARING=pyqudafft the main script imports coulomb_smearing_pyqudafft; with GRID also another grid_size and tuning cache.
    SMEARING=production sbatch test_2pt_pyqudafft_frontier.sh            the reference, grid [1, 1, 1, 8], production tuning cache quda_final_8gcd
    SMEARING=pyqudafft sbatch test_2pt_pyqudafft_frontier.sh             grid [1, 1, 1, 8], production tuning cache: expected IDENTICAL
    later: SMEARING=pyqudafft GRID=2,2,2,1 sbatch ...                    x, y and z split: expected SAME (1e-9 to 1e-7, the solver runs on another grid)
2 h limit (Frontier, 1 node); a job stopped there continues from its saved t_src when submitted again (same command). Then, on a login node:
    python3 compare_2pt_pyqudafft_with_production_frontier.py                                (grid1118_pyqudafft against grid1118_production)
    python3 compare_2pt_pyqudafft_with_production_frontier.py --test grid2221_pyqudafft
The same 24 sources of the same cfgs also run on Delta (grid [1, 1, 1, 4]), so Delta and Frontier can be compared later (expected ~1e-9).

Checked on the Mac (2026-11-27): the smearing module with the real pyquda_comm / pyquda_utils.fft of PyQUDA 0.10.54 under MPI on 10 grids (see the
Delta README); stub runs of this job script (both smearings, GRID=2,2,2,1, the refused cases) and a run of the compare script on mock data.
Not checked: cupy on the GPUs (ROCm here), Sergey's PyQUDA build on Frontier (the job stops early for pyqudafft if fft/ifft/shift/location are
missing), the time per source.
