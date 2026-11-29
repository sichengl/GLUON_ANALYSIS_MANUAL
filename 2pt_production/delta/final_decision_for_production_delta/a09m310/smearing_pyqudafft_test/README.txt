Test of 2pt_production/tools/coulomb_smearing_pyqudafft.py (Coulomb-gauge boosted smearing with PyQUDA's distributed FFT, any process grid)
against the production smearing (../delta_2pt_production_a09m310_stream_e_direction_x/coulomb_smearing_boost_direction.py), on Delta.

No code is copied into this folder. test_2pt_pyqudafft.sh runs the production files of ../delta_2pt_production_a09m310_stream_e_direction_x on
5 cfgs (cfg_list[413..417] = stream e cfgs 2682 .. 2706, direction x) with 24 sources per cfg (3 t_src x 2 x 2 x 2), and changes only the copies
in its run folder: the setup writes to /work/hdd/biqz/sliu54/2pt_production/test_smearing_pyqudafft/grid<GRID>_<SMEARING> and has the 24-source
grid; with SMEARING=pyqudafft the main script imports coulomb_smearing_pyqudafft; with GRID also another grid_size and QUDA tuning cache.
    SMEARING=production sbatch test_2pt_pyqudafft.sh            the reference, grid [1, 1, 1, 4], production tuning cache
    SMEARING=pyqudafft sbatch test_2pt_pyqudafft.sh             grid [1, 1, 1, 4], production tuning cache: expected IDENTICAL
    later: SMEARING=pyqudafft GRID=2,2,1,1 sbatch ...           x and y split: expected SAME (1e-9 to 1e-7, the solver runs on another grid)
6 h limit; a job stopped there continues from its saved t_src when submitted again. Then, on a login node:
    python compare_2pt_pyqudafft_with_production.py                                (grid1114_pyqudafft against grid1114_production)
    python compare_2pt_pyqudafft_with_production.py --test grid2211_pyqudafft

Checked on the Mac (2026-11-27): the real pyquda_comm field classes and pyquda_utils.fft of PyQUDA 0.10.54 under MPI (numpy backend), grids
[1,1,1,1], [1,1,1,4], [2,1,1,1], [1,2,1,1], [1,1,2,1], [2,2,1,1], [1,2,2,1], [2,1,1,2], [2,2,2,1], [2,2,2,2] on an 8 x 12 x 4 x 8 lattice:
sink smearing, source and theta equal to the production math on the whole lattice (max difference 0), and bit for bit equal to the production
module on the t-only grids; the production local FFT and a local roll in theta (negative controls) are wrong on every space-split grid.
Stub runs of the job script (both smearings, the refused cases) and a mock of the compare script pass.
Not checked there: cupy on a GPU, the PyQUDA version on Delta (the job prints it and, for pyqudafft, stops early if fft/ifft/shift/location are
missing), the time per source.
