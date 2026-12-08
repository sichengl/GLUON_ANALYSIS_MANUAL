Test of 2pt_production/tools/coulomb_smearing_myownfft.py (Coulomb-gauge boosted smearing with our own FFT steps, any process grid) against the
production smearing (../delta_2pt_production_a09m310_stream_e_direction_x/coulomb_smearing_boost_direction.py), on Delta.
Separate from ../smearing_pyqudafft_test (the test of coulomb_smearing_pyqudafft.py): the files there are not changed. The job script and the compare
script here are copies of the ones there, for the myownfft smearing only.

No code is copied into this folder. test_2pt_myownfft.sh runs the production files of ../delta_2pt_production_a09m310_stream_e_direction_x on
5 cfgs (cfg_list[413..417] = stream e cfgs 2682 .. 2706, direction x) with 24 sources per cfg (3 t_src x 2 x 2 x 2), and changes only the copies
in its run folder: the main script imports coulomb_smearing_myownfft; the setup writes to
/work/hdd/biqz/sliu54/2pt_production/test_smearing_myownfft/grid<GRID>_myownfft and has the 24-source grid; with GRID also another grid_size and
QUDA tuning cache.
    sbatch test_2pt_myownfft.sh                        grid [1, 1, 1, 4], production tuning cache: expected IDENTICAL
    GRID=1,1,2,2 sbatch test_2pt_myownfft.sh           z split, own tuning cache: expected SAME (1e-9 to 1e-7, the solver runs on another grid)
The reference is the production-smearing run that ../smearing_pyqudafft_test/test_2pt_pyqudafft.sh made with SMEARING=production (job 24715360):
/work/hdd/biqz/sliu54/2pt_production/test_smearing_pyqudafft/grid1114_production. No new production run is needed.
6 h limit; a job stopped there continues from its saved t_src when submitted again. Then, on a login node:
    python compare_2pt_myownfft_with_production.py                                (grid1114_myownfft against grid1114_production)
    python compare_2pt_myownfft_with_production.py --test /work/hdd/biqz/sliu54/2pt_production/test_smearing_myownfft/grid1122_myownfft

What coulomb_smearing_myownfft.py does: the sink smearing without PyQUDA's fft() and ifft(). On a grid split along t only the production lines run
(cupy's FFT of the rank's own array, nothing through host memory or MPI). If x, y or z is split, PyQUDA's redistribute and redistribute_reverse
move the data to whole time slices and back once (6 passes through host memory per sink smearing instead of the 16 of the pyqudafft version).

Checked on the Mac (2026-11-29): the real pyquda_comm field classes and pyquda_utils/fft.py of PyQUDA 0.10.54 under MPI (numpy in place of cupy), 15
grids up to 16 ranks on an 8 x 12 x 8 x 16 lattice, x, y and z boosts: sink smearing equal to the production math on the whole lattice (max
difference 0), bit for bit equal to the pyqudafft module on every grid and to the production module on the t-only grids; the production local FFT
(negative control) is wrong on every space-split grid. Stub runs of the job script (default, GRID=1,1,2,2, the refused cases) and a run of the
compare script on mock data pass.
Not checked there: cupy on a GPU, the time per source. The job stops early if the PyQUDA on Delta has no redistribute / redistribute_reverse in
pyquda_utils/fft.py or no field shift.
