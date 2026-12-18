myownfft_grid2226_test_12node_gpuA100x4 (written 2026-12-17): the Delta a04 code on the MPI grid [2, 2, 2, 6] with the MY OWN FFT smearing.

WHAT
    The Delta a04 m_eff test (../delta_meff_test_a04m310_direction_z, job 25395213: 12 gpuA100x4 nodes, grid [1, 1, 1, 48], production
    smearing) on the same 48 GPUs with the grid [2, 2, 2, 6]: x, y and z split in 2, t in 6, local 32 x 32 x 32 x 32 instead of 64 x 64 x 64 x 4.
    The production smearing stops on a split space (its grid check), so this run uses coulomb_smearing_myownfft.py: on a split space each sink
    smearing moves the propagator to whole time slices (4 per rank) with PyQUDA's redistribute, does the production FFT lines, and moves it back.
    First GPU run of that module and the first a04 run with a split space.
    Everything else is job 25395213's: cfgs, the same 32 sources per cfg, mass -0.0358, c_SW 1.03144, smearings [9, 4.5, 0.8] + [3, 3, 0],
    multigrid blocks [[4, 4, 4, 2], [2, 2, 2, 1]] (here 32^4 -> 8,8,8,16 -> 4,4,4,16; the same number of coarse sites per GPU), mrhs 1,
    nt_chunk 1, gauge fixing 80000 steps, tolerance 1e-8, file names. One task = one cfg; run task 0 (cfg 1002).
    Output: /work/hdd/biqz/sliu54/2pt_production/a04m310_myownfft_grid2226_test_32src_unknownstream_delta_direction_z/
            a04m310_unknownstream_delta_m-0.0358_coulomb_rho9z4p5-rho3_frac0p8-0_smear_direction_z_GEVP_sepq_32src_phyp_fb_tsep42/cfg1002/
    Tuning cache: quda_a04m310_48gpu_12node_gpuA100x4_grid2226, new and empty (kernels are tuned for the local volume; nothing to seed).

FILES (md5, first 8 characters)
    1e136b25  2pt_myownfft_grid2226_test_a04m310_delta.py          = m_eff test main 3eb372c2, only the smearing and setup imports changed (+ header)
    5ac68e9e  setup_2pt_myownfft_grid2226_test_a04m310_delta.py    = m_eff test setup c0bb557a, only grid_size, current_dir, quda_resource_path
                                                                     changed (+ header, multigrid comment)
    4b8c72f1  2pt_myownfft_grid2226_test_a04m310_delta.sh          = m_eff test job fc67ffb0: --time 03:00:00, -J a04_myfft, names, smearing file,
                                                                     + the grid print and PyQUDA file check of the a09 myownfft test (3c409b08)
    64db0fb5  coulomb_smearing_myownfft.py                         byte copy of 2pt_production/tools/coulomb_smearing_myownfft.py
    704ef4a8  compare_2pt_myownfft_grid2226_with_meff_test.py      = a09 myownfft compare bde4cdfe: default folders, 14 files per cfg
    needs 2pt_production/tools/pt2_comm_tools_Equal_energy_perp_q.py (830382e3, on Delta since 2026-12-08)

RUN (from this folder, Delta)
    mkdir -p logs && BOOST_DIRECTION=z sbatch --time=03:00:00 --array=0 --exclude=gpua068,gpua084 2pt_myownfft_grid2226_test_a04m310_delta.sh
    Expected ~1.5-2.5 h: start-up as 25395213 (~50 min, gauge fixing ~45 min of it) + first-time tuning on the new grid + 32 sources.
    At most 12 nodes x 4 GPUs x 3 h = 144 charged GPU h.

READ AFTER THE JOB
    log logs/myownfft_grid2226_test_a04m310_delta_direction_z_<job>_0.out: the grid line [2, 2, 2, 6], the PyQUDA check line, theta after gauge
    fixing (25395213 task 0 for comparison), SINK SMEAR / SOURCE SMEAR / INVERT / contraction times per source vs 25395213 task 0, AFTER INVERT memory,
    gpu_mem_<job>.csv in the run folder (peak of 40 GB).
    Compare (login node): source ~/env_pyquda.sh; python compare_2pt_myownfft_grid2226_with_meff_test.py
    Expected SAME (whole-array difference ~1e-9..1e-7: another grid changes gauge fixing, solver and sum order), not IDENTICAL.
    Needs 25395213 task 0 (cfg 1002) finished: its 14 files in a04m310_meff_test_32src_unknownstream_delta_direction_z/.../cfg1002/.

CHECKED WITHOUT A GPU (2026-12-17, Mac, scratchpad a04_myownfft_grid2226/)
    MPI mock, 48 ranks, grid [2, 2, 2, 6], lattice 8 x 12 x 16 x 96 (local 4 x 6 x 8 x 16, 2 time slices per rank in redistribute), real
    pyquda_comm + pyquda_utils fft.py / phase.py / gatherLattice from the local PyQUDA, numpy for cupy:
      sink smearing (directions z, x, y, nonzero k) = whole-box FFT bit for bit and = direct sum_y K(x - y) P(y) to 4e-15; an FFT of each rank's
      own block only (negative control) is off by 1.2-1.3; source (5 positions incl. rank edges and t = 95) = whole-lattice source bit for bit;
      theta with shift = whole-lattice roll formula (rel 0 and 1.7e-16), a roll inside each block (negative control) off by 0.23 on smooth links;
      the main's sink phases + site sum + gatherLattice(..., [t, -1, -1, -1]) = whole-lattice Fourier sum to 2.2e-15;
      the production smearing (86169bf4) refuses the grid.
    Main: AST identical to the m_eff main apart from the two module names. Setup: AST identical to the m_eff setup once grid_size, current_dir
    and quda_resource_path are put back; local 32^4, coarse 8,8,8,16 and 4,4,4,16 (all even), 4 time slices per rank in redistribute.
    Job script with stubs: srun -N 12 -n 48 ... --icfg 0 --n 1 --boost_direction z, run folder holds the 5 files + logs; non-array submission
    and direction x refused; its PyQUDA file check run for real on the local PyQUDA source finds redistribute, redistribute_reverse, shift.
NOT CHECKED: anything on a GPU; QUDA's gauge fixing, HYP and multigrid on this grid for a04; time and memory of the redistribute on Delta.
