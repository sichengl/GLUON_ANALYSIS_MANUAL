Coulomb gauge fixing with GLU on Riker | milca09m310_32c96 (a09m310)
=====================================================================

Offline Coulomb gauge fixing of the unsmeared MILC links with GLU (github.com/RJHudspith/GLU,
commit c159bbf, double precision, FFTW-accelerated CG), written as double-precision NERSC for
PyQUDA on Frontier. This file is an index; each folder has its own README.txt.

Layout
------
gauge_fixing_production/
    CURRENT production version. Riker, 1 batch node, 8 processes x 16 OpenMP threads,
    stream d or e, cfg 204..4998 step 6. Not yet run on Riker.
    Output: /lustre/orion/lgt132/scratch/$USER/gauge_fixing_production/milca09m310_32c96/stream_<d|e>/

riker_tests/
    glu_coulomb_a09m310_test_riker_1node_32cpu_frontier_1node_8gcd/
        cfg 204, stream e. Riker: GLU at 16, 32, 64 and 128 cores on one node (job 239951);
        optional Frontier step: QUDA fixingOVR on the same field and comparison.
        vendor/ holds the GLU source and the FFTW 3.3.10 tarball; build_glu_a09m310.sh built
        the Riker binary $HOME/software/GLU/riker/ready/bin/GLU from them.
        The "32cpu" in the name is from the first version; the folder name must stay because
        it is also the Orion output folder (see below).

frontier_tests/
    wall_2pt_a09m310_test_frontier_1node_8gcd/
        Frontier, 8 GCDs, cfg 204, t_src 0: zero-momentum wall-source 2pt with no gauge fixing
        (raw), with the GLU field from Riker 239951 cpu64/trial1 (glu), and with QUDA fixingOVR
        at the production settings (ovr).

old_production_code/
    glu_coulomb_a09m310_streame_50cfg_riker_1node_8x16cpu/
        Previous production version: stream e, cfg 204..498 (50 cfgs), same 8 x 16 layout.
        Production batch 240061 was run with it; its output stays where it is.
        GLU_PARAMETERS.txt explains every GLU input-card setting.

Output on Orion
---------------
The tests and the old production code write to
    /lustre/orion/lgt132/scratch/$USER/gauge_fixing/<folder name>/
so the folder names above must not be renamed. The wall 2pt test reads the Riker output through
the riker_tests folder name.

Notes
-----
- The folders were moved here from tests/ on 2026-12-19 (git mv, contents unchanged). Their own
  README upload lines still say "cd .../riker/gauge_fixing/tests"; use the paths above instead.
  md5sums.txt in each folder still matches.
- A local Mac check of gauge_fixing_production against GLU c159bbf passed on 2026-12-19
  (synthetic 4^3 x 8 fields, 8 emulated ranks, independent gauge-invariance and PyQUDA read
  checks). It was kept in the session scratchpad, not in the repo.
- Job results are not recorded in this repo; see the Lattice Jobs sheet and the cluster logs.
