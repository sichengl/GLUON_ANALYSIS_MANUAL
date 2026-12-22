Coulomb gauge fixing with GLU on Riker | a09m310, a06m310, a04m310
==================================================================

Offline Coulomb gauge fixing of the unsmeared MILC links with GLU (github.com/RJHudspith/GLU,
commit c159bbf, double precision, FFTW-accelerated CG). The 2pt production reads the fixed files.

Current code
------------
riker_gauge_fix_glu/
    One code for a09m310 (streams a, b, c, d, e), a06m310 (stream a) and a04m310.
    Riker, 8 GLU runs at the same time per node, 16 OpenMP threads each.
    Input:  /lustre/orion/lgt132/world-shared/DATA/MILC/<ensemble>/gauge_<stream>/<name>.<cfg>
    Output: /lustre/orion/lgt132/world-shared/DATA/MILC/<ensemble>/gauge_<stream>_coulomb/<name>_nersc.<cfg>
            (NERSC, double precision; gauge_format = "nersc" in the 2pt setups)
    Its README.txt has the settings, the checks and the run commands.
    2026-12-22: tested on a Mac with the real GLU, not yet run on Riker.

The PyQUDA alternative (fixingOVR on Frontier, MILC files <name>.<cfg> in the same output folders,
gauge_format = "milc") is 2pt_production/frontier/gauge_fixing_frontier/frontier_gauge_fix.

Older folders (kept on the laptop, not tracked by git since 2026-12-22)
----------------------------------------------------------------------
They are in the git history up to commit aacbbe0. The current code uses none of their files.

gauge_fixing_production/
    Previous version: a09m310 streams d and e only, output in the user's scratch area.
old_production_code/glu_coulomb_a09m310_streame_50cfg_riker_1node_8x16cpu/
    The version before: stream e, cfg 204..498 (50 cfgs), batch 240061.
    GLU_PARAMETERS.txt explains every GLU input-card setting (in Chinese).
riker_tests/glu_coulomb_a09m310_test_riker_1node_32cpu_frontier_1node_8gcd/
    cfg 204, stream e: GLU at 16, 32, 64 and 128 cores (job 239951).
    vendor/ holds the GLU source and the FFTW 3.3.10 tarball; build_glu_a09m310.sh is the build
    script of the Riker binary $HOME/software/GLU/riker/ready/bin/GLU, which the current code runs.
frontier_tests/wall_2pt_a09m310_test_frontier_1node_8gcd/
    cfg 204: wall-source 2pt with no gauge fixing, with GLU and with QUDA fixingOVR.

The two test folders and the 50-cfg folder wrote to
    /lustre/orion/lgt132/scratch/$USER/gauge_fixing/<folder name>/
so do not rename them. The wall-source test finds its GLU field through the riker_tests folder name.
