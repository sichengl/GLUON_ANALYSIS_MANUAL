"""Build the production Coulomb source directly in PyQUDA's RHS batches.

The caller supplies the production boosted_gaussian_kernel. This module is for
the 4-spin, 3-color, complex128 runs with an unsplit spatial lattice. It uses
the same column order, MultiLatticeFermion layout, solver and setFermion calls
as pyquda_utils.core.invertPropagator with restart=0.
"""

from operator import index


def solve_source(dirac, kvec, src_pos, rho_T, rho_z, boost_direction, mrhs, kernel):
    """Return a solved LatticePropagator without a dense source propagator."""
    import cupy as cp
    try:
        from pyquda_utils.core import LatticePropagator, MultiLatticeFermion
    except ImportError:  # Builds that export the field classes only in pyquda.field.
        from pyquda.field import LatticePropagator, MultiLatticeFermion

    info = dirac.latt_info
    if tuple(info.grid_size[:3]) != (1, 1, 1):
        raise ValueError("Coulomb sources require an unsplit spatial lattice")
    mrhs = index(mrhs)
    if mrhs < 1:
        raise ValueError("mrhs must be positive")

    lx, ly, lz, lt = info.size
    x0, y0, z0, t0 = src_pos
    t = t0 - info.gt * lt
    local = 0 <= t < lt
    if local:
        # Use the production kernel and PyQUDA's local time parity. Only a
        # scalar field is reordered, then just the source slice stays live.
        eta = cp.zeros((lt, lz, ly, lx), dtype="<c16")
        eta[t] = cp.roll(kernel(cp, [lx, ly, lz], kvec, rho_T, rho_z, boost_direction),
                         shift=(z0, y0, x0), axis=(0, 1, 2))
        profile = cp.ascontiguousarray(info.evenodd(eta, False, backend="cupy")[:, t])
        del eta
        spin = cp.eye(4)
        color = cp.eye(3)

    result = LatticePropagator(info)
    restart_solve = getattr(dirac, "invertMultiSrcRestart", None)
    for first in range(0, 12, mrhs):
        # PyQUDA zero-initializes b, as relied on in core.invertSequential.
        # Every rank participates in every solve, even those without t0.
        b = MultiLatticeFermion(info, min(mrhs, 12 - first))
        if local:
            for i in range(b.L5):
                s, c = divmod(first + i, 3)
                # Retain source_lexico's two identity multiplications, including
                # the signs of zero components, but only for the requested RHS.
                b[i].data[:, t] = profile[..., None, None] * spin[:, s, None] * color[:, c]
        # Older bindings may only expose the underlying restart=0 call.
        x = restart_solve(b, 0) if restart_solve is not None else dirac.invertMultiSrc(b)
        for i in range(b.L5):
            result.setFermion(x[i], *divmod(first + i, 3))
        del x, b
    return result
