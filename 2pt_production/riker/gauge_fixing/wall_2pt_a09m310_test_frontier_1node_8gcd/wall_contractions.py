"""Zero-momentum a09 correlators on a grid split only along time.

The PyQUDA input has axes (parity, t, z, y, x/2, sink spin, source spin,
sink color, source color). Both parities of each spatial volume must be
local. Return one unnormalized value per local sink time, in lattice order.
"""


def _check_propagator(p, xp):
    if p.ndim != 9 or p.shape[0] != 2 or p.shape[-4:] != (4, 4, 3, 3):
        raise ValueError(f"Expected PyQUDA spin-color propagator, got {p.shape}")
    if p.dtype != xp.complex128:
        raise TypeError(f"Expected complex128 propagator, got {p.dtype}")


def _local_pion(slab, xp):
    # Equal-mass pseudoscalar with gamma5 at both ends. Gamma5 hermiticity
    # reduces the spin-color trace to the squared norm at each sink site.
    return xp.square(xp.abs(slab)).sum()


def point_channel(p, xp):
    """Point source and local pion sink, summed over sink positions."""
    _check_propagator(p, xp)
    return xp.stack([_local_pion(p[:, t], xp) for t in range(p.shape[1])])


def _proton_block(block, xp, cg5, wick):
    # v is a site of a single parity and time. Arrange the last two axes
    # as a spin matrix for each ordered pair of colors (a,d).
    q = xp.ascontiguousarray(block.transpose(0, 3, 4, 1, 2))
    left = xp.ascontiguousarray(xp.einsum("ij,vadik->vadkj", cg5, q))
    diquark = xp.zeros_like(q)
    # D[vcfkn] = eps[abc] eps[def] cg5[ij] q[vadik] q[vbejn].
    # For fixed c,f the four nonzero pairs have a=c+s, b=c-s,
    # d=f+r, e=f-r (mod 3), with epsilon product s*r.
    for s, r in ((1, 1), (-1, -1), (1, -1), (-1, 1)):
        pair = xp.roll(left, (-s, -r), axis=(1, 2)) @ xp.roll(q, (s, r), axis=(1, 2))
        if s == r:
            diquark += pair
        else:
            diquark -= pair
        del pair
    del left
    third = xp.einsum("knml,vcfml->vcfkn", wick, q)
    return (diquark * third).sum()


def wall_channels(p, xp, g4, cg5):
    """Unit wall source at t0=0. WL uses a local sink, WW a coherent wall.

    g4 is gamma(8) and cg5 is gamma(2) @ gamma(8) @ gamma(15). The proton
    uses the positive-parity projector for all times and stays complex.
    No midpoint switch, temporal folding or extra boundary sign is applied.
    """
    _check_propagator(p, xp)
    if g4.shape != (4, 4) or cg5.shape != (4, 4):
        raise ValueError("Expected 4x4 spin matrices")
    projector = (xp.eye(4, dtype=p.dtype) + g4) / 2
    # Direct and exchange Wick contractions in PyQUDA's
    # examples/3_Pion_Proton_2pt.py, with common sink diquark D[vcfkn].
    wick = (xp.einsum("kn,ml->knml", cg5, projector)
            + xp.einsum("kl,mn->knml", cg5, projector))
    nt = p.shape[1]
    pion_ww = xp.empty(nt, dtype=xp.float64)
    proton_wl = xp.zeros(nt, dtype=xp.complex128)
    for t in range(nt):
        # Sum complex amplitudes over both parities before squaring.
        wall = p[:, t].sum(axis=(0, 1, 2, 3))
        pion_ww[t] = xp.square(xp.abs(wall)).sum()
        # One parity of one 32^3 slice is 16,384 sites (36 MiB per
        # complex128 propagator block). Never materialize a full color pair
        # outer product or a lattice-sized proton tensor.
        for parity in range(2):
            block = p[parity, t].reshape(-1, 4, 4, 3, 3)
            proton_wl[t] += _proton_block(block, xp, cg5, wick)
    return dict(pion_wl=point_channel(p, xp), pion_ww=pion_ww, proton_wl=proton_wl)
