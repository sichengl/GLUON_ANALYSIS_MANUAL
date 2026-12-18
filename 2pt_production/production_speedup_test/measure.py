"""Single-source measurements for the isolated resident benchmark.

All numerical arrays are complex128. Only FFTs and contractions downstream of
the full-lattice solves can be restricted to the saved forward/backward times.
"""
from contextlib import contextmanager
from time import perf_counter

import numpy as np
from opt_einsum import contract

from source_rhs import solve_source


@contextmanager
def cache_scope(delta):
    """Match Delta a06's cache preference only during sink and contraction."""
    if not delta:
        yield
        return
    import ctypes
    cuda = ctypes.CDLL("libcuda.so.1")
    old = ctypes.c_int(-1)
    if cuda.cuCtxGetCacheConfig(ctypes.byref(old)) or old.value not in range(4):
        raise RuntimeError("Cannot read CUDA cache preference")
    if cuda.cuCtxSetCacheConfig(0):
        raise RuntimeError("Cannot set CUDA cache preference")
    try:
        yield
    finally:
        if cuda.cuCtxSetCacheConfig(old.value):
            raise RuntimeError("Cannot restore QUDA cache preference")


class Sink:
    """Slab FFTs and all 3×3 gamma pairs for one boost direction."""

    def __init__(self, xp, info, params, direction, gammas, names, g4, g5, charge,
                 eps, momenta, kernel, cases):
        if list(info.grid_size[:3]) != [1, 1, 1] or info.Lt % 2:
            raise ValueError("Requires the production even, time-only decomposition")
        self.xp, self.info, self.params = xp, info, params
        self.direction, self.eps, self.kernel = direction, eps, kernel
        self.momenta = momenta
        self.cases = cases  # (name, q array, optional p_f index array)
        self.cg = xp.stack([charge @ g for g in gammas])
        self.src = self.cg.copy()
        if direction == "y":
            self.src[names.index("G2G5")] *= -1  # source only, after the Gamma(13) fix
        left = xp.stack([g5 @ g for g in gammas])
        right = xp.stack([g4 @ g.conj().T @ g4 @ g5 for g in gammas])
        self.pion = contract("njk,sli->jiklns", left, right).reshape(256, 9)
        # Full EO array, flattened sites, indexed in local lexicographic order.
        lx, ly, lz, lt = info.size
        t, z, y, x = np.ogrid[:lt, :lz, :ly, :lx]
        self.index = xp.asarray((((t + z + y + x) % 2 * lt + t) * lz * ly * lx // 2
                                 + (z * ly + y) * lx // 2 + x // 2).astype(np.int32))
        self.offsets = np.unique(np.concatenate(list(params.fb_index.values())))
        self.filters = None

    def _filters(self):
        xp = self.xp
        if self.filters is None:
            self.filters = {}
            for j, (rt, rz, _) in enumerate(self.params.smear_list):
                for sign in (-1, 1):
                    k = sign * self.params.k_list[j]
                    a = self.kernel(xp, self.info.size[:3], k, rt, rz, self.direction)
                    self.filters[j, sign] = xp.fft.fftn(a).reshape(1, *a.shape, 1, 1, 1, 1)
        return self.filters

    def phases(self, pos):
        """Spatial phases in FFT output order, shared across local times."""
        xp = self.xp
        lx, ly, lz, _ = self.info.size
        x, y, z = xp.arange(lx), xp.arange(ly)[:, None], xp.arange(lz)[:, None, None]
        ph = xp.empty((len(self.momenta), lz, ly, lx), dtype="<c16")
        for i, p in enumerate(self.momenta):
            a, b, c = [2j * np.pi * q / n for q, n in zip(p, (lx, ly, lz))]
            ph[i] = xp.exp(a*x + b*y + c*z - (a*pos[0] + b*pos[1] + c*pos[2])).conj()
        return ph.reshape(len(self.momenta), -1)

    def _contract(self, p1, p2, ph):
        """Project source spins before the spatial sum, keeping both open Dirac indices."""
        xp = self.xp
        nt = p2.shape[0]
        a = p1.reshape(-1, 16, 9)
        b = p2.reshape(-1, 16, 9)
        colors = a.conj() @ b.swapaxes(1, 2)
        pion = (colors.reshape(-1, 256) @ self.pion).reshape(nt, -1, 9)
        del colors
        pion = (ph @ pion).transpose(2, 1, 0).reshape(3, 3, len(ph), nt)
        proton = xp.empty((3, 3, 4, 4, len(ph), nt), dtype="<c16")
        q = p2.reshape(-1, 4, 4, 3, 3)
        for n in range(3):
            d = contract("def,gh,vhjeb,vgida->vijabf", self.eps, self.cg[n], q, q)
            first = contract("abc,vijabf,vlkfc->vlkij", self.eps, d, q)
            del d
            # Exchange dummy colors a,c in the second Wick term. Its epsilon
            # changes sign. Form the sum out of place, since both views overlap.
            both = first + first.swapaxes(-3, -2)
            del first
            site = xp.tensordot(both, self.src, axes=([3, 4], [1, 2]))
            del both
            projected = ph @ site.reshape(nt, -1, 48)
            proton[n] = projected.reshape(nt, len(ph), 4, 4, 3).transpose(4, 2, 3, 1, 0)
            del site, projected
        return pion, proton

    def _forward(self, data, ts):
        if data.dtype != np.dtype("<c16"):
            raise TypeError("Expected complex128 propagator")
        slab = self.xp.take(data.reshape(-1, 4, 4, 3, 3), self.index[ts], axis=0)
        return self.xp.fft.fftn(slab, axes=(1, 2, 3))

    def accumulate(self, corr, i_src, minus, plus, pos, phases, weights):
        xp, params, info = self.xp, self.params, self.info
        offset = (info.gt * info.Lt + np.arange(info.Lt) - pos[3]) % params.GLt
        used = np.isin(offset, self.offsets)
        if not used.any():
            return
        if not phases:
            phases.append(self.phases(pos))
        filters = self._filters()
        for start in range(0, info.Lt, params.nt_chunk):
            ts = slice(start, min(start + params.nt_chunk, info.Lt))
            if not used[ts].any():
                continue
            # One forward transform per distinct solution and slab. Never
            # overwrite these spectra while either sink still needs them.
            fm = self._forward(minus, ts)
            fp = fm if plus is minus else self._forward(plus, ts)
            for j, k in enumerate(params.k_list):
                p1 = xp.fft.ifftn(fm * filters[j, -1], axes=(1, 2, 3))
                p2 = (p1 if fp is fm and not np.any(k) else
                      xp.fft.ifftn(fp * filters[j, 1], axes=(1, 2, 3)))
                pi, pr = self._contract(p1, p2, phases[0])
                del p1, p2
                for (name, _, idx), weight in zip(self.cases, weights):
                    for key, arr in (("pion_" + name, pi), ("proton_" + name + "_dirac", pr)):
                        # [..., (q), p, time]. Keep the source phase *inside*
                        # the spatial-source sum, even for repeated p_f.
                        value = arr[..., None, :, :] if idx is None else xp.take(arr, idx, axis=-2)
                        corr[key][j, i_src, ..., ts] += value * weight[:, None, None]
                        del value
            del fm, fp

    def weights(self, pos, sign, count):
        xyz = {"x": [1, 2, 0], "y": [2, 0, 1], "z": [0, 1, 2]}[self.direction]
        v = np.asarray(pos)[xyz]
        return [self.xp.asarray(np.exp(sign * 2j * np.pi / self.params.GLs * (q @ v)) / count)
                for _, q, _ in self.cases]


def measure(dirac, sink, corr, pos, sign, count, delta, release, logger):
    measure_axes(dirac, [(sink, corr)], pos, sign, count, delta, release, logger)


def measure_axes(dirac, axes, pos, sign, count, delta, release, logger):
    """Only pool equal isotropic, zero-k sources at this exact four-position."""
    groups = {}
    for sink, corr in axes:
        phases = []
        weights = sink.weights(pos, sign, count)
        for i, (rt, rz, _) in enumerate(sink.params.smear_list):
            k = sink.params.k_list[i]
            direction = None if rt == rz and not np.any(k) else sink.direction
            key = (rt, rz, tuple(k), direction, sink.params.mrhs)
            groups.setdefault(key, []).append((sink, corr, i, phases, weights))

    # Keep the boosted solves together, then do the shared solve. No solution
    # survives into the next group, position, gauge or multigrid setup.
    for rt, rz, vec, direction, mrhs in sorted(groups, key=lambda key: key[3] is None):
        targets = groups[rt, rz, vec, direction, mrhs]
        sink = targets[0][0]
        k = np.asarray(vec)
        start = perf_counter()
        release()
        args = (pos, rt, rz, sink.direction, mrhs, sink.kernel)
        minus = solve_source(dirac, -k, *args)
        plus = solve_source(dirac, k, *args) if np.any(k) else minus
        sink.xp.cuda.runtime.deviceSynchronize()
        logger.info(f"RHS AND SOLVE: {perf_counter() - start} secs")
        start = perf_counter()
        with cache_scope(delta):
            for target, corr, i, phases, weights in targets:
                target.accumulate(corr, i, minus.data, plus.data, pos, phases, weights)
            sink.xp.cuda.runtime.deviceSynchronize()
        del minus, plus
        logger.info(f"SINK AND CONTRACT: {perf_counter() - start} secs")
