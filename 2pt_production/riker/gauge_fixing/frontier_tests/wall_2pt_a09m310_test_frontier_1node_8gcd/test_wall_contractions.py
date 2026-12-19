"""CPU checks of the t0=0, fixed positive-parity wall contractions."""
from itertools import permutations
import unittest

import numpy as np

from wall_contractions import point_channel, wall_channels


# PyQUDA DeGrand-Rossi basis, gamma(2), gamma(8) and gamma(15).
G2 = np.array([[0, 0, 0, -1], [0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0]], complex)
G4 = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]], complex)
G5 = np.diag([1, 1, -1, -1]).astype(complex)
CG5 = G2 @ G4 @ G5


def parity(perm):
    return (-1) ** sum(a > b for i, a in enumerate(perm) for b in perm[i + 1:])


def reference_proton(p, g4, cg5):
    # Literal spin contractions from examples/3_Pion_Proton_2pt.py.
    # Enumerate all 6 x 6 color permutations, keeping the terms separate.
    pr = np.broadcast_to((np.eye(4) + g4) / 2, (p.shape[1], 4, 4))
    direct = np.zeros(p.shape[1], complex)
    exchange = np.zeros_like(direct)
    for a, b, c in permutations(range(3)):
        for d, e, f in permutations(range(3)):
            sign = parity((a, b, c)) * parity((d, e, f))
            args = (cg5, cg5, pr, p[..., a, d], p[..., b, e], p[..., c, f])
            direct += sign * np.einsum(
                "ij,kl,tmn,wtzyxik,wtzyxjl,wtzyxmn->t", *args, optimize=True)
            exchange += sign * np.einsum(
                "ij,kl,tmn,wtzyxik,wtzyxjn,wtzyxml->t", *args, optimize=True)
    return direct, exchange


class TestWallContractions(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(204)
        shape = (2, 3, 2, 1, 2, 4, 4, 3, 3)
        self.p = self.rng.normal(size=shape) + 1j * self.rng.normal(size=shape)

    def test_pyquda_reference(self):
        p = self.p
        saved = p.copy()
        got = wall_channels(p, np, G4, CG5)
        self.assertEqual(set(got), {"pion_wl", "pion_ww", "proton_wl"})
        for value in got.values():
            self.assertEqual(value.shape, (3,))
        self.assertEqual(got["proton_wl"].dtype, np.complex128)
        self.assertGreater(np.max(np.abs(got["proton_wl"].imag)), 1)
        direct, exchange = reference_proton(p, G4, CG5)
        self.assertGreater(np.linalg.norm(exchange), 1)
        np.testing.assert_allclose(got["proton_wl"], direct + exchange, rtol=1e-12, atol=1e-11)
        pion = np.einsum("wtzyxjiba,jk,wtzyxklba,li->t",
                         p.conj(), G5 @ G5, p, G5 @ G5, optimize=True)
        # WW contains the off-site cross terms of the two sink amplitudes.
        sites = p.transpose(1, 0, 2, 3, 4, 5, 6, 7, 8).reshape(3, -1, 144)
        ww = np.einsum("tvi,tui->t", sites.conj(), sites, optimize=False)
        np.testing.assert_allclose(got["pion_ww"], ww, rtol=1e-13)
        np.testing.assert_allclose(got["pion_wl"], pion, rtol=1e-13)
        np.testing.assert_allclose(point_channel(p, np), pion, rtol=1e-13)
        np.testing.assert_array_equal(p, saved)

    def test_complex_spin_and_strided_data(self):
        # Dense matrices expose accidental transposes or complex conjugation.
        p = self.p[:, ::-1, :, :, ::-1]
        u, _ = np.linalg.qr(self.rng.normal(size=(4, 4)) + 1j * self.rng.normal(size=(4, 4)))
        g4 = u @ G4 @ u.conj().T
        cg5 = u.T @ CG5 @ u
        got = wall_channels(p, np, g4, cg5)
        direct, exchange = reference_proton(p, g4, cg5)
        np.testing.assert_allclose(got["proton_wl"], direct + exchange, rtol=1e-12, atol=1e-11)

    def test_coherent_wall_and_parities(self):
        p = np.ones((2, 2, 1, 1, 2, 4, 4, 3, 3), complex)
        p[1, 1] *= -1
        got = wall_channels(p, np, G4, CG5)
        np.testing.assert_array_equal(got["pion_wl"], [4 * 144, 4 * 144])
        np.testing.assert_array_equal(got["pion_ww"], [16 * 144, 0])
        np.testing.assert_array_equal(got["proton_wl"], [0, 0])

        # For a unit spin-color matrix every site contributes 12 to the
        # pion and 6*(4+1)*Tr(P+) = 60 to the proton, also at the final t.
        p[:] = np.einsum("ij,ab->ijab", np.eye(4), np.eye(3))
        got = wall_channels(p, np, G4, CG5)
        np.testing.assert_array_equal(got["pion_wl"], [4 * 12, 4 * 12])
        np.testing.assert_array_equal(got["pion_ww"], [16 * 12, 16 * 12])
        np.testing.assert_array_equal(got["proton_wl"], [4 * 60, 4 * 60])

    def test_bad_input(self):
        with self.assertRaises(TypeError):
            wall_channels(self.p.astype(np.complex64), np, G4, CG5)
        with self.assertRaises(ValueError):
            point_channel(self.p[:1], np)
        with self.assertRaises(ValueError):
            wall_channels(self.p, np, G4, CG5[:3])


if __name__ == "__main__":
    unittest.main()
