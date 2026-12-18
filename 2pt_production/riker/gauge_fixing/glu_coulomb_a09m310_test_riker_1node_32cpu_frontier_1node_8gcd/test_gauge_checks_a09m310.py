"""Run with python3 -B test_gauge_checks_a09m310.py. Uses tiny temporary files."""

import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from gauge_checks_a09m310 import measure


DIMS = (3, 2, 4, 3)


def random_su3(shape):
    rng = np.random.default_rng(912)
    size = shape + (3, 3)
    u, _ = np.linalg.qr(rng.normal(size=size) + 1j * rng.normal(size=size))
    u[..., :, 0] /= np.linalg.det(u)[..., None]
    return u


def reference(u):
    # Independent site loop in x,y,z,t coordinates, with explicit four-link paths.
    def link(site, mu):
        return u[tuple(reversed(site)) + (mu,)]

    def shift(site, mu, step=1):
        dst = list(site)
        dst[mu] = (dst[mu] + step) % DIMS[mu]
        return dst

    traces = np.zeros(4)
    theta = np.zeros(DIMS[-1])
    loops = np.zeros(2)
    for site in np.ndindex(DIMS):
        d = np.zeros((3, 3), complex)
        for i in range(4):
            a = link(site, i)
            traces[i] += np.trace(a).real
            if i < 3:
                d += link(shift(site, i, -1), i) - a
            for j in range(i + 1, 4):
                path = a @ link(shift(site, i), j) @ link(shift(site, j), i).conj().T
                loops[int(j == 3)] += np.trace(path @ link(site, j).conj().T).real
        delta = d - d.conj().T
        delta -= np.eye(3) * np.trace(delta) / 3
        theta[site[3]] += np.trace(delta @ delta.conj().T).real
    traces /= 3 * np.prod(DIMS)
    loops /= 9 * np.prod(DIMS)
    theta /= 3 * np.prod(DIMS[:3])
    return dict(theta_t=theta, theta_mean=theta.mean(), theta_max=theta.max(),
                plaq=[loops.mean(), *loops], spatial_link=traces[:3].mean(),
                link_trace=traces.mean())


def encode(u, kind, order):
    data = u.astype(order + ("c8" if kind == "milc" else "c16")).tobytes()
    words = struct.unpack(f"{order}{len(data) // 4}I", data)
    if kind == "milc":
        sums = []
        for period in (29, 31):
            value = 0
            for idx, word in enumerate(words):
                shift = idx % period
                value ^= ((word << shift) | (word >> (32 - shift))) & 0xffffffff
            sums.append(value)
        return struct.pack(order + "5I64x3I", 20103, *u.shape[:4][::-1], 0, *sums) + data
    obs = reference(u)
    header = ["BEGIN_HEADER", "DATATYPE = 4D_SU3_GAUGE_3x3",
              "FLOATING_POINT = IEEE64" + ("BIG" if order == ">" else "LITTLE"),
              f"CHECKSUM = {sum(words) & 0xffffffff:x}",
              f"LINK_TRACE = {obs['link_trace']:.15f}", f"PLAQUETTE = {obs['plaq'][0]:.15f}"]
    header.extend(f"DIMENSION_{i} = {size}" for i, size in enumerate(DIMS, 1))
    return ("\n".join(header) + "\nEND_HEADER\n").encode("ascii") + data


class GaugeChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "links"
        self.u = random_su3(DIMS[::-1] + (4,))

    def read(self, contents, kind):
        self.path.write_bytes(contents)
        return measure(self.path, kind, dims=DIMS)

    def test_random_su3(self):
        for kind in ("milc", "nersc"):
            # Use the exact rounded links to catch any hidden reunitarization.
            u = self.u.astype(np.complex64).astype(np.complex128) if kind == "milc" else self.u
            obs = reference(u)
            for order in ("<", ">"):
                with self.subTest(kind=kind, order=order):
                    got = self.read(encode(self.u, kind, order), kind)
                    json.dumps(got, allow_nan=False)
                    for key, expected in obs.items():
                        np.testing.assert_allclose(got[key], expected, rtol=1e-13, atol=2e-15)
                    for key in ("det_max", "unitarity_max"):
                        if kind == "milc":
                            self.assertTrue(1e-9 < got[key] < 1e-6)
                        else:
                            self.assertLess(got[key], 1e-13)

    def test_periodic_pure_gauge(self):
        g = random_su3(DIMS[::-1])
        links = np.stack([g @ np.roll(g, -1, 3 - mu).conj().swapaxes(-1, -2)
                          for mu in range(4)], axis=4)
        got = self.read(encode(links, "nersc", ">"), "nersc")
        np.testing.assert_allclose(got["plaq"], np.ones(3), rtol=0, atol=2e-14)
        self.assertGreater(got["theta_mean"], 0.1)
        unit = np.broadcast_to(np.eye(3), self.u.shape)
        got = self.read(encode(unit, "nersc", ">"), "nersc")
        self.assertEqual(got["theta_t"], [0.0] * DIMS[-1])
        self.assertEqual(got["spatial_link"], 1.0)

    def test_bad_payload(self):
        for kind in ("milc", "nersc"):
            data = encode(self.u, kind, "<")
            for broken in (data[:-1], data + b"x"):
                with self.assertRaisesRegex(ValueError, "size mismatch"):
                    self.read(broken, kind)
            with self.assertRaisesRegex(ValueError, "checksum"):
                self.read(data[:-8] + bytes([data[-8] ^ 1]) + data[-7:], kind)
            with self.assertRaisesRegex(ValueError, "non-finite"):
                self.read(data[:-8] + struct.pack("<d", float("nan")), kind)
            self.path.write_bytes(data)
            with self.assertRaisesRegex(ValueError, "dimensions"):
                measure(self.path, kind, dims=(3, 2, 4, 4))

    def test_bad_headers(self):
        milc = encode(self.u, "milc", "<")
        for pos in (0, 84, 88, 92):  # magic, order, sum29, sum31
            with self.assertRaises(ValueError):
                self.read(milc[:pos] + bytes([milc[pos] ^ 1]) + milc[pos+1:], "milc")
        nersc = encode(self.u, "nersc", ">")
        for before, after in ((b"IEEE64", b"IEEE32"), (b"3x3", b"3x2"),
                              (b"PLAQUETTE = ", b"PLAQUETTE = 9"),
                              (b"LINK_TRACE = ", b"LINK_TRACE = 9"),
                              (b"END_HEADER", b"CHECKSUM = 0\nEND_HEADER")):
            with self.assertRaises(ValueError):
                self.read(nersc.replace(before, after, 1), "nersc")


if __name__ == "__main__":
    unittest.main()
