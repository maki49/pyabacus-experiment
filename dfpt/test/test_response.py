"""Checks independent of the periodic H2 fixture."""
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.constants import physical_constants
from scipy.linalg import block_diag, eigh

from dfpt.phonons import phonon_modes
from dfpt.response import k_partners, sternheimer


class ResponseTest(unittest.TestCase):
    def test_projector_and_energy_weighted_derivatives(self):
        # Two coupled Bloch sectors, complex matrices, unequal occupied energies and
        # an exactly degenerate occupied pair. The projector has a smooth derivative.
        rng = np.random.default_rng(41)
        def rand():
            return rng.normal(size=(4, 4)) + 1j*rng.normal(size=(4, 4))
        s = []
        h = []
        coeff = []
        energies = np.array([[-2., -.4, .6, 1.1], [-.9, -.9, .7, 1.4]])
        for ek in energies:
            b = rand()
            sk = np.eye(4) + b.conj().T @ b/8
            q, _ = np.linalg.qr(rand())
            c = np.linalg.solve(np.linalg.cholesky(sk).conj().T, q)
            s.append(sk)
            h.append(sk @ (c*ek) @ c.conj().T @ sk)
            coeff.append(c)
        dk, ds = rand(), rand()/5
        h1 = np.array([dk, dk.conj().T])
        s1 = np.array([ds, ds.conj().T])
        g = SimpleNamespace(no=2, c=np.array(coeff), e=energies, h=np.array(h), ints=SimpleNamespace(s=s))
        dp, dw, residual = sternheimer(g, [1, 0], h1, s1, check_residual=True)
        self.assertLess(residual, 2e-14)
        def fold(a, b, z):
            return block_diag(*a) + z*np.block([[np.zeros((4, 4)), b.conj().T], [b, np.zeros((4, 4))]])
        def projectors(z):
            e, c = eigh(fold(h, dk, z), fold(s, ds, z), subset_by_index=(0, 3))
            return 2*c @ c.conj().T, 2*(c*e) @ c.conj().T
        step = 1e-5
        for actual, plus, minus in zip((dp, dw), projectors(step), projectors(-step)):
            fd = (plus-minus)/(2*step)
            np.testing.assert_allclose(actual[0], fd[4:, :4], atol=2e-8, rtol=0)
            np.testing.assert_allclose(actual[1], fd[:4, 4:], atol=2e-8, rtol=0)

    def test_diatomic_optical_normalization(self):
        masses = np.array([1., 4.])
        reduced = .8*physical_constants["atomic mass constant"][0]/physical_constants["electron mass"][0]
        stretch = np.array([1., 0., 0., -1., 0., 0.])
        phi = 0.4*np.outer(stretch, stretch)
        phi[1, 1] = -.1
        D = (1+2j)*stretch[:, None, None, None]
        _, _, omega, _, valid, coupling = phonon_modes(phi, masses, D)
        expected = np.sqrt(.4/(2*reduced))
        self.assertEqual(valid.sum(), 1)
        self.assertTrue(np.isnan(coupling[~valid]).all())
        self.assertAlmostEqual(omega[valid].item(), expected)
        self.assertAlmostEqual(abs(coupling[valid].item()), abs(1+2j)/np.sqrt(2*reduced*expected))

    def test_closed_k_mesh(self):
        k = np.array([[0., 0., 0.], [.5, 0., 0.]])
        np.testing.assert_array_equal(k_partners(k, [0.5, 0.5], np.array([.5, 0., 0.])), [1, 0])
        with self.assertRaises(ValueError):
            k_partners(k, np.array([.4, .6]), np.array([.5, 0., 0.]))
        with self.assertRaises(ValueError):
            k_partners(k, np.array([.5, .5]), np.array([.25, 0., 0.]))


if __name__ == "__main__":
    unittest.main()
