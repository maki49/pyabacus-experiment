"""Analytic checks of the cell phase and the nonorthogonal commutator."""
import unittest

import numpy as np
from scipy.linalg import eigh

from ao import fold_with_derivatives, full_velocity


class Velocity(unittest.TestCase):
    def test_nonorthogonal_commutator(self):
        rng = np.random.default_rng(62)

        def hermitian(*dims):
            a = rng.normal(size=dims) + 1j*rng.normal(size=dims)
            return (a+a.conj().swapaxes(-1, -2))/2

        s = 6*np.eye(4) + hermitian(4, 4)
        h = hermitian(4, 4)
        ds, dh = hermitian(3, 4, 4), hermitian(3, 4, 4)
        # The cell-zero position sum satisfies r^H = r + i dS/dk.
        r = hermitian(3, 4, 4) - .5j*ds
        e, c = eigh(h, s)
        def mo(a):
            return c.conj().T @ a @ c
        ref = .5*(mo(dh) - e[:, None]*mo(ds) + 1j*(e[:, None]-e)*mo(r))
        v = full_velocity(h, s, dh, ds, r, hermitian=False)
        np.testing.assert_allclose(mo(v), ref, atol=1e-14)
        translated = r + np.array([1.5, -2., .1])[:, None, None]*s
        np.testing.assert_allclose(full_velocity(h, s, dh, ds, translated), v, atol=1e-14)

    def test_half_cell(self):
        # In a two-cell BvK chain, R=+1 and R=-1 denote one and the same block.
        k = np.array([[0., 0., 0.], [.5, 0., 0.]])
        lattice = np.array([[4., 1., 0.], [0., 4., 0.], [0., 0., 4.]])
        def fold(x):
            return fold_with_derivatives({(0, 0, (x, 0, 0)): np.array([[.25]])}, lattice, k, [0, 1])
        h, dh = fold(-1)
        hp, dhp = fold(1)
        np.testing.assert_allclose(h, hp, atol=1e-15)
        np.testing.assert_allclose(dh, -dhp, atol=1e-15)
        zero = np.zeros_like(dh)
        args = h, np.ones_like(h), dh, zero, zero
        np.testing.assert_allclose(full_velocity(*args, hermitian=False)[:, 0, 0, 0], [-.5j, .5j], atol=1e-15)
        np.testing.assert_allclose(full_velocity(*args), zero, atol=1e-15)
