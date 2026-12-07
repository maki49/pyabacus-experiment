"""Independent phase, Coulomb and in-memory exciton symmetry checks."""
from importlib.util import find_spec
from types import SimpleNamespace
import unittest

import numpy as np

from lr.domain import GridDomain, collective_roots
from lr.finite_q import FiniteQTDA, TDARoots
from lr.parallel import get_comm
from lr.periodic_exchange import bvk_mesh


class MomentumTDA(unittest.TestCase):
    def test_shifted_coulomb_and_orbital_gauge(self):
        # Analytic plane waves. Folding the electron back into the BZ gives
        # a different reciprocal harmonic for one of the three transitions.
        k = np.zeros((3, 3))
        k[:, 0] = [0, 1/3, -1/3]
        length = 4.
        mesh = (10, 8, 8)
        comm = get_comm()
        domain = GridDomain(mesh, comm if comm.size > 1 else None)
        x = np.arange(mesh[0])[domain.real_slice[0]]/mesh[0]
        x = np.broadcast_to(x[:, None, None], (len(x), *mesh[1:])).ravel()
        wave = k[:, 0, None] + [0., 1.]
        phases = np.exp(1j*np.array([[.24, -.7], [1.34, -.4], [.83, .18]]))
        psi = np.exp(2j*np.pi*x[None, :, None]*wave[:, None, :])*phases[:, None, :]/length**1.5
        g = SimpleNamespace(k=k, weights=np.full(3, 1/3), lattice=np.eye(3)*length, mesh=mesh,
                            domain=domain, comm=comm, dv=length**3/np.prod(mesh), cutoff=12., no=1,
                            input={"esolver_type": "ksdft"}, functional="lda", psi=psi,
                            e=np.array([[-1., 1.5], [-.7, 1.2], [-.4, .8]]))
        for q, partner in ((1/3, [1, 2, 0]), (-1/3, [2, 0, 1]), (4/3, [1, 2, 0])):
            sector = FiniteQTDA(g, [q, 0, 0], kernel="rpa")
            np.testing.assert_array_equal(sector.partner, partner)
            harmonic = 1+k[partner, 0]-k[:, 0]
            phase = phases[:, 0].conj()*phases[partner, 1]
            g2 = (2*np.pi*harmonic/length)**2
            expected = (phase.conj()[:, None]*phase * np.isclose(harmonic[:, None], harmonic)
                        * 16*np.pi/(3*length**3*g2))
            expected += np.diag(g.e[partner, 1]-g.e[:, 0])
            matrix = np.column_stack([sector.apply(v) for v in np.eye(3)])
            np.testing.assert_allclose(matrix, expected, atol=1e-13)
            roots = sector.solve(3)
            np.testing.assert_allclose(roots.energies_ry, np.linalg.eigvalsh(expected), atol=1e-13)
        with self.assertRaisesRegex(ValueError, "partner"):
            FiniteQTDA(g, [.25, 0, 0], kernel="rpa")

    def test_exchange_requires_full_bvk_mesh(self):
        points = np.array([[.5, 0, .5], [0, 0, .5], [.5, 0, 0], [0, 0, 0]])
        np.testing.assert_array_equal(bvk_mesh(points, np.full(4, .25)), [2, 1, 2])
        with self.assertRaisesRegex(ValueError, "Gamma-centered"):
            bvk_mesh(points+.25, np.full(4, .25))

    def test_iterative_complex_multiplets(self):
        rng = np.random.default_rng(11)
        n = 72
        u, _ = np.linalg.qr(rng.normal(size=(n, n)) + 1j*rng.normal(size=(n, n)))
        values = np.r_[.25, .25, .4, .4, np.linspace(1., 3., n-4)]
        a = (u*values) @ u.conj().T
        energies, x, residual = collective_roots(get_comm(), lambda v: a @ v, n, 4, 1e-12, dtype=complex)
        np.testing.assert_allclose(energies, values[:4], atol=1e-12, rtol=0)
        np.testing.assert_allclose(x.conj().T @ x, np.eye(4), atol=1e-12)
        np.testing.assert_array_less(residual, 1e-10)

    @unittest.skipUnless(find_spec("stateid") and find_spec("spgrep"), "needs stateid[symmetry]")
    def test_stateid_doublet_with_complex_gauges(self):
        # A cubic s -> (p_x,p_y) doublet at q along z. Give every (band,k)
        # an unrelated phase and mix both roots by a complex unitary matrix.
        k = np.zeros((4, 3))
        k[:, 2] = [0., .25, .5, -.25]
        p = np.array([1, 2, 3, 0])
        phase = np.exp(1j*np.random.default_rng(18).uniform(-np.pi, np.pi, (4, 4)))
        g = SimpleNamespace(k=k, weights=np.full(4, .25), lattice=4*np.eye(3), sites=np.zeros((1, 3)),
                            channels=[[(0, 0, 0, 0), (0, 1, 0, 0), (0, 1, 0, 1), (0, 1, 0, -1)]],
                            symbols=("H",), c=phase[:, None, :]*np.eye(4), s=np.tile(np.eye(4), (4, 1, 1)), no=1)
        sector = SimpleNamespace(g=g, q=k[1], partner=p, occ=slice(0, 1), virt=slice(1, 4), kernel="rpa")
        x = np.zeros((12, 2), complex)
        x[1:3] = (phase[0, 0]*phase[p[0], 2:].conj())[:, None] * np.array([[1, 1j], [1j, 1]])/np.sqrt(2)
        roots = TDARoots(sector, np.ones(2), x, np.zeros(2))
        data = roots.to_stateid()
        self.assertTrue(np.shares_memory(data.data.x, roots.x))
        self.assertTrue(np.shares_memory(data.overlaps, g.s))
        self.assertTrue(np.shares_memory(data.orbital_coefficients[0][2], g.c))
        report = roots.analyze()
        self.assertEqual(report["little_co_group"], "4mm")
        self.assertEqual(report["little_group_order"], 8)
        self.assertEqual(report["electron_k_indices"], p.tolist())
        translation = np.exp(-2j*np.pi*(k[p, 2]-k[:, 2]))
        np.testing.assert_allclose(translation, -1j, atol=1e-12)
        subspace, = report["subspaces"]
        self.assertEqual(subspace["roots"], [1, 2])
        self.assertLess(subspace["character_residual"], 1e-10)
        for op in subspace["operations"]:
            rotation = np.array(op["rotation_fractional"])
            np.testing.assert_allclose(op["character"], [np.trace(rotation[:2, :2]), 0], atol=1e-10)
        with self.assertRaises(ValueError):
            roots.analyze([[1]])


if __name__ == "__main__":
    unittest.main()
