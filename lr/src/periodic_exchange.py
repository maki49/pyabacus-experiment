"""Finite-q spin-singlet exchange using the native real LibRI contraction in a BvK cell."""
from itertools import product

import numpy as np


def bvk_mesh(points, weights):
    """An unshifted Cartesian product in reciprocal fractional coordinates, in any input order."""
    axes = [np.sort(np.mod(points[:, i]+1e-8, 1.)) for i in range(3)]
    repeat = np.array([1+np.count_nonzero(np.diff(a) > 3e-8) for a in axes])
    scaled = points*repeat
    indices = np.rint(scaled).astype(int) % repeat
    if (np.prod(repeat) != len(points) or len(np.unique(indices, axis=0)) != len(points)
            or np.max(abs(scaled-np.rint(scaled))/repeat) > 1e-8
            or not np.allclose(weights, 1/len(points), atol=1e-10, rtol=0)):
        raise ValueError("LibRI exchange requires a full, uniformly weighted Gamma-centered product k mesh")
    return repeat


class PeriodicExchange:
    """Fold both endpoints into real-space cell orbitals. Keep X complex and directed."""
    def __init__(self, g, kernel):
        from pyabacus.ModuleRI import generate_ri_integrals
        from pylri import RIExchange

        self.repeat = bvk_mesh(g.k, g.weights)
        self.cells = np.array(list(product(*(range(n) for n in self.repeat))))
        nk = len(self.cells)
        lattice = self.repeat[:, None]*g.lattice
        sites = ((self.cells @ g.lattice)[:, None, :] + g.sites).reshape(-1, 3)
        species = list(g.species)*nk
        counts = [len(c) for c in g.channels]*nk
        inp = g.input
        # The supercell volume also gives the native nk-dependent Spencer cutoff for HF.
        cs, vs, _, _ = generate_ri_integrals(
            lattice, sites, species, g.orbital_files, kernel=kernel,
            omega=float(inp["exx_erfc_omega"]) if kernel == "hse" else 0.,
            singularity_correction=inp["exx_singularity_correction"], lcao_ecut=float(inp["lcao_ecut"]),
            lcao_dk=float(inp["lcao_dk"]), lcao_dr=float(inp["lcao_dr"]), lcao_rmax=float(inp["lcao_rmax"]),
            rmesh_times=float(inp["exx_ccp_rmesh_times"]), pca_threshold=float(inp["exx_pca_threshold"]),
            cs_inv_thr=float(inp["exx_cs_inv_thr"]), auxiliary_files=g.auxiliary, derivatives=False,
            partition=(g.comm.rank, g.comm.size))
        layout = (dict(comm=g.comm, process_grid=g.domain.process_grid, block_size=int(inp["nb2d"]) or 8,
                       partitioned=True) if g.comm.size > 1 else {})
        self.exchange = RIExchange(lattice, sites, counts, cs, vs, c_threshold=float(inp["exx_c_threshold"]),
                                   v_threshold=float(inp["exx_v_threshold"]), **layout)
        phases = np.exp(2j*np.pi*(g.k @ self.cells.T))/np.sqrt(nk)
        def embed(axis):
            cells, ao = np.divmod(axis, g.c.shape[1])
            return phases[:, cells, None]*g.c[:, ao, :]
        full = np.arange(sum(counts))
        self.hole = embed(self.exchange.rows if layout else full)
        self.electron = embed(self.exchange.cols if layout else full)

    def apply(self, x, partner, occ, virt):
        dm = np.zeros((self.hole.shape[1], self.electron.shape[1]), complex)
        for k, K in enumerate(partner):
            dm += self.hole[k, :, occ].conj() @ x[k] @ self.electron[K, :, virt].T
        h = self.exchange.apply_exchange(dm.real) + 1j*self.exchange.apply_exchange(dm.imag)
        return np.array([self.hole[k, :, occ].T @ h @ self.electron[K, :, virt].conj()
                         for k, K in enumerate(partner)])
