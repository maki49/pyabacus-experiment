"""Ground-state and finite-q exchange on a Gamma-centred BvK mesh."""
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


def _ri_options(g, kernel):
    inp = g.input
    return dict(kernel=kernel, omega=float(inp["exx_erfc_omega"]) if kernel == "hse" else 0.,
                singularity_correction=inp["exx_singularity_correction"], lcao_ecut=float(inp["lcao_ecut"]),
                lcao_dk=float(inp["lcao_dk"]), lcao_dr=float(inp["lcao_dr"]), lcao_rmax=float(inp["lcao_rmax"]),
                rmesh_times=float(inp["exx_ccp_rmesh_times"]), pca_threshold=float(inp["exx_pca_threshold"]),
                cs_inv_thr=float(inp["exx_cs_inv_thr"]), auxiliary_files=g.auxiliary)


def _ground_integrals(g, kernel, repeat, rows):
    from pyabacus.ModuleRI import RIIntegrator

    options = _ri_options(g, kernel)
    if options["singularity_correction"] != "spencer" or len(g.k) == 1:
        ri = RIIntegrator(g.lattice, g.species, g.orbital_files, **options)
        return ri.compute(g.sites, derivatives=False, partition=(g.comm.rank, g.comm.size))[:2]

    # The native Spencer radius depends on the BvK volume. Only fit rows
    # centred in cell zero. Restore the primitive image labels of the ket.
    cells = np.indices(repeat).reshape(3, -1).T
    sites = ((cells @ g.lattice)[:, None, :] + g.sites).reshape(-1, 3)
    ri = RIIntegrator(repeat[:, None]*g.lattice, list(g.species)*len(cells), g.orbital_files, **options)
    cs, vs = {}, {}
    for i in rows:
        parts = ri.compute(sites, derivatives=False, partition=(i, len(sites)))
        for out, part in zip((cs, vs), parts):
            for (a, b, r), value in part.items():
                cell, j = divmod(b, len(g.sites))
                out[a, j, tuple(cells[cell] + repeat*r)] = value
    return cs, vs


def ground_exchange_blocks(g, kernel):
    """Return rank-local signed K(i,j,R) in Ry for unit exchange fraction."""
    from pylri import PeriodicRIExchange

    repeat = bvk_mesh(g.k, g.weights)
    counts = list(map(len, g.channels))
    offsets = np.cumsum([0, *counts])
    n, extra = divmod(len(counts), g.comm.size)
    begin = g.comm.rank*n + min(g.comm.rank, extra)
    end = begin + n + (g.comm.rank < extra)
    rows = range(begin, end)
    # P(0,R) = sum_k w_k exp(-ikR) C_occ(k) C_occ(k)^H per spin.
    p = np.empty((*repeat, offsets[end]-offsets[begin], offsets[-1]), complex)
    indices = tuple(np.rint(g.k*repeat).astype(int).T % repeat[:, None])
    p[indices] = .5*g.density_matrices(slice(offsets[begin], offsets[end]))
    p = np.fft.fftn(p, axes=(0, 1, 2), norm="forward")
    if g.domain.sum(int(np.any(abs(p.imag) > 1e-7))):
        raise ValueError("Real LibRI requires a time-reversal symmetric ground-state density")
    p = np.ascontiguousarray(p.real)
    density = {}
    for i in rows:
        u = slice(offsets[i]-offsets[begin], offsets[i+1]-offsets[begin])
        for j in range(len(counts)):
            for r in np.ndindex(*repeat):
                density[i, j, r] = p[r][u, offsets[j]:offsets[j+1]]
    cs, vs = _ground_integrals(g, kernel, repeat, rows)
    ri = PeriodicRIExchange(g.lattice, g.sites, counts, cs, vs, repeat, comm=g.comm, partitioned=True,
                            c_threshold=float(g.input["exx_c_threshold"]), v_threshold=float(g.input["exx_v_threshold"]))
    return ri.apply_exchange(density)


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
        cs, vs, _, _ = generate_ri_integrals(lattice, sites, species, g.orbital_files, **_ri_options(g, kernel),
                                            derivatives=False, partition=(g.comm.rank, g.comm.size))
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
