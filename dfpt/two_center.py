"""Two-center tables and Bloch sums in the cell phase convention of ABACUS."""
from itertools import product

import numpy as np
from pyabacus import ModuleBase, ModuleNAO


def translations(lattice, delta, reach):
    inverse = np.linalg.inv(lattice)
    frac = delta @ inverse
    ext = reach * np.linalg.norm(inverse, axis=0)
    lo = np.ceil(-frac - ext - 1e-12).astype(int)
    hi = np.floor(-frac + ext + 1e-12).astype(int)
    for index in product(*(range(a, b+1) for a, b in zip(lo, hi))):
        r = delta + index @ lattice
        if np.linalg.norm(r) <= reach:
            yield index, r


class TwoCenter:
    def __init__(self, basis, upf):
        self.basis = basis
        self.beta = ModuleNAO.RadialCollection()
        self.info = self.beta.build_projectors(upf)
        rmax = max(basis.rcut_max(), self.beta.rcut_max())
        nr = int(rmax / 0.01) + 1
        transformer = ModuleBase.SphericalBesselTransformer()
        for collection in (basis, self.beta):
            collection.set_transformer(transformer)
            collection.set_uniform_grid(True, nr, 2*rmax, "i", True)
        self.s, self.t, self.b = (ModuleNAO.TwoCenterIntegrator() for _ in range(3))
        for table, ket, op in [(self.s, basis, "S"), (self.t, basis, "T"), (self.b, self.beta, "S")]:
            table.tabulate(basis, ket, op, nr, 2*rmax)
        self.orbitals = [basis.orbital_indices(it) for it in range(basis.ntype)]
        self.projector_channels = [self.beta.orbital_indices(it) for it in range(self.beta.ntype)]


def image_phases(lattice, delta, reach, kpoints):
    neighbors = list(translations(lattice, delta, reach))
    shifts = np.asarray([shift for shift, _ in neighbors]).reshape(-1, 3)
    displacements = np.asarray([r for _, r in neighbors], dtype=float).reshape(-1, 3)
    return displacements, np.exp(2j*np.pi*(kpoints @ shifts.T))


def bloch_block(table, bra, ket, displacements, phases):
    values, gradients = table.calculate_batch(bra, ket, displacements, cal_grad=True)
    return np.einsum("kr,rij->kij", phases, values), np.einsum("kr,rija->kaij", phases, gradients)


class BlochIntegrals:
    """S, T and <AO|beta> and their separation derivatives, independently folded at each k."""
    def __init__(self, tables, lattice, sites, species, kpoints):
        widths = [len(tables.orbitals[it]) for it in species]
        offsets = np.cumsum([0, *widths])
        self.atoms = np.repeat(np.arange(len(sites)), widths)
        self.slices = [slice(i, j) for i, j in zip(offsets[:-1], offsets[1:])]
        nk, nao = len(kpoints), offsets[-1]
        self.s = np.zeros((nk, nao, nao), complex)
        self.t = np.zeros_like(self.s)
        self.ds = np.zeros((nk, 3, nao, nao), complex)
        self.dt = np.zeros_like(self.ds)
        self.projectors = []
        for j, jt in enumerate(species):
            info = tables.info[jt]
            nch = len(info.snap_channels)
            b = np.zeros((nk, nao, nch), complex)
            db = np.zeros((nk, 3, nao, nch), complex)
            self.projectors.append((b, db, np.array(info.coupling)))
            for i, it in enumerate(species):
                delta = sites[j] - sites[i]
                bra = tables.orbitals[it]
                ket = tables.orbitals[jt]
                u, v = self.slices[i], self.slices[j]
                reach = tables.basis.rcut_max(it) + tables.basis.rcut_max(jt)
                r, phase = image_phases(lattice, delta, reach, kpoints)
                self.s[:, u, v], self.ds[:, :, u, v] = bloch_block(tables.s, bra, ket, r, phase)
                self.t[:, u, v], self.dt[:, :, u, v] = bloch_block(tables.t, bra, ket, r, phase)
                reach = tables.basis.rcut_max(it) + tables.beta.rcut_max(jt)
                r, phase = image_phases(lattice, delta, reach, kpoints)
                b[:, u], db[:, :, u] = bloch_block(tables.b, bra, tables.projector_channels[jt], r, phase)

    def derivative(self, k, K, atom, axis):
        """Return moving dS, moving d(T+Vnl), and the fixed-AO displacement of Vnl."""
        mask = self.atoms == atom
        def moving(grad):
            return grad[K, axis]*mask[None, :] - grad[k, axis]*mask[:, None]
        ds = moving(self.ds)
        core = moving(self.dt)
        fixed = np.zeros_like(ds)
        for j, (b, db, coupling) in enumerate(self.projectors):
            left = db[K, axis] @ coupling @ b[k].conj().T
            right = b[K] @ coupling @ db[k, axis].conj().T
            if j == atom:
                fixed += left + right
            core -= mask[:, None] * (db[k, axis] @ coupling @ b[k].conj().T)
            core -= (b[K] @ coupling @ db[K, axis].conj().T) * mask[None, :]
        return ds, core + fixed, fixed
