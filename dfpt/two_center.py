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
        self.orbitals = []
        for it in range(len(upf)):
            orbitals = []
            for l in range(basis.lmax(it)+1):
                for z in range(basis.nzeta(it, l)):
                    for m in range(2*l+1):
                        orbitals.append((it, l, z, (m+1)//2 if m % 2 else -(m//2)))
            self.orbitals.append(orbitals)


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
                reach = tables.basis.rcut_max(it) + tables.basis.rcut_max(jt)
                for R, r in translations(lattice, delta, reach):
                    phase = np.exp(2j*np.pi*(kpoints @ R))
                    for u, left in enumerate(tables.orbitals[it], offsets[i]):
                        for v, right in enumerate(tables.orbitals[jt], offsets[j]):
                            for table, val, deriv in [(tables.s, self.s, self.ds), (tables.t, self.t, self.dt)]:
                                value, grad = table.calculate(*left, *right, r, True)
                                val[:, u, v] += phase * value[0]
                                deriv[:, :, u, v] += phase[:, None] * grad
                reach = tables.basis.rcut_max(it) + tables.beta.rcut_max(jt)
                for R, r in translations(lattice, delta, reach):
                    phase = np.exp(2j*np.pi*(kpoints @ R))
                    for u, left in enumerate(tables.orbitals[it], offsets[i]):
                        value, *grad = tables.b.snap(*left, jt, r, True)
                        b[:, u] += phase[:, None] * value
                        db[:, :, u] += phase[:, None, None] * np.asarray(grad)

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
