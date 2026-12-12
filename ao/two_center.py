"""Native two-center integrals in the ABACUS cell-phase convention, with positions in Bohr."""
from functools import cached_property

import numpy as np


def _images(lattice, delta, reach):
    inverse = np.linalg.inv(lattice)
    frac = delta @ inverse
    ext = reach * np.linalg.norm(inverse, axis=0)
    lo = np.ceil(-frac - ext - 1e-12).astype(int)
    hi = np.floor(-frac + ext + 1e-12).astype(int)
    axes = [np.arange(a, b+1) for a, b in zip(lo, hi)]
    shifts = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    r = delta + shifts @ lattice
    inside = np.linalg.norm(r, axis=1) <= reach
    return shifts[inside], r[inside]


def translations(lattice, delta, reach):
    shifts, displacements = _images(lattice, delta, reach)
    for shift, r in zip(shifts, displacements):
        yield tuple(shift.tolist()), r


def image_phases(lattice, delta, reach, kpoints):
    shifts, displacements = _images(lattice, delta, reach)
    if kpoints is None:  # Real Gamma fold
        return displacements, None
    return displacements, np.exp(2j*np.pi*(kpoints @ shifts.T))


def _radial_mesh(*collections):
    from pyabacus.ModuleBase import SphericalBesselTransformer

    radius = max(radial.rcut_max() for radial in collections)
    cutoff = 2 * radius
    nr = int(radius / 0.01) + 1
    transformer = SphericalBesselTransformer()
    for radial in collections:
        radial.set_transformer(transformer)
        radial.set_uniform_grid(True, nr, cutoff, "i", True)
    return nr, cutoff


def _table(bra, ket, operator, mesh):
    from pyabacus.ModuleNAO import TwoCenterIntegrator

    table = TwoCenterIntegrator()
    table.tabulate(bra, ket, operator, *mesh)
    return table


class TwoCenter:
    """Resample the supplied basis once, then tabulate S, T and AO–beta on first use."""
    def __init__(self, basis, upf=None):
        from pyabacus.ModuleNAO import RadialCollection

        self.basis = basis
        self.beta = RadialCollection() if upf is not None else None
        self.info = self.beta.build_projectors(upf) if self.beta is not None else []
        self._mesh = _radial_mesh(basis, self.beta) if self.beta is not None else _radial_mesh(basis)
        self.orbitals = [basis.orbital_indices(it) for it in range(basis.ntype)]
        self.projector_channels = [self.beta.orbital_indices(it) for it in range(len(self.info))]

    @classmethod
    def for_position(cls, basis, upf=None, *, lcao_ecut, lcao_dk=.01, lcao_dr=.01):
        """Use a fresh basis with the extended k mesh of ABACUS PosOpBasis.

        Both the first moment and its origin correction use this quadrature.
        Keep the ordinary SCF tables separate for S, T and the momentum integral.
        """
        if min(lcao_ecut, lcao_dk, lcao_dr) <= 0:
            raise ValueError("Position integral mesh parameters must be positive")
        tables = cls(basis, upf)
        kmax = (2 if lcao_ecut < 20 else 1)*np.sqrt(lcao_ecut)
        nk = 4*((int(kmax/lcao_dk)+4) | 1) + 1
        for radial in (tables.basis, tables.beta, tables.position.weighted):
            if radial is not None:
                radial.set_uniform_grid(False, nk, (nk-1)*lcao_dk, "t", False)
        nr = int(np.ceil(tables._mesh[1]/lcao_dr)) + 1
        tables._mesh = (nr, (nr-1)*lcao_dr)
        return tables

    @cached_property
    def s(self):
        return _table(self.basis, self.basis, "S", self._mesh)

    @cached_property
    def t(self):
        return _table(self.basis, self.basis, "T", self._mesh)

    @cached_property
    def b(self):
        if self.beta is None:
            raise ValueError("AO–projector integrals require UPFs")
        return _table(self.basis, self.beta, "S", self._mesh)

    @cached_property
    def position(self):
        from .position import PositionIntegrals
        return PositionIntegrals(self)


def bloch_block(table, bra, ket, displacements, phases, *, gradients=True):
    """Fold a native atom pair. The derivative acts on the ket centre at fixed bra."""
    values, grad = table.calculate_batch(bra, ket, displacements, cal_grad=gradients)
    if phases is None:
        return (values.sum(axis=0, keepdims=True),
                grad.sum(axis=0).transpose(2, 0, 1)[None] if gradients else None)
    return (np.einsum("kr,rij->kij", phases, values),
            np.einsum("kr,rija->kaij", phases, grad) if gradients else None)


def _atom_slices(offsets):
    return [slice(start, stop) for start, stop in zip(offsets[:-1], offsets[1:])]


def _ao_blocks(basis, lattice, sites, species, kpoints, channels, slices):
    sites = np.asarray(sites)
    for i, bra in enumerate(channels):
        for j, ket in enumerate(channels):
            reach = basis.rcut_max(species[i]) + basis.rcut_max(species[j])
            r, phase = image_phases(lattice, sites[j] - sites[i], reach, kpoints)
            yield slices[i], slices[j], (bra, ket, r, phase)


def overlap_matrices(basis, lattice, sites, species, kpoints, *, ket_center_derivative=False):
    """Return S(k), optionally paired with <mu,k|d/d(tau_nu) nu,k> of shape (nk,3,nao,nao).

    The bra is fixed, including for two orbitals on the same atom. The corresponding
    spatial gradient carries the opposite sign. Only the overlap is tabulated. Supply
    a separate radial collection if Gint still needs to initialize its orbital mesh.
    """
    mesh = _radial_mesh(basis)
    table = _table(basis, basis, "S", mesh)
    channels = [basis.orbital_indices(it) for it in species]
    slices = _atom_slices(np.cumsum([0, *map(len, channels)]))
    nk, nao = len(kpoints), slices[-1].stop
    overlap = np.empty((nk, nao, nao), complex)
    derivative = np.empty((nk, 3, nao, nao), complex) if ket_center_derivative else None
    for u, v, args in _ao_blocks(basis, lattice, sites, species, kpoints, channels, slices):
        values, centre = bloch_block(table, *args, gradients=ket_center_derivative)
        overlap[:, u, v] = values
        if ket_center_derivative:
            derivative[:, :, u, v] = centre
    return (overlap, derivative) if ket_center_derivative else overlap


def _projector_blocks(tables, lattice, sites, species, kpoints, selected, nao, *, gradients=True):
    """Yield B=<AO|beta>, its projector-centre derivative and coupling for each atom.

    selected maps each atom's requested channels onto the AO axis of B. At real Gamma
    only the union of this rank's rows and columns is needed, even for long-range KB blocks.
    """
    sites = np.asarray(sites)
    nk, dtype = (1, float) if kpoints is None else (len(kpoints), complex)
    for j, jt in enumerate(species):
        data = tables.info[jt]
        nch = len(data.snap_channels)
        b = np.zeros((nk, nao, nch), dtype)
        db = np.zeros((nk, 3, nao, nch), dtype) if gradients else None
        for i, (u, bra) in enumerate(selected):
            if not len(bra) or not nch:
                continue
            reach = tables.basis.rcut_max(species[i]) + tables.beta.rcut_max(jt)
            r, phase = image_phases(lattice, sites[j] - sites[i], reach, kpoints)
            b[:, u], grad = bloch_block(tables.b, bra, tables.projector_channels[jt], r, phase, gradients=gradients)
            if gradients:
                db[:, :, u] = grad
        yield b, db, np.asarray(data.coupling)


def _kb_matrix(b, coupling):
    return b @ coupling @ b.conj().swapaxes(-2, -1)


def nonlocal_matrices(tables, lattice, sites, species, kpoints):
    """Build Vnl(k) in Ry from just AO–beta overlaps, streaming one projector centre at a time."""
    channels = [tables.orbitals[it] for it in species]
    offsets = np.cumsum([0, *map(len, channels)])
    selected = list(zip(_atom_slices(offsets), channels))
    matrix = np.zeros((len(kpoints), offsets[-1], offsets[-1]), complex)
    for b, _, coupling in _projector_blocks(tables, lattice, sites, species, kpoints, selected, offsets[-1],
                                           gradients=False):
        matrix += _kb_matrix(b, coupling)
    return matrix


class BlochIntegrals:
    """Cache S, T and AO–projector factors at each k for arbitrary pairs (K,k).

    ds and dt are unmasked ket-centre derivatives, the negative of the spatial gradient.
    """
    def __init__(self, tables, lattice, sites, species, kpoints):
        channels = [tables.orbitals[it] for it in species]
        self.offsets = np.cumsum([0, *map(len, channels)])
        self.slices = _atom_slices(self.offsets)
        self.atoms = np.repeat(np.arange(len(sites)), list(map(len, channels)))
        nk, nao = len(kpoints), len(self.atoms)
        self.s = np.empty((nk, nao, nao), complex)
        self.t = np.empty_like(self.s)
        self.ds = np.empty((nk, 3, nao, nao), complex)
        self.dt = np.empty_like(self.ds)
        for u, v, args in _ao_blocks(tables.basis, lattice, sites, species, kpoints, channels, self.slices):
            self.s[:, u, v], self.ds[:, :, u, v] = bloch_block(tables.s, *args)
            self.t[:, u, v], self.dt[:, :, u, v] = bloch_block(tables.t, *args)
        selected = list(zip(self.slices, channels))
        self.projectors = list(_projector_blocks(tables, lattice, sites, species, kpoints, selected, nao))

    def nonlocal_matrix(self, k):
        """Return the ionic AO matrix Vnl(k) = sum_a B_a(k) D_a B_a(k)^H, in Ry."""
        matrix = np.zeros_like(self.s[k])
        for b, _, coupling in self.projectors:
            matrix += _kb_matrix(b[k], coupling)
        return matrix

    def derivative(self, k, K, atom, axis):
        """Return moving dS, moving d(T+Vnl), and fixed-AO dVnl, with bra K and ket k."""
        mask = self.atoms == atom
        def moving(grad):
            return grad[K, axis]*mask[None, :] - grad[k, axis]*mask[:, None]
        ds = moving(self.ds)
        core = moving(self.dt)
        fixed = np.zeros_like(ds)
        for j, (b, db, coupling) in enumerate(self.projectors):
            if j == atom:
                fixed += db[K, axis] @ coupling @ b[k].conj().T + b[K] @ coupling @ db[k, axis].conj().T
            core -= mask[:, None] * (db[k, axis] @ coupling @ b[k].conj().T)
            core -= (b[K] @ coupling @ db[K, axis].conj().T) * mask[None, :]
        return ds, core + fixed, fixed


def two_center_derivatives(basis, projectors, lattice, sites, species, layout, rows=None, cols=None):
    """Return real Gamma S, atomic dS, dT, dVnl and global AO offsets for the requested axes.

    layout supplies the AO–AO image list. AO–projector images use their own radial cutoffs.
    """
    tables = TwoCenter(basis, projectors)
    channels = [tables.orbitals[it] for it in species]
    offsets = np.cumsum([0, *map(len, channels)])
    if rows is None and cols is None:
        rows = cols = np.arange(offsets[-1])
    elif rows is None or cols is None:
        raise ValueError("specify both local AO axes")
    def ao_axis(indices):
        axis = np.asarray(indices)
        if axis.ndim != 1 or (axis.size and
                (axis.dtype.kind not in "iu" or axis.min() < 0 or axis.max() >= offsets[-1])):
            raise ValueError("Local AO axes must contain global integer orbital indices")
        return axis.astype(np.intp, copy=False)

    rows, cols = ao_axis(rows), ao_axis(cols)
    shape = (len(rows), len(cols))
    overlap = np.zeros(shape)
    ds = np.zeros((len(sites), 3, *shape))
    dt = np.zeros_like(ds)
    dvnl = np.zeros_like(ds)

    def local_channels(indices):
        result = []
        for i, orbitals in enumerate(channels):
            local = np.flatnonzero((offsets[i] <= indices) & (indices < offsets[i+1]))
            result.append((local, orbitals[indices[local]-offsets[i]]))
        return result

    row_channels = local_channels(rows)
    col_channels = local_channels(cols)
    images = {}
    for block in layout:
        i, j, translation = block[:3]
        images.setdefault((i, j), []).append(translation)
    for (i, j), shifts in images.items():
        u, bra = row_channels[i]
        v, ket = col_channels[j]
        if not len(u) or not len(v):
            continue
        r = sites[j] + np.asarray(shifts) @ lattice - sites[i]
        values, grad_s = bloch_block(tables.s, bra, ket, r, None, gradients=(i != j))
        overlap[np.ix_(u, v)] = values[0]
        if i != j:
            _, grad_t = bloch_block(tables.t, bra, ket, r, None)
            for derivative, tensor in ((grad_s[0], ds), (grad_t[0], dt)):
                tensor[i][:, u[:, None], v] -= derivative
                tensor[j][:, u[:, None], v] += derivative

    axes = np.union1d(rows, cols)
    row = np.searchsorted(axes, rows)
    col = np.searchsorted(axes, cols)
    same_axes = np.array_equal(row, col)
    factors = _projector_blocks(tables, lattice, sites, species, None, local_channels(axes), len(axes))
    for centre, (b, db, coupling) in enumerate(factors):
        b, db = b[0], db[0]
        left = db[:, row] @ coupling @ b[col].T
        right = left.swapaxes(1, 2) if same_axes else b[row] @ coupling @ db[:, col].swapaxes(1, 2)
        dvnl[centre] += left + right
        for atom, ((u, _), (v, _)) in enumerate(zip(row_channels, col_channels)):
            dvnl[atom][:, u, :] -= left[:, u, :]
            dvnl[atom][:, :, v] -= right[:, :, v]
    return overlap, ds, dt, dvnl, offsets
