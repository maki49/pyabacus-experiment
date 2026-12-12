"""AO velocities in Hartree Bohr. Input k points are reduced, derivatives Cartesian."""
from itertools import groupby

import numpy as np

from .two_center import _ao_blocks, _atom_slices, _images, bloch_block


def _adjoint(a):
    return a.conj().swapaxes(-1, -2)


def semilocal_velocity(tables, lattice, sites, species, kpoints, *, position_tables=None):
    """Return p + i[Vnl,r] at each k, shape (nk,3,nao,nao).

    The SCF overlap derivative is taken with respect to the ket centre. Both
    B=<AO|beta> and X=<AO|r|beta> in the commutator use the position tables.
    """
    channels = [tables.orbitals[it] for it in species]
    slices = _atom_slices(np.cumsum([0, *map(len, channels)]))
    nk, nao = len(kpoints), slices[-1].stop
    v = np.empty((nk, 3, nao, nao), complex)
    for u, w, args in _ao_blocks(tables.basis, lattice, sites, species, kpoints, channels, slices):
        _, ds = bloch_block(tables.s, *args)
        v[:, :, u, w] = 1j*ds

    pos = position_tables or tables
    pairs = pos.position.pairs(lattice, sites, species, projectors=True)
    for j, group in groupby(pairs, key=lambda pair: pair[1]):
        coupling = np.asarray(pos.info[species[j]].coupling)
        b = np.zeros((nk, nao, len(coupling)), complex)
        x = np.zeros((nk, 3, nao, len(coupling)), complex)
        for i, _, shifts, overlap, moment in group:
            phase = np.exp(2j*np.pi*(kpoints @ shifts.T))
            # Translate each projector image to a common origin BEFORE the Bloch sum.
            centre = sites[j] + shifts @ lattice
            moment -= centre[:, :, None, None]*overlap[:, None]
            b[:, slices[i]] = np.einsum("kr,rij->kij", phase, overlap)
            x[:, :, slices[i]] = np.einsum("kr,raij->kaij", phase, moment)
        term = (b @ coupling)[:, None] @ _adjoint(x)
        v += .5j*(term - _adjoint(term))  # D is in Ry.
    return v


def full_velocity(h, s, dh, ds, r, *, hermitian=True):
    """Projected i[H,r] in a nonorthogonal basis, including k derivatives.

    h (Ry), s have shape (...,nao,nao). Their Cartesian k derivatives and
    the cell-zero position sum r have shape (...,3,nao,nao). Set hermitian=False
    to retain the raw one-sided nearest-image convention of ABACUS.
    """
    sh = np.linalg.solve(s, h)[..., None, :, :]
    v = .5*(dh + _adjoint(sh) @ (1j*r - ds) - 1j*r @ sh)
    # At an even BvK boundary, (i,j,R) and (j,i,-R) can be mapped to the
    # same nearest image. Average the two orientations in the velocity.
    return .5*(v + _adjoint(v)) if hermitian else v


def _phases(lattice, kpoints, shifts):
    phase = np.exp(2j*np.pi*(kpoints @ shifts.T))
    return phase, 1j*phase[:, None, :]*(shifts @ lattice).T


def _fold(values, phase, derivative):
    return (np.einsum("kr,rij->kij", phase, values),
            np.einsum("kar,rij->kaij", derivative, values))


def fold_with_derivatives(blocks, lattice, kpoints, offsets):
    """Fold sparse (i,j,R) blocks into M(k) and dM/dk in the cell-phase convention."""
    slices = _atom_slices(offsets)
    nk, nao = len(kpoints), offsets[-1]
    matrix = np.zeros((nk, nao, nao), complex)
    derivative = np.zeros((nk, 3, nao, nao), complex)
    phases = {}
    for (i, j, shift), block in blocks.items():
        if shift not in phases:
            phases[shift] = _phases(lattice, kpoints, np.array([shift]))
        phase, grad = phases[shift]
        matrix[:, slices[i], slices[j]] += phase[:, :, None]*block
        derivative[:, :, slices[i], slices[j]] += grad[..., None]*block
    return matrix, derivative


def core_matrices(tables, lattice, sites, species, kpoints):
    """T+Vnl, S and their Cartesian k derivatives. Only the Bloch phases depend on k."""
    channels = [tables.orbitals[it] for it in species]
    slices = _atom_slices(np.cumsum([0, *map(len, channels)]))
    nk, nao = len(kpoints), slices[-1].stop
    s = np.empty((nk, nao, nao), complex)
    ds = np.empty((nk, 3, nao, nao), complex)
    h, dh = np.zeros_like(s), np.zeros_like(ds)
    for j, jt in enumerate(species):
        ket = tables.projector_channels[jt]
        b = np.zeros((nk, nao, len(ket)), complex)
        db = np.zeros((nk, 3, nao, len(ket)), complex)
        for i, it in enumerate(species):
            u, w = slices[i], slices[j]
            delta = sites[j] - sites[i]
            reach = tables.basis.rcut_max(it)
            shifts, dr = _images(lattice, delta, reach + tables.basis.rcut_max(jt))
            phase = _phases(lattice, kpoints, shifts)
            overlap, _ = tables.s.calculate_batch(channels[i], channels[j], dr)
            s[:, u, w], ds[:, :, u, w] = _fold(overlap, *phase)
            kinetic, _ = tables.t.calculate_batch(channels[i], channels[j], dr)
            t, dt = _fold(kinetic, *phase)
            h[:, u, w] += t
            dh[:, :, u, w] += dt
            if len(ket):
                shifts, dr = _images(lattice, delta, reach + tables.beta.rcut_max(jt))
                values, _ = tables.b.calculate_batch(channels[i], ket, dr)
                b[:, u], db[:, :, u] = _fold(values, *_phases(lattice, kpoints, shifts))
        if len(ket):
            bd = b @ np.asarray(tables.info[jt].coupling)
            term = bd[:, None] @ _adjoint(db)
            # Keep nonlocal contributions to all AO pairs, including disjoint AOs.
            h += bd @ _adjoint(b)
            dh += term + _adjoint(term)
    return h, s, dh, ds


def position_matrices(tables, lattice, sites, species, kpoints):
    """Bloch sum of <mu,0|r|nu,R>. Keep the cell-origin term even at finite k."""
    slices = _atom_slices(np.cumsum([0]+[len(tables.orbitals[it]) for it in species]))
    r = np.zeros((len(kpoints), 3, slices[-1].stop, slices[-1].stop), complex)
    for i, j, shifts, _, moment in tables.position.pairs(lattice, sites, species):
        phase = np.exp(2j*np.pi*(kpoints @ shifts.T))
        r[:, :, slices[i], slices[j]] = np.einsum("kr,raij->kaij", phase, moment)
    return r
