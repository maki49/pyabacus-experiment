"""Harmonic force response and mass-normalized electron–phonon matrix elements."""
from fractions import Fraction
from itertools import product
from math import prod

import numpy as np
from pyabacus.ModuleGint import GridIntegrator, LocalIonicPotential
from scipy.constants import physical_constants

from electrostatics import ion_force
from linalg import hermitian_eigenpairs
from xc import derivatives_lda
from .fields import FourierGrid
from .two_center import BlochIntegrals


class ForceResponse:
    """Differentiate the KS force along the DFPT tangent (R,P,W); no displaced SCF."""
    def __init__(self, wave, max_cells=64):
        self.wave = wave
        self.g = g = wave.g
        if max_cells < 1:
            raise ValueError("Force supercell limit must be positive")
        fractions = [Fraction(x).limit_denominator(max_cells) for x in wave.q]
        self.repeat = np.array([x.denominator for x in fractions])
        if (np.max(abs(wave.q-np.array([float(x) for x in fractions]))) > 2e-8
                or prod(map(int, self.repeat)) > max_cells):
            raise ValueError(f"Force evaluation needs a commensurate diagonal supercell within {max_cells} cells")
        cells = np.array(list(product(*(range(n) for n in self.repeat))))
        self.cells = cells
        self.phase = np.exp(2j*np.pi*(cells @ wave.q))
        self.self_inverse = np.max(abs(2*wave.q-np.rint(2*wave.q))) < 2e-8
        self.sites = (g.sites[None, :, :] + (cells @ g.lattice)[:, None, :]).reshape(-1, 3)
        self.species = g.species * len(cells)
        self.charges = np.tile(g.charges, len(cells))
        self.lattice = self.repeat[:, None]*g.lattice
        self.mesh = tuple(self.repeat*g.mesh)
        self.fft = FourierGrid(self.mesh, self.lattice, g.cutoff, np.zeros(3))
        # At fixed supercell k, Fourier-transform the primitive density matrix onto cell pairs.
        # Weights are embedded in the matrices, including when several supercell k points remain.
        super_k = g.k * self.repeat
        reps, group = [], []
        for point in super_k:
            for i, representative in enumerate(reps):
                diff = point - representative
                if np.max(abs(diff-np.rint(diff))) < 5e-8:
                    break
            else:
                i = len(reps)
                reps.append(point-np.rint(point))
            group.append(i)
        self.super_k = np.array(reps)
        self.groups = np.asarray(group)
        self.bloch = np.exp(2j*np.pi*(g.k @ cells.T))
        self.p = self.fold(g.p, np.arange(len(g.k)))
        self.w = self.fold(g.w, np.arange(len(g.k)))

    def fold(self, blocks, partner):
        g = self.g
        n = len(self.cells)*g.c.shape[1]
        result = np.zeros((len(self.super_k), n, n), complex)
        for k, K in enumerate(partner):
            phase = self.bloch[K, :, None] * self.bloch[k].conj()
            result[self.groups[k]] += g.weights[k]*np.kron(phase, blocks[k])
        return result

    def force(self, sites, p, w):
        g = self.g
        ints = BlochIntegrals(g.tables, self.lattice, sites, self.species, self.super_k)
        grid = GridIntegrator(self.lattice, sites, self.species, g.basis, self.mesh)
        layout = grid.block_layout
        packed = np.empty(sum(n*m for _, _, _, _, n, m in layout))
        for i, j, R, start, n, m in layout:
            phase = np.exp(-2j*np.pi*(self.super_k @ R))
            block = np.einsum("k,kij->ij", phase, p[:, ints.slices[i], ints.slices[j]])
            packed[start:start+n*m] = block.real.ravel()
        rho = grid.cal_gint_rho(packed, symmetric=True)
        ne = g.ne*len(self.cells)
        normalized = rho*(ne/(grid.grid_weight*rho.sum()))
        ions = LocalIonicPotential(self.lattice, sites, self.species, self.mesh, g.upf,
                                   g.cutoff, pseudo_rcut=g.rcut)
        vxc, = derivatives_lda(normalized, g.libxc, order=1, density_cutoff=1e-10)
        v = ions.field + self.fft.hartree(normalized).real.reshape(self.mesh) + 2*vxc
        force = (ion_force(self.lattice, sites, self.charges) + ions.force(normalized)
                 + grid.cal_gint_fvl(v, packed))
        for i in range(len(sites)):
            for a in range(3):
                for k in range(len(self.super_k)):
                    ds, dc, _ = ints.derivative(k, k, i, a)
                    force[i, a] += (np.einsum("ij,ji", ds, w[k]) - np.einsum("ij,ji", dc, p[k])).real
        return force

    def column(self, atom, axis, response, step):
        if not np.isfinite(step) or step <= 0:
            raise ValueError("Force differentiation step must be finite and positive (Bohr)")
        dp = self.fold(response.dp, self.wave.partner)
        dw = self.fold(response.dw, self.wave.partner)
        # For a real cosine distortion, the -q density is the adjoint of the +q density.
        dp = (dp + dp.conj().transpose(0, 2, 1))/2
        dw = (dw + dw.conj().transpose(0, 2, 1))/2
        u = np.zeros((len(self.cells), len(self.g.sites), 3))
        u[:, atom, axis] = self.phase.real
        u = u.reshape(-1, 3)
        plus = self.force(self.sites + step*u, self.p + step*dp, self.w + step*dw)
        minus = self.force(self.sites - step*u, self.p - step*dp, self.w - step*dw)
        df = (plus-minus).reshape(len(self.cells), -1) / (2*step)
        scale = 1 if self.self_inverse else 2
        return -scale * (self.phase.conj() @ df) / len(self.cells)


def phonon_modes(phi, masses, vertices, frequency_floor=1e-6):
    """phi in Ry/Bohr², masses in u, D in Ry/Bohr; omega in Hartree, g in Ry."""
    if not np.isfinite(frequency_floor) or frequency_floor < 0:
        raise ValueError("Frequency floor must be finite and nonnegative (atomic units)")
    masses = np.asarray(masses, dtype=float)
    if masses.ndim != 1 or not np.all(np.isfinite(masses)) or np.any(masses <= 0):
        raise ValueError("Atomic masses must be finite and positive")
    n = 3*len(masses)
    if phi.shape != (n, n) or vertices.ndim != 4 or vertices.shape[0] != n:
        raise ValueError("Expected 3 Cartesian perturbations per atomic mass")
    if not np.allclose(phi, phi.conj().T, atol=1e-12, rtol=0):
        raise ValueError("Mode projection requires Hermitian force constants")
    mass_au = np.repeat(masses, 3) * physical_constants["atomic mass constant"][0] / physical_constants["electron mass"][0]
    inv = 1/np.sqrt(mass_au)
    dynamical = (inv[:, None] * phi * inv) / 2  # Ry to Hartree
    omega2, modes, _ = hermitian_eigenpairs(dynamical, n, method="eigh")
    roundoff = len(omega2)*np.finfo(float).eps*np.max(abs(omega2))
    omega2[abs(omega2) <= roundoff] = 0.
    omega = np.sign(omega2)*np.sqrt(abs(omega2))
    valid = omega > frequency_floor
    coupling = np.full((len(omega), *vertices.shape[1:]), np.nan + 0j)
    displacement = (modes[:, valid] * inv[:, None]) / np.sqrt(2*omega[valid])
    coupling[valid] = np.einsum("iv,ikmn->vkmn", displacement, vertices)
    return dynamical, omega2, omega, modes, valid, coupling
