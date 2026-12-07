"""Primitive-cell AO samples and Fourier fields for a scalar perturbation at q."""
import numpy as np
from pyabacus.ModuleGint import GridIntegrator
from pyabacus.ModuleGint._local_ionic import _species_shells

from bloch import FourierGrid as BlochGrid, bloch_tiles


class FourierGrid(BlochGrid):
    """Bloch fields for local pseudopotentials and their displacement derivatives."""
    def ionic_shells(self, files, volume, rcut):
        shells, index = np.unique(self.g2[self.keep], return_inverse=True)
        return [_species_shells(path, shells, volume, rcut)[index] for path in files]

    def ionic_derivative(self, shell, position, axis):
        g = self.g[self.keep]
        spectrum = np.zeros(self.g2.shape, complex)
        spectrum[self.keep] = -1j*g[:, axis] * shell * np.exp(-1j*(g @ position))
        return (self.field(spectrum)*np.prod(self.mesh)).ravel()


def sample_bloch(lattice, sites, species, basis, mesh, kpoints):
    grid = GridIntegrator(lattice, sites, species, basis, mesh)
    chi = np.empty((len(kpoints), np.prod(mesh), grid.nao), complex)
    grad = np.empty((len(kpoints), 3, np.prod(mesh), grid.nao), complex)
    for points, values, derivatives in bloch_tiles(grid, kpoints, gradients=True):
        chi[:, points] = values
        grad[:, :, points] = derivatives
    return chi, grad, grid.grid_weight


def project(bra, field, ket, weight):
    return weight * (bra.conj().T @ (field[:, None] * ket))


def density_pair(left, dm, right):
    return np.einsum("pi,pi->p", left @ dm, right.conj())
