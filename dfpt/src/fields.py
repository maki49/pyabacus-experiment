"""Primitive-cell AO samples and Fourier fields for a scalar perturbation at q."""
import numpy as np
from pyabacus.ModuleGint._local_ionic import _species_shells

from ao.grid import bloch_tiles, density_pair, project_field as project, sample_bloch
from bloch import FourierGrid as BlochGrid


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
