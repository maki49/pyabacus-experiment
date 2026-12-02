"""Primitive-cell AO samples and Fourier fields for a scalar perturbation at q."""
import numpy as np
from pyabacus.ModuleGint import GridIntegrator
from pyabacus.ModuleGint._local_ionic import _species_shells


class FourierGrid:
    def __init__(self, mesh, lattice, cutoff, q):
        self.mesh = tuple(mesh)
        axes = [np.rint(np.fft.fftfreq(n)*n) for n in mesh]
        miller = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
        recip = 2*np.pi*np.linalg.inv(lattice).T
        self.g = (miller + q) @ recip
        self.g2 = np.einsum("...i,...i->...", self.g, self.g)
        self.keep = self.g2 <= cutoff
        # A retained mode on the edge can alias its conjugate onto a different G.
        # Enumerate the two omitted faces bordering each axis (also for skew cells).
        for a in range(3):
            bounds = [np.arange(x.min()-1, x.max()+2) for x in axes]
            bounds[a] = [axes[a].min()-1, axes[a].max()+1]
            face = (np.stack(np.meshgrid(*bounds, indexing="ij"), axis=-1) + q) @ recip
            if np.any(np.sum(face**2, axis=-1) <= cutoff):
                raise ValueError("Enlarge the SCF charge mesh to resolve the shifted |G+q| cutoff")
        self.kernel = np.zeros(self.mesh)
        nonzero = self.keep & (self.g2 > 1e-20)
        self.kernel[nonzero] = 8*np.pi/self.g2[nonzero]
        frac = np.stack(np.meshgrid(*(np.arange(n)/n for n in mesh), indexing="ij"), axis=-1)
        self.phase = np.exp(2j*np.pi*(frac @ q))

    def hartree(self, density):
        periodic = density.reshape(self.mesh) * self.phase.conj()
        return (self.phase * np.fft.ifftn(self.kernel * np.fft.fftn(periodic))).ravel()

    def ionic_shells(self, files, volume, rcut):
        shells, index = np.unique(self.g2[self.keep], return_inverse=True)
        return [_species_shells(path, shells, volume, rcut)[index] for path in files]

    def ionic_derivative(self, shell, position, axis):
        g = self.g[self.keep]
        spectrum = np.zeros(self.mesh, complex)
        spectrum[self.keep] = -1j*g[:, axis] * shell * np.exp(-1j*(g @ position))
        return (self.phase * np.fft.ifftn(spectrum) * spectrum.size).ravel()


def sample_bloch(lattice, sites, species, basis, mesh, kpoints):
    grid = GridIntegrator(lattice, sites, species, basis, mesh)
    chi = np.zeros((len(kpoints), np.prod(mesh), grid.nao), complex)
    grad = np.zeros((len(kpoints), 3, np.prod(mesh), grid.nao), complex)
    for tile in grid.tiles(512, gradients=True):
        for image in tile.images:
            phase = np.exp(2j*np.pi*(kpoints @ image.translation))
            chi[:, tile.points, image.orbitals] += phase[:, None, None] * image.values
            grad[:, :, tile.points, image.orbitals] += phase[:, None, None, None] * image.gradients
    return chi, grad, grid.grid_weight


def project(bra, field, ket, weight):
    return weight * (bra.conj().T @ (field[:, None] * ket))


def density_pair(left, dm, right):
    return np.einsum("pi,pi->p", left @ dm, right.conj())
