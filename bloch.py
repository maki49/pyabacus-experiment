"""Shared Bloch phases, k-mesh pairing and primitive-cell Fourier fields for LR and DFPT."""
import argparse
from fractions import Fraction

import numpy as np

from ao.grid import bloch_tiles
from ao.two_center import image_phases, translations


def reduced_coordinate(value):
    try:
        return float(Fraction(value))
    except (ValueError, ZeroDivisionError) as exc:
        raise argparse.ArgumentTypeError("Use a decimal or a fraction such as 1/3") from exc


def k_partners(points, weights, q):
    weights = np.asarray(weights)
    result = []
    for k in points:
        distance = points - k - q
        distance -= np.rint(distance)
        hits = np.flatnonzero(np.max(abs(distance), axis=1) < 3e-8)
        if len(hits) != 1:
            raise ValueError(f"The k mesh must contain exactly one partner for k+q={k+q}")
        result.append(hits[0])
    result = np.asarray(result)
    if len(set(result)) != len(points) or not np.allclose(weights, weights[result], atol=1e-10, rtol=0):
        raise ValueError("Translation by q must permute equally weighted k points")
    return result


class FourierGrid:
    def __init__(self, mesh, lattice, cutoff, q, *, domain=None):
        self.mesh = tuple(mesh)
        axes = [np.rint(np.fft.fftfreq(n)*n) for n in mesh]
        whole = (slice(None),)*3
        rs = whole if domain is None else domain.real_slice
        gs = whole if domain is None else domain.reciprocal_slice
        self.domain = domain
        miller = np.stack(np.meshgrid(*(x[s] for x, s in zip(axes, gs)), indexing="ij"), axis=-1)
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
        self.kernel = np.zeros_like(self.g2)
        nonzero = self.keep & (self.g2 > 1e-20)
        self.kernel[nonzero] = 8*np.pi/self.g2[nonzero]
        frac = np.stack(np.meshgrid(*(np.arange(n)[s]/n for n, s in zip(mesh, rs)), indexing="ij"), axis=-1)
        self.phase = np.exp(2j*np.pi*(frac @ q))

    def spectrum(self, field):
        """Remove the Bloch phase and transform a scalar or Cartesian vector field."""
        phase = self.phase if field.ndim == 3 else self.phase[..., None]
        periodic = field * phase.conj()
        if self.domain is not None:
            return self.domain.fftn(periodic)
        return np.fft.fftn(periodic, axes=(0, 1, 2))

    def field(self, spectrum):
        phase = self.phase if spectrum.ndim == 3 else self.phase[..., None]
        if self.domain is not None:
            return phase*self.domain.ifftn(spectrum)
        return phase*np.fft.ifftn(spectrum, axes=(0, 1, 2))

    def hartree(self, density):
        return self.field(self.kernel*self.spectrum(density.reshape(self.phase.shape))).ravel()
