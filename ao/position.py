"""Position integrals with the reference bra in cell zero, in Bohr."""
from functools import cached_property, lru_cache

import numpy as np

from .two_center import _images, _table


@lru_cache(maxsize=None)
def _direction_cosines(l, target):
    """Real Gaunt coefficients <lm|r_axis/r|target,m'> in ABACUS magnetic order.

    The azimuthal sum and Gauss–Legendre rule integrate these finite angular
    products exactly. This small transform is independent of the radial functions.
    """
    from scipy.special import sph_harm_y

    degree = l + target + 1
    z, weights = np.polynomial.legendre.leggauss(degree//2 + 1)
    phi = np.arange(degree+1) * (2*np.pi/(degree+1))
    theta, phi = np.meshgrid(np.arccos(z), phi, indexing="ij")
    unit = np.array([np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi), np.cos(theta)])

    def harmonics(order):
        values = [sph_harm_y(order, 0, theta, phi).real]
        for m in range(1, order+1):
            y = np.sqrt(2)*sph_harm_y(order, m, theta, phi)
            values.extend((y.real, y.imag))
        return np.array(values)

    return (2*np.pi/(degree+1))*np.einsum("aij,mij,nij,i->amn", unit, harmonics(l),
                                         harmonics(target), weights)


def _weighted_bra(basis, channels, mesh):
    """Make ordinary two-center overlap channels for (r-tau)_axis times each AO."""
    from pyabacus.ModuleBase import SphericalBesselTransformer
    from pyabacus.ModuleNAO import RadialCollection

    radial_data, transforms = [], []
    for it, orbitals in enumerate(channels):
        # Each l shell couples only to l-1 and l+1. Keep the native (l,zeta,m) order.
        shells = []
        for start, (_, l, zeta, m) in enumerate(orbitals):
            if m == 0:
                for target in (l-1, l+1):
                    if target >= 0:
                        shells.append((target, start, l, zeta))
        width = sum(2*target+1 for target, *_ in shells)
        transform = np.zeros((3, len(orbitals), width))
        radials = []
        r = basis(it, *orbitals[0, 1:3]).rgrid
        # UPF-style radial input requires an odd number of samples.
        pad = 1 - len(r)%2
        col = 0
        for target, start, l, zeta in sorted(shells):
            radial = basis(it, l, zeta)
            # The in-memory radial builder expects r times the supplied function (pr=1).
            radials.append((target, np.pad(r**2 * radial.rvalue, (0, pad))))
            transform[:, start:start+2*l+1, col:col+2*target+1] = _direction_cosines(l, target)
            col += 2*target+1
        if pad:
            r = np.append(r, 2*r[-1] - r[-2])
        radial_data.append((basis.symbol(it), r, np.gradient(r), radials))
        transforms.append(transform)
    weighted = RadialCollection()
    weighted._build_projector_radials(radial_data)
    weighted.set_transformer(SphericalBesselTransformer())
    weighted.set_uniform_grid(True, *mesh, "i", True)
    return weighted, transforms


class PositionIntegrals:
    """Tabulate the two bra-centred first moments once per TwoCenter radial mesh."""
    def __init__(self, tables):
        self.tables = tables
        self.weighted, self.transform = _weighted_bra(tables.basis, tables.orbitals, tables._mesh)
        self.channels = [self.weighted.orbital_indices(it) for it in range(self.weighted.ntype)]

    @cached_property
    def orbital(self):
        return _table(self.weighted, self.tables.basis, "S", self.tables._mesh)

    @cached_property
    def projector(self):
        return _table(self.weighted, self.tables.beta, "S", self.tables._mesh)

    def pairs(self, lattice, sites, species, *, projectors=False):
        """Yield i, j, image shifts, overlaps and Cartesian moments, batched over ket images."""
        t = self.tables
        overlap = t.b if projectors else t.s
        moment = self.projector if projectors else self.orbital
        ket_basis = t.beta if projectors else t.basis
        kets = t.projector_channels if projectors else t.orbitals
        sites = np.asarray(sites)
        for j, jt in enumerate(species):
            ket = kets[jt]
            if not len(ket):
                continue
            for i, it in enumerate(species):
                reach = t.basis.rcut_max(it) + ket_basis.rcut_max(jt)
                shifts, dr = _images(lattice, sites[j] - sites[i], reach)
                if not len(shifts):
                    continue
                s, _ = overlap.calculate_batch(t.orbitals[it], ket, dr)
                local, _ = moment.calculate_batch(self.channels[it], ket, dr)
                # Translate the origin from the bra centre back to the cell origin.
                x = self.transform[it] @ local[:, None] + sites[i, :, None, None]*s[:, None]
                yield i, j, shifts, s, x


def position_blocks(tables, lattice, sites, species, *, projectors=False):
    """Return (i,j,R) -> <phi_i,0|r|ket_j,R>, shape (3,ni,nj), for AOs or UPF projectors."""
    result = {}
    for i, j, shifts, _, x in tables.position.pairs(lattice, sites, species, projectors=projectors):
        for shift, block in zip(shifts, x):
            result[i, j, tuple(shift)] = block
    return result
