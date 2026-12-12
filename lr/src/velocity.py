"""Reconstruct AO and KS velocities from scalar ABACUS LCAO orbitals."""
import argparse
from pathlib import Path

import numpy as np
from pyabacus.ModuleGint import LocalIonicPotential

from abacus_io import load_orbitals, require_core_free_pseudo
from ao import (TwoCenter, core_matrices, density, fold_with_derivatives, full_velocity,
                pack_density, position_matrices, semilocal_velocity)
from bloch import FourierGrid
from lr.periodic_exchange import ground_exchange_blocks
from lr.periodic_orbitals import ScalarOrbitals
from xc import derivatives_lda, gga_potential, hse_coefficients, pbe_coefficients


def _exchange(g):
    """Kernel and fraction as resolved by the SCF."""
    fock = float(g.input.get("exx_fock_alpha", 0.))
    erfc = float(g.input.get("exx_erfc_alpha", 0.))
    if g.functional in ("hf", "pbe0", "hse", "hse06") and not (fock or erfc):
        key = "exx_erfc_alpha" if g.functional.startswith("hse") else "exx_fock_alpha"
        if key not in g.input:
            raise ValueError(f"Missing resolved {key} for {g.functional} in INPUT.info")
    if fock and erfc:
        raise ValueError("Simultaneous full and screened exchange is unsupported")
    return ("hse", erfc) if erfc else ("hf", fock)


def _vxc(g, fft, rho, alpha, libxc):
    """Ground-state XC potential in Ry on this rank's FFT grid."""
    if g.functional == "hf":
        return 0.
    for path in g.upf:
        require_core_free_pseudo(path)
    if g.functional == "lda":
        return 2*derivatives_lda(rho, libxc, order=1, density_cutoff=1e-10)[0]
    ig = 1j*fft.g*fft.keep[..., None]
    grad = fft.field(ig*fft.spectrum(rho)[..., None]).real
    sigma = np.sum(grad**2, axis=-1)
    if g.functional in ("hse", "hse06"):
        coeff = hse_coefficients(rho, sigma, alpha, float(g.input["exx_erfc_omega"]), libxc, 1, 1e-10)
    elif g.functional in ("pbe", "pbe0"):
        coeff = pbe_coefficients(rho, sigma, libxc, 1, 1e-10, alpha=alpha)
    else:
        raise ValueError(f"Cannot reconstruct the local XC potential for {g.functional}")
    def divergence(flux):
        return fft.field(np.sum(ig*fft.spectrum(flux), axis=-1)).real
    return 2*gga_potential(rho, grad, sigma, coeff, divergence)


def _local_blocks(g, offsets, alpha, libxc):
    grid = g.grid_integrator()
    dm = g.weights[:, None, None]*g.density_matrices()
    packed = pack_density(grid, dm, offsets, kpoints=g.k)
    rho = density(grid, packed, symmetric=True, packed=True)
    nelec = g.weights @ g.occupations.sum(axis=1)
    rho *= nelec/(grid.grid_weight*g.domain.sum(rho.sum()))
    ionic = LocalIonicPotential(g.lattice, g.sites, g.species, g.mesh, g.upf, g.cutoff,
                                pseudo_rcut=float(g.input["pseudo_rcut"]), fft=g.domain)
    fft = FourierGrid(g.mesh, g.lattice, g.cutoff, np.zeros(3), domain=g.domain)
    field = ionic.field + fft.hartree(rho).real.reshape(rho.shape) + _vxc(g, fft, rho, alpha, libxc)
    return grid.local_blocks(field)


def hamiltonian(g, tables, *, libxc=None):
    """Rebuild H (Ry), S, dH/dk and dS/dk without reading real-space SCF matrices."""
    h, s, dh, ds = core_matrices(tables, g.lattice, g.sites, g.species, g.k)
    kernel, alpha = _exchange(g)
    offsets = np.cumsum([0, *map(len, g.channels)])
    blocks = _local_blocks(g, offsets, alpha, libxc)
    if alpha:
        for key, block in ground_exchange_blocks(g, kernel).items():
            blocks[key] = blocks.get(key, 0.) + alpha*block
    local, derivative = fold_with_derivatives(blocks, g.lattice, g.k, offsets)
    h += g.domain.sum(local)
    dh += g.domain.sum(derivative)
    return h, s, dh, ds


def ao_velocity(g, method="auto", *, libxc=None):
    """Choose the explicit momentum + KB commutator unless EXX requires full H."""
    if method == "auto":
        method = "full" if _exchange(g)[1] else "semilocal"
    if method not in ("semilocal", "full"):
        raise ValueError("Select auto, semilocal or full velocity")
    inp = g.input
    tables = TwoCenter(load_orbitals(g.orbital_files), g.upf if method == "full" else None)
    pos = TwoCenter.for_position(load_orbitals(g.orbital_files), g.upf if method == "semilocal" else None,
                                 lcao_ecut=float(inp["lcao_ecut"]), lcao_dk=float(inp["lcao_dk"]),
                                 lcao_dr=float(inp["lcao_dr"]))
    args = g.lattice, g.sites, g.species, g.k
    if method == "semilocal":
        return semilocal_velocity(tables, *args, position_tables=pos)
    return full_velocity(*hamiltonian(g, tables, libxc=libxc), position_matrices(pos, *args))


def ks_velocity(g, method="auto", *, libxc=None):
    """All saved KS bands, shape (nk,3,nbands,nbands), in Hartree Bohr."""
    v = ao_velocity(g, method, libxc=libxc)
    c = g.c[:, None]
    return c.conj().swapaxes(-1, -2) @ v @ c


def write_velocity(path, velocity, nao):
    """Write the scalar LibRPA velocity_matrix.txt convention in eV Angstrom."""
    nk, _, nbands, _ = velocity.shape
    with Path(path).open("w") as stream:
        stream.write(f"{nk}\n1\n{nbands}\n{nao}\n")
        for ik, components in enumerate(velocity, 1):
            for axis, matrix in enumerate(components, 1):
                stream.write(f"  {axis}  {ik}  1\n")
                for value in matrix.ravel(order="F")*(27.211396*.5291770):
                    stream.write(f"{value.real:26.16f}{value.imag:26.16f}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--method", choices=("auto", "semilocal", "full"), default="auto")
    parser.add_argument("--libxc")
    parser.add_argument("--output", type=Path, default=Path("velocity_matrix.txt"))
    args = parser.parse_args()
    ground = ScalarOrbitals(args.case)
    result = ks_velocity(ground, args.method, libxc=args.libxc)
    if ground.comm.rank == 0:
        write_velocity(args.output, result, ground.c.shape[1])
