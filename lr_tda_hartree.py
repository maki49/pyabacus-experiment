"""Replay the closed-shell Gamma water TDA example using pyabacus, NumPy FFTs and SciPy."""

import argparse
import ctypes as ct
from ctypes.util import find_library
from pathlib import Path
import re

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh
from pyabacus.ModuleNAO import RadialCollection
from pyabacus.io.stru import read_stru

from lr.domain import GridDomain, collective_roots
from lr.parallel import get_comm, lowest_roots_mpi, root_call


def read_input(path):
    fields = [line.partition("#")[0].split() for line in path.read_text().splitlines()]
    return {row[0].lower(): row[1] for row in fields if len(row) >= 2}


def read_gamma_wavefunctions(path):
    lines = path.read_text().splitlines()
    nbands = int(next(row.split()[0] for row in lines if "(number of bands)" in row))
    nao = int(next(row.split()[0] for row in lines if "(number of orbitals)" in row))
    energies = np.array([float(row.split()[0]) for row in lines if "(Ry)" in row])
    occupations = np.array([float(row.split()[0]) for row in lines if "(Occupations)" in row])
    coefficients = np.array([float(x) for row in lines if "#" not in row and "(" not in row for x in row.split()])
    if energies.size != nbands or occupations.size != nbands:
        raise ValueError(f"Incomplete band energies or occupations in {path}")
    return coefficients.reshape(nbands, nao).T, energies, occupations


def lda_kernel(density, libxc_path):
    """Unpolarized Slater exchange and Perdew-Zunger correlation, in Hartree units."""
    library = libxc_path or find_library("xc")
    if not library:
        raise ValueError("Supply --libxc pointing to the libxc used by ABACUS")
    xc = ct.CDLL(str(library))
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    xc.xc_func_alloc.restype = ct.c_void_p
    xc.xc_func_init.argtypes = (ct.c_void_p, ct.c_int, ct.c_int)
    xc.xc_lda_fxc.argtypes = (ct.c_void_p, ct.c_size_t, array, array)
    xc.xc_func_end.argtypes = (ct.c_void_p,)
    xc.xc_func_free.argtypes = (ct.c_void_p,)
    kernel = np.zeros_like(density)
    for identifier in (1, 9):  # XC_LDA_X, XC_LDA_C_PZ
        functional = xc.xc_func_alloc()
        if not functional:
            raise MemoryError("Libxc functional allocation failed")
        try:
            if xc.xc_func_init(functional, identifier, 1) != 0:
                raise ValueError(f"Libxc could not initialize functional {identifier}")
            try:
                component = np.empty_like(density)
                xc.xc_lda_fxc(functional, density.size, density, component)
                kernel += component
            finally:
                xc.xc_func_end(functional)
        finally:
            xc.xc_func_free(functional)
    return kernel


def run(repo, work, libxc_path, *, comm=None, distributed=False):
    comm = get_comm(comm)
    suffix = read_input(work / "INPUT").get("suffix", "ABACUS")
    output = work / f"OUT.{suffix}"
    inp = read_input(output / "INPUT.info")
    kernel = inp["xc_kernel"].lower()
    if (kernel not in ("rpa", "lda") or inp["gamma_only"] != "1" or inp["nspin"] != "1"
            or inp["lr_target_spin"] != "singlet" or int(inp["nocc"]) != -1):
        raise ValueError("Use the real Gamma water singlet example with xc_kernel rpa or lda and the full occupied window")
    structure = read_stru(work / "STRU")
    unit = structure["lat"]["const"]
    lattice = np.array(structure["lat"]["vec"]) * unit
    sites = np.array([atom["coord"] for element in structure["species"] for atom in element["atom"]])
    if structure["coord_type"] != "Cartesian":
        raise ValueError("This example expects ABACUS Cartesian coordinates in units of LATTICE_CONSTANT")
    species = [i for i, element in enumerate(structure["species"]) for _ in element["atom"]]
    orbitals = [str(repo / "tests/PP_ORB" / el["orb_file"]) for el in structure["species"]]
    basis = RadialCollection()
    basis.build(len(orbitals), orbitals, "o")
    log = (output / "running_scf.log").read_text()
    match = re.search(r"FFT grid for charge/potential\s*=\s*\[\s*(\d+),\s*(\d+),\s*(\d+)", log)
    if not match:
        raise ValueError("Missing charge-density grid in the ABACUS running log")
    mesh = tuple(map(int, match.groups()))
    domain = GridDomain(mesh, comm if distributed else None)
    grid = domain.integrator(lattice, sites * unit, species, basis, block_size=int(inp["nb2d"]) or 8)
    c, eps, occupations = read_gamma_wavefunctions(output / "wf_nao.txt")
    nocc = np.count_nonzero(occupations > 1.)
    nvirt = int(inp["nvirt"])
    np.testing.assert_allclose(occupations[:nocc], 2., atol=1e-8)
    np.testing.assert_allclose(occupations[nocc:], 0., atol=1e-8)
    if c.shape[0] != grid.nao or nvirt <= 0 or nocc + nvirt > c.shape[1]:
        raise ValueError("AO layout or transition window does not match the wavefunctions")
    occ = c[:, :nocc]
    virt = c[:, nocc:nocc + nvirt]
    gaps = eps[None, nocc:nocc + nvirt] - eps[:nocc, None]

    miller = domain.miller()
    reciprocal = 2 * np.pi * np.linalg.inv(lattice).T
    g2 = np.sum((miller @ reciprocal)**2, axis=-1)
    mask = (g2 > 0.) & (g2 <= float(inp["ecutrho"]))
    coulomb = np.zeros_like(g2)
    coulomb[mask] = 16 * np.pi / g2[mask]  # 4π times 2 for Ry and 2 for singlet
    fxc = None
    if kernel == "lda":
        row, col = domain.ao_axes(grid, occ)
        rho0 = grid.density(2 * row @ col.T)
        ne_grid = grid.grid_weight * domain.sum(rho0.sum())
        if comm.rank == 0:
            print(f"Grid-integrated ground-state density before normalization: {ne_grid:.10f}")
        rho0 *= occupations.sum() / ne_grid
        fxc = lda_kernel(rho0, libxc_path)

    def apply(x):
        amplitude = x.reshape(nocc, nvirt)
        density = domain.orbital_density(grid, occ, amplitude, virt)
        potential = domain.ifftn(coulomb * domain.fftn(density)).real
        if fxc is not None:
            potential += 4 * fxc * density  # spin factor 2 and Hartree to Ry
        return (gaps * amplitude + domain.project(grid, potential, occ, virt)).ravel()

    n = gaps.size
    count = int(inp["lr_nstates"])
    if not 0 < count < n:
        raise ValueError("eigsh requires 0 < lr_nstates < nocc*nvirt")
    if distributed:
        roots, vecs, residuals = collective_roots(comm, apply, n, count, 1e-12)
    elif comm.size == 1:
        operator = LinearOperator((n, n), matvec=apply, dtype=np.float64)
        roots, vecs = eigsh(operator, k=count, which="SA", tol=1e-12, v0=np.arange(1., n + 1))
        residuals = np.linalg.norm(operator @ vecs - vecs * roots, axis=0)
    else:
        roots, vecs, residuals = lowest_roots_mpi(comm, apply, gaps.ravel(), count, 1e-12)

    ng = 1 + domain.sum(mask.sum())

    def verify_roots():
        spectrum = (output / "trans_analysis_singlet_tda.dat").read_text().splitlines()
        header = next(i for i, row in enumerate(spectrum) if "Excitation Energy" in row)
        reference = np.loadtxt(spectrum[header + 2:header + 2 + count], usecols=1, ndmin=1)
        print(f"{kernel.upper()}, {nocc} × {nvirt}, {mesh}, {ng} G-vectors including zero")
        for i, (omega, abacus, residual) in enumerate(zip(roots, reference, residuals), 1):
            print(f"Root {i}: Python {omega:.9f} Ry, ABACUS {abacus:.6f} Ry, residual {residual:.2e} Ry")
        np.testing.assert_allclose(roots, reference, atol=5e-7, rtol=0.)
        np.testing.assert_array_less(residuals, 1e-10)

    root_call(comm, verify_roots)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="ABACUS source tree containing tests/PP_ORB")
    parser.add_argument("work", type=Path, help="water calculation directory containing INPUT, STRU and OUT.<suffix>")
    parser.add_argument("--libxc", type=Path, help="libxc.so used by ABACUS, for xc_kernel lda")
    parser.add_argument("--distributed", action="store_true")
    args = parser.parse_args()
    run(args.repo, args.work, args.libxc, distributed=args.distributed)
