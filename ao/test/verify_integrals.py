"""Check one-sided derivatives, oriented density blocks and forces with native H and Si orbitals."""
import argparse
from pathlib import Path

import numpy as np
from pyabacus.ModuleGint import GridIntegrator, LocalIonicPotential

from abacus_io import load_orbitals
from ao.grid import density, dvlocal, fvl, gamma_local_derivatives, pack_density, project_field, sample_bloch, vlocal
from ao.two_center import BlochIntegrals, TwoCenter, nonlocal_matrices, overlap_matrices, two_center_derivatives
from ao.velocity import core_matrices, semilocal_velocity


def check(pp_orb):
    orbitals = [pp_orb/"H_gga_6au_60Ry_1s.orb", pp_orb/"Si_dojo_6au_sz.orb"]
    upf = [str(pp_orb/name) for name in ("H_ONCV_PBE2PZ-1.0.upf", "Si_ONCV_PBE-1.0.upf")]
    lattice = np.array([[8., 0., 0.], [.6, 8.4, 0.], [.2, -.3, 8.8]])
    sites = np.array([[1.33, 1.71, 2.11], [3.44, 2.64, 3.28]])
    species = [1, 0]
    kpoints = np.array([[0., 0., 0.], [.25, .125, 0.], [-.25, -.125, 0.]])
    mesh = (32, 30, 28)
    basis = load_orbitals(orbitals)
    tables = TwoCenter(load_orbitals(orbitals), upf)
    ints = BlochIntegrals(tables, lattice, sites, species, kpoints)
    grid = GridIntegrator(lattice, sites, species, basis, mesh)
    chi, grad, weight = sample_bloch(lattice, sites, species, basis, mesh, kpoints)
    def compare(label, value, reference, atol):
        np.testing.assert_allclose(value, reference, atol=atol, rtol=0, err_msg=label)
        print(f"{label:40s} {np.max(np.abs(value-reference)):.3e}")

    s, right = overlap_matrices(load_orbitals(orbitals), lattice, sites, species, kpoints,
                                ket_center_derivative=True)
    compare("independent S table", s, ints.s, 3e-10)
    vnl = nonlocal_matrices(tables, lattice, sites, species, kpoints)
    compare("streamed and cached Vnl(k)", vnl, np.stack([ints.nonlocal_matrix(k) for k in range(3)]), 1e-12)
    compare("Hermitian Vnl(k)", vnl, vnl.conj().swapaxes(-1, -2), 1e-12)

    h, metric, dhdk, dsdk = core_matrices(tables, lattice, sites, species, kpoints)
    compare("core S(k)", metric, s, 1e-12)
    compare("core T+Vnl(k)", h, ints.t+vnl, 1e-12)
    dk = 1e-6
    for a in range(3):
        delta = dk*lattice[:, a]/(2*np.pi)
        hp, sp, *_ = core_matrices(tables, lattice, sites, species, kpoints+delta)
        hm, sm, *_ = core_matrices(tables, lattice, sites, species, kpoints-delta)
        compare(f"dS/dk_{a} vs Cartesian difference", dsdk[:, a], (sp-sm)/(2*dk), 1e-8)
        compare(f"d(T+Vnl)/dk_{a} vs Cartesian difference", dhdk[:, a], (hp-hm)/(2*dk), 1e-8)
    vel = semilocal_velocity(tables, lattice, sites, species, kpoints)
    compare("Hermitian semilocal velocity", vel, vel.conj().swapaxes(-1, -2), 1e-11)
    compare("shifted projector origins", vel,
            semilocal_velocity(tables, lattice, sites+lattice[1], species, kpoints), 1e-11)

    atom, axis, step = 1, 0, 1e-4
    shift = np.zeros_like(sites)
    shift[atom, axis] = step
    plus, minus = [BlochIntegrals(tables, lattice, sites+sign*shift, species, kpoints) for sign in (1, -1)]
    u, v = ints.slices
    compare("ket-centre dS vs displacement", right[:, axis, u, v],
            (plus.s[:, u, v]-minus.s[:, u, v])/(2*step), 5e-8)
    for k in range(len(kpoints)):
        _, dcore, _ = ints.derivative(k, k, atom, axis)
        compare(f"d(T+Vnl) at k index {k}", dcore, (plus.t[k]+plus.nonlocal_matrix(k)
                - minus.t[k]-minus.nonlocal_matrix(k))/(2*step), 1e-7)

    rows, cols = np.array([4, 1, 3]), np.array([2, 4])
    block = np.ix_(rows, cols)
    sub_s, ds, dt, dkb, _ = two_center_derivatives(load_orbitals(orbitals), upf, lattice, sites, species,
                                                   grid.block_layout, rows, cols)
    compare("rectangular Gamma S block", sub_s, s[0][block], 3e-10)
    for i in range(len(sites)):
        for a in range(3):
            ds_ref, core, _ = ints.derivative(0, 0, i, a)
            np.testing.assert_allclose(ds[i, a], ds_ref[block], atol=1e-12)
            np.testing.assert_allclose(dt[i, a]+dkb[i, a], core[block], atol=1e-12)

    x = np.arange(mesh[0])[:, None, None]/mesh[0]
    field = np.broadcast_to(.8 + np.sin(2*np.pi*x), mesh)
    compare("Gamma matrix vs sampled field", vlocal(grid, field), project_field(chi[0], field, chi[0], weight), 1e-10)
    spatial = dvlocal(grid, field)
    compare("dvlocal vs sampled ket gradient", spatial,
            np.stack([project_field(chi[0], field, g, weight) for g in grad[0]]), 1e-8)
    rng = np.random.default_rng(37)
    dm = rng.normal(size=s[0].shape)  # Deliberately directed
    forces = np.array([2*np.einsum("ij,aij->a", dm[:, sl], spatial[:, :, sl]) for sl in ints.slices])
    compare("directed fvl vs 2 x ket contraction", fvl(grid, field, dm), forces, 1e-12)

    c = rng.normal(size=(len(kpoints), grid.nao)) + 1j*rng.normal(size=(len(kpoints), grid.nao))
    weights = np.array([.5, .25, .25])
    p = weights[:, None, None]*c[:, :, None]*c.conj()[:, None, :]
    packed = pack_density(grid, p, ints.offsets, kpoints=kpoints)
    rho = density(grid, packed, packed=True, symmetric=True)
    compare("multi-k packed rho vs sum_k |psi|^2", rho.ravel(),
            weights @ abs(np.einsum("kpi,ki->kp", chi, c))**2, 1e-10)

    def ionic(positions):
        return LocalIonicPotential(lattice, positions, species, mesh, upf, 40.)
    dh = next(matrix for i, a, matrix in gamma_local_derivatives(grid, ionic(sites), np.diff(ints.offsets))
              if (i, a) == (atom, axis))
    def ionic_matrix(positions):
        moved = GridIntegrator(lattice, positions, species, basis, mesh)
        return vlocal(moved, ionic(positions).field)
    compare("dH_ion,loc vs displaced field and AOs", dh,
            (ionic_matrix(sites+shift)-ionic_matrix(sites-shift))/(2*step), 2e-7)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pp_orb", type=Path, help="ABACUS tests/PP_ORB")
    check(parser.parse_args().pp_orb)
