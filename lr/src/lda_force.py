"""Analytic singlet TDA excitation forces for a closed-shell Gamma LDA calculation."""

import argparse
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
from pyabacus.ModuleGint import LocalIonicPotential

from abacus_io import (cell_geometry, load_orbitals, read_charge_mesh,
                       read_gamma_wavefunctions, read_input, read_stru, read_upf_header)
from ao import density as ao_density, fvl, two_center_derivatives
from electrostatics import ion_force
from xc import derivatives_lda

from lr.domain import GridDomain, grid_derivatives
from lr.solvers import casida_roots, solve_z
from lr.parallel import get_comm, map_tasks, root_call

# Use the output units of the source calculation (source_base/constants.h).
RY_EV = 13.605698
BOHR_ANG = 0.5291770


@dataclass
class ForceResult:
    energies: np.ndarray
    excitation_terms: dict
    ground_force: np.ndarray
    z_residuals: np.ndarray

    @property
    def excitation_force(self):
        return sum(self.excitation_terms.values())

    @property
    def total_force(self):
        return self.ground_force + self.excitation_force


def load_case(repo, work, check_two_center=False, *, comm=None, distributed=False):
    comm = get_comm(comm)
    inp = read_input(work / 'INPUT')
    out = work / ('OUT.' + inp.get('suffix', 'ABACUS'))
    fields = read_input(out / 'INPUT.info')
    if (fields['gamma_only'], fields['nspin'], fields['lr_target_spin'], fields['xc_kernel'],
            fields['dft_functional'].lower()) != ('1', '1', 'singlet', 'lda', 'lda'):
        raise ValueError('Expected a Gamma closed-shell singlet with KS and response Slater/PZ LDA')
    if fields['bse_tda'] != 'tda':
        raise ValueError('A TDA ground-state fixture is required')
    stru = read_stru(work / 'STRU')
    if stru['coord_type'] != 'Cartesian':
        raise ValueError('This driver expects Cartesian positions in units of LATTICE_CONSTANT')
    orbital_dir = work / inp['orbital_dir'] if 'orbital_dir' in inp else repo / 'tests/PP_ORB'
    pp_dir = work / inp['pseudo_dir'] if 'pseudo_dir' in inp else repo / 'tests/PP_ORB'
    orbitals = [str(orbital_dir / el['orb_file']) for el in stru['species']]
    valence = []
    for el in stru['species']:
        head = read_upf_header(pp_dir / el['pp_file'])
        if head.get('core_correction', '').upper() != 'F' or head.get('pseudo_type') != 'NC':
            raise ValueError('This driver requires norm-conserving UPF2 potentials without NLCC')
        valence.append(float(head['z_valence']))
    basis = load_orbitals(orbitals)
    lattice, sites, species = cell_geometry(stru)
    mesh = read_charge_mesh((out / 'running_scf.log').read_text())
    domain = GridDomain(mesh, comm if distributed else None)
    grid = domain.integrator(lattice, sites, species, basis, block_size=int(fields["nb2d"]) or 8)
    c, eps, occ = read_gamma_wavefunctions(out / 'wf_nao.txt')
    nocc = np.count_nonzero(occ > 1.)
    if (c.shape != (grid.nao, grid.nao) or not 0 < int(fields['nvirt']) <= grid.nao - nocc
            or int(fields['nocc']) not in (-1, nocc)):
        raise ValueError('Save all MOs with nbands=nao, use all occupied states, and select 0 < nvirt <= nao-nocc')
    np.testing.assert_allclose(occ[:nocc], 2., rtol=0., atol=1e-9)
    np.testing.assert_allclose(occ[nocc:], 0., rtol=0., atol=1e-9)
    projectors = [str(pp_dir / el['pp_file']) for el in stru['species']]
    s, ds, dt, dvnl, offsets = grid_derivatives(
        comm, distributed, grid, basis, projectors, lattice, sites, species)
    cr, cc = domain.ao_axes(grid, c)
    np.testing.assert_allclose(domain.sum(cr.T @ s @ cc), np.eye(grid.nao), atol=2e-7, rtol=0.)
    dcore = dt + dvnl
    if int(fields.get('nbspline', -1)) > 0:
        raise ValueError('LocalIonicPotential requires exact structure factors (nbspline=-1)')
    ionic = LocalIonicPotential(lattice, sites, species, mesh, projectors, float(fields['ecutrho']),
                                pseudo_rcut=float(fields['pseudo_rcut']), fft=domain)
    if check_two_center:
        from lr.test.water_reference import check_ao_derivatives
        check_ao_derivatives(out, c.shape, dt, dvnl, grid, distributed)
    ewald = root_call(comm, lambda: ion_force(lattice, sites, np.array(valence)[species]))
    return fields, c, eps, occ, nocc, lattice, mesh, grid, offsets, ds, dcore, ewald, ionic


def force_components(repo, work, libxc=None, *, check_two_center=False, comm=None, distributed=False):
    """Compute Gamma LDA forces collectively and return all roots on each rank."""
    comm = get_comm(comm)
    fields, c, eps, occ, nocc, lattice, mesh, grid, offsets, ds, dcore, ewald, ionic = load_case(
        repo, work, check_two_center, comm=comm, distributed=distributed)
    domain = GridDomain(mesh, comm if distributed else None)
    nmo = c.shape[1]
    nv = nmo - nocc
    cr, cc = domain.ao_axes(grid, c)
    gs_dm = (cr * occ) @ cc.T
    rho_dm = ao_density(grid, gs_dm, symmetric=True)
    rho0 = rho_dm * (occ.sum() / (grid.grid_weight * domain.sum(rho_dm.sum())))
    vxc, fxc, gxc = derivatives_lda(rho0, libxc)
    miller = domain.miller()
    reciprocal = 2 * np.pi * np.linalg.inv(lattice).T
    g2 = np.sum((miller @ reciprocal)**2, axis=-1)
    keep = (g2 > 0) & (g2 <= float(fields['ecutrho']))
    kernel_g = np.zeros_like(g2)
    kernel_g[keep] = 8*np.pi/g2[keep]

    def hartree(rho):
        return domain.ifftn(kernel_g * domain.fftn(rho)).real

    def kernel(rho):
        return hartree(rho) + 2*fxc*rho

    def mo(potential):
        return domain.project(grid, potential, c, c)

    basis_force = partial(fvl, grid, offsets=offsets)

    gaps = (eps[None, nocc:] - eps[:nocc, None]).ravel()

    def response_column(index):
        i, a = divmod(index, nv)
        pair_dm = np.outer(c[:, i], c[:, nocc+a])
        return mo(kernel(domain.density(grid, pair_dm)))[:nocc, nocc:].ravel()

    count = int(fields['lr_nstates'])
    nactive = int(fields['nvirt'])
    active_pairs = np.arange(gaps.size).reshape(nocc, nv)[:, :nactive].ravel()
    if not 1 <= count <= active_pairs.size:
        raise ValueError('lr_nstates must be between one and the number of active transitions')
    if distributed:
        def interaction_action(x, virtual):
            rho = domain.orbital_density(grid, c[:, :nocc], x.reshape(nocc, -1), virtual)
            return domain.project(grid, kernel(rho), c[:, :nocc], virtual).ravel()

        def orbital_hessian(x):
            return gaps*x + 4*interaction_action(x, c[:, nocc:])

        def tda(x):
            return gaps[active_pairs]*x + 2*interaction_action(x, c[:, nocc:nocc+nactive])

    else:
        interaction = np.column_stack(map_tasks(comm, gaps.size, response_column))
        np.testing.assert_allclose(interaction, interaction.T, atol=2e-11, rtol=0.)
        tda = np.diag(gaps[active_pairs]) + 2*interaction[np.ix_(active_pairs, active_pairs)]
        orbital_hessian = np.diag(gaps) + 4*interaction
    active_gaps = gaps[active_pairs].reshape(nocc, nactive)
    roots, vectors, _ = casida_roots(tda, active_gaps, count, 1e-12, comm=comm)
    vgs = ionic.field + hartree(rho0) + 2*vxc

    def excitation_terms(state):
        vector = vectors[:, state]
        x = np.zeros((nocc, nv))
        x[:, :nactive] = vector.reshape(nocc, nactive)
        t = np.zeros((nmo, nmo))
        t[:nocc, :nocc] = -x @ x.T
        t[nocc:, nocc:] = x.T @ x
        d = np.zeros_like(t)
        d[:nocc, nocc:] = x/2
        d[nocc:, :nocc] = x.T/2
        dm_trans = cr @ d @ cc.T
        rho_trans = ao_density(grid, dm_trans, symmetric=True)
        b_trans = 4*kernel(rho_trans)
        b_third = 4*gxc*rho_trans**2
        g_trans = mo(b_trans) @ d

        def orbital_gradient(t_rel):
            kh = kernel(ao_density(grid, cr @ t_rel @ cc.T, symmetric=True))
            gradient = 2*(eps[:, None]*t_rel + mo(kh+b_third)*occ + g_trans)
            return gradient, kh

        g, _ = orbital_gradient(t)
        if nactive < nv:
            # A truncated TDA root depends on rotations between kept and omitted virtuals.
            # Their occupations coincide, so their stationarity Jacobian is diagonal.
            active = slice(nocc, nocc+nactive)
            exterior = slice(nocc+nactive, nmo)
            differences = eps[None, exterior] - eps[active, None]
            if np.min(differences) < 1e-8:
                raise ValueError('The chosen TDA window cuts a degenerate virtual orbital manifold')
            t[active, exterior] = (g-g.T)[active, exterior] / (2*differences)
            t[exterior, active] = t[active, exterior].T
            g, _ = orbital_gradient(t)
        # Differentiate the KS constraints F_ia = 0 with respect to orbital rotations.
        rhs = (g - g.T)[:nocc, nocc:].ravel()
        multiplier = solve_z(orbital_hessian, rhs, gaps, comm=comm)
        t[:nocc, nocc:] = multiplier.reshape(nocc, nv)/2
        t[nocc:, :nocc] = t[:nocc, nocc:].T
        g, kh = orbital_gradient(t)
        residual = np.max(abs(g-g.T))
        dm_rel = cr @ t @ cc.T
        transition = basis_force(b_trans, dm_trans)
        third_derivative = basis_force(b_third, gs_dm)
        core_force = ionic.force(ao_density(grid, dm_rel, symmetric=True)) - domain.sum(np.einsum('auij,ij->au', dcore, dm_rel))
        relaxed = core_force + basis_force(vgs, dm_rel) + basis_force(kh, gs_dm)
        # C' = C U with U + U^T = -C^T S' C leaves the metric multiplier below.
        edm = cr @ ((g+g.T)/4) @ cc.T
        overlap = domain.sum(np.einsum('auij,ij->au', ds, edm))
        return (transition, third_derivative, relaxed, overlap), residual

    def ground_force():
        gs_force = ewald + ionic.force(rho_dm) - domain.sum(np.einsum('auij,ij->au', dcore, gs_dm)) + basis_force(vgs, gs_dm)
        gs_edm = (cr * (eps*occ)) @ cc.T
        return gs_force + domain.sum(np.einsum('auij,ij->au', ds, gs_edm))

    states = ([excitation_terms(i) for i in range(count)] if distributed else map_tasks(comm, count, excitation_terms))
    terms, residuals = zip(*states)
    names = ('transition', 'third_derivative', 'relaxed', 'overlap')
    scale = RY_EV / BOHR_ANG
    components = {name: np.stack(values)*scale for name, values in zip(names, zip(*terms))}
    return ForceResult(roots, components, (ground_force() if distributed else root_call(comm, ground_force))*scale, np.array(residuals))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('repo', type=Path)
    cli.add_argument('work', type=Path)
    cli.add_argument('--libxc', type=Path)
    cli.add_argument("--distributed", action="store_true")
    args = cli.parse_args()
    comm = get_comm()
    result = force_components(args.repo, args.work, args.libxc, comm=comm, distributed=args.distributed)
    if comm.rank != 0:
        raise SystemExit(0)
    for i, (omega, residual) in enumerate(zip(result.energies, result.z_residuals)):
        print(f'State {i+1}    {omega:.9f} Ry    Z stationarity residual {residual:.2e} Ry')
        print('Excitation-energy force (eV/Angstrom)\n', result.excitation_force[i])
        print('Total excited-state force (eV/Angstrom)\n', result.total_force[i])
