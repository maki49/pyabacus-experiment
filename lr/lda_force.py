"""Analytic singlet TDA excitation forces for a closed-shell Gamma LDA calculation."""

import argparse
import ctypes as ct
from ctypes.util import find_library
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
from pyabacus import ModuleBase, ModuleNAO
from pyabacus.ModuleGint import LocalIonicPotential
from pyabacus.io.stru import read_stru
from scipy.linalg import eigh, solve
from scipy.special import erfc
from xml.etree.ElementTree import iterparse

from lr.domain import GridDomain, collective_roots, collective_z
from lr.parallel import get_comm, map_tasks, root_call
from lr_tda_hartree import read_gamma_wavefunctions, read_input
from two_center import reference as read_complex_matrix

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


def ion_force(lattice, sites, charges):
    """Periodic Ewald point-charge forces in Ry/Bohr for a fixed cell."""
    volume = abs(np.linalg.det(lattice))
    alpha = np.sqrt(np.pi) / volume**(1/3)
    sites = (sites @ np.linalg.inv(lattice) % 1) @ lattice
    reciprocal = 2*np.pi*np.linalg.inv(lattice).T

    def vectors(cell, cutoff, extra):
        extent = np.ceil(cutoff*np.linalg.norm(np.linalg.inv(cell), axis=0)).astype(int) + extra
        indices = np.stack(np.meshgrid(*(np.arange(-n, n+1) for n in extent), indexing='ij'), axis=-1)
        return indices.reshape(-1, 3) @ cell

    # With alpha*r and G/(2*alpha) >= 7 the Gaussian tail is below 6e-22.
    cutoff = 7/alpha
    images = vectors(lattice, cutoff, 1)
    force = np.zeros_like(sites)
    for i, ri in enumerate(sites):
        for j, rj in enumerate(sites):
            delta = ri - rj - images
            radius = np.linalg.norm(delta, axis=1)
            keep = (radius > 0) & (radius < cutoff)
            r = radius[keep]
            weights = erfc(alpha*r)/r**3 + 2*alpha/np.sqrt(np.pi)*np.exp(-(alpha*r)**2)/r**2
            force[i] += charges[i]*charges[j] * (weights @ delta[keep])
    g = vectors(reciprocal, 14*alpha, 0)
    g2 = np.sum(g**2, axis=1)
    keep = (g2 > 0) & (g2 < (14*alpha)**2)
    g, g2 = g[keep], g2[keep]
    phases = np.exp(1j * sites @ g.T)
    sf = charges @ phases
    weights = 4*np.pi/volume*np.exp(-g2/(4*alpha**2))/g2
    force += charges[:, None] * (((phases*sf.conj()).imag * weights) @ g)
    return 2*force


def derivatives_lda(density, library):
    """Libxc derivatives of the XC energy density through order three, in Hartree."""
    xc = ct.CDLL(str(library or find_library('xc') or 'libxc.so'))
    ptr = ct.c_void_p
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    xc.xc_func_alloc.restype = ptr
    xc.xc_func_init.argtypes = (ptr, ct.c_int, ct.c_int)
    xc.xc_func_set_dens_threshold.argtypes = (ptr, ct.c_double)
    xc.xc_func_end.argtypes = xc.xc_func_free.argtypes = (ptr,)
    calls = [xc.xc_lda_vxc, xc.xc_lda_fxc, xc.xc_lda_kxc]
    for call in calls:
        call.argtypes = (ptr, ct.c_size_t, array, array)
        call.restype = None
    result = [np.zeros_like(density) for _ in calls]
    for identifier in (1, 9):  # XC_LDA_X, XC_LDA_C_PZ
        handle = xc.xc_func_alloc()
        if not handle:
            raise MemoryError('Libxc could not allocate a functional')
        try:
            if xc.xc_func_init(handle, identifier, 1):
                raise ValueError(f'Libxc failed to initialize functional {identifier}')
            try:
                # Libxc terminates the process on unsupported KXC. Check the flags first.
                xc.xc_func_get_info.argtypes = (ptr,)
                xc.xc_func_get_info.restype = ptr
                xc.xc_func_info_get_flags.argtypes = (ptr,)
                if not xc.xc_func_info_get_flags(xc.xc_func_get_info(handle)) & (1 << 3):
                    raise ValueError(f'Libxc functional {identifier} needs a build with KXC enabled')
                xc.xc_func_set_dens_threshold(handle, 1e-14)
                for derivative, call in zip(result, calls):
                    part = np.empty_like(density)
                    call(handle, density.size, density, part)
                    derivative += part
            finally:
                xc.xc_func_end(handle)
        finally:
            xc.xc_func_free(handle)
    return result


def two_center_derivatives(basis, projectors, lattice, sites, species, layout, rows=None, cols=None):
    """Construct S, dS, dT and the separable nonlocal pseudopotential derivative at Gamma."""
    beta = ModuleNAO.RadialCollection()
    info = beta.build_projectors(projectors)
    radius = max(basis.rcut_max(), beta.rcut_max())
    cutoff = 2 * radius
    nr = int(radius / 0.01) + 1
    transformer = ModuleBase.SphericalBesselTransformer()
    for orbitals in (basis, beta):
        orbitals.set_transformer(transformer)
        orbitals.set_uniform_grid(True, nr, cutoff, 'i', True)
    overlap_integral = ModuleNAO.TwoCenterIntegrator()
    kinetic_integral = ModuleNAO.TwoCenterIntegrator()
    beta_integral = ModuleNAO.TwoCenterIntegrator()
    overlap_integral.tabulate(basis, basis, 'S', nr, cutoff)
    kinetic_integral.tabulate(basis, basis, 'T', nr, cutoff)
    beta_integral.tabulate(basis, beta, 'S', nr, cutoff)
    channels = []
    for it in species:
        atom = []
        for l in range(basis.lmax(it) + 1):
            for z in range(basis.nzeta(it, l)):
                for m_index in range(2*l + 1):
                    m = (m_index + 1)//2 if m_index % 2 else -(m_index//2)
                    atom.append((it, l, z, m))
        channels.append(atom)
    offsets = np.cumsum([0, *map(len, channels)])
    if rows is None and cols is None:
        rows = cols = np.arange(offsets[-1])
    elif rows is None or cols is None:
        raise ValueError("specify both local AO axes")
    shape = (len(rows), len(cols))
    overlap = np.zeros(shape)
    ds = np.zeros((len(sites), 3, *shape))
    dt = np.zeros_like(ds)
    dvnl = np.zeros_like(ds)

    def local_channels(indices):
        result = [[] for _ in species]
        for local, global_ao in enumerate(indices):
            atom = np.searchsorted(offsets, global_ao, side="right") - 1
            result[atom].append((local, channels[atom][global_ao-offsets[atom]]))
        return result

    row_channels = local_channels(rows)
    col_channels = local_channels(cols)
    for block in layout:
        i, j, translation = block[:3]
        separation = sites[j] + np.asarray(translation) @ lattice - sites[i]
        for u, left in row_channels[i]:
            for v, right in col_channels[j]:
                value, grad_s = overlap_integral.calculate(*left, *right, separation, True)
                _, grad_t = kinetic_integral.calculate(*left, *right, separation, True)
                overlap[u, v] += value[0]
                ds[i, :, u, v] -= grad_s
                ds[j, :, u, v] += grad_s
                dt[i, :, u, v] -= grad_t
                dt[j, :, u, v] += grad_t
    # B_mu,m = sum_R <mu,0|beta_m,R>. Each KB centre contributes B D B^T.
    reciprocal_norm = np.linalg.norm(np.linalg.inv(lattice), axis=0)
    fractional = sites @ np.linalg.inv(lattice)
    axes = np.union1d(rows, cols)
    row = np.searchsorted(axes, rows)
    col = np.searchsorted(axes, cols)
    projector_channels = local_channels(axes)
    for j, it in enumerate(species):
        data = info[it]
        nch = len(data.snap_channels)
        b = np.zeros((len(axes), nch))
        db = np.zeros((len(sites), 3, len(axes), nch))
        for i, orbitals in enumerate(projector_channels):
            reach = basis.rcut_max(species[i]) + beta.rcut_max(it)
            frac = fractional[j] - fractional[i]
            lower = np.ceil(-frac-reach*reciprocal_norm).astype(int)
            upper = np.floor(-frac+reach*reciprocal_norm).astype(int)
            translations = np.stack(np.meshgrid(*(np.arange(lo, hi+1) for lo, hi in zip(lower, upper)),
                                                 indexing='ij'), axis=-1).reshape(-1, 3)
            for separation in (frac+translations) @ lattice:
                if np.linalg.norm(separation) > reach:
                    continue
                for u, orbital in orbitals:
                    value, *grad = beta_integral.snap(*orbital, it, separation, True)
                    b[u] += value
                    if i != j:
                        db[i, :, u] -= grad
                        db[j, :, u] += grad
        def derivative(left, right):
            return np.einsum('avim,mn,jn->avij', db[:, :, left], data.coupling, b[right], optimize=True)
        left = derivative(row, col)
        right = left if np.array_equal(row, col) else derivative(col, row)
        dvnl += left + right.swapaxes(-2, -1)
    return overlap, ds, dt, dvnl, offsets


def grid_derivatives(comm, distributed, grid, basis, projectors, lattice, sites, species):
    args = basis, projectors, lattice, sites, species
    if distributed:
        return two_center_derivatives(*args, grid.block_shapes, grid.rows, grid.cols)
    return root_call(comm, lambda: two_center_derivatives(*args, grid.block_layout), buffers=True)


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
    basis = ModuleNAO.RadialCollection()
    orbitals = [str(orbital_dir / el['orb_file']) for el in stru['species']]
    valence = []
    for el in stru['species']:
        with (pp_dir / el['pp_file']).open('rb') as file:
            head = next(elem.attrib for _, elem in iterparse(file, events=('start',)) if elem.tag == 'PP_HEADER')
        if head.get('core_correction', '').upper() != 'F' or head.get('pseudo_type') != 'NC':
            raise ValueError('This driver requires norm-conserving UPF2 potentials without NLCC')
        valence.append(float(head['z_valence']))
    basis.build(len(orbitals), orbitals, 'o')
    scale = stru['lat']['const']
    lattice = np.array(stru['lat']['vec']) * scale
    sites = np.array([a['coord'] for el in stru['species'] for a in el['atom']]) * scale
    species = [it for it, el in enumerate(stru['species']) for _ in el['atom']]
    log = (out / 'running_scf.log').read_text()
    pattern = r'FFT grid for charge/potential\s*=\s*\[\s*(\d+),\s*(\d+),\s*(\d+)'
    mesh = tuple(map(int, re.search(pattern, log).groups()))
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
        for i in range(len(sites)):
            for a, coord in enumerate('xyz'):
                suffix = f'k1{coord}_ia{i + 1}_nao.txt'
                for label, computed in [('dt', dt), ('dvnl', dvnl)]:
                    native = read_complex_matrix(out / (label+suffix), c.shape)
                    if distributed:
                        native = native[np.ix_(grid.rows, grid.cols)]
                    np.testing.assert_allclose(computed[i, a], native, atol=2e-7, rtol=1e-7)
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
    rho_dm = grid.density(gs_dm)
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

    layout = () if distributed else grid.block_layout
    ndata = sum(rows*cols for _, _, _, _, rows, cols in layout)

    def basis_force(potential, dm):
        if distributed:
            return grid.basis_force(potential, dm)
        packed = np.empty(ndata)
        for i, j, _, offset, rows, cols in layout:
            block = dm[offsets[i]:offsets[i+1], offsets[j]:offsets[j+1]]
            packed[offset:offset+rows*cols] = block.ravel()
        return domain.sum(grid.cal_gint_fvl(potential, packed))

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

        def hessian_action(x):
            return gaps*x + 4*interaction_action(x, c[:, nocc:])

        def tda_action(x):
            return gaps[active_pairs]*x + 2*interaction_action(x, c[:, nocc:nocc+nactive])

        roots, vectors, _ = collective_roots(comm, tda_action, active_pairs.size, count, 1e-12)
    else:
        interaction = np.column_stack(map_tasks(comm, gaps.size, response_column))
        np.testing.assert_allclose(interaction, interaction.T, atol=2e-11, rtol=0.)
        tda = np.diag(gaps[active_pairs]) + 2*interaction[np.ix_(active_pairs, active_pairs)]
        roots, vectors = root_call(comm, lambda: eigh(tda, subset_by_index=(0, count-1)))
        orbital_hessian = np.diag(gaps) + 4*interaction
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
        rho_trans = grid.density(dm_trans)
        b_trans = 4*kernel(rho_trans)
        b_third = 4*gxc*rho_trans**2
        g_trans = mo(b_trans) @ d

        def orbital_gradient(t_rel):
            kh = kernel(grid.density(cr @ t_rel @ cc.T))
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
        multiplier = (collective_z(comm, hessian_action, rhs) if distributed
                      else solve(orbital_hessian, rhs, assume_a='sym'))
        t[:nocc, nocc:] = multiplier.reshape(nocc, nv)/2
        t[nocc:, :nocc] = t[:nocc, nocc:].T
        g, kh = orbital_gradient(t)
        residual = np.max(abs(g-g.T))
        dm_rel = cr @ t @ cc.T
        transition = basis_force(b_trans, dm_trans)
        third_derivative = basis_force(b_third, gs_dm)
        core_force = ionic.force(grid.density(dm_rel)) - domain.sum(np.einsum('auij,ij->au', dcore, dm_rel))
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
