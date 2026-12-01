"""Real-Gamma closed-shell HSE06 TDA Z-vector forces from ground-state orbitals and UPFs."""
import argparse
from pathlib import Path
from xml.etree.ElementTree import iterparse

import numpy as np
from scipy.linalg import eigh, solve
from pyabacus.ModuleNAO import RadialCollection
from pyabacus.io.stru import read_stru

from lr.hybrid_tda import WaterTDA, hse_coefficients
from lr.domain import collective_roots, collective_z
from lr.parallel import get_comm, map_tasks, root_call
from lr.lda_force import BOHR_ANG, RY_EV, ForceResult, ion_force, two_center_derivatives
from lr_tda_hartree import read_gamma_wavefunctions


class SemilocalForce:
    """GS orbital Hessian with raw sigma and the floor-aware third derivative of the TDA kernel."""

    def __init__(self, system, rho, libxc):
        self.system = system
        self.domain = system.domain
        sigma = np.sum(system.grad0**2, axis=-1)
        args = system.alpha, system.omega, libxc
        vr, vs = hse_coefficients(rho, sigma, *args, 1, 1e-10)
        vr = np.where(rho > 1e-10, vr, 0.)
        vs = np.where((rho > 1e-6) & (sigma > 1e-20), vs, 0.)
        hartree = self.domain.ifftn(.5*system.coulomb*self.domain.fftn(rho)).real
        self.gs_potential = hartree + 2*(vr-self.divergence(2*vs[..., None]*system.grad0))
        raw = hse_coefficients(rho, sigma, *args, 2, 1e-14)[1:]
        # KernelXC::Purpose::GroundStateResponse retries using the LR floor only on nonfinite raw coefficients.
        self.used_hessian_floor = bool(self.domain.sum(int(not all(np.isfinite(a).all() for a in raw))))
        self.gs_fxc = (system.vs, system.rr, system.rs, system.ss) if self.used_hessian_floor else raw
        self.kxc = hse_coefficients(rho, np.maximum(sigma, 1e-6), *args, 3, 1e-14)[5:]
        if self.domain.sum(int(not all(np.isfinite(a).all() for a in self.kxc))):
            raise FloatingPointError('Nonfinite HSE third derivative')
        self.jacobian = sigma > 1e-6

    def divergence(self, vector):
        dot = np.sum(self.system.ig*self.domain.fftn(vector), axis=-1)
        return self.domain.ifftn(dot).real

    def gs_response(self, rho):
        vs, rr, rs, ss = self.gs_fxc
        g = self.system.grad0
        rg = self.domain.fftn(rho)
        h = self.system.gradient(rg)
        t = np.sum(g*h, axis=-1)
        v = self.domain.ifftn(.5*self.system.coulomb*rg).real
        vector = (2*rs*rho + 4*ss*t)[..., None]*g + 2*vs[..., None]*h
        return v + 2*(rr*rho + 2*rs*t - self.divergence(vector))

    def third(self, density):
        rrr, rrs, rss, sss = self.kxc
        rs, ss = self.system.rs, self.system.ss
        g = self.system.grad0
        h = self.system.gradient(self.domain.fftn(density))
        t = np.sum(g*h, axis=-1)
        q = np.sum(h*h, axis=-1)
        a = rrr*density**2 + 4*rrs*density*t + 4*rss*t**2 + 2*rs*q
        # The floor acts only on Libxc's sigma argument. Explicit grad(rho) factors still vary below it.
        w = (2*rrs*density**2 + 8*rss*density*t + 8*sss*t**2 + 4*ss*q)*self.jacobian
        vector = w[..., None]*g + (4*rs*density + 8*ss*t)[..., None]*h
        return 4*(a-self.divergence(vector))


def force_components(repo, work, libxc=None, *, nvirt=None, nroots=2, device='cpu', comm=None, distributed=False, exchange_device=None):
    """Return ground, excitation-energy and total forces in eV/Å; ground-state force is unshifted."""
    from pyabacus.ModuleGint import LocalIonicPotential

    system = WaterTDA(repo, work, libxc, nvirt=nvirt, device=device, comm=comm, distributed=distributed, exchange_device=exchange_device)
    comm = system.comm
    if system.kernel != 'hse':
        raise ValueError('An HSE06 closed-shell Gamma ground state is required')
    if int(system.input['nbspline']) > 0:
        raise ValueError('HSE local ionic forces currently require exact structure factors (nbspline=-1)')
    grid = system.grid
    c, eps, occ = read_gamma_wavefunctions(system.out/'wf_nao.txt')
    no, nactive = system.gaps.shape
    nmo = len(eps)
    nv = nmo-no
    if c.shape != (grid.nao, grid.nao):
        raise ValueError('The Z response requires all KS orbitals (nbands=nao)')
    if not 0 < nroots <= no*nactive:
        raise ValueError('Specify 1 <= nroots <= the number of active transitions')
    stru = read_stru(work / 'STRU')
    upf = [str(work / system.input['pseudo_dir'] / s['pp_file']) for s in stru['species']]
    charges = []
    for path in upf:
        with open(path, 'rb') as stream:
            head = next(el.attrib for _, el in iterparse(stream, events=('start',)) if el.tag == 'PP_HEADER')
        if head.get('pseudo_type') != 'NC':
            raise ValueError('The reference force supports norm-conserving, core-free UPF2 files')
        charges.append(float(head['z_valence']))

    domain = system.domain
    layout = domain.global_layout(grid)

    def read_two_center_derivatives():
        basis = RadialCollection()
        basis.build(len(system.orbital_files), system.orbital_files, 'o')
        return two_center_derivatives(basis, upf, system.lattice, system.positions,
                                      system.species, layout)

    overlap, ds, dt, dvnl, offsets = root_call(comm, read_two_center_derivatives, buffers=True)
    np.testing.assert_allclose(c.T@overlap@c, np.eye(nmo), atol=2e-7, rtol=0.)
    dcore = dt+dvnl
    alpha = system.alpha
    gs_dm = (c*occ)@c.T
    rho_raw = domain.density(grid, gs_dm)
    rho = rho_raw * (occ.sum()/(grid.grid_weight*domain.sum(rho_raw.sum())))
    local = SemilocalForce(system, rho, libxc)
    ionic = LocalIonicPotential(system.lattice, system.positions, system.species, domain.mesh, upf,
                                float(system.input['ecutrho']), pseudo_rcut=float(system.input['pseudo_rcut']), fft=domain)
    exx = system.exchange('memory', derivatives=True)

    def mo(pot):
        return domain.project(grid, pot, c, c)

    size = 0 if distributed else sum(nr*nc for _, _, _, _, nr, nc in grid.block_layout)

    def basis_force(pot, dm):
        if distributed:
            return grid.basis_force(pot, dm[np.ix_(grid.rows, grid.cols)])
        packed = np.empty(size)
        for i, j, _, pos, nr, nc in grid.block_layout:
            packed[pos:pos+nr*nc] = dm[offsets[i]:offsets[i+1], offsets[j]:offsets[j+1]].ravel()
        return domain.sum(grid.cal_gint_fvl(pot, packed))

    def frozen_force(dm, rho_dm):
        force = -np.einsum('axij,ij->ax', dcore, dm)
        return force + basis_force(ionic.field, dm) + ionic.force(rho_dm)

    gaps = (eps[None, no:] - eps[:no, None]).ravel()

    # One rank owns a full occupied/virtual column. Both kernels reuse its directed exchange.
    def response_column(index):
        i, a = divmod(index, nv)
        pair = np.outer(c[:, i], c[:, no+a])
        pair_density = domain.density(grid, pair)
        hx = c.T@exx.apply_exchange(pair)@c
        h = (4*mo(local.gs_response(pair_density)) + alpha*(hx+hx.T))[:no, no:].ravel()
        v = None
        if a < nactive:
            v = (mo(system.local_potential(pair_density)) + alpha*hx)[:no, no:no+nactive].ravel()
        return h, v

    if distributed:
        def hessian_action(x):
            dm = c[:, :no] @ x.reshape(no, nv) @ c[:, no:].T
            hx = c.T @ exx.apply_exchange(dm) @ c
            local_h = mo(local.gs_response(domain.density(grid, dm)))
            return gaps*x + (4*local_h + alpha*(hx+hx.T))[:no, no:].ravel()

        roots, vectors, _ = collective_roots(comm, lambda x: system.apply(x, exx),
                                              system.gaps.size, nroots, 1e-12)
    else:
        columns = map_tasks(comm, no*nv, response_column)
        hessian = np.column_stack([h for h, _ in columns])
        tda = np.column_stack([v for _, v in columns if v is not None])
        del columns
        hessian[np.diag_indices_from(hessian)] += gaps
        tda[np.diag_indices_from(tda)] += system.gaps.ravel()
        np.testing.assert_allclose(tda, tda.T, atol=3e-10, rtol=0.)
        np.testing.assert_allclose(hessian, hessian.T, atol=3e-8, rtol=0.)
        roots, vectors = root_call(comm, lambda: eigh(tda, subset_by_index=(0, nroots-1)))

    def excited_state(root):
        vector = vectors[:, root]
        x = np.zeros((no, nv))
        x[:, :nactive] = vector.reshape(no, nactive)
        p = np.zeros((nmo, nmo))
        p[:no, no:] = x
        dm_x = c@p@c.T
        rx = domain.density(grid, dm_x)
        t = np.zeros_like(p)
        t[:no, :no] = -x@x.T
        t[no:, no:] = x.T@x
        b_trans = 2*system.local_potential(rx)
        b_third = local.third(rx)
        q = c.T @ exx.apply_exchange(dm_x) @ c
        # delta(P:H[P]) / delta(U) includes variations of both orbital indices of directed P.
        g_trans = mo(b_trans) @ ((p+p.T)/2) + alpha*(q@p.T + q.T@p)

        def orbital_gradient(rel):
            dm = c@rel@c.T
            vh = local.gs_response(domain.density(grid, dm))
            fock = alpha/2 * (c.T@exx.apply_exchange(dm)@c)
            g = 2*(eps[:, None]*rel + (mo(vh+b_third)+fock)*occ + g_trans)
            return g, vh

        g, _ = orbital_gradient(t)
        if nactive < nv:
            kept = slice(no, no+nactive)
            omitted = slice(no+nactive, nmo)
            denom = eps[None, omitted]-eps[kept, None]
            if np.min(denom) < 1e-8:
                raise ValueError('TDA window intersects a degenerate virtual manifold')
            t[kept, omitted] = (g-g.T)[kept, omitted]/(2*denom)
            t[omitted, kept] = t[kept, omitted].T
            g, _ = orbital_gradient(t)
        rhs = (g-g.T)[:no, no:].ravel()
        z = (collective_z(comm, hessian_action, rhs) if distributed
             else solve(hessian, rhs, assume_a='sym'))
        t[:no, no:] = z.reshape(no, nv)/2
        t[no:, :no] = t[:no, no:].T
        g, vh = orbital_gradient(t)
        residual = np.max(abs(g-g.T))
        dm = c@t@c.T
        edm = c@((g+g.T)/4)@c.T
        terms = {
            'transition': basis_force(b_trans, (dm_x+dm_x.T)/2),
            'third_derivative': basis_force(b_third, gs_dm),
            'relaxed': frozen_force(dm, domain.density(grid, dm)) + basis_force(local.gs_potential, dm) + basis_force(vh, gs_dm),
            'overlap': np.einsum('axij,ij->ax', ds, edm),
            'exchange_transition': alpha*exx.exchange_force(dm_x, dm_x),
            'exchange_relaxed': alpha/2*exx.exchange_force(dm, gs_dm),
        }
        return residual, terms

    def ground_force():
        ewald = ion_force(system.lattice, system.positions, np.array(charges)[system.species])
        force = frozen_force(gs_dm, rho_raw) + basis_force(local.gs_potential, gs_dm) + ewald
        return force + (np.einsum('axij,ij->ax', ds, (c*(eps*occ))@c.T) + alpha/4*exx.exchange_force(gs_dm, gs_dm))

    states = ([excited_state(i) for i in range(nroots)] if distributed else map_tasks(comm, nroots, excited_state))
    ground = ground_force() if distributed else root_call(comm, ground_force)
    unit = RY_EV/BOHR_ANG
    terms = {name: unit*np.stack([forces[name] for _, forces in states]) for name in states[0][1]}
    residuals = np.array([r for r, _ in states])
    return ForceResult(roots, terms, ground*unit, residuals)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('repo', type=Path)
    cli.add_argument('work', type=Path)
    cli.add_argument('--libxc', type=Path)
    cli.add_argument('--nvirt', type=int)
    cli.add_argument('--nroots', type=int, default=2)
    cli.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    cli.add_argument("--exchange-device", choices=("cpu", "cuda"), help="LibRI backend (defaults to --device)")
    cli.add_argument("--distributed", action="store_true")
    args = cli.parse_args()
    comm = get_comm()
    result = force_components(args.repo, args.work, args.libxc, nvirt=args.nvirt, nroots=args.nroots,
                              device=args.device, comm=comm, distributed=args.distributed, exchange_device=args.exchange_device)
    if comm.rank == 0:
        for i, (omega, zerr) in enumerate(zip(result.energies, result.z_residuals)):
            print(f'State {i+1}    {omega:.10f} Ry    Z residual {zerr:.2e} Ry')
            print('Excitation-energy force (eV/Angstrom)\n', result.excitation_force[i])
            print('Total excited-state force (eV/Angstrom)\n', result.total_force[i])
