"""Closed-shell real Gamma TDA with LibRI exchange and a Libxc HSE06 response."""

import argparse
import ctypes as ct
from ctypes.util import find_library
from pathlib import Path
import re
from xml.etree import ElementTree

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh

from lr.domain import GridDomain, collective_roots
from lr.parallel import configure_device, get_comm, lowest_roots_mpi, map_tasks, root_call
from lr_tda_hartree import read_gamma_wavefunctions, read_input
from pyabacus.ModuleNAO import RadialCollection
from pyabacus.io.stru import read_stru


def hse_coefficients(rho, sigma, alpha, omega, libxc, order, density_threshold):
    """Unpolarized HSE06 derivatives at the supplied rho and sigma, in Hartree."""
    if order not in (1, 2, 3):
        raise ValueError("HSE06 derivative order must be 1, 2 or 3")
    lib = ct.CDLL(str(libxc or find_library("xc") or "libxc.so"))
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    lib.xc_func_alloc.restype = ct.c_void_p
    lib.xc_func_init.argtypes = (ct.c_void_p, ct.c_int, ct.c_int)
    lib.xc_func_get_info.argtypes = (ct.c_void_p,)
    lib.xc_func_get_info.restype = ct.c_void_p
    lib.xc_func_info_get_n_ext_params.argtypes = (ct.c_void_p,)
    lib.xc_func_info_get_flags.argtypes = (ct.c_void_p,)
    lib.xc_func_set_ext_params.argtypes = (ct.c_void_p, array)
    lib.xc_func_set_dens_threshold.argtypes = (ct.c_void_p, ct.c_double)
    lib.xc_gga_vxc.argtypes = (ct.c_void_p, ct.c_size_t, array, array, array, array)
    lib.xc_gga_fxc.argtypes = (ct.c_void_p, ct.c_size_t, array, array, array, array, array)
    lib.xc_gga_kxc.argtypes = (ct.c_void_p, ct.c_size_t, array, array, array, array, array, array)
    lib.xc_func_end.argtypes = (ct.c_void_p,)
    lib.xc_func_free.argtypes = (ct.c_void_p,)
    func = lib.xc_func_alloc()
    if not func:
        raise MemoryError("Libxc functional allocation failed")
    outputs = [np.empty_like(rho) for _ in range((2, 5, 9)[order-1])]
    try:
        if lib.xc_func_init(func, 428, 1) != 0:  # XC_HYB_GGA_XC_HSE06, XC_UNPOLARIZED
            raise RuntimeError("Libxc HSE06 initialization failed")
        try:
            if lib.xc_func_info_get_n_ext_params(lib.xc_func_get_info(func)) != 3:
                raise RuntimeError("The HSE06 functional must expose the ABACUS alpha and two omega parameters")
            parameters = np.array([alpha, omega, omega])
            lib.xc_func_set_ext_params(func, parameters)
            lib.xc_func_set_dens_threshold(func, density_threshold)
            lib.xc_gga_vxc(func, rho.size, rho, sigma, *outputs[:2])
            if order >= 2:
                lib.xc_gga_fxc(func, rho.size, rho, sigma, *outputs[2:5])
            if order == 3:
                if not lib.xc_func_info_get_flags(lib.xc_func_get_info(func)) & (1 << 3):
                    raise ValueError("The HSE force needs Libxc compiled with KXC support")
                lib.xc_gga_kxc(func, rho.size, rho, sigma, *outputs[5:])
        finally:
            lib.xc_func_end(func)
    finally:
        lib.xc_func_free(func)
    return outputs


def hse_derivatives(rho, sigma, alpha, omega, libxc):
    """ABACUS LR: evaluate HSE06 response coefficients at the regularized sigma."""
    _, vs, rr, rs, ss = hse_coefficients(rho, np.maximum(sigma, 1e-6),
                                          alpha, omega, libxc, 2, 1e-14)
    if any(not np.isfinite(field).all() for field in (vs, rr, rs, ss)):
        raise FloatingPointError("Non-finite Libxc HSE response coefficients")
    return vs, rr, rs, ss


def require_core_free_pseudo(path):
    """The local HSE response currently uses only the valence ground-state density."""
    try:
        with path.open("rb") as stream:
            for _, element in ElementTree.iterparse(stream, events=("start",)):
                if element.tag != "PP_HEADER":
                    continue
                flag = element.get("core_correction", "").strip().lower()
                if flag in ("f", "false", ".false.", "0"):
                    return
                if flag in ("t", "true", ".true.", "1"):
                    raise ValueError(f"HSE with NLCC requires the core density for fxc: {path}")
                break
    except ElementTree.ParseError as exc:
        raise ValueError(f"Cannot verify the core correction in UPF header: {path}") from exc
    raise ValueError(f"Cannot verify the core_correction flag in the UPF header: {path}")


class WaterTDA:
    """One fixed-geometry, closed-shell singlet HF/HSE Gamma response operator."""

    def __init__(self, repo, work, libxc=None, *, nvirt=None, device="cpu", comm=None, distributed=False, exchange_device=None):
        self.comm = get_comm(comm)
        configure_device(self.comm, device)
        suffix = read_input(work / "INPUT").get("suffix", "ABACUS")
        self.out = work / f"OUT.{suffix}"
        inp = read_input(self.out / "INPUT.info")
        self.input = inp
        self.device = device
        self.exchange_device = device if exchange_device is None else exchange_device
        self.kernel = inp["dft_functional"].lower()
        ground_state_only = inp["esolver_type"].lower() == "ksdft"
        if self.kernel not in ("hf", "hse") or inp["gamma_only"] != "1" or inp["nspin"] != "1":
            raise ValueError("Expected closed-shell Gamma-point HF or HSE orbitals")
        if not ground_state_only and (inp["xc_kernel"].lower() != self.kernel
                or inp["lr_target_spin"] != "singlet" or int(inp["nocc"]) != -1
                or inp["bse_tda"] != "tda" or inp["lr_unrestricted"] != "0"):
            raise ValueError("The native reference must use a matched, restricted singlet TDA kernel")
        structure = read_stru(work / "STRU")
        if structure["coord_type"] != "Cartesian":
            raise ValueError("Expected ABACUS Cartesian sites in units of the lattice constant")
        scale = structure["lat"]["const"]
        self.lattice = np.array(structure["lat"]["vec"]) * scale
        elements = structure["species"]
        self.auxiliary_files = [work / el["abfs_file"] for el in elements if "abfs_file" in el]
        if self.kernel == "hse":
            for el in elements:
                require_core_free_pseudo(work / inp["pseudo_dir"] / el["pp_file"])
        self.positions = np.array([a["coord"] for el in elements for a in el["atom"]]) * scale
        species = [it for it, el in enumerate(elements) for _ in el["atom"]]
        orbital_dir = work / inp.get("orbital_dir", (repo / "tests/PP_ORB").resolve())
        orbitals = [str(orbital_dir / el["orb_file"]) for el in elements]
        self.species = species
        self.orbital_files = orbitals
        basis = RadialCollection()
        basis.build(len(orbitals), orbitals, "o")
        self.nao_per_atom = [sum((2*l + 1)*basis.nzeta(it, l) for l in range(basis.lmax(it) + 1)) for it in species]
        log = (self.out / "running_scf.log").read_text()
        if "#SCF IS CONVERGED#" not in log:
            raise ValueError("A converged ground state is required")
        match = re.search(r"FFT grid for charge/potential\s*=\s*\[\s*(\d+),\s*(\d+),\s*(\d+)", log)
        if not match:
            raise ValueError("Missing charge FFT grid")
        mesh = tuple(map(int, match.groups()))
        self.distributed = distributed
        self.domain = GridDomain(mesh, self.comm if distributed else None)
        self.block_size = int(inp["nb2d"]) or 8
        self.grid = self.domain.integrator(self.lattice, self.positions, species, basis, device, block_size=self.block_size)
        c, eps, occupations = read_gamma_wavefunctions(self.out / "wf_nao.txt")
        nocc = np.count_nonzero(occupations > 1.)
        if nvirt is None:
            nvirt = len(eps) - nocc if ground_state_only else int(inp["nvirt"])
        if not isinstance(nvirt, (int, np.integer)):
            raise ValueError("nvirt must be a positive integer")
        np.testing.assert_allclose(occupations[:nocc], 2., atol=1e-8)
        np.testing.assert_allclose(occupations[nocc:], 0., atol=1e-8)
        if sum(self.nao_per_atom) != c.shape[0] or not 0 < nvirt <= len(eps) - nocc:
            raise ValueError("Wavefunction AO layout or band window mismatch")
        self.occ = c[:, :nocc]
        self.virt = c[:, nocc:nocc+nvirt]
        self.gaps = eps[None, nocc:nocc+nvirt] - eps[:nocc, None]
        miller = self.domain.miller()
        gv = miller @ (2*np.pi*np.linalg.inv(self.lattice).T)
        g2 = np.sum(gv*gv, axis=-1)
        keep = (g2 > 0.) & (g2 <= float(inp["ecutrho"]))
        self.coulomb = np.zeros_like(g2)
        self.coulomb[keep] = 16*np.pi/g2[keep]
        self.ig = 1j*gv*keep[..., None]
        self.alpha = float(inp["exx_erfc_alpha"] if self.kernel == "hse" else inp["exx_fock_alpha"])
        self.omega = float(inp["exx_erfc_omega"]) if self.kernel == "hse" else 0.
        if self.kernel == "hse":
            row, col = self.domain.ao_axes(self.grid, self.occ)
            rho = self.grid.density(2*row @ col.T)
            rho *= occupations.sum() / (self.domain.sum(rho.sum())*self.grid.grid_weight)
            self.grad0 = self.gradient(self.domain.fftn(rho))
            sigma = np.sum(self.grad0**2, axis=-1)
            self.vs, self.rr, self.rs, self.ss = hse_derivatives(rho, sigma, self.alpha, self.omega, libxc)
        self.c_threshold = float(inp["exx_c_threshold"])
        self.v_threshold = float(inp["exx_v_threshold"])

    def exchange(self, source, *, derivatives=False):
        """Build the exchange operator with the same AO ownership as Gint."""
        from pylri import RIExchange, read_ri_blocks

        if source not in ("files", "memory"):
            raise ValueError("integrals must be memory or files")
        if derivatives and source == "files":
            raise ValueError("Use in-memory RI integrals to compute exchange forces")
        geometry = self.lattice, self.positions, self.nao_per_atom
        thresholds = dict(c_threshold=self.c_threshold, v_threshold=self.v_threshold, device=self.exchange_device)
        inp = self.input

        def load_geometry():
            if source == "files":
                cs, vs = read_ri_blocks(self.out, len(self.positions))
                return cs, vs, None, None
            from pyabacus.ModuleRI import generate_ri_integrals
            return generate_ri_integrals(
                self.lattice, self.positions, self.species, self.orbital_files,
                kernel=self.kernel, omega=self.omega,
                singularity_correction=inp["exx_singularity_correction"],
                lcao_ecut=float(inp["lcao_ecut"]), lcao_dk=float(inp["lcao_dk"]),
                lcao_dr=float(inp["lcao_dr"]), lcao_rmax=float(inp["lcao_rmax"]),
                rmesh_times=float(inp["exx_ccp_rmesh_times"]),
                pca_threshold=float(inp["exx_pca_threshold"]),
                cs_inv_thr=float(inp["exx_cs_inv_thr"]), auxiliary_files=self.auxiliary_files,
                derivatives=derivatives, partition=partition,
            )

        partition = (0, 1)
        if self.distributed:
            thresholds.update(comm=self.comm, process_grid=self.domain.process_grid, block_size=self.block_size)
            if source == 'files':
                return RIExchange.from_files(self.out, *geometry, **thresholds)
            partition = (self.comm.rank, self.comm.size)
            cs, vs, dcs, dvs = load_geometry()
            thresholds['partitioned'] = True
        else:
            cs, vs, dcs, dvs = root_call(self.comm, load_geometry, buffers=True)
        exchange = RIExchange(*geometry, cs, vs, **thresholds)
        if derivatives:
            exchange.set_derivatives(dcs, dvs, c_threshold=float(inp["exx_c_grad_threshold"]),
                                     v_threshold=float(inp["exx_v_grad_threshold"]))
        return exchange

    def gradient(self, spectrum):
        return self.domain.ifftn(self.ig*spectrum[..., None]).real

    def local_potential(self, rho):
        rg = self.domain.fftn(rho)
        potential = self.domain.ifftn(self.coulomb*rg).real
        if self.kernel == "hse":
            grad = self.gradient(rg)
            dot = np.sum(self.grad0*grad, axis=-1)
            w = self.grad0*(2*self.rs*rho + 4*self.ss*dot)[..., None] + 2*self.vs[..., None]*grad
            div = self.domain.ifftn(np.sum(self.ig*self.domain.fftn(w), axis=-1)).real
            potential += 4*(self.rr*rho + 2*self.rs*dot - div)
        return potential

    def local_response(self, p):
        pot = self.local_potential(self.domain.density(self.grid, p))
        local = self.grid.local_matrix(pot)
        if self.distributed:
            full = np.zeros((self.grid.nao, self.grid.nao))
            full[np.ix_(self.grid.rows, self.grid.cols)] = local
            return self.domain.sum(full)
        return local

    def apply(self, x, exchange):
        amplitude = x.reshape(self.gaps.shape)
        occ = self.occ[self.grid.rows] if self.distributed else self.occ
        virt = self.virt[self.grid.cols] if self.distributed else self.virt
        p = occ @ amplitude @ virt.T
        potential = self.local_potential(self.grid.density(p))
        h = self.grid.local_matrix(potential) + self.alpha*exchange.apply_exchange(p)
        return (self.gaps*amplitude + self.domain.sum(occ.T @ h @ virt)).ravel()

    def linear_operator(self, exchange):
        """Rank-local operator. solve() distributes its independent trial vectors."""
        n = self.gaps.size
        return LinearOperator((n, n), matvec=lambda x: self.apply(x, exchange), dtype=np.float64)

    def _solve_exchange(self, exchange, nroots, tol):
        op = self.linear_operator(exchange)
        if self.distributed:
            return collective_roots(self.comm, op.matvec, self.gaps.size, nroots, tol)
        if self.comm.size == 1:
            return lowest_roots(op, nroots, tol)
        return lowest_roots_mpi(self.comm, op.matvec, self.gaps, nroots, tol)

    def solve(self, nroots=None, *, integrals="memory", tol=1e-12):
        """Return energies [Ry], state-first X[root, occupied, virtual], and residual norms [Ry]."""
        if integrals not in ("memory", "files"):
            raise ValueError("integrals must be memory or files")
        if nroots is None:
            nroots = min(2, self.gaps.size)
        roots, vectors, residual = self._solve_exchange(self.exchange(integrals), nroots, tol)
        amplitudes = vectors.T.reshape(nroots, *self.gaps.shape)
        return roots, amplitudes, residual


def lowest_roots(op, nroots, tol):
    n = op.shape[0]
    if not isinstance(nroots, (int, np.integer)) or not 1 <= nroots <= n:
        raise ValueError(f"nroots must be an integer from 1 to {n}")
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("Eigensolver tolerance must be finite and positive")
    if nroots == n:
        roots, vectors = np.linalg.eigh(op @ np.eye(n))
    else:
        roots, vectors = eigsh(op, k=nroots, which="SA", tol=tol, v0=np.arange(1., n+1))
    residual = np.linalg.norm(op @ vectors - vectors*roots, axis=0)
    return roots, vectors, residual


def verify(system, exchange, atol):
    n = system.gaps.size
    roots, _, residual = system._solve_exchange(exchange, 2, 1e-12)

    def matrix_column(index):
        trial = np.zeros(n)
        trial[index] = 1.
        return system.apply(trial, exchange)

    columns = ([matrix_column(i) for i in range(n)] if system.distributed
               else map_tasks(system.comm, n, matrix_column))

    def compare():
        _compare_reference(system, roots, residual, np.column_stack(columns), atol)

    return root_call(system.comm, compare)


def _compare_reference(system, roots, residual, a, atol):
    n = len(a)
    ref_roots = np.loadtxt(system.out / "Excitation_Energy_singlet.dat")
    ref_vectors = np.loadtxt(system.out / "Excitation_Amplitude_singlet_1.dat")
    if ref_roots.shape != (n,) or ref_vectors.shape != (n, n):
        raise ValueError("Run the native LAPACK reference with out_wfc_lr=1 and lr_nstates=nocc*nvirt")
    a_ref = (ref_vectors.T*ref_roots) @ ref_vectors
    eigenvalues = np.linalg.eigvalsh(a)
    max_matrix_error = np.max(abs(a - a_ref))
    max_root_error = np.max(abs(eigenvalues - ref_roots))
    print(f"{system.kernel.upper()} {n} transitions, alpha={system.alpha:g}, omega={system.omega:g}")
    print(f"Lowest two roots [Ry]: Python {roots}, ABACUS {ref_roots[:2]}")
    print("Root    Python [Ry]       ABACUS [Ry]       difference [Ry]")
    for index, (value, ref) in enumerate(zip(eigenvalues, ref_roots), 1):
        print(f"{index:4}  {value: .10f}    {ref: .10f}    {value-ref:+.3e}")
    print(f"Max |A-A_native|={max_matrix_error:.3e}, |omega-omega_native|={max_root_error:.3e}, "
          f"|A-A^T|={np.max(abs(a-a.T)):.3e}, iterative residual={max(residual):.3e} Ry")
    np.testing.assert_allclose(a, a.T, rtol=0, atol=3e-10)
    np.testing.assert_allclose(roots, eigenvalues[:2], rtol=0, atol=1e-11)
    np.testing.assert_allclose(a, a_ref, rtol=0, atol=atol)
    np.testing.assert_allclose(eigenvalues, ref_roots, rtol=0, atol=atol)
    np.testing.assert_array_less(residual, 1e-10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--libxc", type=Path)
    parser.add_argument("--integrals", choices=("files", "memory"),
                        help="default is memory for --solve-only, files for validation")
    parser.add_argument("--solve-only", action="store_true", help="solve from ground-state orbitals")
    parser.add_argument("--nroots", type=int, help="number of roots in solve-only mode (default 2)")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--nvirt", type=int, help="override virtual window (ksdft defaults to all empty bands)")
    parser.add_argument("--atol", type=float, help="absolute matrix and root tolerance in Ry")
    parser.add_argument("--exchange-device", choices=("cpu", "cuda"), help="LibRI backend (defaults to --device)")
    parser.add_argument("--distributed", action="store_true")
    args = parser.parse_args()
    if args.nroots is not None and not args.solve_only:
        parser.error("--nroots requires --solve-only")
    if args.atol is not None and args.solve_only:
        parser.error("--atol controls comparison with a native reference")
    system = WaterTDA(args.repo, args.work, args.libxc, nvirt=args.nvirt, device=args.device, distributed=args.distributed, exchange_device=args.exchange_device)
    source = args.integrals or ("memory" if args.solve_only else "files")
    if args.solve_only:
        roots, _, residual = system.solve(args.nroots, integrals=source)
        if system.comm.rank == 0:
            print(f"{system.kernel.upper()} singlet TDA at Gamma, {system.gaps.size} transitions")
            print("Root    excitation [Ry]    residual [Ry]")
            for index, (energy, error) in enumerate(zip(roots, residual), 1):
                print(f"{index:4}    {energy:.12f}    {error:.3e}")
        raise SystemExit(0)
    # The stock Cs/Vs writer uses six significant digits. These thresholds are
    # based on comparison with a 17-digit export of the same native integrals.
    tolerance = 2e-8
    if source == "files":
        tolerance = 2e-5 if system.kernel == "hf" else 2e-6
    verify(system, system.exchange(source), tolerance if args.atol is None else args.atol)
