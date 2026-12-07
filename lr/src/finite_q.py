"""Periodic closed-shell singlet LR-TDDFT in the Tamm–Dancoff approximation at fixed q."""
import argparse
from dataclasses import dataclass
import json
from operator import index
from pathlib import Path
import re
import sys

import numpy as np

from abacus_io import save_result
from bloch import FourierGrid, k_partners, reduced_coordinate
from electrostatics import derivatives_lda
from lr.domain import collective_roots, dense_roots
from lr.hybrid_tda import hse_derivatives, pbe_derivatives, require_core_free_pseudo
from lr.parallel import root_call
from lr.periodic_orbitals import PeriodicOrbitals


@dataclass(frozen=True)
class TDARoots:
    sector: "FiniteQTDA"
    energies_ry: np.ndarray
    x: np.ndarray                 # (hole k, i, a) flattened in C order, then root
    residuals_ry: np.ndarray

    @property
    def amplitudes(self):
        return self.x.T.reshape(len(self.energies_ry), *self.sector.gaps.shape)

    def to_stateid(self):
        from .stateid_adapter import to_stateid
        return to_stateid(self)

    def analyze(self, groups=None, **options):
        from .stateid_adapter import analyze
        return analyze(self, groups, **options)


class FiniteQTDA:
    """Spin-adapted TDA on (hole k, occupied i, virtual a at k+q)."""

    def __init__(self, ground, q, *, kernel=None, nocc=None, nvirt=None, libxc=None):
        self.g = g = ground
        q = np.asarray(q, float)
        if q.shape != (3,) or not np.isfinite(q).all():
            raise ValueError("q needs three finite reciprocal fractional coordinates")
        self.q = q - np.floor(q+0.5)
        self.partner = k_partners(g.k, g.weights, self.q)
        self.sqrtw = np.sqrt(g.weights)
        inp = g.input
        native_lr = inp["esolver_type"] in ("ks-lr", "lr")
        self.kernel = (kernel or (inp["xc_kernel"] if native_lr else g.functional)).lower()
        if self.kernel not in ("rpa", "lda", "pbe", "hf", "hse"):
            raise ValueError("Select an RPA, LDA, PBE, HF or HSE kernel")
        if self.kernel in ("hf", "hse") and g.functional != self.kernel:
            raise ValueError("Use a matched hybrid ground state for exact exchange")
        def window(requested, name, available):
            if requested is not None:
                return index(requested)
            value = int(inp[name]) if native_lr else -1
            return value if value > 0 else available
        no = window(nocc, "nocc", g.no)
        nv = window(nvirt, "nvirt", g.e.shape[1]-g.no)
        if not 0 < no <= g.no or not 0 < nv <= g.e.shape[1]-g.no:
            raise ValueError("The transition window exceeds the occupied or empty KS bands")
        self.occ = slice(g.no-no, g.no)
        self.virt = slice(g.no, g.no+nv)
        self.gaps = g.e[self.partner, None, self.virt]-g.e[:, self.occ, None]
        self.fft = FourierGrid(g.mesh, g.lattice, g.cutoff, self.q, domain=g.domain)
        self.fx = None
        self.gga = None
        self.exchange = None
        if self.kernel in ("lda", "pbe", "hse"):
            for path in g.upf:
                require_core_free_pseudo(path)
            rho = g.density.reshape(self.fft.phase.shape)
            if self.kernel == "lda":
                _, self.fx = derivatives_lda(rho, libxc, order=2)
            else:
                gamma = FourierGrid(g.mesh, g.lattice, g.cutoff, np.zeros(3), domain=g.domain)
                self.grad0 = gamma.field((1j*gamma.g*gamma.keep[..., None])*gamma.spectrum(rho)[..., None]).real
                sigma = np.sum(self.grad0**2, axis=-1)
                if self.kernel == "hse":
                    self.gga = hse_derivatives(rho, sigma, float(inp["exx_erfc_alpha"]), float(inp["exx_erfc_omega"]), libxc)
                else:
                    self.gga = pbe_derivatives(rho, sigma, libxc)
                self.ig = 1j*self.fft.g*self.fft.keep[..., None]
        if self.kernel in ("hf", "hse"):
            self.alpha = float(inp["exx_erfc_alpha"] if self.kernel == "hse" else inp["exx_fock_alpha"])
            self.exchange = g.exchange

    def potential(self, density):
        """Singlet Hartree/adiabatic XC potential in Ry for a full Bloch transition density."""
        fft = self.fft
        spectrum = fft.spectrum(density)
        v = fft.field(2*fft.kernel*spectrum)
        if self.fx is not None:
            v += 4*self.fx*density
        if self.gga is not None:
            vs, rr, rs, ss = self.gga
            grad = fft.field(self.ig*spectrum[..., None])
            dot = np.sum(self.grad0*grad, axis=-1)
            flux = self.grad0*(2*rs*density+4*ss*dot)[..., None] + 2*vs[..., None]*grad
            div = fft.field(np.sum(self.ig*fft.spectrum(flux), axis=-1))
            v += 4*(rr*density+2*rs*dot-div)
        return v

    def apply(self, vector):
        g = self.g
        x = np.asarray(vector).reshape(self.gaps.shape)
        density = np.zeros(g.psi.shape[1], complex)
        for k, K in enumerate(self.partner):
            holes = g.psi[k, :, self.occ]
            electrons = g.psi[K, :, self.virt]
            density += self.sqrtw[k]*np.einsum("pa,pa->p", holes.conj() @ x[k], electrons)
        field = self.potential(density.reshape(self.fft.phase.shape)).reshape(-1, 1)
        local = np.empty_like(self.gaps, dtype=complex)
        for k, K in enumerate(self.partner):
            local[k] = self.sqrtw[k]*g.dv*(g.psi[k, :, self.occ].T @ (field*g.psi[K, :, self.virt].conj()))
        if self.exchange is not None:
            local += self.alpha*self.exchange.apply(x, self.partner, self.occ, self.virt)
        return (self.gaps*x + g.domain.sum(local)).ravel()

    def _pair_rows(self, first, stop):
        g = self.g
        pairs = np.empty((stop-first, g.psi.shape[1]), complex)
        for offset, row in enumerate(pairs, first):
            k, i, a = np.unravel_index(offset, self.gaps.shape)
            np.conjugate(g.psi[k, :, self.occ.start+i], out=row)
            row *= g.psi[self.partner[k], :, self.virt.start+a]
            row *= self.sqrtw[k]
        return pairs

    def _local_matrix(self):
        """One response per column. Tile both pair axes to bound the local grid storage."""
        g = self.g
        n = self.gaps.size
        matrix = np.empty((n, n), complex)
        bytes_per_field = np.prod(g.mesh)*np.dtype(complex).itemsize
        batch_size = max(1, (32*1024**2)//bytes_per_field)
        for col in range(0, n, batch_size):
            end_col = min(n, col+batch_size)
            fields = self._pair_rows(col, end_col)
            for field in fields:
                field[:] = self.potential(field.reshape(self.fft.phase.shape)).ravel().conj()
            for row in range(0, n, batch_size):
                end_row = min(n, row+batch_size)
                pairs = self._pair_rows(row, end_row)
                matrix[row:end_row, col:end_col] = (pairs @ fields.T).conj()*g.dv
        matrix = g.domain.sum(matrix)
        matrix.flat[::n+1] += self.gaps.ravel()
        return matrix

    def solve(self, nroots=None, *, tol=1e-10):
        n = self.gaps.size
        count = min(n, 6) if nroots is None else index(nroots)
        if not 1 <= count <= n or not np.isfinite(tol) or tol <= 0:
            raise ValueError("Invalid root count or eigensolver tolerance")
        # One FFT response per pair suffices for a local kernel. Bound both the
        # dense Hamiltonian size and number of field evaluations for automatic selection.
        if self.exchange is None and n <= 1024 and n*np.prod(self.g.mesh) <= 64*1024**2:
            matrix = self._local_matrix()
            energies, x, residuals = root_call(self.g.comm, lambda: dense_roots(matrix, count))
        else:
            energies, x, residuals = collective_roots(self.g.comm, self.apply, n, count, tol, dtype=complex)
        if not np.isfinite(residuals).all() or max(residuals) > max(10*tol, 1e-11):
            raise RuntimeError(f"TDA residual {max(residuals):.3g} Ry exceeds tolerance")
        return TDARoots(self, energies, x, residuals)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case", type=Path)
    cli.add_argument("--q", type=reduced_coordinate, nargs=3, required=True, metavar=("Q1", "Q2", "Q3"))
    cli.add_argument("--kernel", choices=("rpa", "lda", "pbe", "hf", "hse"))
    cli.add_argument("--nocc", type=int)
    cli.add_argument("--nvirt", type=int)
    cli.add_argument("--nroots", type=int)
    cli.add_argument("--tol", type=float, default=1e-10, help="Eigensolver tolerance in Ry")
    cli.add_argument("--libxc")
    cli.add_argument("--output", type=Path, help="Save energies (Ry), normalized complex X and band/k indices")
    cli.add_argument("--stateid", type=Path, help="Write the little-group and exciton character report")
    cli.add_argument("--groups", nargs="+", help="One-based root groups, e.g. 1,2 3")
    # argparse otherwise treats a negative fraction (or negative scientific notation) as an option.
    argv = [f" {arg}" if re.fullmatch(r"-(?:\d+/\d+|[\d.]+[eE][+-]?\d+)", arg) else arg for arg in sys.argv[1:]]
    args = cli.parse_args(argv)
    if args.groups and not args.stateid:
        cli.error("--groups is used with --stateid")
    if args.stateid and args.output and args.stateid.resolve() == args.output.resolve():
        cli.error("Choose distinct paths for the spectrum and the character report")
    g = PeriodicOrbitals(args.case)
    sector = FiniteQTDA(g, args.q, kernel=args.kernel, nocc=args.nocc, nvirt=args.nvirt, libxc=args.libxc)
    roots = sector.solve(args.nroots, tol=args.tol)
    def output():
        print(f"q = {sector.q}, {sector.kernel.upper()} singlet TDA, {sector.gaps.size} transitions")
        for i, (e, r) in enumerate(zip(roots.energies_ry, roots.residuals_ry), 1):
            print(f"{i:4d}  {e:.10f} Ry   residual {r:.2e} Ry")
        if args.output:
            save_result(args.output, dict(q=sector.q, k=g.k, k_weights=g.weights, electron_k_indices=sector.partner,
                        occupied=np.arange(sector.occ.start, sector.occ.stop), virtual=np.arange(sector.virt.start, sector.virt.stop),
                        energies_ry=roots.energies_ry, amplitudes=roots.amplitudes, residuals_ry=roots.residuals_ry))
        if args.stateid:
            groups = [[int(x) for x in value.split(",")] for value in args.groups] if args.groups else None
            report = roots.analyze(groups)
            args.stateid.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
            print(f"Little co-group {report['little_co_group']}, order {report['little_group_order']} ({args.stateid})")
    root_call(g.comm, output)


if __name__ == "__main__":
    main()
