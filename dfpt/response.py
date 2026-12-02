"""Insulating static Sternheimer response in a complete finite NAO basis."""
from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

from .fields import FourierGrid, density_pair, project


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


@dataclass
class Response:
    D: np.ndarray                # (k, final band m, initial band n), Ry/Bohr
    dp: np.ndarray               # (k, final AO, initial AO)
    dw: np.ndarray               # energy-weighted density matrix, Ry/Bohr
    density: np.ndarray          # full quasi-periodic response on the primitive grid
    field: np.ndarray            # full local screened perturbation, Ry/Bohr
    iterations: int
    density_residual: float
    dm_residual: float
    sternheimer_residual: float


def sternheimer(ground, partner, h, s, *, check_residual=False):
    """Projected forward and adjoint solves; the occupied gauge is eliminated in P and W."""
    g = ground
    p = np.empty_like(h)
    w = np.empty_like(h)
    residual = 0.
    for k, K in enumerate(partner):
        ck, cK = g.c[k], g.c[K]
        ek, eK = g.e[k], g.e[K]
        u = g.no
        hm = cK.conj().T @ h[k] @ ck
        sm = cK.conj().T @ s[k] @ ck
        rhs = hm[u:, :u] - sm[u:, :u]*ek[:u]
        gap = ek[None, :u] - eK[u:, None]
        x = rhs / gap
        # This is the adjoint of the -q solve; h and s occur linearly.
        rhs_left = hm[:u, u:] - eK[:u, None]*sm[:u, u:]
        gap_left = eK[:u, None] - ek[None, u:]
        y = rhs_left / gap_left
        ok, oK = ck[:, :u], cK[:, :u]
        right = cK[:, u:] @ x
        left = y @ ck[:, u:].conj().T
        if check_residual:
            # Evaluate the original AO equations with the replayed H0 and S0.
            # Projection removes the occupied-space Lagrange multipliers.
            right_eq = (g.h[K] @ right + h[k] @ ok
                        - (g.ints.s[K] @ right + s[k] @ ok)*ek[:u])
            left_eq = (left @ g.h[k] + oK.conj().T @ h[k]
                       - eK[:u, None]*(left @ g.ints.s[k] + oK.conj().T @ s[k]))
            residual = max(residual, np.max(abs(cK[:, u:].conj().T @ right_eq)),
                           np.max(abs(left_eq @ ck[:, u:])))
        soo = sm[:u, :u]
        p[k] = 2*((right - oK @ soo) @ ok.conj().T + oK @ left)
        woo = hm[:u, :u] - (eK[:u, None]+ek[None, :u])*soo
        w[k] = 2*((right*ek[:u] + oK @ woo) @ ok.conj().T + (oK*eK[:u]) @ left)
    return p, w, residual


class WaveVector:
    def __init__(self, ground, q):
        q = np.asarray(q, float)
        if q.shape != (3,) or not np.all(np.isfinite(q)):
            raise ValueError("Supply three finite reciprocal fractional coordinates for q")
        self.q = q - np.floor(q + 0.5)
        self.g = ground
        self.partner = k_partners(ground.k, ground.weights, self.q)
        self.fft = FourierGrid(ground.mesh, ground.lattice, ground.cutoff, self.q)
        self.shells = self.fft.ionic_shells(ground.upf, ground.volume, ground.rcut)

    def density(self, dp):
        g = self.g
        return sum(g.weights[k] * density_pair(g.chi[K], dp[k], g.chi[k]) for k, K in enumerate(self.partner))

    def normalize_response(self, density):
        g = self.g
        result = g.norm * density
        if np.max(abs(self.q)) < 1e-12:
            result -= g.rho * (g.dv*result.sum()/g.ne)
        return result

    def project_field(self, field):
        g = self.g
        return np.array([project(g.chi[K], field, g.chi[k], g.dv) for k, K in enumerate(self.partner)])

    def response_potential(self, density, ionic, kb):
        """Return the screened local field and the full fixed-AO operator B(K,k)."""
        field = ionic + self.fft.hartree(density) + self.g.fxc*density
        return field, kb + self.project_field(field)

    def solve(self, atom, axis, tol=1e-9):
        if not np.isfinite(tol) or tol <= 0:
            raise ValueError("Response tolerance must be positive and finite")
        g = self.g
        if not (0 <= atom < len(g.sites) and 0 <= axis < 3):
            raise IndexError("Atom or Cartesian direction out of range")
        mask = g.ints.atoms == atom
        ionic = self.fft.ionic_derivative(self.shells[g.species[atom]], g.sites[atom], axis)
        s = np.empty_like(g.ints.s)
        fixed = np.empty_like(s)
        moving = np.empty_like(s)
        basis_density = np.zeros(g.rho.shape, complex)
        for k, K in enumerate(self.partner):
            s[k], core, fixed[k] = g.ints.derivative(k, K, atom, axis)
            eta_plus = -g.grad[K, axis] * mask
            eta_minus = -g.grad[k, axis] * mask
            basis_density += g.weights[k] * (density_pair(eta_plus, g.p[k], g.chi[k])
                                             + density_pair(g.chi[K], g.p[K], eta_minus))
            moving[k] = (core - fixed[k] + project(eta_minus, g.v, g.chi[k], g.dv)
                         + project(g.chi[K], g.v, eta_plus, g.dv))
        n0 = self.normalize_response(basis_density)
        _, b0 = self.response_potential(n0, ionic, fixed)
        rhs, _, _ = sternheimer(g, self.partner, moving + b0, s)
        zero = np.zeros_like(s)

        def matvec(vector):
            dp = vector.reshape(s.shape)
            dn = self.normalize_response(self.density(dp))
            _, induced = self.response_potential(dn, 0., 0.)
            response, _, _ = sternheimer(g, self.partner, induced, zero)
            return (dp - response).ravel()

        iterations = []
        op = LinearOperator((s.size, s.size), matvec=matvec, dtype=complex)
        coeff, info = gmres(op, rhs.ravel(), rtol=tol, atol=tol*1e-3, callback=iterations.append,
                            callback_type="pr_norm")
        if info:
            raise RuntimeError(f"Screening failed for atom {atom}, direction {axis}, GMRES info={info}")
        dp = coeff.reshape(s.shape)
        n = self.normalize_response(basis_density + self.density(dp))
        field, b = self.response_potential(n, ionic, fixed)
        updated, dw, eq_error = sternheimer(g, self.partner, moving + b, s, check_residual=True)
        dm_error = np.max(abs(updated-dp))
        n_error = np.max(abs(self.normalize_response(self.density(updated-dp))))
        if dm_error > 5*tol*(1+np.linalg.norm(dp)) or n_error > 5*tol*(1+np.linalg.norm(n)):
            raise RuntimeError(f"Inconsistent density response: max |ΔP|={dm_error}, max |Δn|={n_error}")
        if eq_error > max(5*tol, 20*g.ks_error)*(1+np.linalg.norm(moving+b)):
            raise RuntimeError(f"Projected Sternheimer residual {eq_error:.3g} Ry/Bohr exceeds the ground-state accuracy")
        vertex = g.c[self.partner].conj().transpose(0, 2, 1) @ b @ g.c
        return Response(vertex, dp, dw, n, field, len(iterations), n_error, dm_error, eq_error)
