"""Transition-space initial guesses, preconditioners and MPI operator application."""
from operator import index

import numpy as np
from scipy.sparse.linalg import LinearOperator

from linalg import EigenpairConvergenceError, hermitian_eigenpairs, inverse_diagonal, solve_linear
from lr.parallel import collective_solver, map_tasks, root_call


def casida_guess(gaps, count):
    """ABACUS closed-shell set_x_init in (hole k, occupied, virtual) order.

    Start at HOMO-LUMO. The first k point chooses the direction along each
    band-pair diagonal. At finite q its virtual energies are taken at k+q.
    """
    gaps = np.asarray(gaps)
    if gaps.ndim == 2:
        gaps = gaps[None, :, :]
    if gaps.ndim != 3:
        raise ValueError("Expected gaps in (k, occupied, virtual) or (occupied, virtual) order")
    nk, no, nv = gaps.shape
    count = index(count)
    if not 1 <= count <= gaps.size:
        raise ValueError("Invalid number of Casida guess vectors")
    reverse = no >= 2 and nv >= 2 and gaps[0, -2, 0]-1e-5 > gaps[0, -1, 1]
    pairs = []
    for diagonal in range(no+nv-1):
        virtuals = range(max(0, diagonal-no+1), min(diagonal, nv-1)+1)
        for a in reversed(virtuals) if reverse else virtuals:
            i = no-1-diagonal+a
            pairs.append(i*nv+a)
        if len(pairs) >= count:
            break
    x = np.zeros((gaps.size, count))
    for state in range(count):
        k, pair = divmod(state, no*nv)
        x[k*no*nv + pairs[pair], state] = 1./nk
    return x


def casida_roots(hamiltonian, gaps, nroots, tol, *, comm=None, independent=False, dtype=float):
    """Solve the TDA block using the KS gap preconditioner and native cold-start seeds."""
    gaps = np.asarray(gaps)
    n = gaps.size
    k = index(nroots)
    if not 1 <= k <= n:
        raise ValueError("Root count outside the transition space")
    independent = independent and comm is not None and comm.size > 1

    def solve(op):
        if n < 5*k:
            return hermitian_eigenpairs(op, k, method="eigh", tol=tol)
        preconditioner = inverse_diagonal(gaps)

        def iterate(width):
            return hermitian_eigenpairs(op, k, method="lobpcg", preconditioner=preconditioner,
                                        initial_guess=casida_guess(gaps, width), tol=tol)
        # Ranks with a replicated operator can apply additional native trial columns in parallel.
        width = max(k, min(comm.size, n//5)) if independent else k
        # A cluster near the cutoff can require more trial columns.
        wider = min(2*width, n//5)
        while True:
            try:
                return iterate(width)
            except EigenpairConvergenceError:
                if width == wider:
                    # A low-rank interaction can also give linearly dependent search directions.
                    if isinstance(op, np.ndarray) or n <= 64:
                        return hermitian_eigenpairs(op, k, method="eigh", tol=tol)
                    raise
                width = wider

    if isinstance(hamiltonian, np.ndarray):
        return solve(hamiltonian) if comm is None else root_call(comm, lambda: solve(hamiltonian))

    def apply_block(x):
        block = x.reshape(n, -1)
        columns = map_tasks(comm, block.shape[1], lambda j: hamiltonian(block[:, j]))
        result = np.column_stack(columns)
        return result[:, 0] if x.ndim == 1 else result

    def run(apply):
        op = LinearOperator((n, n), matvec=lambda x: apply(x.reshape(n)),
                            matmat=apply if independent else None, dtype=dtype)
        return solve(op)

    return collective_solver(comm, apply_block if independent else hamiltonian, run)


def solve_z(hessian, rhs, gaps, *, comm=None):
    """Static orbital response in the full occupied–virtual space, starting from Z=0."""
    n = rhs.size
    preconditioner = inverse_diagonal(gaps) if gaps is not None else None

    def solve(op):
        return solve_linear(op, rhs, method="minres", preconditioner=preconditioner,
                            initial_guess=np.zeros_like(rhs), tol=1e-14, maxiter=max(100, 5*n),
                            atol=1e-10*max(1., np.linalg.norm(rhs)))

    if isinstance(hessian, np.ndarray):
        return solve(hessian)
    return collective_solver(comm, hessian, lambda apply: solve(LinearOperator((n, n), matvec=apply, dtype=rhs.dtype)))
