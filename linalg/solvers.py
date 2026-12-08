"""Local eigensolvers and linear solves. MPI distribution belongs to the supplied operator."""
from operator import index
import warnings

import numpy as np
from scipy import linalg
from scipy.sparse.linalg import LinearOperator, aslinearoperator, eigsh, gmres, lobpcg, minres


class EigenpairConvergenceError(RuntimeError):
    """The returned Ritz vectors failed the true residual check."""


def inverse_diagonal(diagonal):
    """Positive inverse diagonal as an operator on a vector or a block of columns."""
    d = np.asarray(diagonal).ravel()
    if np.iscomplexobj(d) or not np.all(np.isfinite(d)) or np.any(d <= 0):
        raise ValueError("The preconditioner diagonal must be real, finite and positive")
    with np.errstate(over="ignore"):
        inv = 1.0 / d
    if not np.all(np.isfinite(inv)):
        raise ValueError("The inverse diagonal must be finite")

    def apply(x):
        return inv*x if x.ndim == 1 else inv[:, None]*x

    return LinearOperator((d.size, d.size), matvec=apply, matmat=apply, dtype=inv.dtype)


def _check_hermitian(a):
    if not np.allclose(a, a.conj().T, rtol=1e-9, atol=1e-10):
        raise ValueError("The eigenproblem matrix is not Hermitian")


def _dense_eigenpairs(matrix, op, k):
    n = op.shape[0]
    a = matrix if isinstance(matrix, np.ndarray) else op @ np.eye(n, dtype=op.dtype)
    _check_hermitian(a)
    if k == n:
        roots, vectors = np.linalg.eigh(a)
    else:
        roots, vectors = linalg.eigh(a, subset_by_index=(0, k-1))
    return roots, vectors, a @ vectors


def _lobpcg_eigenpairs(matrix, op, k, initial_guess, preconditioner, tol, maxiter):
    n = op.shape[0]
    guess = np.asarray(initial_guess)
    if guess.ndim != 2 or guess.shape[0] != n or not k <= guess.shape[1] <= n//5:
        raise ValueError(f"lobpcg needs between {k} and {n//5} initial columns of length {n}")
    # SciPy orthonormalizes and updates its work array in place.
    guess = guess.astype(np.result_type(op.dtype, guess.dtype, float), copy=True)
    reached = np.any(guess != 0, axis=1)

    def multiply(x):
        y = op @ x
        if not reached.all():
            magnitude = np.abs(y.reshape(n, -1))
            reached[:] |= np.any(magnitude > np.finfo(magnitude.dtype).eps * magnitude.max(axis=0), axis=1)
        return y

    while True:
        with warnings.catch_warnings():
            # SciPy warns on its stopping estimate. Check the returned eigenpairs below.
            warnings.filterwarnings("ignore", message=r"(Exited |Failed at iteration ).*", category=UserWarning)
            roots, vectors = lobpcg(multiply, guess, M=preconditioner, largest=False, tol=tol,
                                    maxiter=200 if maxiter is None else maxiter)
        roots, vectors = roots[:k], vectors[:, :k]
        applied = multiply(vectors)
        if reached.all():
            return roots, vectors, applied
        # A sparse starting block can be entirely confined to a symmetry sector,
        # with zero residual even when a lower root exists elsewhere.
        if isinstance(matrix, np.ndarray) or n < 10*k:
            return _dense_eigenpairs(matrix, op, k)
        missing = np.flatnonzero(~reached)[:k]
        guess = np.zeros((n, k+len(missing)), dtype=vectors.dtype)
        guess[:, :k] = vectors
        guess[missing, k+np.arange(len(missing))] = 1
        reached[missing] = True


def hermitian_eigenpairs(matrix, nroots, *, method="auto", preconditioner=None, initial_guess=None,
                         tol=1e-10, maxiter=None):
    """Return the lowest eigenvalues, column eigenvectors and true residual norms.

    LOBPCG takes a block of initial columns and an approximate inverse M. ARPACK
    eigsh takes a single starting vector. Dense eigh solves directly. Auto uses
    eigh when the iterative block is too large for the space, otherwise LOBPCG
    for an initial block or an inverse M, and eigsh for a single starting vector.
    """
    op = aslinearoperator(matrix)
    n = op.shape[0]
    k = index(nroots)
    if op.shape != (n, n) or not 1 <= k <= n or not np.isfinite(tol) or tol <= 0:
        raise ValueError("Expected a square operator, a valid root count and a positive tolerance")
    automatic = method == "auto"
    if automatic:
        method = "lobpcg" if preconditioner is not None or np.ndim(initial_guess) == 2 else "eigsh"
    if method not in ("eigh", "lobpcg", "eigsh"):
        raise ValueError(f"Unknown Hermitian eigensolver {method!r}")
    if method == "eigsh" and preconditioner is not None:
        raise ValueError("eigsh takes a mass matrix, use lobpcg for residual preconditioning")
    complex_problem = np.issubdtype(op.dtype, np.complexfloating)
    if k == n or (method == "lobpcg" and n < 5*k) or (method == "eigsh" and complex_problem and k == n-1):
        method = "eigh"

    if method != "eigh" and isinstance(matrix, np.ndarray):
        _check_hermitian(matrix)
    if method == "eigh":
        roots, vectors, applied = _dense_eigenpairs(matrix, op, k)
    elif method == "eigsh":
        if initial_guess is not None and np.shape(initial_guess) != (n,):
            raise ValueError(f"eigsh needs one initial vector of length {n}")
        roots, vectors = eigsh(op, k=k, which="SA", tol=tol, maxiter=maxiter, v0=initial_guess)
        order = np.argsort(roots)
        roots, vectors = roots[order], vectors[:, order]
        if complex_problem:
            # Complex ARPACK may return nonorthogonal partners at a repeated eigenvalue.
            vectors, _ = np.linalg.qr(vectors)
        applied = op @ vectors
        if complex_problem:
            roots, rotation = np.linalg.eigh(vectors.conj().T @ applied)
            vectors, applied = vectors @ rotation, applied @ rotation
    else:
        roots, vectors, applied = _lobpcg_eigenpairs(matrix, op, k, initial_guess, preconditioner, tol, maxiter)
    residual = np.linalg.norm(applied - vectors*roots, axis=0)
    roundoff = 50*np.finfo(roots.dtype).eps*np.maximum(1., np.abs(roots))
    if not np.all(np.isfinite(residual)) or np.any(residual > tol + roundoff):
        if automatic and method != "eigh" and isinstance(matrix, np.ndarray):
            return hermitian_eigenpairs(matrix, k, method="eigh", tol=tol)
        raise EigenpairConvergenceError(f"{method} eigenpair residual {np.max(residual):.3g} exceeds tolerance")
    return roots, vectors, residual


def solve_linear(matrix, rhs, *, method, preconditioner=None, initial_guess=None,
                 tol=1e-10, atol=0., maxiter=None, callback=None):
    """Solve A x = rhs. M applies an approximate inverse; x0 is in solution coordinates.

    MINRES uses its native relative stopping criterion, with atol also checked
    on the true residual. GMRES reports preconditioned residual norms to callback.
    """
    rhs = np.asarray(rhs)
    if not np.isfinite(tol) or tol <= 0 or not np.isfinite(atol) or atol < 0:
        raise ValueError("Invalid linear solver tolerances")
    if method == "solve":
        if preconditioner is not None or initial_guess is not None:
            raise ValueError("The direct solve takes neither a preconditioner nor an initial guess")
        return linalg.solve(matrix, rhs)
    op = aslinearoperator(matrix)
    if rhs.shape not in ((op.shape[0],), (op.shape[0], 1)):
        raise ValueError("Iterative linear solves require one right-hand side")
    rhs = rhs.reshape(-1)
    options = dict(M=preconditioner, x0=initial_guess, rtol=tol, maxiter=maxiter, callback=callback)
    if method == "minres":
        if np.issubdtype(op.dtype, np.complexfloating) or np.iscomplexobj(rhs) or np.iscomplexobj(initial_guess):
            raise ValueError("SciPy MINRES requires a real symmetric system")
        x, info = minres(op, rhs, **options)
    elif method == "gmres":
        x, info = gmres(op, rhs, atol=atol, callback_type="pr_norm", **options)
    else:
        raise ValueError(f"Unknown linear solver {method!r}")
    if info:
        raise RuntimeError(f"{method} did not converge (info={info})")
    residual = np.linalg.norm(op @ x - rhs)
    if not np.isfinite(residual) or residual > max(atol, tol*np.linalg.norm(rhs)) * (1 + 1e-8):
        raise RuntimeError(f"{method} true residual {residual:.3g} exceeds tolerance")
    return x
