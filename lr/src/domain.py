"""Real x slabs, reciprocal y slabs, and collective response operators."""
from math import isqrt
from operator import index

import numpy as np
from scipy.sparse.linalg import LinearOperator, eigsh, minres

from lr.parallel import root_call


class GridDomain:
    def __init__(self, mesh, comm=None):
        self.mesh = tuple(mesh)
        self.comm = comm
        self.size = comm.size if comm is not None else 1
        # Parallel_Blkcyclic::init_grid without swap_grid uses the closest factors, Pr <= Pc.
        pr = isqrt(self.size)
        while self.size % pr:
            pr -= 1
        self.process_grid = (pr, self.size // pr)
        rank = comm.rank if comm is not None else 0
        if self.size > min(mesh[:2]):
            raise ValueError('Slab FFT needs at least one x and y plane per rank')
        def slices(n):
            return [slice(i*n//self.size, (i+1)*n//self.size) for i in range(self.size)]
        self.x = slices(mesh[0])
        self.y = slices(mesh[1])
        self.real_slice = (self.x[rank], slice(None), slice(None))
        self.reciprocal_slice = (slice(None), self.y[rank], slice(None))

    def miller(self):
        axes = [(np.fft.fftfreq(n)*n)[s] for n, s in zip(self.mesh, self.reciprocal_slice)]
        return np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1)

    def sum(self, value):
        if self.size == 1:
            return value
        if np.isscalar(value):
            return self.comm.allreduce(value)
        a = np.ascontiguousarray(value)
        result = np.empty_like(a)
        self.comm.Allreduce(a, result)
        return result

    def _transpose(self, a, forward):
        from mpi4py import MPI
        split, join = (1, 0) if forward else (0, 1)
        outgoing, incoming = (self.y, self.x) if forward else (self.x, self.y)
        chunks = np.split(a, [s.stop for s in outgoing[:-1]], axis=split)
        shapes = [(*a.shape[:join], s.stop-s.start, *a.shape[join+1:]) for s in incoming]
        # After redistribution the split dimension is the local destination range.
        width = outgoing[self.comm.rank].stop - outgoing[self.comm.rank].start
        shapes = [(*s[:split], width, *s[split+1:]) for s in shapes]
        counts = [int(np.prod(s)) for s in shapes]
        buf = np.empty(sum(counts), dtype=np.complex128)
        send = np.concatenate([chunk.ravel() for chunk in chunks]).astype(np.complex128, copy=False)
        self.comm.Alltoallv([send, [c.size for c in chunks], MPI.C_DOUBLE_COMPLEX],
                            [buf, counts, MPI.C_DOUBLE_COMPLEX])
        parts = np.split(buf, np.cumsum(counts)[:-1])
        return np.concatenate([p.reshape(s) for p, s in zip(parts, shapes)], axis=join)

    def fftn(self, a):
        if self.size == 1:
            return np.fft.fftn(a, axes=(0, 1, 2))
        yz = np.fft.fftn(a, axes=(1, 2))
        return np.fft.fft(self._transpose(yz, True), axis=0)

    def ifftn(self, a):
        if self.size == 1:
            return np.fft.ifftn(a, axes=(0, 1, 2))
        x = np.fft.ifft(a, axis=0)
        return np.fft.ifftn(self._transpose(x, False), axes=(1, 2))

    def integrator(self, lattice, sites, species, basis, device='cpu', *, block_size=8):
        from pyabacus.ModuleGint import GridIntegrator, DistributedGridIntegrator
        args = (lattice, sites, species, basis, self.mesh)
        if self.comm is None:
            return GridIntegrator(*args, device=device)
        return DistributedGridIntegrator(*args, comm=self.comm, process_grid=self.process_grid,
                                         block_size=block_size, device=device, grid_slice=self.real_slice)

    def density(self, grid, dm):
        if self.comm is not None:
            dm = dm[np.ix_(grid.rows, grid.cols)]
        return grid.density(dm)

    def orbital_density(self, grid, left, amplitude, right):
        if self.comm is not None:
            left, right = left[grid.rows], right[grid.cols]
        return grid.density(left @ amplitude @ right.T)

    def project(self, grid, potential, left, right):
        if self.comm is not None:
            left, right = left[grid.rows], right[grid.cols]
        return self.sum(left.T @ grid.local_matrix(potential) @ right)

    def ao_axes(self, grid, coeff):
        """Coefficient rows used on either side of a local AO fragment."""
        if self.comm is None:
            return coeff, coeff
        return coeff[grid.rows], coeff[grid.cols]

    def global_layout(self, grid):
        if self.comm is None:
            return grid.block_layout
        local = [(*key, 0, 0, 0) for key in grid.block_shapes]

        if self.size == 1:
            return local
        keys = [b[:3] for b in local]
        batches = self.comm.gather(keys, root=0)
        if self.comm.rank == 0:
            return [(*key, 0, 0, 0) for key in sorted(set().union(*batches))]
        return None


def collective_solver(comm, action, solve):
    """Drive the SciPy solver on rank zero; each matvec is evaluated collectively."""
    def evaluate(x):
        try:
            value = action(x)
            error = None
        except Exception as exc:
            value, error = None, f"rank {comm.rank}: {type(exc).__name__}: {exc}"
        for error in comm.allgather(error):
            if error is not None:
                raise RuntimeError(error)
        return value

    def driver():
        def apply(x):
            comm.bcast(x, root=0)
            return evaluate(x)
        try:
            return solve(apply)
        finally:
            comm.bcast(None, root=0)
    if comm.size == 1:
        return solve(action)
    if comm.rank:
        while True:
            x = comm.bcast(None, root=0)
            if x is None:
                break
            try:
                evaluate(x)
            except RuntimeError:
                # The driver also received the error and will broadcast the stop marker.
                continue
    return root_call(comm, driver)


def dense_roots(matrix, k):
    if np.iscomplexobj(matrix) and not np.allclose(matrix, matrix.conj().T, rtol=1e-9, atol=1e-10):
        raise ValueError("The complex TDA matrix is not Hermitian")
    roots, vec = np.linalg.eigh(matrix)
    roots, vec = roots[:k], vec[:, :k]
    return roots, vec, np.linalg.norm(matrix @ vec-vec*roots, axis=0)


def collective_roots(comm, action, n, k, tol, *, dtype=float):
    k = index(k)
    if not 1 <= k <= n or not np.isfinite(tol) or tol <= 0:
        raise ValueError('Invalid root count or eigensolver tolerance')

    def solve(apply):
        is_complex = np.issubdtype(dtype, np.complexfloating)
        if k == n or (is_complex and (k == n-1 or n <= min(64, 5*k))):
            eye = np.eye(n, dtype=dtype)
            matrix = np.column_stack([apply(v) for v in eye])
            return dense_roots(matrix, k)
        op = LinearOperator((n, n), matvec=apply, dtype=dtype)
        roots, vec = eigsh(op, k=k, which='SA', tol=tol, v0=np.arange(1., n+1))
        order = np.argsort(roots)
        roots, vec = roots[order], vec[:, order]
        if is_complex:
            # Complex ARPACK can return nonorthogonal partners of a degenerate root.
            vec, _ = np.linalg.qr(vec)
        applied = np.column_stack([apply(v) for v in vec.T])
        if is_complex:
            roots, rotation = np.linalg.eigh(vec.conj().T @ applied)
            vec, applied = vec @ rotation, applied @ rotation
        residual = np.linalg.norm(applied-vec*roots, axis=0)
        return roots, vec, np.array(residual)
    return collective_solver(comm, action, solve)


def collective_z(comm, action, rhs):
    def solve(apply):
        n = len(rhs)
        op = LinearOperator((n, n), matvec=apply, dtype=float)
        z, info = minres(op, rhs, rtol=1e-14, maxiter=max(100, 5*n))
        if info or np.linalg.norm(apply(z)-rhs) > 1e-10*max(1., np.linalg.norm(rhs)):
            raise RuntimeError('Z-vector iteration failed the residual check')
        return z
    return collective_solver(comm, action, solve)
