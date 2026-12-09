"""Real x slabs, reciprocal y slabs, and collective response operators."""
from math import isqrt

import numpy as np
from scipy.sparse.linalg import LinearOperator

from ao import density as ao_density, two_center_derivatives, vlocal
from linalg import hermitian_eigenpairs
from lr.parallel import collective_solver, root_call
from lr.solvers import solve_z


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
        return ao_density(grid, dm)

    def orbital_density(self, grid, left, amplitude, right):
        if self.comm is not None:
            left, right = left[grid.rows], right[grid.cols]
        return ao_density(grid, left @ amplitude @ right.T)

    def project(self, grid, potential, left, right):
        if self.comm is not None:
            left, right = left[grid.rows], right[grid.cols]
        return self.sum(left.T @ vlocal(grid, potential) @ right)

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


def grid_derivatives(comm, distributed, grid, basis, projectors, lattice, sites, species):
    """Compute local Gamma AO axes on each rank, or broadcast one replicated calculation."""
    args = basis, projectors, lattice, sites, species
    if distributed:
        return two_center_derivatives(*args, grid.block_shapes, grid.rows, grid.cols)
    return root_call(comm, lambda: two_center_derivatives(*args, grid.block_layout), buffers=True)


def dense_roots(matrix, k):
    return hermitian_eigenpairs(matrix, k, method="eigh")


def collective_roots(comm, action, n, k, tol, *, dtype=float):
    """Compatibility entry for generic Hermitian operators without a supplied diagonal."""
    def solve(apply):
        op = LinearOperator((n, n), matvec=lambda x: apply(x.reshape(n)), dtype=dtype)
        return hermitian_eigenpairs(op, k, method="eigsh", initial_guess=np.arange(1., n+1), tol=tol)
    return collective_solver(comm, action, solve)


def collective_z(comm, action, rhs):
    return solve_z(action, rhs, None, comm=comm)
