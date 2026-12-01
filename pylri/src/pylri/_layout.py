"""Private redistribution between block-cyclic AO fragments and whole LibRI atom pairs."""
from operator import index

import numpy as np
from mpi4py import MPI


def collective_layout(comm, counts, process_grid, block_size):
    """Agree on the layout before entering LibRI or exchanging buffers."""
    choice = error = None
    try:
        if process_grid is not None or block_size is not None:
            pr, pc = map(index, process_grid)
            width = index(block_size)
            if min(pr, pc, width) < 1 or pr*pc != comm.size:
                raise ValueError("invalid AO process grid or block size")
            choice = (pr, pc, width)
    except (TypeError, ValueError, OverflowError) as exc:
        error = str(exc)
    choices = comm.allgather((choice, error))
    for layout, error in choices:
        if error is not None:
            raise ValueError(error)
        if layout != choices[0][0]:
            raise ValueError("AO distribution differs across communicator members")
    return _ExchangeLayout(counts, comm, *choice) if choice else None


class _ExchangeLayout:
    def __init__(self, counts, comm, pr, pc, b):
        self.comm = comm
        self.grid = (pr, pc)
        # Both layouts order local axes by global AO index. The intersection
        # with each peer therefore has the same order at sender and receiver.
        ao = np.arange(sum(counts))
        atom = np.repeat(np.arange(len(counts)), counts)
        ir, ic = divmod(comm.rank, pc)
        self.rows = ao[ao//b % pr == ir]
        self.cols = ao[ao//b % pc == ic]
        self.rows.setflags(write=False)
        self.cols.setflags(write=False)
        atom_rows = ao[atom % pr == ir]
        atom_cols = ao[atom % pc == ic]
        self.ao_shape = (self.rows.size, self.cols.size)
        self.atom_shape = (atom_rows.size, atom_cols.size)

        def indices(row_owner, col_owner):
            parts = []
            for rank in range(comm.size):
                row, col = divmod(rank, pc)
                u = np.flatnonzero(row_owner == row)
                v = np.flatnonzero(col_owner == col)
                parts.append((u[:, None]*col_owner.size + v).ravel())
            return np.concatenate(parts), [part.size for part in parts]

        self.ao_order = indices(atom[self.rows] % pr, atom[self.cols] % pc)
        self.atom_order = indices(atom_rows//b % pr, atom_cols//b % pc)

    def _move(self, matrix, source, dest, shape):
        buf = np.empty(dest[0].size)
        self.comm.Alltoallv([matrix.ravel()[source[0]], source[1], MPI.DOUBLE],
                            [buf, dest[1], MPI.DOUBLE])
        out = np.empty(shape)
        out.ravel()[dest[0]] = buf
        return out

    def to_atoms(self, density):
        error = None
        try:
            density = np.asarray(density)
            if density.shape != self.ao_shape or density.dtype.kind not in "fiu":
                raise ValueError(f"expected a real local AO density of shape {self.ao_shape}")
            density = np.asarray(density, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            error = str(exc)
        for message in self.comm.allgather(error):
            if message is not None:
                raise ValueError(message)
        return self._move(density, self.ao_order, self.atom_order, self.atom_shape)

    def to_ao(self, matrix):
        return self._move(matrix, self.atom_order, self.ao_order, self.ao_shape)
