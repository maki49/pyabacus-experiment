"""Real AO exchange using ABACUS local-RI coefficients and Coulomb blocks."""

from pathlib import Path

import numpy as np
from mpi4py import MPI

from ._layout import collective_layout as _collective_layout
from ._exchange import _Exchange, cuda_compiled


def _real(array, name):
    values = np.asarray(array)
    if values.dtype.kind not in "fiu":
        raise ValueError(f"{name} must contain real numbers")
    values = np.ascontiguousarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must be finite")
    return values


def _check_thresholds(c_threshold, v_threshold):
    for threshold in (c_threshold, v_threshold):
        if not np.isfinite(threshold) or threshold < 0:
            raise ValueError("RI geometry thresholds must be finite and nonnegative")


def _communicator(comm):
    if MPI.Is_finalized() or not MPI.Is_initialized():
        raise RuntimeError("RIExchange requires an active MPI runtime")
    comm = MPI.COMM_SELF if comm is None else comm
    if not isinstance(comm, MPI.Intracomm) or comm == MPI.COMM_NULL:
        raise ValueError("comm must be an active MPI intracommunicator")
    # LibComm's send, receive and completion threads enter MPI concurrently,
    # even when LibRI redistributes the tensors only within COMM_SELF.
    provided = MPI.Query_thread()
    if comm.size > 1:
        provided = comm.allreduce(provided, op=MPI.MIN)
    if provided < MPI.THREAD_MULTIPLE:
        raise RuntimeError("LibRI requires MPI_THREAD_MULTIPLE. Initialize MPI with "
                           "thread support before constructing RIExchange "
                           "(mpi4py defaults to MPI4PY_RC_THREAD_LEVEL=multiple).")
    return comm


def _on_root(comm, read, *, broadcast):
    """Validate on the input owner before peers enter the next RI collective."""
    if comm.size == 1:
        return read()
    value = None
    error = None
    if comm.rank == 0:
        try:
            value = read()
        except Exception as exc:
            error = exc
    error, shared = comm.bcast((error, value if broadcast else None), root=0)
    if error is not None:
        raise error
    return shared if broadcast else value


def _geometry(lattice, positions, nao_per_atom, c_threshold, v_threshold, device):
    lattice = _real(lattice, "lattice")
    positions = _real(positions, "positions")
    counts = np.asarray(nao_per_atom)
    if counts.ndim != 1 or counts.dtype.kind not in "iu" or not counts.size or np.any(counts <= 0):
        raise ValueError("nao_per_atom must contain positive integer counts")
    if lattice.shape != (3, 3) or np.linalg.det(lattice) == 0.:
        raise ValueError("lattice must be a nonsingular 3x3 matrix")
    if positions.shape != (counts.size, 3):
        raise ValueError("positions must contain one Cartesian row per atom")
    _check_thresholds(c_threshold, v_threshold)
    return lattice, positions, counts.tolist(), c_threshold, v_threshold, device


def _read_blocks(path, coefficients, nat):
    # ABACUS writes row and column atom indices starting at one. Only the
    # shape of each individual block is authoritative for a sparse data set.
    result = {}
    with path.open() as stream:
        header = stream.readline().split()
        if len(header) != 2 or int(header[0]) != nat:
            raise ValueError(f"Expected a single-rank {nat}-atom tensor file: {path}")
        int(header[1])
        words = (word for line in stream for word in line.split())
        for first in words:
            try:
                i, j = int(first) - 1, int(next(words)) - 1
                cell = tuple(int(next(words)) for _ in range(3))
                dims = tuple(int(next(words)) for _ in range(3 if coefficients else 2))
                if min(dims) < 1 or not (0 <= i < nat and 0 <= j < nat):
                    raise ValueError(f"Invalid block dimensions or atom indices in {path}")
                # Text order is AO_i, AO_j, auxiliary_i for coefficients.
                number = 1
                for length in dims:
                    number *= length
                values = np.fromiter(words, dtype=np.float64, count=number).reshape(dims)
                key = (i, j, cell)
                if key in result:
                    raise ValueError(f"Duplicate block {key} in {path}")
                result[key] = np.moveaxis(values, 2, 0) if coefficients else values
            except (StopIteration, RuntimeError, ValueError) as exc:
                raise ValueError(f"Invalid or truncated real tensor block in {path}: {exc}") from exc
    if not result:
        raise ValueError(f"No tensor blocks in {path}")
    return result


def read_ri_blocks(output, nat):
    """Return coefficient and metric dictionaries from single-rank ABACUS text output."""
    output = Path(output)
    return _read_blocks(output / "Cs", True, nat), _read_blocks(output / "Vs", False, nat)


class PeriodicRIExchange:
    """Real BvK exchange with the same (i,j,R) block convention as pyabacus.

    With partitioned=True each rank supplies Cs, Vs and P for its contiguous
    first-atom partition and receives K for that partition. Otherwise rank
    zero supplies all inputs and the returned K is replicated.
    """

    def __init__(self, lattice, positions, nao_per_atom, Cs, Vs, period, *,
                 c_threshold=0., v_threshold=0., device="cpu", comm=None, partitioned=False):
        self._comm = _communicator(comm)

        def settings():
            repeat = np.asarray(period)
            if repeat.shape != (3,) or repeat.dtype.kind not in "iu" or np.any(repeat < 1):
                raise ValueError("Expected three positive integer BvK periods")
            return (*_geometry(lattice, positions, nao_per_atom, c_threshold, v_threshold, device),
                    repeat.tolist(), partitioned)

        lat, sites, counts, ct, vt, device, repeat, split = _on_root(self._comm, settings, broadcast=True)
        self._native = _Exchange(lat, sites, counts, Cs, Vs, ct, vt, device, self._comm.py2f(),
                                 split, (0, 0), repeat)

    def apply_exchange(self, density):
        """Contract real single-spin P(i,j,R) into signed K(i,j,R) in Ry.

        Supply each residue class once. The output uses the nearest image of
        j relative to i as in ABACUS. Multiply the hybrid fraction externally.
        """
        return self._native.apply_periodic(density)


class RIExchange:
    """Real-Gamma, closed-shell singlet TDA exchange.

    lattice rows and Cartesian atom positions have the same units (Bohr).
    nao_per_atom, atom indices, and both axes of each density matrix follow
    ABACUS orbital order. Keys for Cs and Vs are (i,j,(Rx,Ry,Rz)) with
    zero-based atoms and the source lattice image. Each C array has shape
    (naux_i,nao_i,nao_j), each V array (naux_i,naux_j).

    With comm=None each rank operates independently on MPI.COMM_SELF.
    With a multi-rank intracommunicator every method is collective in the
    same order. By default rank zero supplies the density and every rank receives
    the full exchange matrix. Set process_grid=(Pr,Pc) and block_size=b on
    every member for 2D block-cyclic AO input and output (row-major ranks, AO
    block (0,0) on rank 0). rows and cols give the local global AO indices.
    partitioned=True independently selects first-atom shards of Cs, Vs and
    their derivatives (as returned by pyabacus).
    Keep the communicator active for the lifetime of this object.
    """

    def __init__(self, lattice, positions, nao_per_atom, Cs, Vs, *,
                 c_threshold=0., v_threshold=0., device="cpu", comm=None, partitioned=False,
                 process_grid=None, block_size=None):
        self._comm = _communicator(comm)
        lattice, positions, counts, ct, vt, device = _on_root(
            self._comm, lambda: _geometry(lattice, positions, nao_per_atom, c_threshold, v_threshold, device),
            broadcast=True)
        if self._comm.size > 1:
            partitioned = self._comm.bcast(partitioned, root=0)
        self._layout = _collective_layout(self._comm, counts, process_grid, block_size)
        grid = self._layout.grid if self._layout else (0, 0)
        self._native = _Exchange(lattice, positions, counts, Cs, Vs, ct, vt,
                                 device, self._comm.py2f(), partitioned, grid, (1, 1, 1))

    @property
    def rows(self):
        """Global AO rows in local order for block-cyclic input and output."""
        return self._layout.rows if self._layout else None

    @property
    def cols(self):
        """Global AO columns in local order for block-cyclic input and output."""
        return self._layout.cols if self._layout else None

    @classmethod
    def from_files(cls, output, lattice, positions, nao_per_atom, *,
                   c_threshold=0., v_threshold=0., device="cpu", comm=None, process_grid=None, block_size=None):
        """Read real OUT.*/Cs and Vs from a single-rank ABACUS producer on rank zero."""
        comm = _communicator(comm)
        blocks = _on_root(comm, lambda: read_ri_blocks(output, len(nao_per_atom)), broadcast=False)
        Cs, Vs = blocks if comm.rank == 0 else (None, None)
        return cls(lattice, positions, nao_per_atom, Cs, Vs,
                   c_threshold=c_threshold, v_threshold=v_threshold, device=device, comm=comm,
                   process_grid=process_grid, block_size=block_size)

    def apply_exchange(self, density):
        """Return the signed AO exchange response in Ry for exchange fraction one.

        Pass P = C_occ @ X @ C_virt.T, with no extra occupation or spin factor.
        With a layout, supply only this rank's P[np.ix_(rows, cols)] rectangle
        and project the returned local H with a sum over ranks.
        """
        if self._layout:
            return self._layout.to_ao(self._native.apply(self._layout.to_atoms(density)))
        h = self._native.apply(density)
        if self._comm.size > 1:
            self._comm.Allreduce(MPI.IN_PLACE, h, op=MPI.SUM)
        return h

    def set_derivatives(self, dCs, dVs, *, c_threshold=0., v_threshold=0.):
        """Load relative second-center Cartesian derivatives (three block dictionaries)."""
        def thresholds():
            _check_thresholds(c_threshold, v_threshold)
            return c_threshold, v_threshold

        ct, vt = _on_root(self._comm, thresholds, broadcast=True)
        self._native.set_derivatives(dCs, dVs, ct, vt)

    def exchange_force(self, left, right):
        """Return -d/dR sum(left * apply_exchange(right)) at fixed real AO densities.

        The (natoms, 3) result is in Ry/Bohr at unit exchange weight. Supply the
        spin and energy prefactors for the desired closed-shell force term.
        """
        # LibRI cal_force already reduces the atom forces across its communicator.
        if self._layout:
            identical = self._comm.allreduce(left is right, op=MPI.LAND)
            left = self._layout.to_atoms(left)
            right = left if identical else self._layout.to_atoms(right)
        return self._native.exchange_force(left, right)
