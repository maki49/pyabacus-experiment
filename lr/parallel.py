"""MPI tasks for closed-shell Gamma LR calculations on replicated AO grids."""

import os

import numpy as np


class _Serial:
    rank = 0
    size = 1


def get_comm(comm=None):
    if comm is not None:
        return comm
    try:
        from mpi4py import MPI
    except ModuleNotFoundError as error:
        if error.name != 'mpi4py':
            raise
        if any(int(os.environ.get(key, '1')) > 1
               for key in ('PMI_SIZE', 'PMIX_JOB_SIZE', 'OMPI_COMM_WORLD_SIZE')):
            raise RuntimeError('Install mpi4py for a multi-process LR run') from error
        return _Serial()
    return MPI.COMM_WORLD


def root_call(comm, function, *, buffers=False):
    """Execute once and return the result everywhere. Use buffers for large RI arrays."""
    if comm.size == 1:
        return function()
    error, value = None, None
    if comm.rank == 0:
        try:
            value = function()
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
    error = comm.bcast(error, root=0)
    if error is not None:
        raise RuntimeError(f'LR rank 0 failed: {error}')
    if buffers:
        from mpi4py.util import pkl5
        return pkl5.Intracomm(comm).bcast(value, root=0)
    return comm.bcast(value, root=0)


def map_tasks(comm, count, function):
    """Evaluate each independent index on one rank; return in input order everywhere."""
    if comm.size == 1:
        return [function(i) for i in range(count)]
    error, local = None, []
    try:
        for index in range(comm.rank, count, comm.size):
            local.append(function(index))
    except Exception as exc:
        error = f'LR task {index} on rank {comm.rank}: {type(exc).__name__}: {exc}'
    batches = comm.allgather((error, local))
    ordered = [None] * count
    for rank, (error, values) in enumerate(batches):
        if error is not None:
            raise RuntimeError(error)
        ordered[rank::comm.size] = values
    return ordered


def configure_device(comm, device):
    """Use the same visible CUDA device as LibDDLA 0.0.7 on MPI.COMM_SELF."""
    if device != 'cuda':
        return
    import ctypes
    from mpi4py import MPI

    # DDLA selects again when LibRI creates its GPU queue. A reordered LR
    # communicator must retain the launcher's node-local process numbering.
    local_rank = 0
    if MPI.COMM_WORLD.size > 1:
        for key in ('OMPI_COMM_WORLD_LOCAL_RANK', 'MPI_LOCALRANKID',
                    'MV2_COMM_WORLD_LOCAL_RANK', 'PALS_LOCAL_RANKID'):
            try:
                rank = int(os.environ[key])
            except (KeyError, ValueError):
                continue
            if rank >= 0:
                local_rank = rank
                break
    error = None
    try:
        from pyabacus.ModuleGint import _gint_pack
        runtime = ctypes.CDLL(_gint_pack.__file__)
        count = ctypes.c_int()
        if runtime.cudaGetDeviceCount(ctypes.byref(count)) or count.value == 0:
            raise RuntimeError('no visible CUDA device')
        index = local_rank % count.value
        if runtime.cudaSetDevice(index):
            raise RuntimeError(f'cudaSetDevice({index}) failed')
    except (ImportError, OSError, AttributeError, RuntimeError) as exc:
        error = f'CUDA selection on rank {comm.rank}: {exc}'
    for message in comm.allgather(error):
        if message is not None:
            raise RuntimeError(message)


def lowest_roots_mpi(comm, matvec, gaps, nroots, tol):
    """Solve the replicated transition problem, distributing independent operator applications."""
    from scipy.linalg import eigh
    from scipy.sparse.linalg import LinearOperator, eigsh, lobpcg
    import warnings

    gaps = np.asarray(gaps).ravel()
    n = gaps.size
    if not isinstance(nroots, (int, np.integer)) or not 1 <= nroots <= n:
        raise ValueError('nroots must be an integer within the transition space')
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError('the eigensolver tolerance must be positive and finite')

    # LOBPCG falls back to a full solve at this block-to-dimension ratio.
    if n <= 5*nroots:
        def column(i):
            x = np.zeros(n)
            x[i] = 1.
            return matvec(x)

        columns = map_tasks(comm, n, column)

        def diagonalize():
            matrix = np.column_stack(columns)
            roots, vectors = eigh(matrix, subset_by_index=(0, nroots-1))
            residual = np.linalg.norm(matrix @ vectors - vectors*roots, axis=0)
            return roots, vectors, residual

        return root_call(comm, diagonalize)

    def evaluate(block):
        columns = map_tasks(comm, block.shape[1], lambda j: matvec(block[:, j]))
        return np.column_stack(columns)

    if comm.rank != 0:
        while True:
            block = comm.bcast(None, root=0)
            if block is None:
                break
            try:
                evaluate(block)
            except RuntimeError:
                # The driver receives the same task error and releases every worker below.
                continue
        return root_call(comm, None)

    def iterate():
        def apply(x):
            block = np.asarray(x).reshape(n, -1)
            if comm.size > 1:
                comm.bcast(block, root=0)
            result = evaluate(block)
            return result[:, 0] if x.ndim == 1 else result

        operator = LinearOperator((n, n), matvec=apply, matmat=apply, dtype=float)
        try:
            # Extra trial vectors let multiple ranks work even for a single requested root.
            block_size = max(nroots, min(comm.size, n//5))
            guess = np.random.default_rng(0).standard_normal((n, block_size))
            guess[np.argsort(gaps)[:block_size], np.arange(block_size)] += np.sqrt(n)
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', message=r'Exited .*', category=UserWarning)
                roots, vectors = lobpcg(operator, guess, largest=False, tol=tol, maxiter=200)
            roots, vectors = roots[:nroots], vectors[:, :nroots]
            residual = np.linalg.norm(apply(vectors)-vectors*roots, axis=0)
            if np.any(residual > max(tol, 50*np.finfo(float).eps)) or not np.isfinite(residual).all():
                roots, vectors = eigsh(operator, k=nroots, which='SA', tol=tol, v0=np.arange(1., n+1))
                residual = np.linalg.norm(apply(vectors)-vectors*roots, axis=0)
            return roots, vectors, residual
        finally:
            if comm.size > 1:
                comm.bcast(None, root=0)

    return root_call(comm, iterate)
