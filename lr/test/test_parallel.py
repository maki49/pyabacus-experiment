"""Run with mpiexec -n 2 python -m unittest lr.test.test_parallel to exercise MPI workers."""

import ctypes
import os
import unittest
from unittest.mock import Mock, patch

import numpy as np
from mpi4py import MPI

from lr.parallel import configure_device, lowest_roots_mpi


def cuda_runtime(count):
    def get_device_count(output):
        ctypes.cast(output, ctypes.POINTER(ctypes.c_int))[0] = count
        return 0

    return Mock(cudaGetDeviceCount=get_device_count, cudaSetDevice=Mock(return_value=0))


class TestParallel(unittest.TestCase):
    def test_cuda_device(self):
        from pyabacus.ModuleGint import _gint_pack

        world = MPI.COMM_WORLD
        node = world.Split_type(MPI.COMM_TYPE_SHARED, key=world.rank)
        local = node.rank
        node.Free()
        ordered = world.Split(color=0, key=-world.rank)
        singleton = world.Split(color=world.rank, key=0)
        env = dict(os.environ)
        for key in ('OMPI_COMM_WORLD_LOCAL_RANK', 'MPI_LOCALRANKID',
                    'MV2_COMM_WORLD_LOCAL_RANK', 'PALS_LOCAL_RANKID'):
            env.pop(key, None)
        try:
            for name, comm in [('world', world), ('reordered', ordered), ('singleton', singleton)]:
                for devices, launch_rank in [(2, True), (1, True), (2, False)]:
                    with self.subTest(group=name, devices=devices, launch_rank=launch_rank):
                        runtime = cuda_runtime(devices)
                        settings = env.copy()
                        if launch_rank:
                            # A one-process job can inherit stale node numbering from its parent.
                            settings['MPI_LOCALRANKID'] = str(local if world.size > 1 else 1)
                        with patch.dict(os.environ, settings, clear=True), patch.object(
                            ctypes, 'CDLL', return_value=runtime
                        ) as load:
                            configure_device(comm, 'cuda')
                        load.assert_called_once_with(_gint_pack.__file__)
                        selected = runtime.cudaSetDevice.call_args.args[0]
                        expected = local % devices if launch_rank and world.size > 1 else 0
                        self.assertEqual(world.allgather(selected), world.allgather(expected))
        finally:
            singleton.Free()
            ordered.Free()

    def test_missing_gpu_reaches_every_rank(self):
        from pyabacus.ModuleGint import _gint_pack

        comm = MPI.COMM_WORLD
        failed_rank = comm.size - 1
        runtime = cuda_runtime(0 if comm.rank == failed_rank else 2)
        expected = f'CUDA selection on rank {failed_rank}: no visible CUDA device'
        with patch.object(ctypes, 'CDLL', return_value=runtime) as load:
            with self.assertRaisesRegex(RuntimeError, expected):
                configure_device(comm, 'cuda')
        load.assert_called_once_with(_gint_pack.__file__)
        comm.Barrier()

    @unittest.skipIf(MPI.COMM_WORLD.size < 2, 'requires an MPI worker')
    def test_single_root_distributes_trial_columns(self):
        from lr.solvers import casida_roots

        comm = MPI.COMM_WORLD
        n = 8*comm.size
        gaps = np.linspace(1., 2., n)
        a = np.diag(gaps) + 0.02
        calls = 0

        def apply(x):
            nonlocal calls
            calls += 1
            return a @ x

        roots, _, _ = casida_roots(apply, gaps[None, :], 1, 1e-10, comm=comm, independent=True)
        np.testing.assert_allclose(roots[0], np.linalg.eigvalsh(a)[0], atol=1e-12)
        self.assertTrue(all(comm.allgather(calls)))

    @unittest.skipIf(MPI.COMM_WORLD.size < 2, 'requires an MPI worker')
    def test_matvec_worker_failure_releases_all_ranks(self):
        comm = MPI.COMM_WORLD
        for dimension in [4, 20]:  # Dense columns and iterative trial vectors.
            with self.subTest(dimension=dimension):
                gaps = np.arange(1., dimension+1)

                def apply(vector):
                    if comm.rank == 1:
                        raise ValueError('injected matvec error')
                    return gaps * vector

                with self.assertRaisesRegex(RuntimeError, 'rank 1: ValueError: injected matvec error'):
                    lowest_roots_mpi(comm, apply, gaps, nroots=2, tol=1e-10)
                comm.Barrier()





class TestSlabFFT(unittest.TestCase):
    @unittest.skipUnless(MPI.COMM_WORLD.size > 1, "requires mpiexec")
    def test_collective_action_error(self):
        from lr.domain import collective_solver
        comm = MPI.COMM_WORLD
        def fail(x):
            if comm.rank == 1:
                raise ValueError("bad matrix")
            return x
        with self.assertRaisesRegex(RuntimeError, "bad matrix"):
            collective_solver(comm, fail, lambda apply: apply(np.ones(2)))
        comm.Barrier()

    def test_uneven_scalar_and_vector(self):
        from lr.domain import GridDomain
        comm = MPI.COMM_WORLD
        mesh = (2*comm.size+1, 3*comm.size+1, 7)
        grid = GridDomain(mesh, comm)
        rng = np.random.default_rng(72)
        for shape in [mesh, (*mesh, 3)]:
            a = rng.normal(size=shape)
            local = a[grid.real_slice]
            result = grid.fftn(local)
            expected = np.fft.fftn(a, axes=(0, 1, 2))[grid.reciprocal_slice]
            np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(grid.ifftn(result), local, rtol=1e-12, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
