"""Native LibRI exchange compared with an explicit dense RI calculation."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from mpi4py import MPI
from pylri import PeriodicRIExchange, RIExchange, read_ri_blocks


class TestGammaExchange(unittest.TestCase):
    def setUp(self):
        self.device = os.environ.get("PYLRI_TEST_DEVICE", "cpu")
        self.rng = np.random.default_rng(47)
        self.nao = (1, 2)
        self.naux = (2, 3)
        self.cs, self.vs = {}, {}
        self.home = (0, 0, 0)
        for i in range(2):
            for j in range(2):
                key = (i, j, self.home)
                self.cs[key] = self.rng.normal(size=(self.naux[i], self.nao[i], self.nao[j]))
                self.vs[key] = self.rng.normal(size=(self.naux[i], self.naux[j]))
        image = (0, 1, (1, -1, 0))
        self.cs[image] = self.cs[0, 1, self.home] * .33
        self.vs[image] = self.vs[0, 1, self.home] * .47
        # A periodic metric has the transpose in the reverse atom-image block.
        self.vs[1, 0, (-1, 1, 0)] = self.vs[image].T
        self.vs[1, 0, self.home] = self.vs[0, 1, self.home].T
        for i in range(2):
            key = (i, i, self.home)
            self.vs[key] = self.vs[key] + self.vs[key].T
            self.cs[key] = self.cs[key] + self.cs[key].transpose(0, 2, 1)
        self.geometry = (np.eye(3)*6., [[0., 0., 0.], [1., 2., .5]], self.nao)

    @staticmethod
    def dense_tensors(cs, vs):
        ao = [slice(0, 1), slice(1, 3)]
        aux = [slice(0, 2), slice(2, 5)]
        b = np.zeros((5, 3, 3))
        v = np.zeros((5, 5))
        for (i, j, _), c in cs.items():
            b[aux[i], ao[i], ao[j]] += c
            b[aux[i], ao[j], ao[i]] += c.transpose(0, 2, 1)
        for (i, j, _), block in vs.items():
            v[aux[i], aux[j]] += block
        return b, v

    def test_dense_exchange_with_images(self):
        b, v = self.dense_tensors(self.cs, self.vs)
        exchange = RIExchange(*self.geometry, self.cs, self.vs, device=self.device)
        p = self.rng.normal(size=(3, 3))
        ref = -2*np.einsum('umn,uv,vij,nj->mi', b, v, b, p)
        self.assertGreater(np.max(abs(ref-ref.T)), 1.)
        np.testing.assert_allclose(exchange.apply_exchange(p), ref, atol=1e-11)
        np.testing.assert_allclose(exchange.apply_exchange(1e-9*p), 1e-9*ref, atol=1e-20)
        np.testing.assert_array_equal(exchange.apply_exchange(0.*p), np.zeros_like(p))
        np.testing.assert_allclose(exchange.apply_exchange(-p), -ref, atol=1e-11)

    def test_periodic_exchange(self):
        # Three primitive images, including an oriented off-site C. Compare to
        # an independent dense contraction of the explicitly repeated cell.
        b, v = np.zeros((15, 9, 9)), np.zeros((15, 15))
        slices = (slice(0, 1), slice(1, 3))
        def ao(cell, i):
            return slice(3*cell+slices[i].start, 3*cell+slices[i].stop)
        def aux(cell, i):
            return slice(5*cell, 5*cell+2) if i == 0 else slice(5*cell+2, 5*cell+5)
        p = self.rng.normal(size=(3, 3, 3))
        dm = np.zeros((9, 9))
        for t in range(3):
            for (i, j, r), a in self.cs.items():
                u, w = ao(t, i), ao((t+r[0])%3, j)
                b[aux(t, i), u, w] += a
                b[aux(t, i), w, u] += a.transpose(0, 2, 1)
            for (i, j, r), a in self.vs.items():
                v[aux(t, i), aux((t+r[0])%3, j)] += a
            for r in range(3):
                dm[3*t:3*t+3, 3*r:3*r+3] = p[(r-t)%3]
        ref = -2*np.einsum("umn,uv,vij,nj->mi", b, v, b, dm, optimize=True)
        comm = MPI.COMM_WORLD
        rows = np.array_split(np.arange(2), comm.size)[comm.rank]
        def local(blocks):
            return {key: block for key, block in blocks.items() if key[0] in rows}
        exchange = PeriodicRIExchange(*self.geometry, local(self.cs), local(self.vs), (3, 1, 1),
                                      comm=comm, partitioned=True, device=self.device)
        blocks = {(i, j, (r, 0, 0)): p[r, slices[i], slices[j]]
                  for i in rows for j in range(2) for r in range(3)}
        h = exchange.apply_exchange(blocks)
        self.assertEqual(len(h), 6*len(rows))
        for (i, j, (x, y, z)), block in h.items():
            self.assertIn(i, rows)
            self.assertIn(x, (-1, 0, 1))
            self.assertEqual((y, z), (0, 0))
            np.testing.assert_allclose(block, ref[ao(0, i), ao(x%3, j)], atol=1e-11, rtol=0)

    def test_plain_readonly_geometry_is_snapshotted(self):
        def readonly_views(blocks):
            result = {}
            for key, array in blocks.items():
                view = array.view()
                view.setflags(write=False)
                result[key] = view
            return result

        b, v = self.dense_tensors(self.cs, self.vs)
        exchange = RIExchange(*self.geometry, readonly_views(self.cs), readonly_views(self.vs),
                              device=self.device)
        for array in (*self.cs.values(), *self.vs.values()):
            array.fill(0)
        p = self.rng.normal(size=(3, 3))
        expected = -2 * np.einsum('umn,uv,vij,nj->mi', b, v, b, p)
        np.testing.assert_allclose(exchange.apply_exchange(p), expected, atol=1e-11)

    def test_derivative_different_directed_densities_and_images(self):
        exchange = RIExchange(*self.geometry, self.cs, self.vs, device=self.device)
        left, right = self.rng.normal(size=(2, 3, 3))
        with self.assertRaisesRegex(RuntimeError, "set_derivatives"):
            exchange.exchange_force(left, right)
        dc = tuple({key: self.rng.normal(size=c.shape) for key, c in self.cs.items()}
                   for _ in range(3))
        dv = tuple({key: self.rng.normal(size=v.shape) for key, v in self.vs.items()}
                   for _ in range(3))
        for axis in range(3):
            for i in range(2):
                dc[axis][i, i, self.home].fill(0.)
                dv[axis][i, i, self.home].fill(0.)
            for i, j, image in self.vs:
                if i < j:
                    reverse = tuple(-x for x in image)
                    dv[axis][j, i, reverse] = -dv[axis][i, j, image].T
        h_before = exchange.apply_exchange(right)
        exchange.set_derivatives(dc, dv)
        step = 1e-5
        for outer in (left, right, right.copy()):
            force = exchange.exchange_force(outer, right)
            for atom in range(2):
                for axis in range(3):
                    def energy(offset):
                        def displaced(data, grad):
                            return {k: t + offset*((k[1] == atom) - (k[0] == atom))*grad[k]
                                    for k, t in data.items()}
                        b, v = self.dense_tensors(displaced(self.cs, dc[axis]), displaced(self.vs, dv[axis]))
                        return -2*np.einsum("mi,umn,uv,vij,nj->", outer, b, v, b, right)
                    fd = (energy(-step)-energy(step))/(2*step)
                    np.testing.assert_allclose(force[atom, axis], fd, rtol=1e-8, atol=2e-8)
            np.testing.assert_allclose(force.sum(axis=0), 0., atol=1e-12)
        np.testing.assert_allclose(exchange.apply_exchange(right), h_before, atol=1e-12)

    @unittest.skipUnless(MPI.COMM_WORLD.size > 1, "requires mpiexec -n 2 or more")
    def test_collective_exchange_and_derivatives(self):
        # A reversed subcommunicator has a different input owner from world.
        world = MPI.COMM_WORLD
        group = world.Split(0, world.size - 1 - world.rank)
        try:
            root = group.rank == 0
            ref = RIExchange(*self.geometry, self.cs, self.vs, device=self.device)
            exx = RIExchange(*(self.geometry if root else (None, None, None)),
                             self.cs if root else None, self.vs if root else None,
                             device=self.device, comm=group)
            left, right = self.rng.normal(size=(2, 3, 3))
            href = ref.apply_exchange(right)
            np.testing.assert_allclose(exx.apply_exchange(right if root else None), href,
                                       atol=1e-12, rtol=1e-12)
            with self.assertRaisesRegex(ValueError, "square"):
                exx.apply_exchange(np.ones((3, 2)) if root else None)
            dc = tuple({k: self.rng.normal(size=v.shape) for k, v in self.cs.items()} for _ in range(3))
            dv = tuple({k: self.rng.normal(size=v.shape) for k, v in self.vs.items()} for _ in range(3))
            ref.set_derivatives(dc, dv)
            exx.set_derivatives(dc if root else None, dv if root else None)
            for outer in (left, right, right.copy()):
                expected = ref.exchange_force(outer, right)
                actual = exx.exchange_force(outer if root else None, right if root else None)
                np.testing.assert_allclose(actual, expected, atol=2e-11, rtol=1e-12)
            # Raw replicated matrices/geometry can also be supplied by every rank.
            replicated = RIExchange(*self.geometry, self.cs, self.vs, device=self.device, comm=group)
            np.testing.assert_allclose(replicated.apply_exchange(right), href, atol=1e-12, rtol=1e-12)
            # The default, process-local object can work on different input per rank.
            np.testing.assert_allclose(ref.apply_exchange((world.rank+1)*right),
                                       (world.rank+1)*href, atol=1e-12, rtol=1e-12)
        finally:
            group.Free()

    @unittest.skipUnless(MPI.COMM_WORLD.size > 1, "requires multiple MPI ranks")
    def test_partitioned_geometry(self):
        comm = MPI.COMM_WORLD
        owned = np.array_split(np.arange(len(self.nao)), comm.size)[comm.rank]
        def shard(data):
            return {key: value for key, value in data.items() if key[0] in owned}
        model = RIExchange(*self.geometry, shard(self.cs), shard(self.vs),
                           comm=comm, partitioned=True)
        reference = RIExchange(*self.geometry, self.cs, self.vs)
        dm = self.rng.normal(size=(3, 3))
        np.testing.assert_allclose(model.apply_exchange(dm), reference.apply_exchange(dm), atol=1e-12)
        dc = tuple({k: self.rng.normal(size=v.shape) for k, v in self.cs.items()} for _ in range(3))
        dv = tuple({k: self.rng.normal(size=v.shape) for k, v in self.vs.items()} for _ in range(3))
        model.set_derivatives(tuple(map(shard, dc)), tuple(map(shard, dv)))
        reference.set_derivatives(dc, dv)
        np.testing.assert_allclose(model.exchange_force(dm, dm), reference.exchange_force(dm, dm), atol=1e-11)

    def test_block_cyclic_exchange_and_force(self):
        world = MPI.COMM_WORLD
        comm = world.Split(0, world.size-1-world.rank)
        try:
            reference = RIExchange(*self.geometry, self.cs, self.vs)
            left, right = self.rng.normal(size=(2, 3, 3))
            dc = tuple({k: self.rng.normal(size=v.shape) for k,v in self.cs.items()} for _ in range(3))
            dv = tuple({k: self.rng.normal(size=v.shape) for k,v in self.vs.items()} for _ in range(3))
            reference.set_derivatives(dc, dv)
            h = reference.apply_exchange(right)
            f = reference.exchange_force(left, right)
            same = reference.exchange_force(right, right)
            for dims, width in [(MPI.Compute_dims(comm.size, 2), 1), ((1, comm.size), 2)]:
                exchange = RIExchange(*self.geometry, self.cs, self.vs, comm=comm,
                                      process_grid=dims, block_size=width)
                ir, ic = divmod(comm.rank, dims[1])
                ao = np.arange(3)
                rows = ao[ao//width % dims[0] == ir]
                cols = ao[ao//width % dims[1] == ic]
                np.testing.assert_array_equal(exchange.rows, rows)
                np.testing.assert_array_equal(exchange.cols, cols)
                slab = np.ix_(rows, cols)
                p = right[slab]
                np.testing.assert_allclose(exchange.apply_exchange(p), h[slab], atol=1e-12)
                exchange.set_derivatives(dc, dv)
                np.testing.assert_allclose(exchange.exchange_force(left[slab], p), f, atol=2e-11)
                # Ranks may disagree locally about object identity.
                alias = p if comm.rank % 2 == 0 else p.copy()
                np.testing.assert_allclose(exchange.exchange_force(alias, p), same, atol=2e-11)
                bad = np.empty((1, 0)) if comm.rank == 0 else p
                with self.assertRaisesRegex(ValueError, "local AO"):
                    exchange.apply_exchange(bad)
                np.testing.assert_allclose(exchange.apply_exchange(2*p), 2*h[slab], atol=1e-12)
            with self.assertRaises(ValueError):
                RIExchange(*self.geometry, self.cs, self.vs, comm=comm,
                           process_grid=(1, comm.size), block_size=0 if comm.rank == 0 else 1)
        finally:
            comm.Free()

    def test_text_layout(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            for name, tensors in (("Cs", self.cs), ("Vs", self.vs)):
                with (out / name).open('w') as stream:
                    print("2 1", file=stream)
                    for (i, j, image), data in tensors.items():
                        if name == "Cs":
                            data = np.moveaxis(data, 0, 2)
                        print(i+1, j+1, *image, file=stream)
                        print(*data.shape, file=stream)
                        print(*data.ravel(), file=stream)
            disk = RIExchange.from_files(out, *self.geometry, device=self.device)
            memory = RIExchange(*self.geometry, self.cs, self.vs, device=self.device)
            p = self.rng.normal(size=(3, 3))
            expected = memory.apply_exchange(p)
            np.testing.assert_allclose(disk.apply_exchange(p), expected, atol=1e-12)
            comm = MPI.COMM_WORLD
            if comm.size > 1:
                collective = RIExchange.from_files(out if comm.rank == 0 else None,
                                                   *self.geometry, device=self.device, comm=comm)
                np.testing.assert_allclose(collective.apply_exchange(p), expected, atol=1e-12)
            (out / 'Cs').write_text('2 1\n1 1 0 0 0\n1 1 2\n')
            with self.assertRaisesRegex(ValueError, 'truncated'):
                read_ri_blocks(out, 2)
            if comm.size > 1:
                with self.assertRaisesRegex(ValueError, 'truncated'):
                    RIExchange.from_files(out if comm.rank == 0 else None, *self.geometry, comm=comm)

    def test_explicit_device_selection(self):
        import pylri
        with self.assertRaisesRegex(ValueError, "device"):
            RIExchange(*self.geometry, self.cs, self.vs, device="unknown")
        if not pylri.cuda_compiled:
            with self.assertRaisesRegex(ValueError, "PYLRI_CUDA"):
                RIExchange(*self.geometry, self.cs, self.vs, device="cuda")

    def test_mpi_thread_level(self):
        comm = MPI.COMM_WORLD
        # An insufficient thread level on one participant must reach all peers.
        level = MPI.THREAD_FUNNELED if comm.rank == comm.size - 1 else MPI.THREAD_MULTIPLE
        with patch.object(MPI, "Query_thread", return_value=level):
            with self.assertRaisesRegex(RuntimeError, "MPI_THREAD_MULTIPLE"):
                RIExchange(*self.geometry, self.cs, self.vs, comm=comm)

    def test_rejects_complex_and_wrong_shapes(self):
        e = RIExchange(*self.geometry, self.cs, self.vs, device=self.device)
        with self.assertRaises(ValueError):
            e.apply_exchange(np.ones((3, 3), dtype=complex))
        with self.assertRaises(ValueError):
            e.apply_exchange(np.ones((3, 2)))
        self.cs[0, 1, self.home] = np.ones((2, 2, 1))
        with self.assertRaisesRegex(ValueError, "AO counts"):
            RIExchange(*self.geometry, self.cs, self.vs, device=self.device)
