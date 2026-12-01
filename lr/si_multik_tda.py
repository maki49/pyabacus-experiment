"""Compare distributed pyabacus Gint and a q=0 multi-k Si TDA replay to native ABACUS."""
import argparse
import json
from pathlib import Path
import re

import numpy as np
from mpi4py import MPI
from pyabacus.ModuleNAO import RadialCollection
from pyabacus.io.stru import read_stru

from grid_integrals import reference as read_csr
from lr.domain import GridDomain
from lr_tda_hartree import read_input
from two_center import reference as read_hk


def wavefunctions(path):
    bands = re.split(r"^\s*\d+ \(band\)\s*$", path.read_text(), flags=re.M)
    nao = int(re.search(r"(\d+) \(number of orbitals\)", bands[0])[1])
    coeff, energy, occ = [], [], []
    for band in bands[1:]:
        e, f, data = band.strip().split("\n", 2)
        energy.append(float(e.split()[0]))
        occ.append(float(f.split()[0]))
        pairs = np.asarray(data.split(), float).reshape(nao, 2)
        coeff.append(pairs[:, 0] + 1j*pairs[:, 1])
    return np.asarray(coeff).T, np.array(energy), np.array(occ)


def load_grid_reference(case, comm):
    # Only the reference transport translates native z slabs to the caller's x slabs.
    local = []
    for part in ("R", "I"):
        with (case/f"native-field-{part}-{comm.rank}.txt").open() as f:
            nx, ny, nz, start, width = map(int, f.readline().split())
            local.append(np.loadtxt(f).reshape(nx, ny, width, 2))
    if len(list(case.glob("native-field-R-*.txt"))) != comm.size:
        raise ValueError("Run Python and the native diagnostic with the same MPI size")
    domain = GridDomain((nx, ny, nz), comm)
    xs = domain.x
    chunks = [local[0][s] + 1j*local[1][s] for s in xs]
    incoming = comm.alltoall([(start, block) for block in chunks])
    pieces = sorted(incoming, key=lambda item: item[0])
    z = 0
    for offset, block in pieces:
        if z != offset:
            raise ValueError("Native z slabs overlap or leave a gap")
        z += block.shape[2]
    assert z == nz
    fields = np.concatenate([block for _, block in pieces], axis=2)
    return domain, fields[..., 0], fields[..., 1]


def compare_local_blocks(case, grid, coords, offsets, field, comm):
    errors = []
    for part, potential in (("R", field.real), ("I", field.imag)):
        h = grid.local_blocks(potential)
        rows = grid.rows
        cols = grid.cols
        py = {}
        for (i, j, r), mat in h.items():
            u = rows[(rows >= offsets[i]) & (rows < offsets[i+1])] - offsets[i]
            v = cols[(cols >= offsets[j]) & (cols < offsets[j+1])] - offsets[j]
            assert mat.shape == (len(u), len(v))
            for m, row in enumerate(u):
                for n, col in enumerate(v):
                    py[(i, j, *r, row, col)] = mat[m, n]
        ref = {}
        with (case/f"native-hR-{part}-{comm.rank}.txt").open() as f:
            pr, pc, ir, ic, nb = map(int, f.readline().split())
            assert (ir, ic) == coords == divmod(comm.rank, pc)
            for line in f:
                *indices, value = line.split()
                key = tuple(map(int, indices))
                i, j, _, _, _, u, v = key
                assert ((offsets[i]+u)//nb % pr, (offsets[j]+v)//nb % pc) == coords
                assert key not in ref
                ref[key] = float(value)
        absent = ref.keys()-py.keys()
        extra = py.keys()-ref.keys()
        mismatch = comm.allreduce(len(absent)+len(extra), op=MPI.SUM)
        if mismatch:
            raise AssertionError(f"{part}: {mismatch} missing or extra rank-local AO entries")
        err = max(abs(py[key]-ref[key]) for key in py)
        peak = max(map(abs, ref.values()))
        errors.append((err, peak))
        if part == "R":
            counts = comm.allgather([len(ref), len(absent), len(extra)])
    return counts, [comm.allreduce(v, op=MPI.MAX) for pair in errors for v in pair]


def folding_error(out, kvec, nao):
    """An independent sign check against native H(k), S(k) before band projection."""
    errors = {}
    negative = []
    for prefix, csr in (("s", "sr_nao.csr"), ("h", "hrs1_nao.csr")):
        hr = read_csr(out/csr)
        errors[prefix] = 0.
        for k, point in enumerate(kvec):
            hk = read_hk(out/f"{prefix}k{k+1}_nao.txt", (nao, nao))
            folded = sum(np.exp(2j*np.pi*np.dot(point, r))*v for r, v in hr.items())
            errors[prefix] = max(errors[prefix], np.max(abs(folded-hk)))
            if prefix == "s":
                negative.append(np.max(abs(folded.conj()-hk)))
    return errors, max(negative)


def run(repo, case, comm):
    out = case/"OUT.silicon"
    inp = read_input(out/"INPUT.info")
    structure = read_stru(case/"STRU")
    assert structure["coord_type"] == "Cartesian"
    el, = structure["species"]
    unit = structure["lat"]["const"]
    lattice = np.array(structure["lat"]["vec"])*unit
    sites = np.array([a["coord"] for a in el["atom"]])*unit
    basis = RadialCollection()
    basis.build(1, [str(repo/"tests/PP_ORB"/el["orb_file"])], "o")
    domain, ref_rho, ref_field = load_grid_reference(case, comm)
    with (case/f"native-hR-R-{comm.rank}.txt").open() as f:
        pr, pc, ir, ic, nb = map(int, f.readline().split())
    grid = domain.integrator(lattice, sites, [0, 0], basis, block_size=int(inp["nb2d"]))
    nao = grid.nao
    assert nao == 26 and nb == 2
    offsets = [0, nao//2, nao]
    counts, (hr_re, peak_re, hr_im, peak_im) = compare_local_blocks(
        case, grid, (ir, ic), offsets, ref_field, comm)
    kpoints = np.loadtxt(case/"KPT", skiprows=3)
    kvec = kpoints[:, :3]
    weights = kpoints[:, 3]/kpoints[:, 3].sum()
    nk = len(kvec)
    nocc, nvirt = 4, 2
    coeff, energies, occupations = zip(*(wavefunctions(out/f"wfk{k+1}_nao.txt") for k in range(nk)))
    for k in range(nk):
        np.testing.assert_allclose(occupations[k], [2*weights[k]]*nocc + [0]*nvirt)
    idx = [(k, i, a) for k in range(nk) for i in range(nocc) for a in range(nocc, nocc+nvirt)]
    axis = np.arange(nao)
    rows = [np.flatnonzero((offsets[i] <= grid.rows) & (grid.rows < offsets[i+1])) for i in range(2)]
    cols = [np.flatnonzero((offsets[i] <= grid.cols) & (grid.cols < offsets[i+1])) for i in range(2)]
    np.testing.assert_array_equal(grid.rows, axis[axis//nb % pr == ir])
    np.testing.assert_array_equal(grid.cols, axis[axis//nb % pc == ic])
    sub = {(i,j): np.ix_(rows[i],cols[j]) for i in range(2) for j in range(2)}
    keys = list(grid.block_shapes)
    phase = {r: np.exp(2j*np.pi*(kvec @ r)) for _, _, r in keys}
    miller = domain.miller()
    g2 = np.sum((miller @ (2*np.pi*np.linalg.inv(lattice).T))**2, axis=-1)
    kernel = np.zeros_like(g2)
    mask = (g2 > 0.) & (g2 <= float(inp["ecutrho"]))
    kernel[mask] = 16*np.pi/g2[mask]  # singlet Hartree in Ry
    A = np.empty((len(idx), len(idx)), dtype=complex)
    for t, (k, i, a) in enumerate(idx):
        c = coeff[k]
        dm = weights[k]*np.outer(c[grid.rows, i].conj(), c[grid.cols, a])
        blocks = {(u,v,r): phase[r][k]*dm[sub[u,v]] for u,v,r in keys}
        rho = (grid.density_from_blocks({key: b.real for key, b in blocks.items()}) +
               1j*grid.density_from_blocks({key: b.imag for key, b in blocks.items()}))
        field = domain.ifftn(domain.fftn(rho)*kernel)
        if t == 8:
            rho_err = comm.allreduce(np.max(abs(rho-ref_rho)), op=MPI.MAX)
            field_err = comm.allreduce(np.max(abs(field-ref_field)), op=MPI.MAX)
        hr_r = grid.local_blocks(field.real)
        hr_i = grid.local_blocks(field.imag)
        hk = np.zeros((nk, *grid.shape), dtype=complex)
        for u,v,r in keys:
            row, col = sub[u,v]
            h = hr_r[u,v,r] + 1j*hr_i[u,v,r]
            hk[:, row, col] += phase[r][:,None,None]*h
        column = [(c[grid.rows,nocc:].conj().T @ h @ c[grid.cols,:nocc]).T
                  for c, h in zip(coeff, hk)]
        A[:, t] = domain.sum(np.array(column).ravel())
        A[t, t] += energies[k][a] - energies[k][i]

    raw = np.loadtxt(case/"native-A.txt")
    native = (raw[:,0] + 1j*raw[:,1]).reshape(A.shape, order="F")
    roots = np.linalg.eigvalsh(A)
    plain = np.loadtxt(out/"trans_analysis_singlet_tda.dat", skiprows=5, max_rows=len(idx), usecols=1)
    fold_err, wrong_phase = folding_error(out, kvec, nao)
    metrics = dict(process_grid=[pr,pc], block_size=nb, native_missing_extra_by_rank=counts,
                   hR_real=hr_re, hR_imag=hr_im, hR_native_real_peak=peak_re, hR_native_imag_peak=peak_im,
                   rho=rho_err, potential=field_err, hk_fold=fold_err["h"], sk_fold=fold_err["s"], reversed_overlap_phase=wrong_phase,
                   hermiticity=np.max(abs(A-A.conj().T)), native_A=np.max(abs(A-native)),
                   A_imag_peak=np.max(abs(A.imag)), roots=np.max(abs(roots-np.linalg.eigvalsh(native))),
                   printed_roots=np.max(abs(roots-plain)), energies_Ry=roots.tolist())
    if comm.rank == 0:
        print(json.dumps(metrics, indent=2), flush=True)
    assert np.isfinite(A).all()
    assert max(hr_re, hr_im) < 2e-12 and peak_im > 1e-5
    assert rho_err < 1e-9 and field_err < 2e-8
    assert max(fold_err.values()) < 2e-7 and wrong_phase > 1e-3
    assert metrics["hermiticity"] < 2e-12 and metrics["A_imag_peak"] > 1e-4
    assert metrics["native_A"] < 2e-8 and metrics["roots"] < 2e-8
    assert metrics["printed_roots"] < 5.1e-6


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("case", type=Path)
    args = parser.parse_args()
    run(args.repo.resolve(), args.case.resolve(), MPI.COMM_WORLD)
