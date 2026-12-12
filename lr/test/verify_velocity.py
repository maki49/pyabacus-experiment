"""Check scalar KS velocities against native rpa_out_vel and independent SCF H(R), S(R), r(R)."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from abacus_io import load_orbitals, read_csr, read_input
from ao import TwoCenter
from dfpt.test.verify_h2 import H2_EXAMPLE, scf
from lr.periodic_orbitals import ScalarOrbitals
from lr.velocity import hamiltonian, ks_velocity, write_velocity


def generate(work, abacus, pp_orb):
    for name in ("rpa", "hf", "hse", "hse2", "pbe0"):
        fields = read_input(H2_EXAMPLE/"INPUT")
        fields.update(pseudo_dir=pp_orb, orbital_dir=pp_orb, cal_force=0)
        stru = (H2_EXAMPLE/"STRU").read_text()
        if name == "rpa":
            stru = stru.replace("60Ry_1s.orb", "60Ry_2s1p.orb")
            fields.update(nbands=10, rpa=1, rpa_out_vel=1, out_mat_xc=1, out_librpa_ver=1,
                          exx_pca_threshold=1e-3, shrink_abfs_pca_thr=.1, shrink_lu_inv_thr=1e-3,
                          exx_singularity_correction="massidda", exx_ccp_rmesh_times=1,
                          rpa_ccp_rmesh_times=1, exx_real_number=1)
        else:
            fields.update(dft_functional="hse" if name == "hse2" else name, exx_ccp_rmesh_times=1.5, exx_separate_loop=0,
                          out_hsr="1 14", out_mat_r="1 14")
        inp = "INPUT_PARAMETERS\n" + "".join(f"{k} {v}\n" for k, v in fields.items())
        nk = 2 if name == "hse2" else 3
        scf(work/name, abacus, dict(INPUT=inp, STRU=stru, KPT=f"K_POINTS\n0\nGamma\n{nk} 1 1 0 0 0\n"))


def _positions(out):
    if (out/"rrx_nao.csr").exists():
        return [read_csr(out/f"rr{a}_nao.csr") for a in "xyz"]
    # Older ABACUS builds write the three sparse directions back to back for each R.
    lines = (out/"rr_nao.txt").read_text().splitlines()
    n, cells = [int(row.split()[-1]) for row in lines[1:3]]
    items = iter(" ".join(lines[3:]).split())
    directions = [{}, {}, {}]
    for _ in range(cells):
        key = tuple(int(next(items)) for _ in range(3))
        for blocks in directions:
            matrix = blocks[key] = np.zeros((n, n))
            nnz = int(next(items))
            if nnz:
                values = [float(next(items)) for _ in range(nnz)]
                cols = [int(next(items)) for _ in range(nnz)]
                ptr = [int(next(items)) for _ in range(n+1)]
                matrix[np.repeat(np.arange(n), np.diff(ptr)), cols] = values
    assert next(items, None) is None
    return directions


def _fold(g, blocks):
    shifts = np.array(list(blocks))
    phase = np.exp(2j*np.pi*(g.k @ shifts.T))
    values = np.array(list(blocks.values()))
    return (np.einsum("kr,rij->kij", phase, values),
            np.einsum("kr,ra,rij->kaij", phase, 1j*(shifts @ g.lattice), values))


def _error(actual, reference, tol):
    np.testing.assert_allclose(actual, reference, atol=tol, rtol=0)
    return np.max(abs(actual-reference))


def check_full(case, libxc):
    g = ScalarOrbitals(case)
    out = case/"OUT.h2"
    s, ds = _fold(g, read_csr(out/"sr_nao.csr"))
    h, dh = _fold(g, read_csr(out/"hrs1_nao.csr"))
    r = np.stack([_fold(g, axis)[0] for axis in _positions(out)], axis=1)
    # Independently eliminate S^-1 H using the saved generalized eigenpairs.
    c = g.c[:, None]
    def mo(a):
        return c.conj().swapaxes(-1, -2) @ a @ c
    e = g.e[:, None, :, None]
    raw = .5*(mo(dh) - e*mo(ds) + 1j*(e-e.swapaxes(-1, -2))*mo(r))
    reference = .5*(raw + raw.conj().swapaxes(-1, -2))
    actual = ks_velocity(g, libxc=libxc)
    _error(actual, actual.conj().swapaxes(-1, -2), 1e-12)
    dv = _error(actual, reference, 1e-6)
    tables = TwoCenter(load_orbitals(g.orbital_files), g.upf)
    hp, sp, dhp, dsp = hamiltonian(g, tables, libxc=libxc)
    _error(sp, s, 1e-8)
    _error(dsp, ds, 1e-8)
    err_h = _error(hp, h, 1e-6)
    err_dh = _error(dhp, dh, 1e-6)
    if not g.comm.rank:
        print(f"{case.name}  H {err_h:.3e} Ry   dH/dk {err_dh:.3e} Ry Bohr   v {dv:.3e} Ha Bohr")


def check_semilocal(case):
    g = ScalarOrbitals(case)
    reference = (case/"OUT.librpa/velocity_matrix.txt").read_text().splitlines()
    with TemporaryDirectory() as tmp:
        output = Path(tmp)/"velocity_matrix.txt"
        write_velocity(output, ks_velocity(g), g.c.shape[1])
        result = output.read_text().splitlines()
    assert len(result) == len(reference)
    error = 0.
    for row, ref in zip(result, reference):
        if len(ref.split()) == 2:
            error = max(error, abs(complex(*map(float, row.split())) - complex(*map(float, ref.split()))))
        else:
            assert row.split() == ref.split()
    assert error < 3e-6
    if not g.comm.rank:
        print(f"rpa_out_vel   v {error:.3e} eV Angstrom")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("build/velocity"))
    parser.add_argument("--abacus", type=Path)
    parser.add_argument("--pp-orb", type=Path)
    parser.add_argument("--libxc")
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    if not args.reuse:
        from lr.parallel import get_comm
        if not args.abacus or not args.pp_orb or get_comm().size != 1:
            parser.error("Generate with --abacus and --pp-orb in serial, then pass --reuse under MPI")
        generate(args.work, args.abacus.resolve(), args.pp_orb.resolve())
    check_semilocal(args.work/"rpa")
    for name in ("hf", "hse", "hse2", "pbe0"):
        check_full(args.work/name, args.libxc)
