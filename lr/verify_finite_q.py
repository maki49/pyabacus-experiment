"""Fold the three primitive H2 TDA momentum sectors into an independent ABACUS supercell."""
import argparse
from pathlib import Path
import shutil

import numpy as np

from abacus_io import read_input
from dfpt.verify_h2 import scf
from lr.finite_q import FiniteQTDA, PeriodicOrbitals


KERNELS = ("rpa", "lda", "pbe", "hf", "hse")


def generate(work, abacus, pp_orb, kernel):
    sample = Path(__file__).resolve().parents[1]/"dfpt/examples/h2"
    fields = read_input(sample/"INPUT")
    fields.update(pseudo_dir=pp_orb, orbital_dir=pp_orb, cal_force=0,
                  dft_functional="lda" if kernel == "rpa" else kernel)
    if kernel in ("hf", "hse"):
        fields.update(exx_ccp_rmesh_times=1.5, exx_separate_loop=0)
    stru = (sample/"STRU").read_text()

    def run(name, mesh, structure):
        inp = "INPUT_PARAMETERS\n" + "".join(f"{k} {v}\n" for k, v in fields.items())
        scf(work/f"{kernel}-{name}", abacus,
            dict(INPUT=inp, STRU=structure, KPT=f"K_POINTS\n0\nGamma\n{mesh} 1 1 0 0 0\n"))

    run("primitive", 3, stru)
    head, atoms = stru.rsplit("\n2\n", 1)
    head = head.replace("8 0 0\n", "24 0 0\n") + "\n6\n"
    positions = [line.split() for line in atoms.splitlines()]
    atoms = "".join(f"{float(x)+8*t:.12f} {' '.join(rest)}\n" for t in range(3) for x, *rest in positions)
    fields.update(nx=108, gamma_only=1, nbands=6, esolver_type="ks-lr", xc_kernel=kernel,
                  nocc=3, nvirt=3, lr_nstates=9, lr_solver="lapack", out_wfc_lr=1, abs_gauge="none")
    run("super", 1, head+atoms)


def fold_orbitals(primitive, supercell):
    """Overlap of each primitive Bloch orbital with the independent Gamma KS eigenvectors."""
    nk, nao, nb = primitive.c.shape
    shifts = np.arange(nk)
    phase = np.exp(2j*np.pi*primitive.k[:, :1]*shifts) / np.sqrt(nk)
    bloch = (phase[:, :, None, None]*primitive.c[:, None]).reshape(nk, nk*nao, nb)
    rotation = (supercell.c[0].conj().T @ supercell.s[0]) @ bloch
    np.testing.assert_allclose(rotation[:, supercell.no:, :primitive.no], 0, atol=5e-7)
    np.testing.assert_allclose(rotation[:, :supercell.no, primitive.no:], 0, atol=5e-7)
    return rotation[:, :supercell.no, :primitive.no], rotation[:, supercell.no:, primitive.no:]


def compare(work, kernel):
    primitive = PeriodicOrbitals(work/f"{kernel}-primitive")
    supercell = PeriodicOrbitals(work/f"{kernel}-super")
    holes, electrons = fold_orbitals(primitive, supercell)
    out = work/f"{kernel}-super"/"OUT.h2"
    reference_energies = np.loadtxt(out/"Excitation_Energy_singlet.dat")
    vectors = np.loadtxt(out/"Excitation_Amplitude_singlet_1.dat")
    reference = (vectors.T*reference_energies) @ vectors
    projected_error = residual = 0.
    energies, sectors = [], []
    for q in (0., 1/3, -1/3):
        sector = FiniteQTDA(primitive, [q, 0., 0.], kernel=kernel)
        # The folded electron-hole pair transforms as U_h* x U_e.
        columns = [np.kron(holes[k, :, i].conj(), electrons[K, :, a]) for k, K in enumerate(sector.partner)
                   for i in range(holes.shape[2]) for a in range(electrons.shape[2])]
        w = np.column_stack(columns)
        sectors.append(w)
        matrix = np.column_stack([sector.apply(x) for x in np.eye(len(columns))])
        np.testing.assert_allclose(matrix, matrix.conj().T, atol=1e-10, rtol=0)
        projected_error = max(projected_error, np.max(abs(matrix-w.conj().T @ reference @ w)))
        residual = max(residual, np.max(abs(reference @ w-w @ matrix)))
        roots = sector.solve(nroots=len(columns))
        np.testing.assert_allclose(matrix @ roots.x, roots.x*roots.energies_ry, atol=1e-10, rtol=0)
        energies.extend(roots.energies_ry)
    all_sectors = np.column_stack(sectors)
    np.testing.assert_allclose(all_sectors.conj().T @ all_sectors, np.eye(len(reference)), atol=1e-7, rtol=0)
    spectral_error = np.max(abs(np.sort(energies)-reference_energies))
    if primitive.comm.rank == 0:
        print(f"{kernel.upper():4s}  |A-W†A_native W| {projected_error:.3e}   "
              f"|A_native W-WA| {residual:.3e}   |ΔE| {spectral_error:.3e} Ry", flush=True)
    np.testing.assert_array_less([projected_error, residual, spectral_error], 2e-7)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--abacus")
    parser.add_argument("--pp-orb", type=Path, help="ABACUS tests/PP_ORB directory")
    parser.add_argument("--kernels", nargs="+", choices=KERNELS, default=KERNELS)
    parser.add_argument("--reuse", action="store_true", help="Use previous primitive and supercell SCFs")
    args = parser.parse_args()
    if not args.reuse:
        executable = shutil.which(args.abacus or "abacus")
        if executable is None or args.pp_orb is None:
            parser.error("Supply --abacus and --pp-orb to generate the reference")
        from lr.parallel import get_comm
        if get_comm().size != 1:
            parser.error("Generate native cases in serial, then use --reuse for an MPI check")
    for kernel in args.kernels:
        if not args.reuse:
            generate(args.work, executable, args.pp_orb.resolve(), kernel)
        compare(args.work, kernel)


if __name__ == "__main__":
    main()
