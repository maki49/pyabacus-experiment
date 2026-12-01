"""Check image-resolved grid integrals against ABACUS's diamond Si S(R)."""

import argparse
from pathlib import Path

import numpy as np
from pyabacus.ModuleGint import GridIntegrator
from pyabacus.ModuleNAO import RadialCollection


def reference(path):
    """Read the real, single-spin CSR fixture and retain every lattice translation."""
    lines = path.read_text().splitlines()
    nao = int(next(line.split()[0] for line in lines if "# number of localized basis" in line))
    ncell = int(next(line.split()[0] for line in lines if "# number of Bravais" in line))
    first = next(i for i, line in enumerate(lines) if line.strip() == "# CSR values") - 1
    tokens = iter(" ".join(line.partition("#")[0] for line in lines[first:]).split())
    blocks = {}
    for _ in range(ncell):
        translation = tuple(int(next(tokens)) for _ in range(3))
        nnz = int(next(tokens))
        values = np.fromiter((float(next(tokens)) for _ in range(nnz)), float)
        columns = np.fromiter((int(next(tokens)) for _ in range(nnz)), int)
        ptr = np.fromiter((int(next(tokens)) for _ in range(nao + 1)), int)
        matrix = np.zeros((nao, nao))
        matrix[np.repeat(np.arange(nao), np.diff(ptr)), columns] = values
        blocks[translation] = matrix
    assert next(tokens, None) is None
    return blocks


def check(repo, n, device="cpu"):
    pp_orb = repo / "tests/PP_ORB"
    basis = RadialCollection()
    basis.build(1, [str(pp_orb / "Si_dojo_6au_sz.orb")], "o")
    # Match tests/03_NAO_multik/scf_out_hsr/STRU. Lattice rows are in Bohr.
    lattice = 15.3 * np.array([[0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    positions = np.array([[0, 0, 0], [0.25, 0.25, 0.25]]) @ lattice
    mesh = (n,) * 3
    grid = GridIntegrator(lattice, positions, [0, 0], basis, mesh, device=device)
    # A constant potential projects to overlap. Keep R until after the comparison.
    overlap = grid.cal_gint_vl(np.ones(mesh))
    ref = reference(repo / "tests/03_NAO_multik/scf_out_hsr/sr_nao.csr.ref")
    computed = {}
    nw = grid.nao // len(positions)
    for i, j, translation, offset, rows, cols in grid.block_layout:
        block = overlap[offset:offset + rows * cols].reshape(rows, cols)
        if translation not in computed:
            computed[translation] = np.zeros((grid.nao, grid.nao))
        computed[translation][i*nw:(i+1)*nw, j*nw:(j+1)*nw] = block
    error = max(np.max(abs(computed.get(r, 0.) - ref.get(r, 0.))) for r in ref.keys() | computed.keys())
    print(f"Si {n}³ grid, {len(ref)} reference translations, max |S_grid(R) - S_ABACUS(R)| = {error:.3e}")

    # Exercise both map directions with the same nonconstant potential on this grid.
    z = np.arange(n) / n
    potential = np.broadcast_to(1 + np.cos(2 * np.pi * z), mesh)
    # Four doubly occupied test states normalized in the reference AO metric.
    trial = np.random.default_rng(42).normal(size=(grid.nao, 4))
    s_gamma = sum(ref.values())
    chol = np.linalg.cholesky(trial.T @ s_gamma @ trial)
    c = np.linalg.solve(chol, trial.T).T
    dm = 2 * c @ c.T
    # A Gamma test DM repeats the same AO block for every lattice translation.
    packed_dm = np.empty_like(overlap)
    for i, j, r, offset, rows, cols in grid.block_layout:
        block = dm[i*nw:(i+1)*nw, j*nw:(j+1)*nw]
        packed_dm[offset:offset + rows * cols] = block.ravel()
    vl = grid.cal_gint_vl(potential)
    rho = grid.cal_gint_rho(packed_dm, symmetric=True)
    matrix = grid.local_matrix(potential)
    np.testing.assert_allclose(packed_dm @ vl, np.sum(matrix * dm), atol=1e-12)
    residual = abs(np.sum(dm * matrix) - grid.grid_weight * np.sum(potential * rho))
    electron_count = grid.grid_weight * rho.sum()
    print(f"Integrated test density = {electron_count:.9f} electrons (target 8)")
    print(f"Gamma potential/density contraction residual = {residual:.3e}")
    np.testing.assert_allclose(np.sum(dm * matrix), grid.grid_weight * np.sum(potential * rho), atol=1e-11, rtol=1e-13)
    # Compare the contracted force with the three directed AO gradient matrices.
    gradient = grid.cal_gint_dvlocal(potential)
    force = grid.cal_gint_fvl(potential, packed_dm)
    contracted = np.zeros_like(force)
    for _, ket, _, start, rows, cols in grid.block_layout:
        block = slice(start, start + rows * cols)
        contracted[ket] += 2 * (gradient[:, block] @ packed_dm[block])
    np.testing.assert_allclose(force, contracted, atol=2e-11, rtol=1e-12)
    print(f"Max |fvl - contracted dvlocal| = {np.max(abs(force - contracted)):.3e} Ry/Bohr ({device})")
    return error, electron_count


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("repo", type=Path, help="path to the ABACUS source checkout")
    cli.add_argument("--mesh", type=int, default=48, help="grid points per primitive lattice vector")
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = cli.parse_args()
    if args.mesh < 1:
        cli.error("--mesh must be positive")
    error, electrons = check(args.repo, args.mesh, args.device)
    if args.mesh == 48:
        np.testing.assert_array_less(error, 3e-6)
        np.testing.assert_allclose(electrons, 8, atol=3e-5, rtol=0)
