"""Compare two-center kinetic and KB projector derivatives to the ABACUS H2 fixture."""
import argparse
from pathlib import Path
import re

import numpy as np
from pyabacus import ModuleBase, ModuleNAO


def tables(orbital_file, pseudo_file):
    ao = ModuleNAO.RadialCollection()
    ao.build(1, [str(orbital_file)], "o")
    beta = ModuleNAO.RadialCollection()
    info, = beta.build_projectors([str(pseudo_file)])
    rmax = max(ao.rcut_max(), beta.rcut_max())
    cutoff = 2 * rmax
    nr = int(rmax / 0.01) + 1
    transformer = ModuleBase.SphericalBesselTransformer()
    for collection in (ao, beta):
        collection.set_transformer(transformer)
        collection.set_uniform_grid(True, nr, cutoff, "i", True)

    kinetic = ModuleNAO.TwoCenterIntegrator()
    kinetic.tabulate(ao, ao, "T", nr, cutoff)
    overlap_beta = ModuleNAO.TwoCenterIntegrator()
    overlap_beta.tabulate(ao, beta, "S", nr, cutoff)
    orbitals = []
    for l in range(ao.lmax(0) + 1):
        for zeta in range(ao.nzeta(0, l)):
            for index in range(2 * l + 1):
                m = (index + 1) // 2 if index % 2 else -(index // 2)
                orbitals.append((0, l, zeta, m))
    return kinetic, overlap_beta, orbitals, info


def derivative_blocks(kinetic, overlap_beta, orbitals, info, separation):
    # Both H ions carry AOs and projectors. Differentiate with respect to z of ion 1.
    z = np.array([0.0, separation])
    rows = [(i, orbital) for i in range(len(z)) for orbital in orbitals]
    dt = np.zeros((len(rows), len(rows)))
    for i, (left, bra) in enumerate(rows):
        for j, (right, ket) in enumerate(rows):
            r = np.array([0.0, 0.0, z[right] - z[left]])
            _, grad = kinetic.calculate(*bra, *ket, r, True)
            dt[i, j] = (int(right == 1) - int(left == 1)) * grad[2]
    dvnl = np.zeros_like(dt)
    for center in range(len(z)):
        x = np.empty((len(rows), len(info.snap_channels)))
        dx = np.empty_like(x)
        for i, (atom, orbital) in enumerate(rows):
            r = np.array([0.0, 0.0, z[center] - z[atom]])
            values, _, _, grad_z = overlap_beta.snap(*orbital, 0, r, True)
            x[i] = values
            dx[i] = (int(center == 1) - int(atom == 1)) * np.asarray(grad_z)
        one_side = dx @ info.coupling @ x.T
        dvnl += one_side + one_side.T
    return dt, dvnl


def reference(path, shape):
    pairs = re.findall(r"\(([\d.eE+\-]+),([\d.eE+\-]+)\)", path.read_text())
    values = np.array([complex(float(re), float(im)) for re, im in pairs])
    return values.reshape(shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="ABACUS source checkout containing tests/PP_ORB")
    args = parser.parse_args()
    inputs = args.repo / "tests/PP_ORB"
    dt, dvnl = derivative_blocks(
        *tables(inputs / "H_gga_6au_60Ry_2s1p.orb", inputs / "H_ONCV_PBE-1.0.upf"),
        separation=0.74 * 1.889726,
    )
    refs = args.repo / "tests/02_NAO_Gamma/scf_out_dh/dhk_ref"
    for label, result in [("dt", dt), ("dvnl", dvnl)]:
        expected = reference(refs / f"{label}k1z_ia2_nao.txt", result.shape)
        error = np.max(abs(result - expected))
        print(f"{label}: {result.shape} matrix, max absolute error {error:.3e} Ry/Bohr")
        np.testing.assert_allclose(result, expected, atol=2e-8, rtol=2e-7)
