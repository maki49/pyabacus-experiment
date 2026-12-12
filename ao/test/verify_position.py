"""Compare all Cartesian position blocks to ABACUS out_mat_r and check projector origins."""
import argparse
from pathlib import Path

import numpy as np

from abacus_io import cell_geometry, load_orbitals, read_csr, read_input, read_stru
from ao import TwoCenter, position_blocks


def check(case, spin=1):
    stru = read_stru(case/"STRU")
    lattice, sites, species = cell_geometry(stru)
    inp = read_input(case/"INPUT")
    files = [case/inp["orbital_dir"]/el["orb_file"] for el in stru["species"]]
    upf = [case/inp["pseudo_dir"]/el["pp_file"] for el in stru["species"]]
    tables = TwoCenter.for_position(load_orbitals(files), upf,
                                    lcao_ecut=float(inp.get("lcao_ecut", inp["ecutwfc"])))
    rr = position_blocks(tables, lattice, sites, species)
    offsets = np.cumsum([0]+[len(tables.orbitals[it]) for it in species])
    nao = spin*offsets[-1]
    for a, axis in enumerate("xyz"):
        residual = read_csr(case/f"rr{axis}_nao.csr.ref")
        for (i, j, shift), x in rr.items():
            u = slice(spin*offsets[i], spin*offsets[i+1])
            v = slice(spin*offsets[j], spin*offsets[j+1])
            residual.setdefault(shift, np.zeros((nao, nao)))[u, v] -= np.kron(x[a], np.eye(spin))
        error = max(np.max(abs(block)) for block in residual.values())
        print(f"{case.name} r{axis}   {error:.3e} Bohr")
        assert error < 2e-7

    # Changing the reference cell adds the same lattice vector times S for each ket image.
    beta = position_blocks(tables, lattice, sites, species, projectors=True)
    assert beta
    shift = lattice[0]-lattice[1]
    for i, j, images, s, x in tables.position.pairs(lattice, sites+shift, species, projectors=True):
        for r, overlap, moment in zip(images, s, x):
            np.testing.assert_allclose(moment, beta[i, j, tuple(r)] + shift[:, None, None]*overlap,
                                       atol=2e-11, rtol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tests", type=Path, help="ABACUS tests directory")
    root = parser.parse_args().tests/"03_NAO_multik"
    check(root/"nscf_out_hsr_tr_rr")
    check(root/"scf_out_hsr_spin4", spin=2)
