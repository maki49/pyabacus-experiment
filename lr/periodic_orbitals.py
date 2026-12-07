"""Scalar ABACUS LCAO orbitals for neutral excitations on an unreduced k mesh."""
from functools import cached_property
from pathlib import Path
import re

import numpy as np
from pyabacus import ModuleBase, ModuleNAO
from pyabacus.ModuleGint import GridIntegrator

from abacus_io import (cell_geometry, load_orbitals, read_charge_mesh, read_gamma_wavefunctions,
                       read_input, read_k_mesh, read_k_wavefunctions, read_stru)
from bloch import bloch_tiles, image_phases
from lr.domain import GridDomain
from lr.parallel import get_comm


def overlap_matrices(basis, lattice, sites, species, kpoints):
    """S(k) from the native two-center integral. Resamples the supplied radial table."""
    channels = [basis.orbital_indices(it) for it in species]
    offsets = np.cumsum([0, *map(len, channels)])
    radius = basis.rcut_max()
    ngrid = int(radius/0.01)+1
    basis.set_transformer(ModuleBase.SphericalBesselTransformer())
    basis.set_uniform_grid(True, ngrid, 2*radius, "i", True)
    integrator = ModuleNAO.TwoCenterIntegrator()
    integrator.tabulate(basis, basis, "S", ngrid, 2*radius)
    overlaps = np.empty((len(kpoints), offsets[-1], offsets[-1]), complex)
    for i, bra in enumerate(channels):
        for j, ket in enumerate(channels):
            reach = basis.rcut_max(species[i]) + basis.rcut_max(species[j])
            displacements, phases = image_phases(lattice, sites[j]-sites[i], reach, kpoints)
            values, _ = integrator.calculate_batch(bra, ket, displacements)
            overlaps[:, offsets[i]:offsets[i+1], offsets[j]:offsets[j+1]] = np.einsum("kr,rij->kij", phases, values)
    return overlaps


class PeriodicOrbitals:
    """KS data, AO metrics and sampled orbitals shared by calculations at different q."""
    def __init__(self, case, *, comm=None):
        self.comm = get_comm(comm)
        case = Path(case)
        inp = read_input(case/"INPUT")
        out = case/("OUT."+inp.get("suffix", "ABACUS"))
        self.input = fields = read_input(out/"INPUT.info")
        log = (out/"running_scf.log").read_text()
        if "#SCF IS CONVERGED#" not in log:
            raise ValueError(f"A converged SCF is required in {out}")
        self.functional = fields["dft_functional"].lower()
        if self.functional == "default":
            # With the default, ABACUS takes the functional from its pseudopotentials.
            names = {name.lower() for name in re.findall(r"Exchange-correlation functional\s*=\s*(\S+)", log)}
            if len(names) == 1:
                self.functional = names.pop()
        if self.functional == "pz":
            self.functional = "lda"
        if (fields["basis_type"], fields["nspin"]) != ("lcao", "1") or int(fields.get("lspinorb", 0)):
            raise ValueError("Use a closed-shell scalar LCAO ground state")
        gamma = fields["gamma_only"] == "1"
        if not gamma and fields["symmetry"] != "-1":
            raise ValueError("Use symmetry -1 to retain the full k mesh")
        self.k, self.weights = read_k_mesh(out)
        if gamma and (len(self.k) != 1 or np.max(abs(self.k)) > 1e-8):
            raise ValueError("gamma_only requires a single Gamma point")
        if gamma:
            bands = [read_gamma_wavefunctions(out/"wf_nao.txt")]
        else:
            bands = [read_k_wavefunctions(out/f"wfk{k+1}_nao.txt") for k in range(len(self.k))]
        self.c, self.e, occ = map(np.asarray, zip(*bands))
        occ = occ/self.weights[:, None]
        self.no = int(np.count_nonzero(occ[0] > 1.))
        if (not all(np.isfinite(x).all() for x in (self.c, self.e, occ))
                or not 0 < self.no < self.e.shape[1] or not np.allclose(occ[:, :self.no], 2., atol=2e-6, rtol=0)
                or not np.allclose(occ[:, self.no:], 0., atol=2e-6, rtol=0)
                or np.min(self.e[:, self.no:]) <= np.max(self.e[:, :self.no])):
            raise ValueError("Save occupied and empty bands of a gapped, integer-occupied ground state")
        stru = read_stru(case/inp.get("stru_file", "STRU"))
        self.lattice, self.sites, self.species = cell_geometry(stru)
        elements = stru["species"]
        self.symbols = tuple(elements[it]["symbol"] for it in self.species)
        self.orbital_files = [case/fields["orbital_dir"]/el["orb_file"] for el in elements]
        self.upf = [case/fields["pseudo_dir"]/el["pp_file"] for el in elements]
        self.auxiliary = [case/el["abfs_file"] for el in elements if "abfs_file" in el]
        basis = load_orbitals(self.orbital_files)
        self.channels = [basis.orbital_indices(it) for it in self.species]
        self.mesh = read_charge_mesh(log)
        self.cutoff = float(fields["ecutrho"])
        self.domain = domain = GridDomain(self.mesh, self.comm if self.comm.size > 1 else None)
        grid = GridIntegrator(self.lattice, self.sites, self.species, basis, self.mesh, grid_slice=domain.real_slice)
        if self.c.shape[1] != grid.nao:
            raise ValueError("Orbital file and WFC AO dimensions differ")
        self.dv = grid.grid_weight
        nr = (domain.real_slice[0].stop - domain.real_slice[0].start)*self.mesh[1]*self.mesh[2]
        self.psi = np.empty((len(self.k), nr, self.e.shape[1]), complex)
        for points, chi, _ in bloch_tiles(grid, self.k):
            self.psi[:, points] = chi @ self.c
        # Gint sampled the original .orb mesh before the two-center transform.
        self.s = overlap_matrices(basis, self.lattice, self.sites, self.species, self.k)
        err = np.max(abs(self.c.conj().transpose(0, 2, 1) @ self.s @ self.c - np.eye(self.e.shape[1])))
        if not np.isfinite(err) or err > 3e-6:
            raise ValueError(f"Ground-state C†SC error {err:.3g}. Check the AO basis and k mesh")

    @cached_property
    def density(self):
        rho = 2*np.einsum("k,kpi,kpi->p", self.weights, self.psi[:, :, :self.no].conj(),
                          self.psi[:, :, :self.no]).real
        return rho * (2*self.no/(self.dv*self.domain.sum(rho.sum())))

    @cached_property
    def exchange(self):
        from lr.periodic_exchange import PeriodicExchange
        return PeriodicExchange(self, self.functional)
