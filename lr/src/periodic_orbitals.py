"""Scalar ABACUS LCAO orbitals for neutral excitations on an unreduced k mesh."""
from functools import cached_property
from pathlib import Path
import re

import numpy as np
from pyabacus.ModuleGint import GridIntegrator

from abacus_io import (cell_geometry, load_orbitals, read_charge_mesh, read_gamma_wavefunctions,
                       read_input, read_k_mesh, read_k_wavefunctions, read_stru)
from ao import bloch_tiles, overlap_matrices
from lr.domain import GridDomain
from lr.parallel import get_comm


class ScalarOrbitals:
    """Read an unreduced scalar SCF without sampling all wavefunctions on the grid."""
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
        self.occupations = occ/self.weights[:, None]
        if not all(np.isfinite(x).all() for x in (self.c, self.e, self.occupations)):
            raise ValueError("Nonfinite SCF wavefunctions, energies or occupations")
        stru = read_stru(case/inp.get("stru_file", "STRU"))
        self.lattice, self.sites, self.species = cell_geometry(stru)
        elements = stru["species"]
        self.symbols = tuple(elements[it]["symbol"] for it in self.species)
        self.orbital_files = [case/fields["orbital_dir"]/el["orb_file"] for el in elements]
        self.upf = [case/fields["pseudo_dir"]/el["pp_file"] for el in elements]
        self.auxiliary = [case/el["abfs_file"] for el in elements if "abfs_file" in el]
        self.basis = load_orbitals(self.orbital_files)
        self.channels = [self.basis.orbital_indices(it) for it in self.species]
        if self.c.shape[1] != sum(map(len, self.channels)):
            raise ValueError("Orbital file and WFC AO dimensions differ")
        self.mesh = read_charge_mesh(log)
        self.cutoff = float(fields["ecutrho"])
        self.domain = GridDomain(self.mesh, self.comm if self.comm.size > 1 else None)

    def grid_integrator(self):
        return GridIntegrator(self.lattice, self.sites, self.species, self.basis, self.mesh,
                              grid_slice=self.domain.real_slice)

    def density_matrices(self, rows=slice(None)):
        """Spin-summed P(k) without k weights, optionally restricted to a set of AO rows."""
        occupied = np.flatnonzero(np.any(self.occupations != 0., axis=0))
        if not occupied.size:
            raise ValueError("SCF orbitals contain no occupied bands")
        n = occupied[-1]+1
        c = self.c[:, :, :n]
        return (c[:, rows]*self.occupations[:, None, :n]) @ c.conj().transpose(0, 2, 1)


class PeriodicOrbitals(ScalarOrbitals):
    """KS data, AO metrics and sampled orbitals shared by calculations at different q."""
    def __init__(self, case, *, comm=None):
        super().__init__(case, comm=comm)
        occ = self.occupations
        self.no = int(np.count_nonzero(occ[0] > 1.))
        if (not 0 < self.no < self.e.shape[1] or not np.allclose(occ[:, :self.no], 2., atol=2e-6, rtol=0)
                or not np.allclose(occ[:, self.no:], 0., atol=2e-6, rtol=0)
                or np.min(self.e[:, self.no:]) <= np.max(self.e[:, :self.no])):
            raise ValueError("Save occupied and empty bands of a gapped, integer-occupied ground state")
        domain = self.domain
        grid = self.grid_integrator()
        self.dv = grid.grid_weight
        nr = (domain.real_slice[0].stop - domain.real_slice[0].start)*self.mesh[1]*self.mesh[2]
        self.psi = np.empty((len(self.k), nr, self.e.shape[1]), complex)
        for points, chi, _ in bloch_tiles(grid, self.k):
            self.psi[:, points] = chi @ self.c
        # Keep self.basis on its original mesh for later Gint calls.
        self.s = overlap_matrices(load_orbitals(self.orbital_files), self.lattice, self.sites, self.species, self.k)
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
