"""Converged closed-shell, norm-conserving LCAO ground state for static DFPT."""
from pathlib import Path

import numpy as np
from pyabacus.ModuleGint import LocalIonicPotential

from abacus_io import (cell_geometry, load_orbitals, read_charge_mesh, read_gamma_wavefunctions,
                       read_input, read_k_mesh, read_k_wavefunctions, read_stru, read_upf_header)
from electrostatics import derivatives_lda
from .fields import FourierGrid, density_pair, project, sample_bloch
from .two_center import BlochIntegrals, TwoCenter


class GroundState:
    def __init__(self, case, libxc=None):
        case = Path(case)
        inp = read_input(case / "INPUT")
        out = case / ("OUT." + inp.get("suffix", "ABACUS"))
        fields = read_input(out / "INPUT.info")
        log = (out / "running_scf.log").read_text()
        if "#SCF IS CONVERGED#" not in log:
            raise ValueError("DFPT needs a converged SCF")
        if (fields["basis_type"], fields["nspin"], fields["dft_functional"].lower()) != ("lcao", "1", "lda"):
            raise ValueError("Use a scalar, closed-shell Slater/PZ LDA LCAO ground state")
        if fields["symmetry"] != "-1" and fields["gamma_only"] != "1":
            raise ValueError("Use symmetry -1 for the full k mesh")
        if (int(fields["nbspline"]) > 0 or fields["vdw_method"].lower() != "none"
                or any(int(fields.get(key, 0)) for key in ("dft_plus_u", "deepks_scf", "efield_flag", "imp_sol",
                                                           "lspinorb", "gate_flag", "dip_cor_flag"))):
            raise ValueError("This workflow supports the unmodified scalar KS Hamiltonian and exact structure factors")
        stru = read_stru(case / inp.get("stru_file", "STRU"))
        self.lattice, self.sites, self.species = cell_geometry(stru)
        elements = stru["species"]
        self.symbols = np.array([elements[it]["symbol"] for it in self.species])
        self.masses = np.array([elements[it]["mass"] for it in self.species])
        self.upf = [str(case / fields["pseudo_dir"] / el["pp_file"]) for el in elements]
        charges = []
        for path in self.upf:
            head = read_upf_header(path)
            if head.get("pseudo_type") != "NC" or head.get("core_correction", "").lower() not in ("f", "false", ".false.", "0"):
                raise ValueError(f"Use scalar numeric NC UPF2 without NLCC: {path}")
            charges.append(float(head["z_valence"]))
        self.charges = np.array(charges)[self.species]
        orbitals = [case / fields["orbital_dir"] / el["orb_file"] for el in elements]
        self.basis = load_orbitals(orbitals)
        # Two-center tabulation resamples its radial functions. Gint needs the original .orb mesh.
        self.tables = TwoCenter(load_orbitals(orbitals), self.upf)
        self.k, self.weights = read_k_mesh(out)
        self.mesh = read_charge_mesh(log)
        self.cutoff = float(fields["ecutrho"])
        self.rcut = float(fields["pseudo_rcut"])
        self.libxc = libxc
        self.volume = abs(np.linalg.det(self.lattice))
        self.ints = BlochIntegrals(self.tables, self.lattice, self.sites, self.species, self.k)
        self.chi, self.grad, self.dv = sample_bloch(self.lattice, self.sites, self.species, self.basis, self.mesh, self.k)
        if fields["gamma_only"] == "1":
            if len(self.k) != 1 or np.max(abs(self.k)) > 1e-10:
                raise ValueError("gamma_only requires the Gamma point")
            bands = [read_gamma_wavefunctions(out/"wf_nao.txt")]
        else:
            bands = [read_k_wavefunctions(out/f"wfk{i+1}_nao.txt") for i in range(len(self.k))]
        self.c, self.e, occ = map(np.asarray, zip(*bands))
        occ = occ / self.weights[:, None]
        if not all(np.isfinite(a).all() for a in (self.c, self.e, occ)):
            raise ValueError("Non-finite LCAO coefficients, energies or occupations")
        self.no = int(np.sum(occ[0] > 1))
        if self.c.shape[1] != self.chi.shape[2] or self.c.shape[1] != self.c.shape[2] or not 0 < self.no < self.c.shape[1]:
            raise ValueError("Save all LCAO bands (nbands=nao), including an empty band")
        if (np.max(abs(occ[:, :self.no]-2)) > 1e-6 or np.max(abs(occ[:, self.no:])) > 1e-6
                or np.min(self.e[:, self.no:]) <= np.max(self.e[:, :self.no]) + 1e-8):
            raise ValueError("Static insulating response requires a gap and integer closed-shell occupations")
        self.o = self.c[:, :, :self.no]
        self.p = 2*self.o @ self.o.conj().transpose(0, 2, 1)
        self.w = 2*(self.o*self.e[:, None, :self.no]) @ self.o.conj().transpose(0, 2, 1)
        self.ne = 2*self.no
        if abs(self.charges.sum()-self.ne) > 1e-7:
            raise ValueError("A neutral primitive cell is required")
        rho = sum(w * density_pair(a, p, a).real for w, a, p in zip(self.weights, self.chi, self.p))
        self.norm = self.ne / (self.dv*rho.sum())
        self.rho = self.norm*rho
        ions = LocalIonicPotential(self.lattice, self.sites, self.species, self.mesh, self.upf,
                                   self.cutoff, pseudo_rcut=self.rcut)
        fft = FourierGrid(self.mesh, self.lattice, self.cutoff, np.zeros(3))
        vxc, fxc = derivatives_lda(self.rho, libxc, order=2, density_cutoff=1e-10)
        self.v = ions.field.ravel() + fft.hartree(self.rho).real + 2*vxc
        self.fxc = 2*fxc
        self.metric_error = 0.
        self.ks_error = 0.
        self.h = np.empty_like(self.ints.s)
        for k, c in enumerate(self.c):
            h = self.ints.t[k] + project(self.chi[k], self.v, self.chi[k], self.dv)
            for b, _, coupling in self.ints.projectors:
                h += b[k] @ coupling @ b[k].conj().T
            self.h[k] = h
            s = self.ints.s[k]
            self.metric_error = max(self.metric_error, np.max(abs(c.conj().T @ s @ c - np.eye(len(c)))))
            self.ks_error = max(self.ks_error, np.max(abs(h @ c - (s @ c)*self.e[k])))
        if self.metric_error > 2e-6 or self.ks_error > 5e-5:
            raise ValueError(f"Ground-state replay mismatch: C†SC {self.metric_error:.3g}, KS residual {self.ks_error:.3g} Ry")
