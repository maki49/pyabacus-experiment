"""Pass a finite-q pyabacus TDA eigensystem to stateid in its original orbital gauge."""
import numpy as np
from scipy.constants import physical_constants

from stateid.models import AOLabel, BasisConvention, LRData, Structure, TDAData
from stateid.workflows import analyze_exciton


def to_stateid(roots):
    sector = roots.sector
    g = sector.g
    labels = tuple(AOLabel(atom, g.symbols[atom], int(l), int(z)+1, int(m))
                   for atom, channels in enumerate(g.channels) for _, l, z, m in channels)
    occ = range(sector.occ.start, sector.occ.stop)
    virt = range(sector.virt.start, sector.virt.stop)
    rows = np.array([(k, 0, i, 0, a) for k in range(len(g.k)) for i in occ for a in virt])
    ev = physical_constants["Rydberg constant times hc in eV"][0]
    ang = physical_constants["Bohr radius"][0]*1e10
    data = LRData(roots.x, None, roots.energies_ry*ev, rows, "TDA", source="pyabacus-call",
                  converged=np.ones(len(roots.energies_ry), dtype=bool))
    return TDAData(data=data, channel="singlet", kpoints_fractional=g.k, weights=g.weights,
                   orbital_coefficients=(tuple(g.c),), overlaps=g.s, occupied_counts=(g.no,),
                   windows={0: (occ, virt)}, cell=Structure(g.lattice*ang, g.sites @ np.linalg.inv(g.lattice), g.symbols),
                   ao_labels=labels, unreduced=True, basis_convention=BasisConvention(bloch_phase=1, bloch_ratom=0),
                   q_fractional=sector.q, electron_k_indices=sector.partner,
                   metadata={"kernel": sector.kernel, "energy_unit_input": "Ry", "amplitude_weight": "sqrt(w_k)"})


def analyze(roots, groups=None, *, energy_atol_ev=1e-4, **options):
    from spglib import get_pointgroup
    data = to_stateid(roots)
    if groups is None:
        groups = [part.tolist() for part in np.split(np.arange(1, len(roots.energies_ry)+1),
                  np.flatnonzero(np.diff(data.data.energies_ev) > energy_atol_ev)+1)]
    report = analyze_exciton(data, roots=groups, energy_atol_ev=energy_atol_ev, **options)
    operations = report["subspaces"][0]["operations"]
    rotations = np.unique([op["rotation_fractional"] for op in operations], axis=0)
    report["little_co_group"] = get_pointgroup(rotations)[0].strip()
    return report
