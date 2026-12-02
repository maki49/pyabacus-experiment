"""Compute the phonons and screened electron–phonon vertex at one wave vector."""
import argparse
from fractions import Fraction
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.constants import physical_constants

from .ground import GroundState
from .phonons import ForceResponse, phonon_modes
from .response import WaveVector


def calculate(ground, q, *, tol=1e-9, force_step=1e-3, max_cells=64, frequency_floor=1e-6, gamma_asr=True):
    wave = WaveVector(ground, q)
    force = ForceResponse(wave, max_cells)
    nat = len(ground.sites)
    columns, vertices, residuals = [], [], []
    for atom in range(nat):
        for axis in range(3):
            response = wave.solve(atom, axis, tol)
            columns.append(force.column(atom, axis, response, force_step))
            vertices.append(response.D)
            residuals.append((response.iterations, response.sternheimer_residual, response.dm_residual,
                              response.density_residual))
    phi = np.stack(columns, axis=1)
    vertices = np.asarray(vertices)
    asr = gamma_asr and np.max(abs(wave.q)) < 1e-12
    herm_error = np.max(abs(phi-phi.conj().T))
    if not np.isfinite(herm_error) or herm_error > 1e-4:
        raise ValueError(f"Raw Hessian is not Hermitian: {herm_error:.4g} Ry/Bohr²")
    phi_used = (phi+phi.conj().T)/2
    if asr:
        translation = np.tile(np.eye(3), (nat, 1))
        projector = np.eye(3*nat) - translation @ translation.T/nat
        phi_used = projector @ phi_used @ projector
    dyn, omega2, omega, modes, valid, coupling = phonon_modes(phi_used, ground.masses, vertices, frequency_floor)
    time = physical_constants["atomic unit of time"][0]
    return dict(q=wave.q, k=ground.k, k_plus_q=wave.partner, k_weights=ground.weights,
                phase_convention="Bloch and displacement phases exp(+2pi i k.R), exp(+2pi i q.R); no ionic basis phase",
                lattice_bohr=ground.lattice, positions_bohr=ground.sites, masses_u=ground.masses,
                atomic_symbols=ground.symbols, fft_mesh=ground.mesh, ecutrho_Ry=ground.cutoff, response_tol=tol,
                band_energy_Ry=ground.e, nocc=ground.no,
                D_Ry_per_bohr=vertices.reshape(nat, 3, *vertices.shape[1:]),
                phi_raw_Ry_per_bohr2=phi, phi_used_Ry_per_bohr2=phi_used,
                dynamical_au=dyn, omega2_au=omega2, signed_frequency_THz=omega/(2*np.pi*time*1e12),
                eigenvectors=modes, valid_mode=valid, g_Ry=coupling,
                gamma_asr_applied=asr, hermiticity_error=herm_error, force_step_bohr=force_step,
                force_supercell=force.repeat, frequency_floor_au=frequency_floor,
                iterations=np.asarray(residuals)[:, 0].astype(int),
                sternheimer_residual=np.asarray(residuals)[:, 1], dm_residual=np.asarray(residuals)[:, 2],
                density_residual=np.asarray(residuals)[:, 3],
                ground_metric_error=ground.metric_error, ground_ks_residual_Ry=ground.ks_error)


def save_result(path, result):
    path = Path(path)
    stream = NamedTemporaryFile(dir=path.parent, prefix=path.name+".", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            np.savez_compressed(stream, **result)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def reduced_coordinate(value):
    try:
        return float(Fraction(value))
    except (ValueError, ZeroDivisionError) as exc:
        raise argparse.ArgumentTypeError("Use a decimal or a fraction such as 1/3") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, help="ABACUS case containing INPUT, STRU and OUT.<suffix>")
    parser.add_argument("--q", type=reduced_coordinate, nargs=3, required=True, metavar=("Q1", "Q2", "Q3"))
    parser.add_argument("--output", type=Path, required=True, help="Output NPZ")
    parser.add_argument("--libxc", help="Path to a Libxc shared library providing Slater/PZ LDA")
    parser.add_argument("--tol", type=float, default=1e-9)
    parser.add_argument("--force-step", type=float, default=1e-3, help="Tangent differentiation step in Bohr")
    parser.add_argument("--max-cells", type=int, default=64, help="Largest diagonal supercell for force evaluation")
    parser.add_argument("--frequency-floor", type=float, default=1e-6, help="Minimum positive angular frequency in a.u. for g")
    parser.add_argument("--no-gamma-asr", action="store_true", help="Keep the raw translation drift at Gamma")
    args = parser.parse_args()
    result = calculate(GroundState(args.case, args.libxc), args.q, tol=args.tol, force_step=args.force_step,
                       max_cells=args.max_cells, frequency_floor=args.frequency_floor, gamma_asr=not args.no_gamma_asr)
    save_result(args.output, result)
    print(f"q = {result['q']}; signed frequencies (THz) = {result['signed_frequency_THz']}")
    print(f"max density residual = {max(result['density_residual']):.3e}, "
          f"raw force-constant Hermiticity error = {result['hermiticity_error']:.3e} Ry/Bohr²")
    print(f"Wrote {args.output} with {sum(result['valid_mode'])} normalized modes")


if __name__ == "__main__":
    main()
