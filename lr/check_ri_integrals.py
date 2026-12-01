"""Check real-Gamma RI integrals and their derivatives for a native ABACUS water run."""
import argparse
from pathlib import Path

import numpy as np
from pyabacus.io.stru import read_stru
from pylri import RIExchange, read_ri_blocks


def input_fields(path):
    fields = [line.partition("#")[0].split() for line in path.read_text().splitlines()]
    return {row[0]: row[1] for row in fields if len(row) >= 2}


def reference_case(work, orbital_dir):
    structure = read_stru(work / "STRU")
    if structure["coord_type"] != "Cartesian":
        raise ValueError("This water reference expects Cartesian coordinates in lattice-constant units")
    scale = structure["lat"]["const"]
    lattice = np.array(structure["lat"]["vec"]) * scale
    elements = structure["species"]
    positions = np.array([a["coord"] for el in elements for a in el["atom"]]) * scale
    species = [it for it, el in enumerate(elements) for _ in el["atom"]]
    inp = input_fields(work / "INPUT")
    output = work / f"OUT.{inp.get('suffix', 'ABACUS')}"
    info = input_fields(output / "INPUT.info")
    orbdir = orbital_dir or (work / info["orbital_dir"])
    orbitals = [str(orbdir / el["orb_file"]) for el in elements]
    auxiliary = [work / el["abfs_file"] for el in elements if "abfs_file" in el]
    return lattice, positions, species, orbitals, auxiliary, output, info


def check_files(disk, generated, name, *, digits):
    if disk.keys() != generated.keys():
        raise AssertionError(f"{name} block keys differ; missing {disk.keys() - generated.keys()}, "
                             f"extra {generated.keys() - disk.keys()}")
    atol, rtol = (2e-9, 1e-9) if digits == 17 else (2e-8, 5.1e-6)
    error = 0.
    for key, ref in disk.items():
        actual = generated[key]
        error = max(error, np.max(abs(actual-ref)))
        np.testing.assert_allclose(actual, ref, rtol=rtol, atol=atol, err_msg=f"{name} {key}")
    print(f"{name}: {len(disk)} native blocks, maximum absolute difference {error:.4e}")


def check_derivative(name, central, analytic, plus, minus, delta, step, relative_tol):
    if not (central.keys() == plus.keys() == minus.keys()):
        raise AssertionError("The finite difference crosses a real-space block cutoff")
    if len(analytic) != 3 or any(component.keys() != central.keys() for component in analytic):
        raise AssertionError(f"{name}: derivative block set disagrees with values")
    err = 0.
    scale = 0.
    for key in central:
        i, j, _ = key
        direction = delta[j] - delta[i]
        exact = sum(analytic[k][key]*direction[k] for k in range(3))
        fd = (plus[key]-minus[key])/(2*step)
        err = max(err, np.max(abs(exact-fd)))
        scale = max(scale, np.max(abs(fd)))
    print(f"{name}: maximum directional FD error {err:.4e}, maximum |FD| {scale:.4e} per bohr")
    if scale == 0 or err > relative_tol*scale:
        raise AssertionError(f"{name}: relative displacement derivative disagrees with central difference")


def check(work, digits, step, device, orbital_dir):
    from pyabacus.ModuleRI import generate_ri_integrals

    lattice, positions, species, orbitals, auxiliary, output, info = reference_case(work, orbital_dir)
    kernel = info["dft_functional"].lower()
    settings = dict(kernel=kernel, auxiliary_files=auxiliary, lcao_ecut=float(info["lcao_ecut"]),
                    lcao_dk=float(info["lcao_dk"]), lcao_dr=float(info["lcao_dr"]),
                    lcao_rmax=float(info["lcao_rmax"]), kmesh_times=4.,
                    rmesh_times=float(info["exx_ccp_rmesh_times"]),
                    pca_threshold=float(info["exx_pca_threshold"]),
                    cs_inv_thr=float(info["exx_cs_inv_thr"]),
                    singularity_correction=info["exx_singularity_correction"])
    if kernel == "hse":
        settings["omega"] = float(info["exx_erfc_omega"])
    print(f"{kernel.upper()} native files {output}, LibRI {device}", flush=True)
    cs_file, vs_file = read_ri_blocks(output, len(species))

    def generate(pos, derivatives):
        return generate_ri_integrals(lattice, pos, species, orbitals, derivatives=derivatives, **settings)

    cs, vs, dcs, dvs = generate(positions, True)
    check_files(cs_file, cs, "C", digits=digits)
    check_files(vs_file, vs, "V", digits=digits)
    counts = [cs_file[i, i, (0, 0, 0)].shape[1] for i in range(len(species))]
    screening = dict(c_threshold=float(info["exx_c_threshold"]), v_threshold=float(info["exx_v_threshold"]))
    ex_file = RIExchange(lattice, positions, counts, cs_file, vs_file, **screening)
    ex_mem = RIExchange(lattice, positions, counts, cs, vs, device=device, **screening)
    rng = np.random.default_rng(43)
    p = rng.normal(size=(sum(counts), sum(counts)))
    h_ref = ex_file.apply_exchange(p)
    h = ex_mem.apply_exchange(p)
    print(f"Directed AO exchange: max error {np.max(abs(h-h_ref)):.4e} Ry, "
          f"max |H-H.T| {np.max(abs(h-h.T)):.3e} Ry")
    np.testing.assert_allclose(h, h_ref, rtol=0, atol=1e-7 if digits == 17 else 5e-5)
    delta = rng.normal(size=positions.shape)
    delta /= np.max(abs(delta))
    c_plus, v_plus, _, _ = generate(positions + step*delta, False)
    c_minus, v_minus, _, _ = generate(positions - step*delta, False)
    ex_mem.set_derivatives(dcs, dvs)
    def perturbed_exchange(c, v, offset):
        return RIExchange(lattice, positions + offset*delta, counts, c, v, device=device, **screening)
    plus = perturbed_exchange(c_plus, v_plus, step)
    minus = perturbed_exchange(c_minus, v_minus, -step)
    response_derivative = (minus.apply_exchange(p) - plus.apply_exchange(p))/(2*step)
    if device == "cuda":
        cpu = RIExchange(lattice, positions, counts, cs, vs, **screening)
        cpu.set_derivatives(dcs, dvs)
        cpu_h = cpu.apply_exchange(p)
        print(f"CPU/GPU AO matrix max difference {np.max(abs(h-cpu_h)):.4e} Ry")
        np.testing.assert_allclose(h, cpu_h, atol=2e-11, rtol=2e-12)
    for label, left in (("mixed", rng.normal(size=p.shape)), ("same", p)):
        force = ex_mem.exchange_force(left, p)
        if device == "cuda":
            cpu_f = cpu.exchange_force(left, p)
            print(f"CPU/GPU {label} force max difference {np.max(abs(force-cpu_f)):.4e} Ry/Bohr")
            np.testing.assert_allclose(force, cpu_f, atol=2e-10, rtol=2e-12)
        fd = np.sum(left*response_derivative)
        projected = np.sum(force*delta)
        print(f"{label} AO exchange force along displacement: {projected:.8f}, FD {fd:.8f}, "
              f"absolute difference {abs(projected - fd):.3e} Ry/Bohr")
        np.testing.assert_allclose(force.sum(axis=0), 0., atol=2e-10)
        np.testing.assert_allclose(projected, fd, atol=8e-6, rtol=2e-6)
    # ABACUS interpolates values and analytic radial derivatives separately.
    # In this water basis the O-H fitting metric has condition number 1e5.
    check_derivative("dC", cs, dcs, c_plus, c_minus, delta, step, 6e-4)
    check_derivative("dV", vs, dvs, v_plus, v_minus, delta, step, 3e-6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="directory with native INPUT, STRU, OUT.*/Cs and Vs")
    parser.add_argument("--digits", type=int, choices=(6, 17), default=6, help="native Cs/Vs text precision")
    parser.add_argument("--step", type=float, default=3e-4, help="Cartesian displacement scale in Bohr")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="LibRI contraction backend")
    parser.add_argument("--orbital-dir", type=Path, help="local path to the orbitals used by this run")
    args = parser.parse_args()
    if not np.isfinite(args.step) or args.step <= 0:
        parser.error("--step must be positive and finite")
    check(args.work, args.digits, args.step, args.device, args.orbital_dir)
