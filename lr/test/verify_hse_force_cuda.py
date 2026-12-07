"""Compare CPU and CUDA singlet HSE06 forces from identical water KS orbitals."""
import argparse
from pathlib import Path

import numpy as np

from lr.hse_force import force_components
from lr.parallel import get_comm, root_call
from lr.test.verify_hse_force import check
from abacus_io import read_input


def verify_devices(repo, reference, libxc, *, ground_state=None, step=1e-5):
    comm = get_comm()
    snapshots = [reference, *sorted(reference.glob("fd*"))]
    if len(snapshots) != 19:
        raise ValueError("Expected the central geometry and 18 displaced H2O references")
    first = read_input(reference / "OUT.autotest/INPUT.info")
    native_device = first["device"].lower()
    for job in snapshots:
        info = read_input(job / "OUT.autotest/INPUT.info")
        if info["device"].lower() != native_device:
            raise ValueError(f"Inconsistent native device at {job}")
        if native_device == "gpu" and (info["device_exx"] != "gpu" or info["ks_solver"] != "cusolver"):
            raise ValueError(f"Native GPU reference needs device_exx gpu and ks_solver cusolver at {job}")
        if int(info["out_ri_cv"]) or int(info["out_mat_dh_vl"]):
            raise ValueError(f"Native reference exported RI or local-potential derivative matrices at {job}")
    if comm.rank == 0:
        print(f"Native reference device={native_device}, device_exx={first['device_exx']}, "
          f"ks_solver={first['ks_solver']} across all 19 geometries")
    work = reference if ground_state is None else ground_state
    # The eight TDA transitions use 4 occupied and 2 virtual orbitals. All 23
    # orbitals in wf_nao.txt are still available to the ground-state response.
    settings = dict(libxc=libxc, nvirt=2, nroots=2)
    cuda = force_components(repo, work, device="cuda", **settings)
    cpu = force_components(repo, work, device="cpu", **settings)
    root_call(comm, lambda: _compare_devices(reference, cuda, cpu, step))


def _compare_devices(reference, cuda, cpu, step):
    if cuda.excitation_terms.keys() != cpu.excitation_terms.keys():
        raise ValueError("The two devices returned different force terms")
    print("Maximum CUDA vs CPU differences from identical KS wavefunctions")
    for name in ("energies", "ground_force", "excitation_force", "total_force", *cpu.excitation_terms):
        if name in cpu.excitation_terms:
            actual, expected = cuda.excitation_terms[name], cpu.excitation_terms[name]
        else:
            actual, expected = getattr(cuda, name), getattr(cpu, name)
        print(f"{name:<30} {np.max(np.abs(actual-expected)):.3e}")
        tolerance = 2e-8 if name == "energies" else 1e-6
        np.testing.assert_allclose(actual, expected, rtol=0, atol=tolerance, err_msg=name)
    check(reference, cuda, step, 1e-4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("reference", type=Path, help="water run with the native force and 18 displacements")
    parser.add_argument("--ground-state", type=Path, help="optional separate ksdft input with matching geometry")
    parser.add_argument("--step", type=float, default=1e-5, help="one-sided Cartesian step in Bohr")
    parser.add_argument("--libxc", type=Path, help="path to the native reference's KXC-enabled Libxc")
    args = parser.parse_args()
    verify_devices(args.repo.resolve(), args.reference.resolve(), args.libxc,
                   ground_state=args.ground_state, step=args.step)
