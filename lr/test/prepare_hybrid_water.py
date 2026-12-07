"""Prepare the closed-shell water HF or HSE benchmark for a single-rank ABACUS run."""

import argparse
from pathlib import Path
import shutil

def prepare(repo, directory, functional, write_ri=True, ground_state_only=False, for_forces=False):
    source = repo / "tests/08_RI/lr_tddft_lda_s1_gamma"
    directory.mkdir(parents=True, exist_ok=False)
    for name in ("STRU", "KPT"):
        shutil.copyfile(source / name, directory / name)
    ground_state_only = ground_state_only or for_forces
    lines = []
    updates = {
        "pseudo_dir": str((repo / "tests/PP_ORB").resolve()),
        "orbital_dir": str((repo / "tests/PP_ORB").resolve()),
        "xc_kernel": functional,
        "scf_thr": "1e-10",
        "lr_nstates": "8",
        "cal_force": "0",
    }
    if for_forces:
        updates.update(nbands="23", ecutwfc="20", scf_thr="1e-12")
    for line in (source / "INPUT").read_text().splitlines():
        fields = line.split()
        if ground_state_only and fields:
            if fields[0].startswith(("lr_", "abs_")) or fields[0] in {"xc_kernel", "nvirt"}:
                continue
            if fields[0] == "esolver_type":
                line = "esolver_type ksdft"
        if fields and fields[0] in updates:
            line = f"{fields[0]} {updates[fields[0]]}"
        lines.append(line)
    lines.extend([
        f"dft_functional {functional}", "exx_real_number 1",
        "exx_ccp_rmesh_times 1", "exx_separate_loop 0",
        "out_wfc_lcao 1", f"out_ri_cv {int(write_ri and not ground_state_only)}",
    ])
    if for_forces:
        lines.append("out_mat_dh_vl 0")
    if not ground_state_only:
        lines.append("out_wfc_lr 1")
    (directory / "INPUT").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    if not __package__:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from lr.parallel import get_comm, root_call

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("functional", choices=("hf", "hse"))
    parser.add_argument("--no-ri-output", action="store_true", help="skip native Cs/Vs text output for an in-memory test")
    parser.add_argument("--ground-state-only", action="store_true",
                        help="prepare ksdft with ground-state wavefunctions and no RI text output")
    parser.add_argument("--force-input", action="store_true",
                        help="prepare pure KS orbitals for Python Z-vector forces (all 23 bands, 20 Ry)")
    args = parser.parse_args()
    root_call(get_comm(), lambda: prepare(args.repo, args.directory, args.functional,
                                         write_ri=not args.no_ri_output, ground_state_only=args.ground_state_only,
                                         for_forces=args.force_input))
