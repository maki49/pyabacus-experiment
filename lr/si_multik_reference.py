"""Build a diagnostic copy of a native Ninja ABACUS executable for the Si multi-k test."""
import argparse
import json
from pathlib import Path
import shlex
import shutil
import subprocess


def instrument(build, destination, target):
    """Use the original compile/link flags; replace two objects only in the copied executable."""
    destination.mkdir(parents=True, exist_ok=False)
    db = json.loads((build / "compile_commands.json").read_text())
    ninja = next(line.split("=", 1)[1] for line in (build / "CMakeCache.txt").read_text().splitlines()
                 if line.startswith("CMAKE_MAKE_PROGRAM:"))
    commands = subprocess.check_output([ninja, "-C", build, "-t", "commands", target], text=True)
    link = shlex.split(commands.splitlines()[-1])
    if link[:2] != [":", "&&"] or link[-2:] != ["&&", ":"]:
        raise ValueError("Expected a direct CMake Ninja executable link")
    link = link[2:-2]
    probe = Path(__file__).with_name("si_multik_probe.h").resolve()
    for name in ("hamilt_casida.cpp", "operator_lr_hxc.cpp"):
        entry, = (x for x in db if Path(x["file"]).name == name and x["output"] in link)
        source = Path(entry["file"])
        code = source.read_text()
        if name == "hamilt_casida.cpp":
            marker = "        return Amat_full;"
            insertion = """        if (GlobalV::MY_RANK == 0) {
                std::ofstream out("native-A.txt");
                out.precision(17);
                for (const auto& a : Amat_full) out << std::real(a) << " " << std::imag(a) << "\\n";
            }
"""
        else:
            marker = "            LR_Util::set_HR_real_imag_part(hr_real_imag, *this->hR, part);"
            insertion = """            static int action_part = 0;
            if (action_part / 2 == 8) {
                dump_silicon_trial(pmat, hr_real_imag, this->pot.lock()->get_rho_basis(),
                                   rho, vr_hxc.c, part, GlobalV::MY_RANK);
            }
            ++action_part;
"""
        if code.count(marker) != 1:
            raise ValueError(f"Unrecognized probe location in {source}")
        src = destination / name
        src.write_text(f'#include "{probe}"\n' + code.replace(marker, insertion + marker))
        args = shlex.split(entry["command"])
        obj = destination / (name+".o")
        args[args.index(entry["file"])] = str(src)
        args[args.index("-o")+1] = str(obj)
        subprocess.run([*args, "-iquote", str(source.parent)], cwd=entry["directory"], check=True)
        link[link.index(entry["output"])] = str(obj)
    exe = destination / "abacus-si-probe"
    link[link.index("-o")+1] = str(exe)
    subprocess.run(link, cwd=build, check=True)
    return exe


def prepare(repo, case):
    case.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(repo / "tests/08_RI/lr_tddft_multik/STRU", case / "STRU")
    (case / "INPUT").write_text(f"""INPUT_PARAMETERS
suffix silicon
pseudo_dir {repo}/tests/PP_ORB
orbital_dir {repo}/tests/PP_ORB
calculation scf
esolver_type ks-lr
basis_type lcao
ks_solver scalapack_gvx
symmetry -1
gamma_only 0
nbands 6
nspin 1
nb2d 2
ecutwfc 20
scf_thr 1e-11
scf_nmax 100
dft_functional lda
smearing_method gaussian
smearing_sigma 0.001
mixing_beta 0.45
xc_kernel rpa
nvirt 2
lr_nstates 24
lr_solver lapack
out_wfc_lcao 1
out_mat_hs2 1 14
out_mat_hs 1 14
cal_force 0
""")
    (case / "KPT").write_text("K_POINTS\n3\nDirect\n0 0 0 1\n0.19 0.08 0.12 1\n-0.19 -0.08 -0.12 1\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("repo", "build", "work"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--target", default="abacus_basic_para")
    args = parser.parse_args()
    prepare(args.repo.resolve(), args.work.resolve()/"case")
    print(instrument(args.build.resolve(), args.work.resolve()/"probe", args.target))
