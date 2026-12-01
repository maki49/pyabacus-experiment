"""Generate and verify real Gamma H2O HSE06 analytic forces against native and displaced roots."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
from pyabacus.io.stru import read_stru

from lr.lda_force import BOHR_ANG, RY_EV
from lr.parallel import get_comm, root_call
from lr.verify_lda_force import LABELS, case_input, energies_and_roots, native_tables, native_reference_env


def generate(repo, base, abacus, step, jobs, native_device):
    template = repo / 'tests/08_RI/lr_tddft_lda_s1_gamma'
    base.mkdir(parents=True, exist_ok=False)
    lines = (template / 'STRU').read_text().splitlines()
    atoms = [i for i, line in enumerate(lines) if len(line.split()) == 6]
    assert len(atoms) == 3 and read_stru(template / 'STRU')['lat']['const'] == 1.
    settings = dict(nbands=23, nvirt=2, lr_nstates=2, dft_functional='hse', xc_kernel='hse',
                    exx_real_number=1, exx_ccp_rmesh_times=1, exx_separate_loop=0,
                    ecutwfc=20, scf_thr='1e-12', orbital_dir=repo/'tests/PP_ORB',
                    pseudo_dir=repo/'tests/PP_ORB', out_ri_cv=0, out_mat_dh_vl=0, out_wfc_lr=1)
    if native_device == 'gpu':
        settings.update(device='gpu', ks_solver='cusolver', device_exx='gpu')
    source = (template/'INPUT').read_text()
    center = case_input(source, dict(settings, cal_force=1, test_force=1, out_wfc_lcao=1))
    displaced = case_input(source, dict(settings, cal_force=0, out_wfc_lcao=0))
    env = native_reference_env()

    def run(job):
        i, j, sign = job
        if sign:
            folder = base / f'fd{i}{j}{sign:+d}'
            folder.mkdir()
            stru = lines.copy()
            row = stru[atoms[i]].split()
            row[j] = str(float(row[j]) + sign*step)
            stru[atoms[i]] = ' '.join(row)
            inp = displaced
        else:
            folder, stru, inp = base, lines, center
        (folder/'STRU').write_text('\n'.join(stru)+'\n')
        shutil.copyfile(template/'KPT', folder/'KPT')
        (folder/'INPUT').write_text(inp)
        with (folder/'case.log').open('w') as stream:
            subprocess.run([abacus], cwd=folder, env=env, check=True, stdout=stream, stderr=subprocess.STDOUT)

    todo = [(0, 0, 0)] + [(i, j, s) for i in range(3) for j in range(3) for s in (1, -1)]
    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(run, todo))


def check(base, result, step, fd_atol):
    log = (base/'OUT.autotest/running_scf.log').read_text()
    nroots, nat, _ = result.excitation_force.shape

    def positions(path):
        s = read_stru(path/'STRU')
        return s['lat']['const']*np.array([a['coord'] for el in s['species'] for a in el['atom']])

    def energies(path):
        ground, omega, character = energies_and_roots(path, nroots)
        folder = path/'OUT.autotest'
        # These native files retain more digits than terminal or spectrum tables.
        roots_file = folder/'Excitation_Energy_singlet.dat'
        if roots_file.is_file():
            omega = np.loadtxt(roots_file, ndmin=1)[:nroots]
        raw = (folder/'running_scf.log').read_text()
        last_ks = re.findall(r'^\s*E_KohnSham\s+[\d.eE+\-]+\s+([\d.eE+\-]+)', raw, re.MULTILINE)
        if last_ks:
            ground = float(last_ks[-1])
        return ground, omega, character

    def compare(label, computed, reference, limit):
        if computed.shape != reference.shape:
            raise ValueError(f'Shape mismatch for {label}: {computed.shape} vs {reference.shape}')
        print(f'{label:<48} {np.max(abs(computed-reference)):.3e} (limit {limit:.1e})', flush=True)
        np.testing.assert_allclose(computed, reference, atol=limit, rtol=0.)

    print('Maximum absolute error in Ry (energies and Z) or eV/Angstrom (forces)')
    _, omega, character = energies(base)
    compare('TDA energies', result.energies, omega, 2e-8)
    compare('Z stationarity', result.z_residuals, np.zeros(nroots), 2e-10)
    labels = dict(LABELS, exchange_transition='EXX DMTRANS FORCE (eV/Angstrom)',
                  exchange_relaxed='EXX GS-(T+Z) FORCE (eV/Angstrom)')
    for name, label in labels.items():
        compare(label, result.excitation_terms[name], native_tables(log, label, nat), 4e-6)
    native_ground, = native_tables(log, 'Ground State FORCE (eV/Angstrom)', nat)
    table = log.split('Excitation-energy force contributions (-dOmega/dR) of each state: (eV/Angstrom)')[1]
    rows = [line.split('force')[1].split() for line in table.split('TIME STATISTICS')[0].splitlines() if 'force' in line]
    native = np.array(rows, float).reshape(nroots, nat, 3)
    compare('Ground-state force before drift correction', result.ground_force, native_ground, 4e-6)
    compare('Excitation-energy force vs native', result.excitation_force, native, 4e-6)
    compare('Total force vs native', result.total_force, native+native_ground, 5e-6)
    excitation_fd = np.empty_like(native)
    total_fd = np.empty_like(native)
    center = positions(base)
    for i in range(nat):
        for axis in range(3):
            values = []
            for sign in (1, -1):
                path = base/f'fd{i}{axis}{sign:+d}'
                ground, omega, assignment = energies(path)
                if assignment != character:
                    raise ValueError(f'TDA root changed dominant transition in {path}')
                move = np.zeros_like(center)
                move[i, axis] = sign*step
                np.testing.assert_allclose(positions(path)-center, move, atol=1e-12, rtol=0.)
                values.append((omega*RY_EV, ground+omega*RY_EV))
            fd = -(np.array(values[0])-values[1])/(2*step*BOHR_ANG)
            excitation_fd[:, i, axis], total_fd[:, i, axis] = fd
    compare('Excitation-energy force vs central difference', result.excitation_force, excitation_fd, fd_atol)
    compare('Total force vs central difference', result.total_force, total_fd, fd_atol)
    compare('Native excitation force vs central difference', native, excitation_fd, fd_atol)
    compare('Native total force vs central difference', native+native_ground, total_fd, fd_atol)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('repo', type=Path)
    cli.add_argument('work', type=Path)
    cli.add_argument('--abacus', type=Path)
    cli.add_argument('--jobs', type=int, default=1)
    cli.add_argument('--step', type=float, default=1e-5, help='half step for each Cartesian central difference in Bohr')
    cli.add_argument('--native-device', choices=('cpu', 'gpu'), default='cpu')
    cli.add_argument('--fd-atol', type=float, default=1e-4, help='central-difference tolerance in eV/Angstrom')
    cli.add_argument('--libxc', type=Path)
    cli.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    cli.add_argument('--reuse', action='store_true')
    cli.add_argument('--references-only', action='store_true')
    args = cli.parse_args()
    if args.step <= 0 or args.jobs < 1 or args.fd_atol <= 0:
        cli.error('step, jobs and FD tolerance must all be positive')
    comm = get_comm()
    if not args.reuse:
        if args.abacus is None:
            cli.error('--abacus is required for generating the validation fixtures')
        root_call(comm, lambda: generate(args.repo.resolve(), args.work, args.abacus.resolve(),
                                         args.step, args.jobs, args.native_device))
    if not args.references_only:
        from lr.hse_force import force_components
        result = force_components(args.repo.resolve(), args.work, args.libxc, device=args.device)
        root_call(comm, lambda: check(args.work, result, args.step, args.fd_atol))
