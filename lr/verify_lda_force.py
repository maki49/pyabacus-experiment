"""Check the H2O LDA forces against ABACUS force components and 18 displaced energies."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
from pyabacus.io.stru import read_stru

from lr.lda_force import BOHR_ANG, RY_EV, force_components
from lr.parallel import get_comm, root_call


LABELS = {
    'transition': 'HXC DMTRANS FORCE (eV/Angstrom)',
    'third_derivative': 'GXC DMTRANS FORCE (eV/Angstrom)',
    'relaxed': 'H_GS-(T+Z) FORCE (without EXX) (eV/Angstrom)',
    'overlap': 'OVERLAP-EDM FORCE (eV/Angstrom)',
}


def case_input(base_text, fields):
    kept = [line for line in base_text.splitlines() if not line.split() or line.split()[0] not in fields]
    return '\n'.join(kept + [f'{key} {value}' for key, value in fields.items()]) + '\n'


def native_reference_env():
    """Run each native reference as a fresh single-rank process, including under mpiexec."""
    prefixes = ('PMI_', 'PMIX_', 'MPI_LOCAL', 'OMPI_COMM_WORLD_', 'OMPI_MCA_ess',
                'OMPI_MCA_orte_', 'OMPI_MCA_pmix', 'I_MPI_HYDRA_UUID')
    env = {key: value for key, value in os.environ.items() if not key.startswith(prefixes)}
    env.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    return env


def generate(repo, base, abacus, step, jobs, nvirt):
    sample = repo / 'tests/08_RI/lr_tddft_lda_s1_gamma'
    base.mkdir(parents=True, exist_ok=False)
    arr = (sample / 'STRU').read_text().splitlines()
    # This fixture has Cartesian coordinates with LATTICE_CONSTANT = 1 Bohr.
    atom_lines = [i for i, row in enumerate(arr) if len(row.split()) == 6]
    assert len(atom_lines) == 3 and read_stru(sample / 'STRU')['lat']['const'] == 1.
    common = dict(nbands=23, nvirt=nvirt, dft_functional='lda', ecutwfc=20,
                  scf_thr='1e-12', pseudo_dir=repo/'tests/PP_ORB', orbital_dir=repo/'tests/PP_ORB')
    template = (sample / 'INPUT').read_text()
    energies = case_input(template, dict(common, cal_force=0))
    central = case_input(template, dict(common, cal_force=1, test_force=1, out_wfc_lcao=1,
                                        out_mat_dh_t='1 15', out_mat_dh_vl='0', out_mat_dh_vnl='1 15'))
    env = native_reference_env()

    def run(path, structure, inp):
        (path / 'STRU').write_text('\n'.join(structure)+'\n')
        shutil.copyfile(sample / 'KPT', path / 'KPT')
        (path / 'INPUT').write_text(inp)
        with (path / 'case.log').open('w') as stream:
            subprocess.run([abacus], cwd=path, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)

    run(base, arr, central)

    def displaced(args):
        atom, axis, sign = args
        path = base / f'fd{atom}{axis}{sign:+d}'
        path.mkdir()
        rows = arr.copy()
        values = rows[atom_lines[atom]].split()
        values[axis] = str(float(values[axis]) + sign*step)
        rows[atom_lines[atom]] = ' '.join(values)
        run(path, rows, energies)

    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(displaced, [(i, j, s) for i in range(3) for j in range(3) for s in (1, -1)]))


def native_tables(log, label, nat):
    tables = []
    for block in log.split('#'+label+'#')[1:]:
        lines = [line.split()[1:] for line in block.splitlines()[:nat+5]
                 if re.match(r'\s*[A-Za-z]+\d+\s', line)]
        if len(lines) != nat:
            raise ValueError(f'Incomplete {label} table')
        tables.append(np.array(lines, dtype=float))
    if not tables:
        raise ValueError(f'No {label} table found, use test_force 1 for the reference run')
    return np.array(tables)


def energies_and_roots(case, count):
    log = (case / 'OUT.autotest/running_scf.log').read_text()
    if '#SCF IS CONVERGED#' not in log:
        raise ValueError(f'SCF failed in {case}')
    ground = float(re.findall(r'#TOTAL ENERGY#\s*([-+\d.eE]+)', log)[-1])
    text = (case / 'case.log').read_text()
    vals = re.search(r'eigenvalues: \(Ry\)\s*\n([^\n]+)', text).group(1)
    omega = np.array(vals.split()[:count], dtype=float)
    transitions = (case / 'OUT.autotest/trans_analysis_singlet_tda.dat').read_text().split('Excitation rate')[-1]
    # Both H2O roots stay isolated and have one identifiable >90% weight transition.
    character = [None]*count
    for row in transitions.splitlines():
        fields = row.split()
        if len(fields) == 6 and fields[0].isdigit() and float(fields[4]) > .9:
            root = int(fields[0])
            if root < count:
                character[root] = tuple(map(int, fields[1:3]))
    if None in character:
        raise ValueError(f'Ambiguous root assignment in {case}')
    return ground, omega, character


def check(repo, base, libxc, step, *, comm=None):
    comm = get_comm(comm)
    result = force_components(repo, base, libxc, check_two_center=True, comm=comm)
    root_call(comm, lambda: _check_result(base, result, step))
    return result


def _check_result(base, result, step):
    log = (base / 'OUT.autotest/running_scf.log').read_text()
    nroot, nat, _ = result.excitation_force.shape
    _, ref_omega, character = energies_and_roots(base, nroot)

    def compare(label, value, ref, tolerance):
        if value.shape != ref.shape:
            raise ValueError(f'{label} shape mismatch {value.shape} and {ref.shape}')
        diff = np.max(abs(value-ref))
        print(f'{label:<44} {diff:.3e}   (limit {tolerance:.1e})')
        np.testing.assert_allclose(value, ref, atol=tolerance, rtol=0.)

    print('Maximum absolute errors in Ry (energy and Z) or eV/Angstrom (force)')
    compare('TDA energies', result.energies, ref_omega, 1e-8)
    compare('Z stationarity', result.z_residuals, np.zeros(nroot), 1e-10)
    for key, label in LABELS.items():
        compare(label, result.excitation_terms[key], native_tables(log, label, nat), 3e-6)
    ground_ref, = native_tables(log, 'Ground State FORCE (eV/Angstrom)', nat)
    compare('Ground-state force before drift correction', result.ground_force, ground_ref, 3e-6)
    table = log.split('Excitation-energy force contributions (-dOmega/dR) of each state: (eV/Angstrom)')[1]
    entries = [row.split('force')[-1].split() for row in table.split('TIME STATISTICS')[0].splitlines() if 'force' in row]
    native = np.array(entries, dtype=float).reshape(nroot, nat, 3)
    compare('Excitation-energy force vs native', result.excitation_force, native, 3e-6)
    compare('Total force vs native', result.total_force, native+ground_ref, 4e-6)
    excitation_fd = np.empty_like(native)
    total_fd = np.empty_like(native)
    for i in range(nat):
        for j in range(3):
            energy = []
            for sign in (1, -1):
                path = base / f'fd{i}{j}{sign:+d}'
                ground, omega, roots = energies_and_roots(path, nroot)
                if roots != character:
                    raise ValueError(f'TDA root character changed on displacement {path}')
                center = read_stru(base / 'STRU')
                moved = read_stru(path / 'STRU')
                def positions(stru):
                    return stru['lat']['const'] * np.array([a['coord'] for el in stru['species'] for a in el['atom']])
                expected = np.zeros((nat, 3))
                expected[i, j] = sign*step
                np.testing.assert_allclose(positions(moved)-positions(center), expected, atol=1e-12, rtol=0.)
                energy.append((omega*RY_EV, ground+omega*RY_EV))
            deriv = -(np.array(energy[0])-np.array(energy[1])) / (2*step*BOHR_ANG)
            excitation_fd[:, i, j], total_fd[:, i, j] = deriv
    compare('Excitation-energy force vs finite difference', result.excitation_force, excitation_fd, 2e-4)
    compare('Total force vs finite difference', result.total_force, total_fd, 2e-4)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo', type=Path)
    parser.add_argument('work', type=Path, help='New directory, or the completed run with --reuse')
    parser.add_argument('--abacus', type=Path, help='ABACUS with LR forces, per-atom AO derivative output and Libxc KXC')
    parser.add_argument('--libxc', type=Path)
    parser.add_argument('--step', type=float, default=.001, help='central-difference half step in Bohr')
    parser.add_argument('--nvirt', type=int, default=19, choices=(2, 19), help='number of virtual orbitals in the H2O TDA window')
    parser.add_argument('--jobs', type=int, default=1, help='number of simultaneous single-thread displacement jobs')
    parser.add_argument('--reuse', action='store_true', help='read all 19 calculations from an existing work directory')
    args = parser.parse_args()
    if args.step <= 0 or args.jobs < 1:
        parser.error('step and jobs must be positive')
    comm = get_comm()
    if not args.reuse:
        if args.abacus is None:
            parser.error('set --abacus for a new run')
        root_call(comm, lambda: generate(args.repo.resolve(), args.work, args.abacus.resolve(),
                                         args.step, args.jobs, args.nvirt))
    check(args.repo.resolve(), args.work, args.libxc, args.step)
