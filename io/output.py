"""ABACUS matrix, force and excitation readers and result archive output."""
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np


def read_complex_matrix(path, shape):
    pairs = re.findall(r"\(([\d.eE+\-]+),([\d.eE+\-]+)\)", path.read_text())
    values = np.array([complex(float(re), float(im)) for re, im in pairs])
    return values.reshape(shape)


def read_csr(path):
    """Read the real, single-spin CSR fixture and retain every lattice translation."""
    lines = path.read_text().splitlines()
    nao = int(next(line.split()[0] for line in lines if "# number of localized basis" in line))
    ncell = int(next(line.split()[0] for line in lines if "# number of Bravais" in line))
    first = next(i for i, line in enumerate(lines) if line.strip() == "# CSR values") - 1
    tokens = iter(" ".join(line.partition("#")[0] for line in lines[first:]).split())
    blocks = {}
    for _ in range(ncell):
        translation = tuple(int(next(tokens)) for _ in range(3))
        nnz = int(next(tokens))
        values = np.fromiter((float(next(tokens)) for _ in range(nnz)), float)
        columns = np.fromiter((int(next(tokens)) for _ in range(nnz)), int)
        ptr = np.fromiter((int(next(tokens)) for _ in range(nao + 1)), int)
        matrix = np.zeros((nao, nao))
        matrix[np.repeat(np.arange(nao), np.diff(ptr)), columns] = values
        blocks[translation] = matrix
    assert next(tokens, None) is None
    return blocks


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


def read_cube(path):
    """Scalar, single-frame ABACUS cube with z varying fastest."""
    with path.open() as stream:
        next(stream)
        next(stream)
        nat = int(next(stream).split()[0])
        mesh = tuple(int(next(stream).split()[0]) for _ in range(3))
        if nat < 0 or min(mesh) < 1:
            raise ValueError(f"Expected a scalar cube on a positive mesh in {path}")
        for _ in range(nat):
            next(stream)
        return np.fromstring(stream.read(), sep=" ").reshape(mesh)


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
