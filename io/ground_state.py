"""Readers for ABACUS LCAO ground states, orbitals and pseudopotentials."""
from pathlib import Path
import re
from xml.etree import ElementTree

import numpy as np
from pyabacus.ModuleNAO import RadialCollection
from pyabacus.io.stru import read_stru


def read_input(path):
    fields = [line.partition("#")[0].split() for line in path.read_text().splitlines()]
    return {row[0].lower(): row[1] for row in fields if len(row) >= 2}


def read_gamma_wavefunctions(path):
    lines = path.read_text().splitlines()
    nbands = int(next(row.split()[0] for row in lines if "(number of bands)" in row))
    nao = int(next(row.split()[0] for row in lines if "(number of orbitals)" in row))
    energies = np.array([float(row.split()[0]) for row in lines if "(Ry)" in row])
    occupations = np.array([float(row.split()[0]) for row in lines if "(Occupations)" in row])
    coefficients = np.array([float(x) for row in lines if "#" not in row and "(" not in row for x in row.split()])
    if energies.size != nbands or occupations.size != nbands:
        raise ValueError(f"Incomplete band energies or occupations in {path}")
    return coefficients.reshape(nbands, nao).T, energies, occupations


def read_k_wavefunctions(path):
    bands = re.split(r"^\s*\d+ \(band\)\s*$", path.read_text(), flags=re.M)
    nao = int(re.search(r"(\d+) \(number of orbitals\)", bands[0])[1])
    coeff, energy, occ = [], [], []
    for band in bands[1:]:
        e, f, data = band.strip().split("\n", 2)
        energy.append(float(e.split()[0]))
        occ.append(float(f.split()[0]))
        pairs = np.asarray(data.split(), float).reshape(nao, 2)
        coeff.append(pairs[:, 0] + 1j*pairs[:, 1])
    return np.asarray(coeff).T, np.array(energy), np.array(occ)


def cell_geometry(structure):
    """Return row lattice vectors and positions in Bohr, and atom-to-species indices."""
    scale = structure["lat"]["const"]
    lattice = np.array(structure["lat"]["vec"]) * scale
    species = [it for it, el in enumerate(structure["species"]) for _ in el["atom"]]
    xyz = np.array([a["coord"] for el in structure["species"] for a in el["atom"]])
    kind = structure["coord_type"].lower()
    if kind == "direct":
        xyz = xyz @ lattice
    elif kind == "cartesian":
        xyz = xyz * scale
    else:
        raise ValueError(f"Unsupported STRU coordinate type {kind}")
    return lattice, xyz, species


def load_orbitals(paths):
    basis = RadialCollection()
    files = [str(path) for path in paths]
    basis.build(len(files), files, "o")
    return basis


def read_upf_header(path):
    with Path(path).open("rb") as stream:
        try:
            for _, node in ElementTree.iterparse(stream, events=("start",)):
                if node.tag == "PP_HEADER":
                    return dict(node.attrib)
        except ElementTree.ParseError as exc:
            raise ValueError(f"Invalid UPF header in {path}") from exc
    raise ValueError(f"Missing PP_HEADER in {path}")


def read_charge_mesh(log):
    match = re.search(r"FFT grid for charge/potential\s*=\s*\[\s*(\d+),\s*(\d+),\s*(\d+)", log)
    if not match:
        raise ValueError("Missing charge-density grid in the ABACUS running log")
    return tuple(map(int, match.groups()))


def read_k_mesh(output):
    """Actual unreduced k points from KPT.info; use explicit Direct KPT for full precision."""
    lines = (output / "KPT.info").read_text().splitlines()
    first = next(i for i, line in enumerate(lines) if "DIRECT_X" in line)
    rows = []
    for line in lines[first+1:]:
        fields = line.split()
        if len(fields) != 5 or not fields[0].isdigit():
            break
        rows.append([float(x) for x in fields[1:]])
    if not rows:
        raise ValueError(f"Empty k mesh in {output}/KPT.info")
    data = np.array(rows)
    kfile = output.parent / read_input(output / "INPUT.info").get("kpoint_file", "KPT")
    if kfile.is_file():
        fields = [line.partition("#")[0].split() for line in kfile.read_text().splitlines()]
        fields = [row for row in fields if row]
        if len(fields) >= 3 and fields[2][0].lower() == "direct":
            raw = np.array([[float(x) for x in row[:4]] for row in fields[3:3+int(fields[1][0])]])
            if raw.shape != data.shape or not np.allclose(raw[:, :3], data[:, :3], atol=1e-8, rtol=0):
                raise ValueError("Expected an unreduced explicit Direct k mesh in ABACUS output order")
            data = raw
    if not np.all(np.isfinite(data)) or np.any(data[:, 3] <= 0):
        raise ValueError("Expected finite k points and positive weights")
    return data[:, :3], data[:, 3] / data[:, 3].sum()


def require_core_free_pseudo(path):
    """Local XC response uses the valence ground-state density."""
    flag = read_upf_header(path).get("core_correction", "").strip().lower()
    if flag in ("f", "false", ".false.", "0"):
        return
    if flag in ("t", "true", ".true.", "1"):
        raise ValueError(f"NLCC response requires the core density for fxc: {path}")
    raise ValueError(f"Cannot verify the core_correction flag in the UPF header: {path}")
