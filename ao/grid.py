"""Local fields in the AO basis, using native real Gint or sampled Bloch orbitals."""
import numpy as np


def vlocal(grid, field):
    """Project a real field at Gamma. A distributed integrator returns its local AO block."""
    return grid.local_matrix(field)


def density(grid, dm, *, symmetric=False, packed=False):
    """Contract a Gamma AO matrix (rank-local for distributed Gint), or packed real-space blocks."""
    if packed:
        return grid.cal_gint_rho(dm, symmetric=symmetric)
    return grid.density(dm, symmetric=symmetric)


def _ao_offsets(grid, offsets):
    if offsets is None:
        widths = {}
        for i, j, _, _, nr, nc in grid.block_layout:
            widths[i], widths[j] = nr, nc
        if sorted(widths) != list(range(len(widths))) or sum(widths.values()) != grid.nao:
            raise ValueError("Pass global AO offsets when the grid slice omits atoms")
        offsets = np.cumsum([0, *(widths[i] for i in range(len(widths)))])
    offsets = np.asarray(offsets)
    if (offsets.ndim != 1 or offsets.size < 2 or offsets.dtype.kind not in "iu"
            or offsets[0] != 0 or offsets[-1] != grid.nao or np.any(offsets[1:] <= offsets[:-1])):
        raise ValueError("AO offsets must partition the grid's orbitals in atom order")
    return offsets


def _dvlocal_blocks(grid, field):
    """Integrate once and expose views of both orientations in native packed storage."""
    if not hasattr(grid, "cal_gint_dvlocal"):
        raise NotImplementedError("Matrix-valued dvlocal requires a native GridIntegrator with block_layout")
    packed = grid.cal_gint_dvlocal(field)
    return ((i, j, packed[:, start:start+nr*nc].reshape(3, nr, nc))
            for i, j, _, start, nr, nc in grid.block_layout)


def dvlocal(grid, field, offsets=None):
    """Return <mu|field|grad_r nu> at Gamma, shape (3,nao,nao), for a GridIntegrator.

    A grid slice contributes only its own quadrature points. If it omits atoms, pass
    global AO offsets in atom order. The native integral differentiates the ket at fixed field.
    """
    blocks = _dvlocal_blocks(grid, field)
    offsets = _ao_offsets(grid, offsets)
    result = np.zeros((3, grid.nao, grid.nao))
    for i, j, block in blocks:
        result[:, offsets[i]:offsets[i+1], offsets[j]:offsets[j+1]] += block
    return result


def gamma_local_derivatives(grid, ions, nao_per_atom):
    """Yield (atom, axis, dH_ion,loc) in Ry/Bohr, including field and both AO derivatives."""
    offsets = _ao_offsets(grid, np.cumsum([0, *nao_per_atom]))
    by_ket = [[] for _ in offsets[1:]]
    for i, j, block in _dvlocal_blocks(grid, ions.field):
        by_ket[j].append((slice(offsets[i], offsets[i+1]), block))
    for atom, (start, stop) in enumerate(zip(offsets[:-1], offsets[1:])):
        for axis in range(3):
            dh = vlocal(grid, ions.derivative_field(atom, axis))
            for bra, block in by_ket[atom]:
                dh[bra, start:stop] -= block[axis]
                dh[start:stop, bra] -= block[axis].T
            yield atom, axis, dh


def pack_density(grid, dm, offsets=None, *, kpoints=None):
    """Pack a Gamma AO matrix or the real part of sum_k exp(-2 pi i k.R) P(k).

    The caller includes occupations and k weights. Both block orientations are retained.
    The resulting array can be reused by native rho and fvl on this grid.
    """
    offsets = _ao_offsets(grid, offsets)
    dm = np.asarray(dm)
    if kpoints is None:
        if dm.shape != (grid.nao, grid.nao) or np.iscomplexobj(dm):
            raise ValueError("Gamma packing requires a real (nao,nao) matrix")
    else:
        kpoints = np.asarray(kpoints)
        if kpoints.ndim != 2 or kpoints.shape[1] != 3 or dm.shape != (len(kpoints), grid.nao, grid.nao):
            raise ValueError("Bloch packing requires (nk,3) k points and (nk,nao,nao) weighted matrices")
    layout = grid.block_layout
    size = 0
    if layout:
        start, nr, nc = layout[-1][3:]
        size = start + nr*nc
    packed = np.empty(size)
    for i, j, translation, start, nr, nc in layout:
        u, v = slice(offsets[i], offsets[i+1]), slice(offsets[j], offsets[j+1])
        if kpoints is None:
            block = dm[u, v]
        else:
            phase = np.exp(-2j*np.pi*(kpoints @ translation))
            block = np.einsum("k,kij->ij", phase, dm[:, u, v]).real
        if block.shape != (nr, nc):
            raise ValueError("AO offsets disagree with the native atom block")
        packed[start:start+nr*nc].reshape(nr, nc)[:] = block
    return packed


def fvl(grid, field, dm, *, offsets=None, packed=False):
    """Native AO-basis force (natoms,3), twice the directed ket contraction.

    Pass a rank-local 2D Gamma DM to a distributed integrator (collective). On a
    GridIntegrator, supply a dense Gamma DM (optional global AO offsets) or set packed=True
    to reuse a real-space DM. Spin factors, occupations and k weights belong to the caller.
    """
    if packed:
        return grid.cal_gint_fvl(field, dm)
    if hasattr(grid, "basis_force"):
        return grid.basis_force(field, dm)
    return grid.cal_gint_fvl(field, pack_density(grid, dm, offsets))


def bloch_tiles(grid, kpoints, *, gradients=False):
    """Yield local native AO samples summed over images with the ABACUS cell phase."""
    for tile in grid.tiles(512, gradients=gradients):
        size = tile.points.stop-tile.points.start
        chi = np.zeros((len(kpoints), size, grid.nao), complex)
        grad = np.zeros((len(kpoints), 3, size, grid.nao), complex) if gradients else None
        for image in tile.images:
            phase = np.exp(2j*np.pi*(kpoints @ image.translation))
            chi[:, :, image.orbitals] += phase[:, None, None]*image.values
            if gradients:
                grad[:, :, :, image.orbitals] += phase[:, None, None, None]*image.gradients
        yield tile.points, chi, grad


def sample_bloch(lattice, sites, species, basis, mesh, kpoints):
    """Sample Bloch AOs and their spatial gradients on the whole primitive-cell mesh."""
    from pyabacus.ModuleGint import GridIntegrator

    grid = GridIntegrator(lattice, sites, species, basis, mesh)
    chi = np.empty((len(kpoints), np.prod(mesh), grid.nao), complex)
    grad = np.empty((len(kpoints), 3, np.prod(mesh), grid.nao), complex)
    for points, values, derivatives in bloch_tiles(grid, kpoints, gradients=True):
        chi[:, points] = values
        grad[:, :, points] = derivatives
    return chi, grad, grid.grid_weight


def project_field(bra, field, ket, weight):
    """Return <bra,K|field_q|ket,k> from cell samples, including their full Bloch phases."""
    return weight * (bra.conj().T @ (np.asarray(field).reshape(-1, 1) * ket))


def density_pair(left, dm, right):
    """Pointwise diagonal of left @ dm @ right^H on this grid slice."""
    return np.einsum("pi,pi->p", left @ dm, right.conj())
