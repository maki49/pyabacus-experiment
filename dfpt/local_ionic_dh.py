"""Gamma local-pseudopotential AO derivative matrices for a periodic LCAO cell."""
import numpy as np


def gamma_local_derivatives(grid, ions, nao_per_atom):
    """Yield (atom, axis, dH_vl) in Ry/bohr. Keep one derivative matrix at a time.

    grid is a pyabacus GridIntegrator, ions a LocalIonicPotential on the same
    geometry and mesh. nao_per_atom follows the grid's input atom order.
    """
    offsets = np.cumsum([0, *nao_per_atom])
    if offsets[-1] != grid.nao or np.any(np.diff(offsets) <= 0):
        raise ValueError("AO counts must match the grid")
    # The native dvlocal kernel returns <phi_i | V | spatial gradient phi_j>.
    gradients = grid.cal_gint_dvlocal(ions.field)
    layout = grid.block_layout
    for atom in range(len(nao_per_atom)):
        for axis in range(3):
            ket = np.zeros((grid.nao, grid.nao))
            for i, j, _, start, rows, cols in layout:
                if j == atom:
                    block = gradients[axis, start:start + rows*cols].reshape(rows, cols)
                    ket[offsets[i]:offsets[i+1], offsets[j]:offsets[j+1]] += block
            explicit = grid.local_matrix(ions.derivative_field(atom, axis))
            yield atom, axis, explicit - ket - ket.T
