"""Compare the water TDA matrix and AO force derivatives with native ABACUS output."""
import numpy as np

from abacus_io import read_complex_matrix
from lr.parallel import map_tasks, root_call


def verify_hybrid_tda(system, exchange, atol):
    n = system.gaps.size
    roots, _, residual = system._solve_exchange(exchange, 2, 1e-12)

    def matrix_column(index):
        trial = np.zeros(n)
        trial[index] = 1.
        return system.apply(trial, exchange)

    columns = ([matrix_column(i) for i in range(n)] if system.distributed
               else map_tasks(system.comm, n, matrix_column))

    def compare():
        _compare_reference(system, roots, residual, np.column_stack(columns), atol)

    return root_call(system.comm, compare)


def _compare_reference(system, roots, residual, a, atol):
    n = len(a)
    ref_roots = np.loadtxt(system.out / "Excitation_Energy_singlet.dat")
    ref_vectors = np.loadtxt(system.out / "Excitation_Amplitude_singlet_1.dat")
    if ref_roots.shape != (n,) or ref_vectors.shape != (n, n):
        raise ValueError("Run the native LAPACK reference with out_wfc_lr=1 and lr_nstates=nocc*nvirt")
    a_ref = (ref_vectors.T*ref_roots) @ ref_vectors
    eigenvalues = np.linalg.eigvalsh(a)
    max_matrix_error = np.max(abs(a - a_ref))
    max_root_error = np.max(abs(eigenvalues - ref_roots))
    print(f"{system.kernel.upper()} {n} transitions, alpha={system.alpha:g}, omega={system.omega:g}")
    print(f"Lowest two roots [Ry]: Python {roots}, ABACUS {ref_roots[:2]}")
    print("Root    Python [Ry]       ABACUS [Ry]       difference [Ry]")
    for index, (value, ref) in enumerate(zip(eigenvalues, ref_roots), 1):
        print(f"{index:4}  {value: .10f}    {ref: .10f}    {value-ref:+.3e}")
    print(f"Max |A-A_native|={max_matrix_error:.3e}, |omega-omega_native|={max_root_error:.3e}, "
          f"|A-A^T|={np.max(abs(a-a.T)):.3e}, iterative residual={max(residual):.3e} Ry")
    np.testing.assert_allclose(a, a.T, rtol=0, atol=3e-10)
    np.testing.assert_allclose(roots, eigenvalues[:2], rtol=0, atol=1e-11)
    np.testing.assert_allclose(a, a_ref, rtol=0, atol=atol)
    np.testing.assert_allclose(eigenvalues, ref_roots, rtol=0, atol=atol)
    np.testing.assert_array_less(residual, 1e-10)


def check_ao_derivatives(out, shape, dt, dvnl, grid, distributed):
    for i in range(len(dt)):
        for a, coord in enumerate('xyz'):
            suffix = f'k1{coord}_ia{i + 1}_nao.txt'
            for label, computed in [('dt', dt), ('dvnl', dvnl)]:
                native = read_complex_matrix(out / (label+suffix), shape)
                if distributed:
                    native = native[np.ix_(grid.rows, grid.cols)]
                np.testing.assert_allclose(computed[i, a], native, atol=2e-7, rtol=1e-7)
