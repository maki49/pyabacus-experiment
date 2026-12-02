"""Periodic ion forces (Ry/Bohr) and unpolarized Slater/PZ LDA derivatives (Hartree)."""
import ctypes as ct
from ctypes.util import find_library

import numpy as np
from scipy.special import erfc


def ion_force(lattice, sites, charges):
    """Periodic Ewald point-charge forces in Ry/Bohr for a fixed cell."""
    volume = abs(np.linalg.det(lattice))
    alpha = np.sqrt(np.pi) / volume**(1/3)
    sites = (sites @ np.linalg.inv(lattice) % 1) @ lattice
    reciprocal = 2*np.pi*np.linalg.inv(lattice).T

    def vectors(cell, cutoff, extra):
        extent = np.ceil(cutoff*np.linalg.norm(np.linalg.inv(cell), axis=0)).astype(int) + extra
        indices = np.stack(np.meshgrid(*(np.arange(-n, n+1) for n in extent), indexing='ij'), axis=-1)
        return indices.reshape(-1, 3) @ cell

    # With alpha*r and G/(2*alpha) >= 7 the Gaussian tail is below 6e-22.
    cutoff = 7/alpha
    images = vectors(lattice, cutoff, 1)
    force = np.zeros_like(sites)
    for i, ri in enumerate(sites):
        for j, rj in enumerate(sites):
            delta = ri - rj - images
            radius = np.linalg.norm(delta, axis=1)
            keep = (radius > 0) & (radius < cutoff)
            r = radius[keep]
            weights = erfc(alpha*r)/r**3 + 2*alpha/np.sqrt(np.pi)*np.exp(-(alpha*r)**2)/r**2
            force[i] += charges[i]*charges[j] * (weights @ delta[keep])
    g = vectors(reciprocal, 14*alpha, 0)
    g2 = np.sum(g**2, axis=1)
    keep = (g2 > 0) & (g2 < (14*alpha)**2)
    g, g2 = g[keep], g2[keep]
    phases = np.exp(1j * sites @ g.T)
    sf = charges @ phases
    weights = 4*np.pi/volume*np.exp(-g2/(4*alpha**2))/g2
    force += charges[:, None] * (((phases*sf.conj()).imag * weights) @ g)
    return 2*force


def derivatives_lda(density, library, order=3, *, density_cutoff=0.):
    """Libxc derivatives of the XC energy density through order three, in Hartree."""
    xc = ct.CDLL(str(library or find_library('xc') or 'libxc.so'))
    ptr = ct.c_void_p
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    xc.xc_func_alloc.restype = ptr
    xc.xc_func_init.argtypes = (ptr, ct.c_int, ct.c_int)
    xc.xc_func_set_dens_threshold.argtypes = (ptr, ct.c_double)
    xc.xc_func_end.argtypes = xc.xc_func_free.argtypes = (ptr,)
    calls = [xc.xc_lda_vxc, xc.xc_lda_fxc, xc.xc_lda_kxc]
    if order not in (1, 2, 3):
        raise ValueError("Supported LDA derivative orders are 1 to 3")
    calls = calls[:order]
    for call in calls:
        call.argtypes = (ptr, ct.c_size_t, array, array)
        call.restype = None
    result = [np.zeros_like(density) for _ in calls]
    for identifier in (1, 9):  # XC_LDA_X, XC_LDA_C_PZ
        handle = xc.xc_func_alloc()
        if not handle:
            raise MemoryError('Libxc could not allocate a functional')
        try:
            if xc.xc_func_init(handle, identifier, 1):
                raise ValueError(f'Libxc failed to initialize functional {identifier}')
            try:
                # Libxc terminates the process on unsupported KXC. Check the flags first.
                xc.xc_func_get_info.argtypes = (ptr,)
                xc.xc_func_get_info.restype = ptr
                xc.xc_func_info_get_flags.argtypes = (ptr,)
                if order == 3 and not xc.xc_func_info_get_flags(xc.xc_func_get_info(handle)) & (1 << 3):
                    raise ValueError(f'Libxc functional {identifier} needs a build with KXC enabled')
                xc.xc_func_set_dens_threshold(handle, 1e-14)
                for derivative, call in zip(result, calls):
                    part = np.empty_like(density)
                    call(handle, density.size, density, part)
                    derivative += part
            finally:
                xc.xc_func_end(handle)
        finally:
            xc.xc_func_free(handle)
    if density_cutoff:
        for derivative in result:
            derivative[density <= density_cutoff] = 0.
    return result
