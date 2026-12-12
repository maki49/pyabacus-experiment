"""Unpolarized derivatives of the XC energy density in Hartree atomic units."""
import ctypes as ct
from ctypes.util import find_library

import numpy as np


HSE_SIGMA_FLOOR = 1e-6
_array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
_ptr = ct.c_void_p


def _coefficients(rho, sigma, functional, library, order, threshold, parameters=None):
    """Return density derivatives through order, ordered by the number of sigma derivatives."""
    if order not in (1, 2, 3):
        raise ValueError("Libxc derivative order must be 1, 2 or 3")
    rho = np.ascontiguousarray(rho, dtype=np.float64)
    inputs = [rho]
    family = "lda"
    if sigma is not None:
        sigma = np.ascontiguousarray(sigma, dtype=np.float64)
        if sigma.shape != rho.shape:
            raise ValueError("rho and sigma must have the same grid shape")
        inputs.append(sigma)
        family = "gga"

    lib = ct.CDLL(str(library or find_library("xc") or "libxc.so"))
    lib.xc_func_alloc.restype = _ptr
    lib.xc_func_init.argtypes = (_ptr, ct.c_int, ct.c_int)
    lib.xc_func_end.argtypes = lib.xc_func_free.argtypes = (_ptr,)
    lib.xc_func_get_info.argtypes = (_ptr,)
    lib.xc_func_get_info.restype = _ptr
    func = lib.xc_func_alloc()
    if not func:
        raise MemoryError("Libxc functional allocation failed")
    try:
        if lib.xc_func_init(func, functional, 1):
            raise ValueError(f"Libxc failed to initialize functional {functional}")
        try:
            info = lib.xc_func_get_info(func)
            if order == 3:
                # Calling KXC on a functional without this flag terminates the process.
                lib.xc_func_info_get_flags.argtypes = (_ptr,)
                if not lib.xc_func_info_get_flags(info) & (1 << 3):
                    raise ValueError(f"Libxc functional {functional} needs a build with KXC enabled")
            if parameters is not None:
                lib.xc_func_info_get_n_ext_params.argtypes = (_ptr,)
                if lib.xc_func_info_get_n_ext_params(info) != len(parameters):
                    raise ValueError("Unexpected Libxc external parameter count")
                lib.xc_func_set_ext_params.argtypes = (_ptr, _array)
                lib.xc_func_set_ext_params(func, np.asarray(parameters, dtype=np.float64))
            if threshold is not None:
                lib.xc_func_set_dens_threshold.argtypes = (_ptr, ct.c_double)
                lib.xc_func_set_dens_threshold(func, threshold)
            result = []
            for degree, name in enumerate(("vxc", "fxc", "kxc")[:order], 1):
                count = degree + 1 if sigma is not None else 1
                fields = [np.empty_like(rho) for _ in range(count)]
                call = getattr(lib, f"xc_{family}_{name}")
                call.argtypes = [_ptr, ct.c_size_t] + [_array] * (len(inputs) + count)
                call.restype = None
                call(func, rho.size, *inputs, *fields)
                result.extend(fields)
            return result
        finally:
            lib.xc_func_end(func)
    finally:
        lib.xc_func_free(func)


def derivatives_lda(density, library=None, order=3, *, density_cutoff=0., density_threshold=1e-14):
    """Slater/PZ vxc, fxc and kxc, through the requested order. Cutoff masks the output."""
    rho = np.asarray(density)
    x = _coefficients(rho, None, 1, library, order, density_threshold)
    c = _coefficients(rho, None, 9, library, order, density_threshold)
    for part, correlation in zip(x, c):
        part += correlation
        if density_cutoff:
            part[rho <= density_cutoff] = 0.
    return x


def hse_coefficients(rho, sigma, alpha, omega, libxc, order, density_threshold):
    """Raw HSE06 derivatives at the supplied density and squared gradient."""
    return _coefficients(rho, sigma, 428, libxc, order, density_threshold, (alpha, omega, omega))


def pbe_coefficients(rho, sigma, libxc, order, density_threshold, *, alpha=0.):
    """Local PBE or PBE0 derivatives, with fraction alpha of PBE exchange removed."""
    x = _coefficients(rho, sigma, 101, libxc, order, density_threshold)
    c = _coefficients(rho, sigma, 130, libxc, order, density_threshold)
    return tuple((1-alpha)*left + right for left, right in zip(x, c))


def pbe_derivatives(rho, sigma, libxc=None):
    """PBE response coefficients (v_sigma, f_rhorho, f_rhosigma, f_sigmasigma)."""
    return pbe_coefficients(rho, sigma, libxc, 2, 1e-14)[1:]


def hse_derivatives(rho, sigma, alpha, omega, libxc=None):
    """HSE06 LR response coefficients evaluated with the ABACUS sigma floor."""
    fields = hse_coefficients(rho, np.maximum(sigma, HSE_SIGMA_FLOOR), alpha, omega, libxc, 2, 1e-14)[1:]
    if not all(np.isfinite(field).all() for field in fields):
        raise FloatingPointError("Non-finite Libxc HSE response coefficients")
    return tuple(fields)
