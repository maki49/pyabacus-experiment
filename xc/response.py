"""Semilocal kernel actions in Hartree. The caller supplies the real or Bloch divergence."""
import numpy as np


def gga_potential(rho, gradient, sigma, coefficients, divergence):
    """Ground-state GGA potential with the ABACUS density and gradient cutoffs."""
    vr, vs = coefficients
    vr = np.where(rho > 1e-10, vr, 0.)
    vs = np.where((rho > 1e-6) & (sigma > 1e-20), vs, 0.)
    return vr - divergence(2*vs[..., None]*gradient)


def gga_response(density, gradient, ground_gradient, coefficients, divergence):
    """Apply fxc to a density variation and its gradient, including the GGA flux."""
    vs, rr, rs, ss = coefficients
    dot = np.sum(ground_gradient * gradient, axis=-1)
    flux = ground_gradient * (2*rs*density + 4*ss*dot)[..., None] + 2*vs[..., None]*gradient
    return rr*density + 2*rs*dot - divergence(flux)


def gga_third_response(density, gradient, ground_gradient, fxc, kxc, sigma_jacobian, divergence):
    """Contract a real transition density twice with kxc, including the sigma-floor derivative."""
    _, _, rs, ss = fxc
    rrr, rrs, rss, sss = kxc
    dot = np.sum(ground_gradient*gradient, axis=-1)
    norm2 = np.sum(gradient*gradient, axis=-1)
    scalar = rrr*density**2 + 4*rrs*density*dot + 4*rss*dot**2 + 2*rs*norm2
    # The floor applies to Libxc's sigma argument only. Explicit gradients also vary below it.
    weight = (2*rrs*density**2 + 8*rss*density*dot + 8*sss*dot**2 + 4*ss*norm2)*sigma_jacobian
    flux = weight[..., None]*ground_gradient + (4*rs*density + 8*ss*dot)[..., None]*gradient
    return scalar - divergence(flux)
