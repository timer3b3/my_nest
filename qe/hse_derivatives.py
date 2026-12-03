"""Analytic density derivative of the HSE06 spin Hessian at zero magnetization."""
import ctypes
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=8)
def wpbeh_library(path):
    try:
        library = ctypes.CDLL(str(path))
    except OSError as error:
        raise RuntimeError(f'Build the HSE06 derivative adapter with qe/xc/build.sh: {path}') from error
    row = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    library.nest_wpbeh_derivative.argtypes = [ctypes.c_int, ctypes.c_double, row, row, row]
    library.nest_wpbeh_derivative.restype = ctypes.c_int
    return library


def spin_hessian(fx):
    return .5*(fx[0,:,0] - fx[0,:,1] - fx[1,:,0] + fx[1,:,1])


def spin_third(kxc):
    return spin_hessian(kxc).mean(axis=2)


def wpbeh_exchange(avg, path):
    density = np.ascontiguousarray(avg[0,0])
    grad = avg[0,1:]
    sigma = np.einsum('ig,ig->g', grad, grad)
    derivative = wpbeh_library(path).nest_wpbeh_derivative
    components = np.zeros((len(density), 9))
    out = np.empty_like(components)
    for omega, weight in ((0.,1.), (.11,-.25)):
        if derivative(len(density), omega, density, sigma, out):
            raise ValueError('HSE06 analytic derivatives require Libxc 7.1.2')
        components += weight*out
    vs, nn, ns, ss, nnn, nns, nss, sss, _ = components.T
    hess = np.empty((4,4,len(density)))
    third = np.empty((4,4,4,len(density)))
    hess[0,0] = nn
    third[0,0,0] = .5*nnn
    for i, gi in enumerate(grad, 1):
        hess[0,i] = hess[i,0] = 2*gi*ns
        third[0,0,i] = third[0,i,0] = third[i,0,0] = gi*nns
        for j, gj in enumerate(grad, 1):
            hess[i,j] = 2*(i==j)*vs + 4*gi*gj*ss
            third[0,i,j] = third[i,0,j] = third[i,j,0] = (i==j)*ns + 2*gi*gj*nss
            for k, gk in enumerate(grad, 1):
                third[i,j,k] = 2*((i==j)*gk + (i==k)*gj + (j==k)*gi)*ss + 4*gi*gj*gk*sss
    if not np.isfinite(third).all():
        raise FloatingPointError('Nonfinite short-range exchange derivative')
    return hess, third


@lru_cache(maxsize=8)
def check_hse_runtime(path):
    from pyscf.dft import libxc, numint
    if libxc.__version__ != '7.1.2':
        raise ValueError('HSE06 forces require the matching private Libxc 7.1.2 build')
    avg = np.zeros((2,4,2))
    avg[:,0] = (.13,.7)
    avg[:,1:,1] = (-.03,.07,.02)
    ni = numint.NumInt()
    native = spin_hessian(ni.eval_xc_eff('HSE06', avg, deriv=2, spin=1)[2]
                          - ni.eval_xc_eff('GGA_C_PBE', avg, deriv=2, spin=1)[2])
    reference, _ = wpbeh_exchange(avg, path)
    if abs(reference[1,1,0]) < 1e-3 or not np.allclose(native,reference,rtol=1e-9,atol=1e-10):
        raise ValueError('Use the same continuous-gradient Libxc build in QE, PySCF and the adapter')


def xc_root_derivatives(ni, xc, avg, exe):
    if xc != 'HSE06':
        exc, v, fx, kxc = ni.eval_xc_eff(xc, avg, deriv=3, spin=1)
        return exc, v, fx, spin_third(kxc)
    exc, v, fx, _ = ni.eval_xc_eff(xc, avg, deriv=2, spin=1)
    path = exe.parent/'libnest_wpbeh.so'
    check_hse_runtime(path)
    _, x3 = wpbeh_exchange(avg, path)
    correlation = ni.eval_xc_eff('GGA_C_PBE', avg, deriv=3, spin=1)[3]
    return exc, v, fx, x3 + spin_third(correlation)
