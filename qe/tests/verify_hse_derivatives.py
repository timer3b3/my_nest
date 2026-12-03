"""Compare the analytic HSE06 spin Hessian and its derivative with native Libxc."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from pyscf.dft import numint

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hse_derivatives import spin_hessian, spin_third, wpbeh_exchange


def verify(folder):
    ni = numint.NumInt()
    n, s = np.meshgrid([.001,.01,.05,.13,.7],[0.,1e-6,.03,.12,.3,1.,3.])
    n, s = n.ravel(), s.ravel()
    axis = np.array([2.,-3.,1.])/np.sqrt(14)
    point = np.vstack((n, axis[:,None]*(s*n**(4./3))))
    avg = np.stack((point,point))
    h, third = wpbeh_exchange(avg,folder/'libnest_wpbeh.so')
    corr = ni.eval_xc_eff('GGA_C_PBE', avg, deriv=3, spin=1)
    h += spin_hessian(corr[2])
    third += spin_third(corr[3])

    def hessian(x):
        return spin_hessian(ni.eval_xc_eff('HSE06', x, deriv=2, spin=1)[2])

    baseline = hessian(avg)
    scale = np.maximum(1.,abs(baseline).max(axis=(0,1)))
    result = dict(points=len(n),max_scaled_hessian_difference=float(np.max(abs(h-baseline)/scale)),
                  max_scaled_derivative_difference={})
    for fraction in (1e-3,3e-4,1e-4):
        largest=0.
        for i in range(4):
            step = fraction*(n if i==0 else n**(4./3))
            shift = np.zeros_like(avg)
            shift[:,i] = .5*step
            fd = (hessian(avg+shift)-hessian(avg-shift))/(2*step)
            scale = np.maximum(1.,abs(fd).max(axis=(0,1)))
            largest = max(largest,float(np.max(abs(fd-third[:,:,i])/scale)))
        result['max_scaled_derivative_difference'][str(fraction)] = largest
    # WPBEH changes its reduced-gradient formula at s=1. Record both
    # one-sided values to distinguish a crossing from an adjoint error.
    n0 = .05
    g0 = 2*(6*np.pi**2*n0)**(1./3)*n0
    jumps = {}
    for offset in (1e-5,1e-7,1e-9):
        ref = np.zeros((2,4,2))
        ref[:,0] = n0
        ref[:,1] = g0*np.array([1-offset,1+offset])
        exc = ni.eval_xc_eff('HSE06',ref,deriv=0,spin=1)[0]
        jumps[str(offset)] = float(exc[1]-exc[0])
    result['s_one_energy_difference_Ha_per_electron'] = jumps
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bin',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    result=verify(args.bin.resolve())
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    if result['max_scaled_hessian_difference']>=1e-9 or result['max_scaled_derivative_difference']['0.0001']>=5e-5:
        raise ValueError(f'HSE06 derivative verification failed: {result}')
