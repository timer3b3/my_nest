#!/usr/bin/env python
# Copyright 2026 The NEST Developers. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

"""Single-k and multi-k periodic AOCSCF on a small neutral H4 model.

The mesh and basis keep this demonstration inexpensive. Converge them before
using the energies for physical predictions. Both energies are per input cell.
"""

import numpy as np
from pyscf import lib
from pyscf.pbc import dft, gto

from nest import aocscf  # noqa: F401 - registers periodic .average_occ()


def main():
    lib.num_threads(1)
    for nk in (1, 3):
        cell = gto.M(
            a=np.eye(3) * 7,
            unit='Bohr',
            atom='H .2 .3 .4; H 1.6 .4 .3; H .6 2 .5; H 2.2 2.4 .8',
            basis='gth-szv',
            pseudo='gth-pade',
            mesh=[21] * 3,
            spin=2 * nk,  # two unpaired electrons per cell; multi-k uses BvK counts
            precision=1e-8,
            verbose=3,
        )
        base = dft.ROKS(cell) if nk == 1 else dft.KROKS(cell, cell.make_kpts([nk, 1, 1]))
        mf = base.average_occ()
        mf.xc = 'PBE'
        mf.conv_tol = 1e-9
        mf.conv_tol_grad = 1e-6
        mf.max_cycle = 100
        mf.run()
        if not mf.converged:
            raise RuntimeError(f'AOCSCF did not converge for nk={nk}')
        print(f'nk = {nk}, magnetization per cell = {cell.spin / nk:g}')
        print(f'Average-occupation energy: {mf.e_avg_occ:.12f} Ha')
        print(f'High-spin reported energy: {mf.e_tot:.12f} Ha')
        point = cell.get_abs_kpts([.13, .07, .02])
        print('Average-potential band energies:', mf.get_bands(point)[0])


if __name__ == '__main__':
    main()
