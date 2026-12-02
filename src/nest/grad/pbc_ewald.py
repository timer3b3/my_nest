# Copyright 2026 The NEST Developers. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
"""Fixed-cell nuclear repulsion gradient for the three-dimensional PBC drivers."""

import numpy as np
from pyscf import lib
from pyscf.pbc.gto import ewald_methods


def ewald_nuc_grad(cell):
    if cell.use_particle_mesh_ewald:
        return ewald_methods.ewald_nuc_grad(cell)

    eta, cutoff = cell.get_ewald_params()
    grad = ewald_methods._get_ewald_direct_nuc_grad(cell, eta, cutoff)
    charges = cell.atom_charges()
    # Use the reciprocal mesh of cell.ewald(), independent of the SCF FFT mesh.
    log_precision = np.log(cell.precision / (charges.sum() * 16 * np.pi**2))
    mesh = cell.cutoff_to_mesh(-2 * eta**2 * log_precision)
    gv, _, weight = cell.get_Gv_weights(mesh)

    # PySCF 2.15's C loop updates one output vector across SIMD lanes.
    # Reduce all G explicitly. Bound the size of the complex (atom, G) arrays.
    block = max(1, 2**20 // len(charges))
    for start, stop in lib.prange(0, len(gv), block):
        g = gv[start:stop]
        g2 = np.einsum('gi,gi->g', g, g)
        g2[g2 == 0] = np.inf
        kernel = (4 * np.pi * weight / g2) * np.exp(-g2 / (4 * eta**2))
        zsi = cell.get_SI(g) * charges[:, None]
        # d|sum_A Z_A exp(-iG.R_A)|^2/2 gives Im(ZSI_A * conj(sum ZSI)) G.
        grad += (zsi * zsi.sum(axis=0).conj()).imag @ (kernel[:, None] * g)
    return grad
