# Copyright 2026 The NEST Developers. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

"""Optical transitions and real-space densities of single-k NT-TDA roots."""

import numpy as np
from pyscf import lib
from pyscf.lib import logger
from pyscf.pbc.dft.numint import eval_ao

from nest.nttda import nttda as molecular


def dipole_integrals(mf, gauge, picture_change=True):
    """AO integrals of i*v for vertical transitions at the SCF k point."""
    if gauge != 'velocity':
        raise NotImplementedError('Single-k periodic NT-TDA supports the velocity gauge')
    cell = mf.cell
    if cell._ecp:
        raise NotImplementedError('Velocity-gauge ECP commutators require a GTH pseudopotential')
    iv = -cell.pbc_intor('int1e_ipovlp', comp=3, hermi=0, kpts=mf.kpt)
    # Hydrogen GTH potentials may have only a local part.
    if any(proj[1] for pp in cell._pseudo.values() for proj in pp[5:]):
        from pyscf.pbc.gto.pseudo.ppnl_velgauge import get_gth_pp_nl_velgauge_commutator
        iv = iv + get_gth_pp_nl_velgauge_commutator(cell, q=np.zeros(3), kpts=mf.kpt)
    return iv


def transition_velocity_dipole(td, ref=1, state=None):
    """Return i<ref|v|state> in a.u., shape (targets, 3), for 1-based roots."""
    return molecular._transition_moment(td, ref, state, 'velocity', True)


def oscillator_strength(td, ref=1, state=None, gauge='velocity'):
    """Signed dimensionless strengths between roots in the same spin channel."""
    if gauge == 'length':
        raise NotImplementedError('Single-k periodic NT-TDA supports the velocity gauge')
    return molecular.oscillator_strength(td, ref, state, gauge=gauge)


def localization(td, state=None, mesh=None):
    """Compute real-space inverse participation ratios (Bohr^-3).

    Use a uniform mesh over one cell. For each normalized root, diagonalize
    its spin-summed one-body difference density relative to the reference.
    Positive and negative eigenvalues define attachment and detachment. Their
    integrated weights coincide (transferred_charge, in electrons). A vanishing
    density has undefined IPR (NaN). The open-shell IPR uses the summed density
    of all singly occupied reference orbitals. Root indices are 1-based.
    """
    roots = molecular._root_indices(td, state)
    cell, mf = td.cell, td._scf
    mesh = np.asarray(cell.mesh if mesh is None else mesh)
    if mesh.shape != (3,) or mesh.dtype.kind not in 'iu' or np.any(mesh < 1):
        raise ValueError('mesh must contain three positive integers')
    mo = mf.mo_coeff
    open_mask = mf.mo_occ == 1
    # Each entry contains natural orbitals (in the AO basis) and positive weights.
    densities = [(mo[:, open_mask], np.ones(np.count_nonzero(open_mask)))]
    charges = []
    for root in roots:
        # NEST stores <a_p^dagger a_q>. The ordinary ket-bra density is its transpose.
        dm = molecular.transition_dm(td, root, root).T
        eig, vec = np.linalg.eigh(dm)
        charges.append(eig[eig > 1e-12].sum())
        for sign in (1, -1):
            keep = sign * eig > 1e-12
            densities.append((mo @ vec[:, keep], sign * eig[keep]))

    coords = cell.get_uniform_grids(mesh)
    mass = np.zeros(len(densities))
    square = np.zeros_like(mass)
    for start, stop in lib.prange(0, len(coords), 2048):
        ao = eval_ao(cell, coords[start:stop], kpt=mf.kpt)
        for i, (coeff, weights) in enumerate(densities):
            if weights.size:
                rho = abs(ao @ coeff)**2 @ weights
                mass[i] += rho.sum()
                square[i] += rho @ rho
    dv = cell.vol / len(coords)
    ipr = np.full_like(mass, np.nan)
    np.divide(square, dv * mass**2, out=ipr, where=mass > 0)
    return dict(state=roots + 1, open_shell_ipr=ipr[0], attachment_ipr=ipr[1::2],
                detachment_ipr=ipr[2::2], transferred_charge=np.asarray(charges))


def analyze(td, verbose=None, *, state=None, mesh=None):
    """Report root energies, transferred charge and real-space IPRs per cell."""
    data = localization(td, state, mesh)
    log = logger.new_logger(td, verbose)
    log.note('Single-k NT-TDA  deltaS=%+d  open-shell IPR=%.8g Bohr^-3',
             td.deltaS, data['open_shell_ipr'])
    log.note('Root   Energy (Ha)   Transferred (e)   Attachment IPR   Detachment IPR (Bohr^-3)')
    for root, weight, attach, detach in zip(data['state'], data['transferred_charge'],
                                            data['attachment_ipr'], data['detachment_ipr']):
        log.note('%4d  %12.7f  %14.7f   %14.7g   %14.7g',
                 root, td.e[root-1], weight, attach, detach)
    return td
