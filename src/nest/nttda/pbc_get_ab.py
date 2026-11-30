# Copyright 2026 The NEST Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Independent dense single-k NT-TDA matrix for small cells."""

from contextlib import nullcontext

import numpy as np
from pyscf import lib

from pyscf.pbc import df
from pyscf.pbc.df.rsdf_builder import estimate_ke_cutoff_for_omega

from nest.nttda.nttda import _exchange_terms
from nest.nttda.get_ab import _assemble_a
from nest.nttda.pbc import PBCNTTDA, _check_reference, _response_reference


def get_ab(mf, deltaS=-1, nobeta=False, frozen=None):
    """Return the unprojected matrix, retaining the OO identity in deltaS=-1."""
    td = PBCNTTDA(mf, frozen=frozen)
    c, o, v = _check_reference(td, deltaS)
    f0, fz, kref = _reference_matrices(mf, c, o, v, nobeta)
    return _assemble_a(deltaS, len(c), len(o), len(v), f0, fz, kref)


def _exchange_integrals(mf, omega):
    """Use the same range and integration mesh as periodic DF.get_jk."""
    backend = mf.with_df
    if omega is not None and omega > 0 and type(backend) in (df.GDF, df.MDF):
        backend = df.AFTDF(mf.cell, mf.with_df.kpts)
        cutoff = estimate_ke_cutoff_for_omega(mf.cell, omega)
        backend.mesh = mf.cell.cutoff_to_mesh(cutoff)
    return nullcontext(backend) if omega is None else backend.range_coulomb(omega)


def _mo_eri(mf, mo, omega):
    with _exchange_integrals(mf, omega) as integrals:
        eri = integrals.ao2mo(mo, mf.kpt, compact=False)
    return eri.reshape((mo.shape[1],) * 4)


def _pair_features(bra, ket, xctype):
    """Grid density, gradient and kinetic-density features of a Bloch MO pair."""
    pair = lib.einsum('xgp,gq->xgpq', bra.conj(), ket[0])
    if xctype != 'LDA':
        pair[1:] += lib.einsum('gp,xgq->xgpq', bra[0].conj(), ket[1:])
    if xctype == 'MGGA':
        tau = .5 * lib.einsum('xgp,xgq->gpq', bra[1:].conj(), ket[1:])
        pair = np.concatenate((pair, tau[None]))
    return pair


def _reference_matrices(mf, c, o, v, nobeta=False):
    reference = _response_reference(mf)
    mo = reference.mo_coeff[:, np.concatenate((c, o, v))]
    nmo = mo.shape[1]
    cell, ni = mf.cell, mf._numint
    kref = np.zeros((nmo,) * 4, dtype=mo.dtype)
    for weight, omega in _exchange_terms(mf):
        eri = _mo_eri(mf, mo, omega)
        kref -= weight * eri.transpose(0, 3, 1, 2)  # (pr|sq)

    # Frozen orbitals still contribute to the reference density.
    xctype = ni._xc_type(mf.xc)
    if xctype != 'HF':
        for ao, _, mask, weight, _ in ni.block_loop(
                cell, mf.grids, cell.nao, deriv=int(xctype != 'LDA'), kpt=mf.kpt, max_memory=mf.max_memory):
            rho = .5 * ni.eval_rho2(cell, ao, reference.mo_coeff, mf.mo_occ, mask, xctype, with_lapl=False)
            fxc = ni.eval_xc_eff(mf.xc, (rho, rho), deriv=2, xctype=xctype, spin=1)[2]
            fref = .5 * (fxc[0, :, 0] - fxc[0, :, 1] - fxc[1, :, 0] + fxc[1, :, 1])
            phi = (ao @ mo).reshape(-1, len(weight), nmo)
            pair = _pair_features(phi, phi, xctype)
            weighted = lib.einsum('xyg,ygrs->xgrs', fref * weight, pair.conj())
            kref += lib.einsum('xgpq,xgrs->pqrs', pair, weighted)

    open_slice = slice(len(c), len(c) + len(o))
    fz = .5 * np.einsum('pquu->pq', kref[:, :, open_slice, open_slice])
    dm = reference.make_rdm1()
    if nobeta:
        avg = .5 * (dm[0] + dm[1])
        dm = np.array([avg, avg])
    va, vb = reference.get_veff(dm=dm)
    f0 = mo.conj().T @ (reference.get_hcore() + .5 * (va + vb)) @ mo
    return f0, fz, kref
