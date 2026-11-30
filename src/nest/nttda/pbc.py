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

"""Single-k NT-TDA on periodic restricted open-shell orbitals."""

import numpy as np
from pyscf import lib
from pyscf.pbc import df, dft
from pyscf.pbc.lib.kpts_helper import is_zero
from pyscf.pbc.tdscf.rhf import TDBase

from nest.aocscf.pbc import PBCAverageOccupationROKS, _check_supported, _occupation_array
from nest.nttda import nttda as molecular, pbc_properties


def _check_mean_field(mf):
    if not isinstance(mf, dft.roks.ROKS):
        raise NotImplementedError('Periodic NTTDA requires a single-k ROKS reference')
    _check_periodic_settings(mf)
    if mf.mo_coeff.dtype not in (np.float64, np.complex128):
        raise NotImplementedError('Periodic NTTDA requires double-precision orbitals')


def _check_periodic_settings(mf):
    _check_supported(mf)
    if type(mf.with_df) not in (df.GDF, df.FFTDF, df.MDF) or mf.rsjk:
        raise NotImplementedError('Periodic NTTDA requires GDF, FFTDF or MDF')
    supported = ('HF', 'LDA', 'SVWN', 'LDA,VWN', 'PBE', 'PBE0', 'TPSS',
                 'HSE06', 'CAM-B3LYP', 'HYB_GGA_XC_LC_WPBE')
    if mf.xc.strip().upper() not in supported or mf.do_nlc():
        raise NotImplementedError(f'Unsupported periodic NT-TDA functional: {mf.xc}')
    if not mf.converged or mf.mo_coeff is None or mf.mo_occ is None:
        raise RuntimeError('Run periodic SCF to convergence before NTTDA')


def _check_reference(td, delta_s):
    mf = td._scf
    _check_mean_field(mf)
    occ = _occupation_array(mf, mf.mo_occ)
    no = np.count_nonzero(occ == 1)
    if delta_s not in (-1, 0, 1):
        raise ValueError('deltaS must be -1, 0, or 1')
    if delta_s == -1 and no < 2:
        raise ValueError('deltaS=-1 requires reference spin S >= 1')
    if no == 0 or no != mf.cell.spin:
        raise NotImplementedError('Periodic NTTDA requires n_open == cell.spin > 0')
    c, o, v = molecular._orbital_indices(td)
    if delta_s == 1 and (not c.size or not v.size):
        raise ValueError('No active NTTDA excitations remain for the requested spin channel')
    return c, o, v


def _response_reference(mf):
    # The lazy Davidson operator outlives its construction. Give it its own
    # exxdiv setting, including calls made after the user reuses the SCF object.
    reference = mf.copy()
    reference.exxdiv = None
    if not is_zero(mf.kpt) and not np.iscomplexobj(mf.mo_coeff):
        reference.mo_coeff = mf.mo_coeff.astype(np.complex128)
    if mf.xc.strip().upper() == 'HF' and not isinstance(mf, PBCAverageOccupationROKS):
        reference.get_veff = reference.to_hf().get_veff
    return reference


def _single_k_td(td, delta_s):
    _check_reference(td, delta_s)
    working = td.copy()
    working._scf = _response_reference(td._scf)
    return working


def gen_vind_sfd(td):
    return molecular.gen_vind_sfd(_single_k_td(td, -1), mo_grid=True)


def gen_vind_sc(td):
    return molecular.gen_vind_sc(_single_k_td(td, 0), mo_grid=True)


def gen_vind_sfu(td):
    return molecular.gen_vind_sfu(_single_k_td(td, 1))


class PBCNTTDA(TDBase):
    """Vertical excitation energies relative to the high-spin energy per cell."""

    deltaS = -1
    nobeta = False
    singlet = None
    _keys = {'deltaS', 'nobeta'}

    kernel = molecular.NTTDA.kernel
    init_guess = molecular.NTTDA.init_guess
    get_frozen_mask = molecular.NTTDA.get_frozen_mask
    gen_vind_sfd = gen_vind_sfd
    gen_vind_sc = gen_vind_sc
    gen_vind_sfu = gen_vind_sfu

    def __init__(self, mf, frozen=None):
        # PySCF TDBase otherwise starts an SCF calculation on an unbuilt reference.
        _check_mean_field(mf)
        super().__init__(mf, frozen=frozen)

    def check_sanity(self):
        _check_reference(self, self.deltaS)
        return super().check_sanity()

    def get_ab(self):
        from nest.nttda.pbc_get_ab import get_ab
        return get_ab(self._scf, deltaS=self.deltaS, nobeta=self.nobeta, frozen=self.frozen)

    def nuc_grad_method(self):
        from nest.grad.pbc_nttda import Gradients
        return Gradients(self)

    Gradients = nuc_grad_method

    _dipole_integrals = staticmethod(pbc_properties.dipole_integrals)
    transition_velocity_dipole = pbc_properties.transition_velocity_dipole
    oscillator_strength = pbc_properties.oscillator_strength
    localization = pbc_properties.localization
    analyze = pbc_properties.analyze
    get_nto = lib.invalid_method('get_nto')


dft.roks.ROKS.NTTDA = lib.class_as_method(PBCNTTDA)
