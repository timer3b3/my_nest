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

"""Periodic average-occupation ROKS with a high-spin reported energy.

The SCF potential, ``energy_tot()`` and bands belong to the unpolarized
average-occupation state. After SCF, ``e_avg_occ`` stores that energy and
``e_tot`` reports the polarized high-spin energy on the same orbitals.
K-point densities do not contain quadrature weights; energies are per cell.
"""

import numpy as np
from pyscf import lib
from pyscf.lib import logger
from pyscf.pbc import dft
from pyscf.pbc.dft import multigrid
from pyscf.pbc.lib.kpts import KPoints
from pyscf.pbc.lib.kpts_helper import is_zero
from pyscf.pbc.scf import khf
from pyscf.pbc.scf.hf import eigh_with_canonical_orth
from pyscf.soscf.newton_ah import _CIAH_SOSCF


def _is_kmf(mf):
    return isinstance(mf, dft.kroks.KROKS)


def is_periodic_roks(mf):
    """Whether an object follows the periodic ROKS/KROKS interface."""
    return isinstance(mf, (dft.kroks.KROKS, dft.roks.ROKS))


def _kpoint_array(points, name, single=False):
    if isinstance(points, KPoints):
        raise NotImplementedError(f'{name} requires full equal-weight points, not an IBZ KPoints object')
    raw = np.asarray(points)
    if np.iscomplexobj(raw):
        raise ValueError(f'{name} must contain real finite k-point coordinates')
    try:
        points = np.asarray(raw, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError(f'{name} must contain real finite k-point coordinates') from error
    if single and points.shape == (3,):
        points = points[None, :]
    if points.ndim != 2 or points.shape[1] != 3 or len(points) == 0 or not np.all(np.isfinite(points)):
        shape = '(3,) or (n, 3)' if single else '(n, 3)'
        raise ValueError(f'{name} must have nonempty shape {shape} with finite coordinates')
    return points


def _check_supported(mf):
    if isinstance(mf, _CIAH_SOSCF) or hasattr(mf, 'undo_sgm'):
        raise NotImplementedError('Periodic AOCSCF does not support Newton or SGM wrappers')
    if getattr(mf, 'sigma', None) is not None:
        raise NotImplementedError('Periodic AOCSCF does not support smearing')
    if mf.cell.dimension != 3:
        raise NotImplementedError('Periodic AOCSCF requires a three-dimensional cell')
    if mf.cell.charge != 0:
        if _is_kmf(mf):
            raise NotImplementedError('Charged periodic AOCSCF requires a single k point')
        if not float(mf.cell.charge).is_integer():
            raise ValueError('Periodic AOCSCF requires an integer supercell charge')
        if mf.cell.nelectron != mf.cell.atom_charges().sum() - mf.cell.charge:
            raise ValueError('Electron count is inconsistent with the supercell charge')
    if getattr(mf, 'with_x2c', None) is not None:
        raise NotImplementedError('Periodic AOCSCF with sfx2c1e has not been validated')
    multigrid_types = tuple(
        cls
        for name in ('MultiGridNumInt', 'MultiGridNumInt2')
        if isinstance(cls := getattr(multigrid, name, None), type)
    )
    if isinstance(mf._numint, multigrid_types):
        raise NotImplementedError('Periodic AOCSCF with multigrid has not been validated')
    if _is_kmf(mf):
        kpts = _kpoint_array(mf.kpts, 'mf.kpts')
        nkpts = len(kpts)
    else:
        nkpts = 1
    na, nb = mf.nelec
    if na != int(na) or nb != int(nb) or not 0 <= nb <= na or na + nb != mf.cell.tot_electrons(nkpts):
        raise ValueError('Periodic AOCSCF requires integer Nalpha >= Nbeta >= 0 and the cell electron count')


def _occupation_array(mf, mo_occ):
    try:
        occ = np.asarray(mo_occ, dtype=float)
    except ValueError as error:
        raise NotImplementedError('Ragged periodic occupations require a separate adapter') from error
    multi_k = _is_kmf(mf)
    if occ.ndim != (2 if multi_k else 1) or (multi_k and occ.shape[0] != len(mf.kpts)):
        raise ValueError(f'Unexpected periodic orbital occupation shape: {occ.shape}')
    # make_rdm1 identifies closed orbitals using exact equality to 2.
    if not np.all(np.isin(occ, (0.0, 1.0, 2.0))):
        raise NotImplementedError('Periodic AOCSCF requires exact integer 2/1/0 occupations')
    actual = (int(np.count_nonzero(occ > 0)), int(np.count_nonzero(occ == 2)))
    if actual != tuple(mf.nelec):
        raise ValueError(
            f'Periodic occupations give (Nalpha, Nbeta)={actual}, expected {mf.nelec}. '
            'Check degeneracies at the occupation boundary; fractional occupations '
            'and automatic selection within a degenerate manifold are not supported.'
        )
    return occ


def _total_density(mf, dm):
    if dm is None or np.isscalar(dm):
        return dm
    arr = np.asarray(dm)
    ndim = 3 if _is_kmf(mf) else 2
    if arr.ndim == ndim + 1 and arr.shape[0] == 2:
        arr = arr[0] + arr[1]
    if arr.ndim != ndim or arr.shape[-1] != arr.shape[-2]:
        raise ValueError(f'Unexpected periodic density shape: {arr.shape}')
    if _is_kmf(mf) and arr.shape[0] != len(mf.kpts):
        raise ValueError('Density k-point axis does not match mf.kpts')
    return arr


def _pack_veff(veff):
    tags = {name: getattr(veff, name, None) for name in ('ecoul', 'exc', 'vj', 'vk')}
    return lib.tag_array(np.asarray((veff, veff)), **tags)


def _gamma_real_density(dm, points):
    # The upstream Gamma NumInt path allocates a real XC matrix and cannot
    # combine it with complex J/K matrices. Do not silently discard currents.
    if np.iscomplexobj(dm) and is_zero(points):
        if np.max(abs(dm.imag)) > 1e-12:
            raise NotImplementedError('Complex Gamma-point densities/probes require a separate PySCF backend adapter')
        return dm.real
    return dm


def _high_spin_reference(mf):
    """Polarized reference on the same orbitals, grid and exchange backend."""
    old_cls, new_cls = (
        (KAverageOccupationROKS, dft.kroks.KROKS) if _is_kmf(mf) else (PBCAverageOccupationROKS, dft.roks.ROKS)
    )
    cls = lib.replace_class(mf.__class__, old_cls, new_cls)
    reference = lib.view(mf, cls)
    if not _is_kmf(mf) and mf.xc.strip().upper() == 'HF':
        # The single-k UKS HF-only grid path returns an extra k axis.
        # ROHF evaluates the same polarized energy directly from J and K.
        reference = reference.to_hf()
    if not _is_kmf(mf) and mf.converged and mf._eri is None:
        # Keep the direct FFT exchange zero mode used to optimize these
        # orbitals, even if available memory has changed since the SCF.
        reference._is_mem_enough = lambda: False
    reference.scf_summary = mf.scf_summary.copy()
    return reference


def _high_spin_energy_and_summary(mf):
    if mf.mo_coeff is None or mf.mo_occ is None:
        raise RuntimeError('Run periodic SCF before evaluating the high-spin energy')
    _occupation_array(mf, mf.mo_occ)
    reference = _high_spin_reference(mf)
    dm = reference.make_rdm1(mf.mo_coeff, mf.mo_occ)
    points = mf.kpts if _is_kmf(mf) else mf.kpt
    dm = _gamma_real_density(dm, points)
    veff = reference.get_veff(reference.cell, dm)
    energy = reference.energy_tot(dm=dm, h1e=reference.get_hcore(), vhf=veff)
    return energy, reference.scf_summary


def _response_orbitals(mf, mo_coeff, mo_occ):
    try:
        coeff = np.asarray(mo_coeff)
        occ = np.asarray(mo_occ, dtype=float)
    except ValueError as error:
        raise NotImplementedError('Ragged periodic response orbitals require a separate adapter') from error
    ndim = 3 if _is_kmf(mf) else 2
    if coeff.ndim == ndim + 1 and coeff.shape[0] == 2:
        if not np.allclose(coeff[0], coeff[1], rtol=1e-10, atol=1e-12):
            raise ValueError('Periodic AOCSCF requires shared alpha/beta orbital coefficients')
        if occ.shape != (2,) + coeff.shape[1:-2] + (coeff.shape[-1],):
            raise ValueError('Spin-resolved coefficients require matching spin-resolved occupations')
        coeff, occ = coeff[0], occ.sum(axis=0)
    if coeff.ndim != ndim or occ.shape != coeff.shape[:-2] + (coeff.shape[-1],):
        raise ValueError(f'Unexpected periodic response orbital shapes: {coeff.shape}, {occ.shape}')
    _occupation_array(mf, occ)
    return coeff, occ


def gen_response(mf, mo_coeff=None, mo_occ=None, with_j=True, hermi=0, max_memory=None, with_nlc=True):
    """q=0 derivative of the common average potential, with the spin axis first.

    Single-k probes have shape (2, [nvec,] nao, nao); multi-k probes have
    shape (2, [nvec,] nk, nao, nao). This density response is independent of
    the unsupported orbital Hessian/Newton solver.

    ``hermi=0`` extends the physical Hermitian-density derivative complex
    linearly. Validate a general X=H+i*A via Hermitian H and A, not a direct
    finite difference of the nonlinear real-density XC potential at X.
    Gamma probes must be real; ``hermi=2`` is not supported.
    """
    _check_supported(mf)
    if hermi not in (0, 1):
        raise NotImplementedError('Periodic AOCSCF anti-Hermitian probes have not been validated')
    mo_coeff = mf.mo_coeff if mo_coeff is None else mo_coeff
    mo_occ = mf.mo_occ if mo_occ is None else mo_occ
    if mo_coeff is None or mo_occ is None:
        raise RuntimeError('Supply reference orbitals and occupations or run periodic SCF first')
    coeff, occ = _response_orbitals(mf, mo_coeff, mo_occ)
    multi_k = _is_kmf(mf)
    points = mf.kpts if multi_k else mf.kpt
    # Preserve PySCF's Becke-grid pruning without evaluating an unnecessary
    # full J/K potential. Uniform grids are built lazily by NumInt.block_loop.
    total = _total_density(mf, mf.make_rdm1(coeff, occ))
    total = _gamma_real_density(total, points)
    mf.initialize_grids(mf.cell, total, points)
    reference = lib.view(mf, dft.krks.KRKS if multi_k else dft.rks.RKS)
    # Keep bound J/K implementations when dropping the ROKS/AOCSCF class.
    reference.get_jk, reference.get_j, reference.get_k = mf.get_jk, mf.get_j, mf.get_k
    response = reference.gen_response(coeff, occ, hermi=hermi, max_memory=max_memory, with_nlc=with_nlc)
    density_shape = coeff.shape[:-2] + (coeff.shape[-2],) * 2

    def vind(dm1):
        arr = np.asarray(dm1)
        ndim = len(density_shape) + 1
        if arr.ndim not in (ndim, ndim + 1) or arr.shape[0] != 2 or arr.shape[-len(density_shape) :] != density_shape:
            raise ValueError(f'Unexpected periodic response density shape: {arr.shape}')
        total = arr[0] + arr[1]
        total = _gamma_real_density(total, points)
        potential = response(total)
        if not with_j:
            # RKS/KRKS gen_response has no with_j argument. Keep its unpolarized
            # charge XC kernel (singlet=None); selecting triplet would change it.
            potential = potential - mf.get_j(mf.cell, total, hermi, points)
        return np.asarray((potential, potential))

    return vind


def _newton_unavailable(mf, *args, **kwargs):
    raise NotImplementedError('Periodic AOCSCF needs a validated shared-orbital Hessian before enabling Newton/SGM')


def _x2c_unavailable(mf, *args, **kwargs):
    raise NotImplementedError('Periodic AOCSCF with sfx2c1e/X2C has not been validated')


def _multigrid_unavailable(mf, *args, **kwargs):
    raise NotImplementedError('Periodic AOCSCF with multigrid has not been validated')


def _smearing_unavailable(mf, *args, **kwargs):
    raise NotImplementedError('Periodic AOCSCF does not support smearing')


class _PeriodicAverageOccupation:
    _keys = {'e_avg_occ'}

    def __init__(self, *args, **kwargs):
        kpts = args[1] if len(args) > 1 else kwargs.get('kpts')
        if _is_kmf(self) and isinstance(kpts, KPoints):
            raise NotImplementedError('Periodic AOCSCF requires full equal-weight k points, not an IBZ KPoints object')
        super().__init__(*args, **kwargs)
        self.e_avg_occ = None

    def build(self, cell=None):
        # PySCF only calls check_sanity automatically at sufficient verbosity.
        _check_supported(self)
        if self.mo_occ is not None:
            _occupation_array(self, self.mo_occ)
        return super().build(cell)

    def check_sanity(self):
        _check_supported(self)
        if self.mo_occ is not None:
            _occupation_array(self, self.mo_occ)
        if _is_kmf(self):
            # KROHF inherits KRHF's closed-shell sanity warning, which treats
            # valid open-shell odd-k meshes as problematic. Counts above are
            # checked with KROHF's BvK convention instead.
            return khf.KSCF.check_sanity(self)
        return super().check_sanity()

    def make_rdm1(self, mo_coeff=None, mo_occ=None, **kwargs):
        occ = self.mo_occ if mo_occ is None else mo_occ
        if occ is not None:
            _occupation_array(self, occ)
        return super().make_rdm1(mo_coeff, mo_occ, **kwargs)

    def dump_flags(self, verbose=None):
        super().dump_flags(verbose)
        log = logger.new_logger(self, verbose)
        log.info('SCF potential and bands: periodic average occupation (equal alpha/beta density)')
        log.info('Reported total energy: high spin on average-occupation orbitals (per input cell)')
        if _is_kmf(self):
            na, nb = self.nelec
            log.info(
                'BvK (Nalpha, Nbeta) = %s over nk = %d; M_cell = %.6g',
                self.nelec,
                len(self.kpts),
                (na - nb) / len(self.kpts),
            )
        return self

    def _finalize(self):
        self.e_avg_occ = self.e_tot
        if self.mo_coeff is not None and self.mo_occ is not None:
            self.e_tot, self.scf_summary = _high_spin_energy_and_summary(self)
        if not self.converged:
            logger.warn(self, 'SCF not converged; reported energies refer to the last iterate')
        logger.note(self, 'average-occupation SCF energy (per cell) = %.15g', self.e_avg_occ)
        return super()._finalize()

    gen_response = gen_response
    newton = _newton_unavailable

    def nuc_grad_method(self):
        """Return the fixed-lattice nuclear gradient driver for the reported e_tot."""
        from nest.grad.pbc_aocscf import Gradients
        return Gradients(self)

    Gradients = nuc_grad_method
    sfx2c1e = x2c1e = x2c = _x2c_unavailable
    multigrid_numint = _multigrid_unavailable
    smearing = _smearing_unavailable


class PBCAverageOccupationROKS(_PeriodicAverageOccupation, dft.roks.ROKS):
    """Single-k periodic average-occupation ROKS, with a high-spin ``e_tot``."""

    def get_veff(self, cell=None, dm=None, dm_last=0, vhf_last=0, hermi=1, kpt=None, kpts_band=None):
        _check_supported(self)
        cell = self.cell if cell is None else cell
        dm = self.make_rdm1() if dm is None else dm
        kpt = self.kpt if kpt is None else kpt
        # Periodic RKS/KRKS do not use incremental dm_last/vhf_last in PySCF 2.15.
        total = _gamma_real_density(_total_density(self, dm), kpt)
        veff = dft.rks.get_veff(self, cell, total, hermi=hermi, kpt=kpt, kpts_band=kpts_band)
        return _pack_veff(veff)

    def get_occ(self, mo_energy=None, mo_coeff=None):
        occ = super().get_occ(mo_energy, mo_coeff)
        return _occupation_array(self, occ)

    def get_bands(self, kpts_band, cell=None, dm=None, kpt=None):
        """Average-potential bands using canonical orthogonalization.

        Uses PySCF's canonical overlap policy, independently of instance eig
        overrides. Removed columns are zero padded with INVALID_ORBITAL_ENERGY.
        """
        band = _kpoint_array(kpts_band, 'kpts_band', single=True)
        single_band = np.asarray(kpts_band).ndim == 1
        cell = self.cell if cell is None else cell
        dm = self.make_rdm1() if dm is None else dm
        kpt = self.kpt if kpt is None else kpt
        hcore = np.asarray([self.get_hcore(cell, kpt=k) for k in band])
        overlap = np.asarray([self.get_ovlp(cell, kpt=k) for k in band])
        potential = self.get_veff(cell, dm, kpt=kpt, kpts_band=band)[0]
        energy, coeff = eigh_with_canonical_orth(hcore + potential, overlap)
        return (energy[0], coeff[0]) if single_band else (energy, coeff)


class KAverageOccupationROKS(_PeriodicAverageOccupation, dft.kroks.KROKS):
    """Full equal-weight k-point average-occupation ROKS.

    ``cell.spin`` is the BvK electron-number difference, so the average
    magnetization per input cell is ``cell.spin / len(kpts)`` unless
    ``mf.nelec`` is explicitly overridden.
    """

    def get_veff(self, cell=None, dm=None, dm_last=0, vhf_last=0, hermi=1, kpts=None, kpts_band=None):
        _check_supported(self)
        cell = self.cell if cell is None else cell
        dm = self.make_rdm1() if dm is None else dm
        kpts = _kpoint_array(self.kpts if kpts is None else kpts, 'kpts')
        if len(kpts) != len(self.kpts):
            raise ValueError('Alternate sampling k points must match the density k-point axis')
        total = _gamma_real_density(_total_density(self, dm), kpts)
        veff = dft.krks.get_veff(self, cell, total, hermi=hermi, kpts=kpts, kpts_band=kpts_band)
        return _pack_veff(veff)

    def get_occ(self, mo_energy_kpts=None, mo_coeff_kpts=None):
        energy = self.mo_energy if mo_energy_kpts is None else mo_energy_kpts
        try:
            arr = np.asarray(energy)
        except ValueError as error:
            raise NotImplementedError('Ragged periodic orbital energies require a separate adapter') from error
        if arr.ndim != 2 or arr.shape[0] != len(self.kpts):
            raise ValueError(f'Expected periodic orbital energies (nk, nmo); got {arr.shape}')
        occ = super().get_occ(energy, mo_coeff_kpts)
        return _occupation_array(self, occ)

    def get_bands(self, kpts_band, cell=None, dm_kpts=None, kpts=None):
        """Average-potential bands; canonical overlap policy and padding as in single-k."""
        band = _kpoint_array(kpts_band, 'kpts_band', single=True)
        single_band = np.asarray(kpts_band).ndim == 1
        cell = self.cell if cell is None else cell
        dm = self.make_rdm1() if dm_kpts is None else dm_kpts
        kpts = self.kpts if kpts is None else kpts
        hcore = self.get_hcore(cell, kpts=band)
        overlap = self.get_ovlp(cell, kpts=band)
        potential = self.get_veff(cell, dm, kpts=kpts, kpts_band=band)[0]
        energy, coeff = eigh_with_canonical_orth(hcore + potential, overlap)
        return (energy[0], coeff[0]) if single_band else (energy, coeff)


def average_occ(mf):
    """Convert periodic ROKS/KROKS, preserving the cell and J/K/grid configuration."""
    if not is_periodic_roks(mf):
        raise TypeError('Periodic average_occ() requires a PBC ROKS or KROKS object')
    _check_supported(mf)
    if isinstance(mf, _PeriodicAverageOccupation):
        return mf
    for name in ('get_veff', 'get_occ', 'make_rdm1', 'energy_elec', 'energy_tot', '_finalize'):
        if name in mf.__dict__:
            raise NotImplementedError(f'Periodic AOCSCF does not support an instance override of {name}')
    old_cls, new_cls = (
        (dft.kroks.KROKS, KAverageOccupationROKS) if _is_kmf(mf) else (dft.roks.ROKS, PBCAverageOccupationROKS)
    )
    cls = lib.replace_class(mf.__class__, old_cls, new_cls)
    averaged = lib.view(mf, cls)
    averaged.scf_summary = mf.scf_summary.copy()
    averaged.converged = False
    averaged.e_tot = averaged.e_avg_occ = None
    if averaged.mo_occ is not None:
        _occupation_array(averaged, averaged.mo_occ)
    return averaged


dft.roks.ROKS.average_occ = average_occ
dft.kroks.KROKS.average_occ = average_occ
