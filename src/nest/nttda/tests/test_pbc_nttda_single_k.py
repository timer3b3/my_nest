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

"""Single-k NT-TDA acceptance tests (implementation guide, layer 5)."""

import unittest

import numpy as np
from pyscf.pbc import df, dft, gto
from pyscf.pbc.df.rsdf_builder import estimate_ke_cutoff_for_omega
from pyscf.pbc.dft.rks import _get_jk

from nest.nttda import pbc, pbc_get_ab
from nest.nttda.nttda import _exchange_terms
from nest.nttda.tests.test_pbc_nttda import (
    COMMON, GENERATORS, check_action_and_roots, physical_basis, reference as gamma_reference,
    trace_mode,
)


RANGES = {'HSE06': ((.25, -.11),), 'HYB_GGA_XC_LC_WPBE': ((1., .4),),
          'CAM-B3LYP': ((.19, None), (.46, .33))}
TWIST = np.array([.17, .23, .11])


def cell_h4():
    return gto.M(**COMMON, a=8 * np.eye(3), basis='gth-szv', pseudo='gth-pade',
                 mesh=[25] * 3, precision=1e-9)


def reference(cell, xc, backend='GDF', twist=None, average=True):
    kpt = cell.get_abs_kpts(twist) if twist is not None else np.zeros(3)
    mf = dft.ROKS(cell, kpt=kpt, xc=xc)
    if backend == 'GDF':
        mf = mf.density_fit()
        if twist is None:
            mf.with_df.mesh = cell.mesh
    elif backend == 'MDF':
        mf = mf.mix_density_fit()
    if average:
        mf = mf.average_occ()
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)
    assert mf.converged
    return mf


def check_ranges(mf):
    ref = pbc._response_reference(mf)
    c = mf.mo_coeff
    terms = _exchange_terms(ref)
    expected = RANGES[mf.xc]
    assert len(terms) == len(expected)
    for (w, omega), (w_ref, omega_ref) in zip(terms, expected):
        np.testing.assert_allclose(w, w_ref, atol=1e-14, rtol=0)
        assert omega == omega_ref
    transition = np.zeros((c.shape[1], c.shape[1]))
    transition[1:, 0] = [.3, -.4, .5]
    densities = [(np.diag(mf.mo_occ == 1), 1), (transition, 0), (np.diag(mf.mo_occ), 1)]
    weighted_k = [0.] * len(densities)
    for w, omega in terms:
        integrals = pbc_get_ab._mo_eri(ref, c, omega)
        backend = ref.with_df
        if omega is not None and omega > 0 and type(backend) in (df.GDF, df.MDF):
            backend_name = 'AFTDF'
            mesh = ref.cell.cutoff_to_mesh(estimate_ke_cutoff_for_omega(ref.cell, omega))
        else:
            backend_name = type(backend).__name__
            mesh = backend.mesh
        for i, (d, hermi) in enumerate(densities):
            dm = c @ d @ c.conj().T
            j = np.einsum('pqsr,rs->pq', integrals, d)
            k = np.einsum('prsq,rs->pq', integrals, d)
            weighted_k[i] += w * k
            for dense, get in ((j, ref.get_j), (k, ref.get_k)):
                ao = get(ref.cell, dm, hermi=hermi, kpt=ref.kpt, omega=omega)
                np.testing.assert_allclose(dense, c.conj().T @ ao @ c, atol=1e-10, rtol=0)
        print(f'{mf.xc} {type(ref.with_df).__name__} omega={omega} integral backend={backend_name} '
              f'DF mesh={mesh}, cell mesh={ref.cell.mesh}, XC points={len(ref.grids.weights)}')
    for k, (d, hermi) in zip(weighted_k, densities):
        dm = c @ d @ c.conj().T
        _, scaled = _get_jk(ref, ref.cell, dm, hermi, ref.kpt, with_j=False)
        np.testing.assert_allclose(k, c.conj().T @ scaled @ c, atol=1e-10, rtol=0)


def check_complex(td, rng):
    ds = td.deltaS
    a = td.get_ab()
    raw, diag = GENERATORS[ds](td)
    assert np.isrealobj(diag)
    hermiticity = np.linalg.norm(a - a.conj().T, ord=np.inf)
    assert hermiticity < 1e-12, hermiticity
    x = rng.normal(size=(3, len(a))) + 1j * rng.normal(size=(3, len(a)))
    error = abs(raw(x) - (a @ x.T).T).max()
    assert error < 1e-11, error
    residual = 0.
    if ds == -1:
        occ = td._scf.mo_occ[td.get_frozen_mask()]
        q = trace_mode(*(np.count_nonzero(occ == f) for f in (2, 1, 0)))
        residual = max(np.linalg.norm(a @ q), np.linalg.norm(raw(q[None])[0]))
        assert residual < 1e-11, residual
    u = physical_basis(td, len(a))
    spectrum = np.linalg.eigvalsh(u.conj().T @ a @ u)
    roots = min(len(spectrum), 3)
    td.kernel(nstates=roots)
    assert np.all(td.converged)
    np.testing.assert_allclose(td.e, spectrum[:roots], atol=1e-8, rtol=0)
    print(f'{td._scf.xc} deltaS={ds} Hermiticity={hermiticity:.2e}, '
          f'root error={max(abs(td.e-spectrum[:roots])):.2e}' +
          (f', ZEET={residual:.2e}' if ds == -1 else ''))
    return spectrum, error


class SingleK(unittest.TestCase):
    def test_mdf_short_range_control(self):
        # Keep the guide's Gamma PBE0/GDF orbitals fixed while changing only the integrals.
        base = gamma_reference('PBE0')
        mf = dft.ROKS(base.cell, xc='HSE06').mix_density_fit()
        mf.exxdiv = None
        mo = base.mo_coeff
        dm = (mo * base.mo_occ) @ mo.T

        def exchange(omega):
            return .25 * mo.T @ mf.get_k(dm=dm, omega=omega) @ mo

        shift = abs(exchange(-.11) - (exchange(None) - exchange(.11))).max()
        self.assertAlmostEqual(shift, 1.13e-3, delta=2e-5)
        print(f'MDF HSE06 direct short range vs full minus long range: {shift:.8e} Ha')

    def test_gamma_range_separation(self):
        cell = cell_h4()
        for backend in ('GDF', 'MDF', 'FFTDF'):
            for xc in RANGES:
                with self.subTest(backend=backend, xc=xc):
                    mf = reference(cell, xc, backend)
                    check_ranges(mf)
                    for ds in GENERATORS:
                        td = mf.NTTDA().set(deltaS=ds, conv_tol=1e-10)
                        check_action_and_roots(td, complex_probe=True)

    def test_twist_reversal_and_phases(self):
        cell = cell_h4()
        rng = np.random.default_rng(1037)
        for xc in ('SVWN', 'PBE', 'TPSS', 'PBE0', 'HSE06', 'CAM-B3LYP'):
            with self.subTest(xc=xc):
                plus = reference(cell, xc, twist=TWIST)
                minus = reference(cell, xc, twist=-TWIST)
                for mf in (plus, minus):
                    self.assertGreater(abs(mf.mo_coeff.imag).max(), .01)
                phased = plus.copy()
                phased.mo_coeff = plus.mo_coeff * np.exp(2j*np.pi*rng.random(len(plus.mo_occ)))
                for ds in GENERATORS:
                    results = [check_complex(mf.NTTDA().set(deltaS=ds, conv_tol=1e-10), rng)
                               for mf in (plus, minus, phased)]
                    (e, _), (rev, _), (rot, _) = results
                    np.testing.assert_allclose(e, rev, atol=1e-8, rtol=0)
                    np.testing.assert_allclose(e, rot, atol=1e-10, rtol=0)
                    print(f'{xc} deltaS={ds} max action={max(v for _, v in results):.2e}, '
                          f'time reversal={max(abs(e-rev)):.2e}, phase={max(abs(e-rot)):.2e}')

    def test_roks_and_doublet(self):
        cell = cell_h4()
        rng = np.random.default_rng(187)
        ordinary = reference(cell, 'PBE', twist=TWIST, average=False)
        for ds in GENERATORS:
            for nobeta in (False, True):
                check_complex(ordinary.NTTDA().set(deltaS=ds, nobeta=nobeta, conv_tol=1e-10), rng)
        h3 = gto.M(atom=COMMON['atom'].rsplit(';', 1)[0], unit='Bohr', spin=1, a=cell.a,
                   basis='gth-szv', pseudo='gth-pade', mesh=cell.mesh, precision=cell.precision, verbose=0)
        doublet = reference(h3, 'HF', twist=TWIST)
        dm = np.asarray(doublet.make_rdm1())
        j, k = doublet.get_jk(dm=dm)
        e1 = np.einsum('pq,qp', doublet.get_hcore(), dm.sum(axis=0))
        e2 = .5 * np.einsum('spq,sqp', j.sum(axis=0) - k, dm)
        self.assertAlmostEqual(doublet.e_tot, h3.energy_nuc() + (e1 + e2).real, delta=1e-11)
        for ds in (0, 1):
            check_complex(doublet.NTTDA().set(deltaS=ds, conv_tol=1e-10), rng)

    def test_twisted_rsh_backends(self):
        cell = cell_h4()
        rng = np.random.default_rng(421)
        for backend in ('FFTDF', 'MDF'):
            for xc in ('HSE06', 'CAM-B3LYP'):
                with self.subTest(backend=backend, xc=xc):
                    mf = reference(cell, xc, backend, TWIST)
                    for ds in GENERATORS:
                        check_complex(mf.NTTDA().set(deltaS=ds, conv_tol=1e-10), rng)
