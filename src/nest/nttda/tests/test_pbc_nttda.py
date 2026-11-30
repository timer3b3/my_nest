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

"""Acceptance tests for triplet Gamma-point AOCSCF + NT-TDA (guide §7)."""

import numpy as np
import unittest
from unittest.mock import patch
from scipy.linalg import null_space
from scipy.optimize import linear_sum_assignment

from pyscf import dft, gto
from pyscf.pbc import dft as pdft, gto as pgto
from pyscf.pbc import df
from pyscf.pbc.tools.pbc import madelung

from nest.nttda import PBCNTTDA, pbc, pbc_get_ab
from nest.nttda.get_ab import _assemble_a


ATOM = 'H .2 .3 .4; H 1.6 .4 .3; H .6 2.0 .5; H 2.2 2.4 .8'
COMMON = dict(atom=ATOM, unit='Bohr', spin=2, verbose=0)
GENERATORS = {-1: pbc.gen_vind_sfd, 0: pbc.gen_vind_sc, 1: pbc.gen_vind_sfu}


def reference(xc):
    cell = pgto.M(**COMMON, a=8 * np.eye(3), basis='gth-szv', pseudo='gth-pade',
                  precision=1e-8, mesh=[25] * 3)
    mf = pdft.ROKS(cell, xc=xc).density_fit().average_occ().run(conv_tol=1e-11)
    assert mf.converged
    return mf


def trace_mode(nc, no, nv):
    q = np.zeros((nc + no, no + nv))
    q[nc:, :no] = np.eye(no) / np.sqrt(no)
    return q.ravel()


def physical_basis(td, size):
    if td.deltaS != -1:
        return np.eye(size)
    occ = td._scf.mo_occ[td.get_frozen_mask()]
    q = trace_mode(*(np.count_nonzero(occ == f) for f in (2, 1, 0)))
    return null_space(q[None])


def check_action_and_roots(td, complex_probe=False):
    a = td.get_ab()
    raw_vind, hdiag = GENERATORS[td.deltaS](td)
    assert a.shape == (hdiag.size, hdiag.size)
    assert np.max(abs(a - a.T)) < 1e-12
    action = raw_vind(np.eye(hdiag.size)).T
    np.testing.assert_allclose(action, a, atol=1e-11, rtol=0)
    if complex_probe:
        rng = np.random.default_rng(217)
        x = rng.normal(size=(2, len(a))) + 1j * rng.normal(size=(2, len(a)))
        np.testing.assert_allclose(raw_vind(x), x @ a.T, atol=1e-11, rtol=0)
    if td.deltaS == -1:
        occ = td._scf.mo_occ[td.get_frozen_mask()]
        q = trace_mode(*(np.count_nonzero(occ == f) for f in (2, 1, 0)))
        assert np.linalg.norm(a @ q) < 1e-11
        residual = np.linalg.norm(raw_vind(q[None])[0])
        assert residual < 1e-11
        print(f'{td._scf.xc} frozen={td.frozen} raw ZEET residual={residual:.3e}')
    u = physical_basis(td, len(a))
    expected = np.linalg.eigvalsh(u.T @ a @ u)[:3]
    td.kernel(nstates=len(expected))
    assert np.all(td.converged)
    np.testing.assert_allclose(td.e, expected, atol=1e-8, rtol=0)
    for energy, (x, _) in zip(td.e, td.xy):
        assert np.linalg.norm(a @ x.ravel() - energy*x.ravel()) < 1e-10
    print(f'{td._scf.xc} deltaS={td.deltaS} frozen={td.frozen}: '
          f'max column error={abs(action-a).max():.2e}, '
          f'max root error={abs(expected-td.e).max():.2e}, roots={td.e}')


def all_electron_reference(xc, length=None, level=4, auxbasis='cc-pv5z-jkfit'):
    kwargs = dict(**COMMON, basis='sto-3g', max_memory=1800)
    if length is None:
        mf = dft.ROKS(gto.M(**kwargs), xc=xc)
    else:
        cell = pgto.M(**kwargs, a=np.eye(3)*length, precision=1e-9)
        mf = pdft.ROKS(cell, xc=xc)
    mf = mf.density_fit(auxbasis=auxbasis).average_occ()
    mf.grids.level = level
    mf.run(conv_tol=1e-12, conv_tol_grad=1e-8)
    assert mf.converged
    return mf


def aligned_states(mf, molecular, check_davidson=False):
    # Nondegenerate H4 MOs in the same atom-centered basis and order. Fix
    # orbital phases before comparing signed particle-hole amplitudes.
    overlap = molecular.mo_coeff.T @ molecular.get_ovlp() @ mf.mo_coeff
    assert np.min(abs(overlap.diagonal())) > .9
    c, o, v = np.split(np.sign(overlap.diagonal()), [1, 3])
    cv = np.outer(c, v).ravel()
    phases = {
        -1: np.outer(np.r_[c, o], np.r_[o, v]).ravel(),
        0: np.r_[np.outer(c, o).ravel(), cv, 1., np.outer(o, v).ravel(), cv],
        1: cv,
    }
    states = []
    for ds in (-1, 0, 1):
        td = mf.NTTDA().set(deltaS=ds)
        a = td.get_ab()
        u = physical_basis(td, len(a))
        energy, coeff = np.linalg.eigh(u.T @ a @ u)
        if check_davidson:
            td.conv_tol = 1e-10
            td.kernel(nstates=len(energy))
            assert np.all(td.converged)
            np.testing.assert_allclose(td.e, energy, atol=1e-8, rtol=0)
        states.append((energy, phases[ds][:, None] * (u @ coeff)))
    return states


def match_states(molecular_states, states, report=False):
    matched = []
    for (_, ref), (energy, vec) in zip(molecular_states, states):
        similarity = abs(ref.T @ vec)
        rows, indices = linear_sum_assignment(-similarity)
        assert np.min(similarity[rows, indices]) > .8
        if report:
            print('  matched amplitude overlaps:', similarity[rows, indices])
        matched.extend(energy[indices])
    return np.asarray(matched)


def check_molecular_limit(xc):
    molecular = all_electron_reference(xc)
    states = aligned_states(molecular, molecular, check_davidson=True)
    reference = match_states(states, states)
    # Test grid and auxiliary-basis errors separately in both geometries.
    for length in (None, 16):
        baseline = (reference if length is None else
                    match_states(states, aligned_states(all_electron_reference(xc, length), molecular)))
        for level, aux in [(5, 'cc-pv5z-jkfit'), (4, 'cc-pvqz-jkfit')]:
            mf = all_electron_reference(xc, length, level, aux)
            shift = match_states(states, aligned_states(mf, molecular)) - baseline
            print(f'{xc} L={length} level={level} aux={aux} max shift={max(abs(shift)):.2e}')
            assert max(abs(shift)) < 3e-5

    previous = None
    for length in (12, 16, 20, 40, 52):
        mf = all_electron_reference(xc, length)
        current = match_states(states, aligned_states(mf, molecular, check_davidson=(length == 52)), report=True)
        error = current - reference
        change = None if previous is None else current - previous
        print(f'{xc} L={length} Bohr; matched roots (-1, 0, +1): '
              f'molecular errors={error}, adjacent-box changes={change}')
        previous = current
    assert max(abs(error)) < 1e-4
    assert max(abs(change)) < 1e-4

class MolecularLimit(unittest.TestCase):
    def test_pbe(self):
        check_molecular_limit('PBE')

    def test_pbe0(self):
        check_molecular_limit('PBE0')


class GammaTriplet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.refs = [reference(xc) for xc in ('PBE', 'PBE0')]

    def test_columns_and_roots(self):
        for mf in self.refs:
            for ds in GENERATORS:
                with self.subTest(xc=mf.xc, delta_s=ds):
                    check_action_and_roots(mf.NTTDA().set(deltaS=ds, conv_tol=1e-10))
            self.assertEqual(mf.exxdiv, 'ewald')

    def test_ewald_controls(self):
        mf = self.refs[1]
        c, o, v = (np.where(mf.mo_occ == f)[0] for f in (2, 1, 0))
        counts = (len(c), len(o), len(v))
        q = trace_mode(*counts)
        f0, fz, kref = pbc_get_ab._reference_matrices(mf, c, o, v)
        g = .25 * madelung(mf.cell, mf.kpt)
        C = mf.mo_coeff
        f0_e = C.T @ (mf.get_hcore() + mf.get_veff()[0]) @ C
        expected = -.5 * g * np.diag(mf.mo_occ)
        np.testing.assert_allclose(f0_e - f0, expected, atol=1e-10, rtol=0)
        eye = np.eye(C.shape[1])
        dk = -g * np.einsum('pr,sq->pqrs', eye, eye)
        dz = -.5 * g * np.diag(mf.mo_occ == 1)

        def raw_matrix(ds, use_f0, use_fz, use_kernel):
            # Route the three actual JK evaluations independently. Only the
            # spin projector uses hermi=1 in the response generator.
            working = mf.copy()
            working.exxdiv = 'ewald' if use_kernel else None
            scalar = mf.copy()
            scalar.exxdiv = 'ewald' if use_f0 else None
            projector = mf.copy()
            projector.exxdiv = 'ewald' if use_fz else None
            kernel_k = working.get_k

            def get_k(cell, dm, hermi, omega=None):
                op = projector.get_k if hermi == 1 else kernel_k
                return op(cell, dm, hermi, omega=omega)

            working.get_k = get_k
            working.get_fock = scalar.get_fock
            with patch.object(pbc, '_response_reference', return_value=working):
                raw, diag = GENERATORS[ds](mf.NTTDA().set(deltaS=ds))
            return raw(np.eye(diag.size)).T

        for ds in GENERATORS:
            base = _assemble_a(ds, *counts, f0, fz, kref)
            together = _assemble_a(ds, *counts, f0_e, fz + dz, kref + dk)
            actual = raw_matrix(ds, True, True, True)
            np.testing.assert_allclose(actual, together, atol=1e-11, rtol=0)
            np.testing.assert_allclose(together, base, atol=1e-11, rtol=0)
            if ds == -1:
                self.assertLess(np.linalg.norm(actual @ q), 1e-11)
                mixed = _assemble_a(ds, *counts, f0, fz + dz, kref)
                for a in (mixed, raw_matrix(ds, False, True, False)):
                    self.assertLess(np.linalg.norm((a - base) @ q - g*q), 1e-9)
            if ds == 1:
                mixed = _assemble_a(ds, *counts, f0_e, fz, kref)
                for a in (mixed, raw_matrix(ds, True, False, False)):
                    self.assertAlmostEqual((a - base).item(), g, delta=1e-9)
        print(f'PBE0/GDF Ewald controls: predicted and observed shift {g:.9f} Ha')

    def test_reference_energy(self):
        for mf in self.refs:
            high_spin = pdft.ROKS(mf.cell, xc=mf.xc).density_fit(with_df=mf.with_df)
            high_spin.grids = mf.grids
            dm = high_spin.make_rdm1(mf.mo_coeff, mf.mo_occ)
            e_hs = high_spin.energy_tot(dm=dm, h1e=high_spin.get_hcore(), vhf=high_spin.get_veff(dm=dm))
            self.assertAlmostEqual(mf.e_tot, e_hs, delta=1e-11)
            self.assertGreater(abs(e_hs - mf.e_avg_occ), 1e-5)
            for ds in GENERATORS:
                td = mf.NTTDA().set(deltaS=ds, conv_tol=1e-10).run()
                other = mf.NTTDA().set(deltaS=ds, nobeta=True, conv_tol=1e-10).run()
                self.assertTrue(np.all(td.converged) and np.all(other.converged))
                np.testing.assert_allclose(other.e, td.e, atol=1e-12, rtol=0)
                np.testing.assert_allclose(td.e_tot, e_hs + td.e, atol=1e-11, rtol=0)

    def test_frozen(self):
        for mf in self.refs:
            full = mf.NTTDA().get_ab()
            for frozen, rows, cols in [(1, [1, 2], [0, 1, 2]), ([3], [0, 1, 2], [0, 1])]:
                with self.subTest(xc=mf.xc, frozen=frozen):
                    td = mf.NTTDA(frozen=frozen).set(conv_tol=1e-10)
                    indices = np.arange(9).reshape(3, 3)[np.ix_(rows, cols)].ravel()
                    np.testing.assert_allclose(td.get_ab(), full[np.ix_(indices, indices)], atol=1e-11, rtol=0)
                    check_action_and_roots(td)
            for entry in ('get_ab', 'kernel'):
                with self.assertRaisesRegex(ValueError, 'open-shell'):
                    getattr(mf.NTTDA(frozen=[1]), entry)()
                with self.assertRaisesRegex(ValueError, 'No active'):
                    getattr(mf.NTTDA(frozen=1).set(deltaS=1), entry)()

    def test_domain(self):
        mf = self.refs[0]
        h3 = pgto.M(atom=ATOM.rsplit(';', 1)[0], a=np.eye(3)*8, unit='Bohr',
                     basis='gth-szv', pseudo='gth-pade', spin=1, mesh=[25]*3, verbose=0)
        doublet = pdft.ROKS(h3, xc='PBE').density_fit().average_occ().run()
        self.assertTrue(doublet.converged)
        invalid_occ = mf.copy()
        invalid_occ.mo_occ = np.array([2., 2., 0., 0.])
        plain = pdft.ROKS(mf.cell, xc='PBE').density_fit()
        multi = pdft.KROKS(mf.cell, kpts=mf.cell.make_kpts([2, 1, 1])).average_occ()
        backend = mf.copy()
        backend.with_df = df.AFTDF(mf.cell)
        unsupported = mf.copy()
        unsupported.xc = 'BLYP'
        cold = pdft.ROKS(mf.cell, xc='PBE').density_fit().average_occ()
        with patch.object(cold, 'run', side_effect=AssertionError('unexpected SCF')):
            with self.assertRaisesRegex(RuntimeError, 'convergence'):
                cold.NTTDA()
        for reference, error, msg in [(invalid_occ, ValueError, 'occupations'), (doublet, ValueError, 'S >= 1'),
                                      (plain, RuntimeError, 'convergence'), (multi, NotImplementedError, 'single-k'),
                                      (backend, NotImplementedError, 'GDF'),
                                      (unsupported, NotImplementedError, 'Unsupported')]:
            for entry in ('get_ab', 'kernel'):
                with self.subTest(reference=type(reference), entry=entry), self.assertRaisesRegex(error, msg):
                    getattr(PBCNTTDA(reference), entry)()
        with self.assertRaisesRegex(RuntimeError, 'convergence'):
            multi.NTTDA()
