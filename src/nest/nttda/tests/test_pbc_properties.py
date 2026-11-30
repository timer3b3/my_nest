# Copyright 2026 The NEST Developers. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

"""Single-k optical, localization and charged-supercell acceptance tests."""

from itertools import combinations
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.linalg import null_space
from pyscf.pbc import dft, gto
from pyscf.pbc.dft.numint import eval_ao
from pyscf.pbc.gto.pseudo.ppnl_velgauge import VelGaugePPNLHelper, get_gth_pp_nl_velgauge
from pyscf.pbc.tools.pbc import get_coulG

from nest.nttda import pbc_properties
from nest.nttda.nttda import _sc_vector_slices, transition_dm
from nest.nttda.tests.test_pbc_nttda import ATOM, GENERATORS, trace_mode


def determinants(n, na, nb):
    return [sum(1 << p for p in a) + sum(1 << (n+p) for p in b)
            for a in combinations(range(n), na) for b in combinations(range(n), nb)]


def excitation(p, q, source, target):
    """Slater determinant matrix of a_p^dagger a_q, including the fermion sign."""
    out = np.zeros((len(target), len(source)))
    index = {det: i for i, det in enumerate(target)}
    for j, det in enumerate(source):
        if det & (1 << q):
            hole = det ^ (1 << q)
            if not hole & (1 << p):
                swaps = (det & ((1 << q)-1)).bit_count() + (hole & ((1 << p)-1)).bit_count()
                out[index[hole | (1 << p)], j] = (-1)**swaps
    return out


def spin_adapted_basis(ds):
    # Five spatial orbitals: one closed, two open, two virtual. Project the
    # elementary excitations onto the highest-weight kernel of S+ at M=1+ds.
    n = 5
    ref = determinants(n, 3, 1)[:1]
    sector = determinants(n, 3+ds, 1-ds)
    if ds < 1:
        higher = determinants(n, 4+ds, -ds)
        raise_spin = sum(excitation(p, n+p, sector, higher) for p in range(n))
        highest = null_space(raise_spin)
    else:
        highest = np.eye(len(sector))

    def vector(i, a, scalar=False):
        if ds == -1:
            seed = excitation(n+a, i, ref, sector)
        elif ds == 1:
            seed = excitation(a, n+i, ref, sector)
        else:
            aa = excitation(a, i, ref, sector)
            bb = excitation(n+a, n+i, ref, sector)
            seed = aa + bb if scalar else bb - aa
        vec = highest @ (highest.T @ seed[:, 0])
        # Projecting the OO diagonals removes exactly the common trace mode.
        if ds != -1 or i != a:
            vec /= np.linalg.norm(vec)
        return vec

    if ds == -1:
        cols = [vector(i, a) for i in range(3) for a in range(1, 5)]
    elif ds == 1:
        cols = [vector(0, a) for a in (3, 4)]
    else:
        ref_col = np.zeros(len(sector))
        ref_col[sector.index(ref[0])] = -1
        cols = ([vector(0, u) for u in (1, 2)] + [vector(0, a) for a in (3, 4)] +
                [ref_col] + [vector(u, a) for u in (1, 2) for a in (3, 4)] +
                [vector(0, a, scalar=True) for a in (3, 4)])
    return sector, np.column_stack(cols)


class DeterminantDensities(unittest.TestCase):
    def test_complex_spin_tensors(self):
        occ = np.array([2, 1, 1, 0, 0])
        n = len(occ)
        rng = np.random.default_rng(465)
        for ds in GENERATORS:
            with self.subTest(deltaS=ds):
                sector, basis = spin_adapted_basis(ds)
                x = rng.normal(size=(basis.shape[1], 2)) + 1j*rng.normal(size=(basis.shape[1], 2))
                if ds == -1:
                    q = trace_mode(1, 2, 2)
                    x -= q[:, None] * (q @ x)
                x, _ = np.linalg.qr(x)
                ci = basis @ x
                np.testing.assert_allclose(ci.conj().T @ ci, np.eye(2), atol=2e-14)
                td = SimpleNamespace(deltaS=ds, xy=[(z, 0) for z in x.T],
                                     get_frozen_mask=lambda: np.ones(n, bool),
                                     _scf=SimpleNamespace(mo_occ=occ))
                for ket in (0, 1):
                    gamma = np.empty((n, n), complex)
                    for p, q in np.ndindex(n, n):
                        epq = excitation(p, q, sector, sector) + excitation(p+n, q+n, sector, sector)
                        gamma[p, q] = np.vdot(ci[:, 0], epq @ ci[:, ket])
                    if ket == 0:
                        gamma -= np.diag(occ)
                    np.testing.assert_allclose(transition_dm(td, 0, ket), gamma, rtol=0, atol=2e-14)


def run_td(mf, ds, frozen=None):
    td = mf.NTTDA(frozen=frozen).set(deltaS=ds, nstates=3, conv_tol=1e-9, lindep=1e-18).run()
    assert np.all(td.converged)
    return td


class TransitionProperties(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cell = gto.M(atom='C .2 .3 .4; H 1.9 .8 .5; H .3 2.3 1.0', unit='Bohr',
                         a=8*np.eye(3), spin=2, basis='gth-szv', pseudo='gth-pade',
                         precision=1e-9, mesh=[25]*3, verbose=0)
        k = cls.cell.get_abs_kpts([.25, .125, 0.])
        cls.mfs = []
        for point in (k, -k, np.zeros(3)):
            mf = dft.ROKS(cls.cell, kpt=point, xc='PBE').density_fit().average_occ().run(conv_tol=1e-11)
            assert mf.converged
            cls.mfs.append(mf)

    def test_nonlocal_velocity_and_strength(self):
        for mf in self.mfs[::2]:
            cell, k = mf.cell, mf.kpt
            helper = VelGaugePPNLHelper(cell, kpts=k[None])
            helper.build()
            step = 1e-5
            dv = np.array([(get_gth_pp_nl_velgauge(cell, dq, k, helper)
                            - get_gth_pp_nl_velgauge(cell, -dq, k, helper)) / (2*step)
                           for dq in step * np.eye(3)])
            bare = -cell.pbc_intor('int1e_ipovlp', comp=3, kpts=k)
            iv = pbc_properties.dipole_integrals(mf, 'velocity')
            np.testing.assert_allclose(iv, bare + 1j*dv, atol=1e-9, rtol=0)
            np.testing.assert_allclose(iv, -iv.conj().transpose(0, 2, 1), atol=1e-10)
            coeff = mf.mo_coeff
            for ds in GENERATORS:
                with self.subTest(k=k, deltaS=ds):
                    td = run_td(mf, ds)
                    dip = td.transition_velocity_dipole()
                    gamma = transition_dm(td, 0, 1)
                    dm = coeff @ gamma.T @ coeff.conj().T
                    expected = np.einsum('xpq,qp->x', bare + 1j*dv, dm)
                    np.testing.assert_allclose(dip[0], expected, atol=1e-9, rtol=0)
                    self.assertGreater(abs(expected - np.einsum('xpq,qp->x', bare, dm)).max(), 1e-5)
                    de = td.e[1:] - td.e[0]
                    f = 2 * np.sum(abs(dip)**2, axis=1) / (3*de)
                    np.testing.assert_allclose(td.oscillator_strength(), f, atol=1e-12)
                    self.assertAlmostEqual(td.oscillator_strength(ref=2, state=1), -f[0], delta=1e-11)
                    np.testing.assert_allclose(td.transition_velocity_dipole(2, 1)[0], -dip[0].conj(), atol=1e-11)
                    print(f'CH2 k={k} deltaS={ds:+d} max FD error={abs(dip[0]-expected).max():.2e} '
                          f'f(1->2)={f[0]:.8g}')

    def test_phases_reversal_and_localization(self):
        plus, minus = self.mfs[:2]
        phase = np.exp(1j*np.arange(plus.mo_occ.size)**2)
        phased = plus.copy()
        phased.mo_coeff = plus.mo_coeff * phase
        for ds in GENERATORS:
            # Freeze a closed orbital to exercise the full MO density embedding.
            frozen = 1 if ds == -1 else None
            original = run_td(plus, ds, frozen)
            obs = original.localization(state=[2, 1])
            for mf in (phased, minus):
                other = run_td(mf, ds, frozen)
                np.testing.assert_allclose(original.oscillator_strength(), other.oscillator_strength(),
                                           atol=1e-8, rtol=0)
                for key, value in other.localization(state=[2, 1]).items():
                    np.testing.assert_allclose(value, obs[key], atol=1e-7, rtol=0)
            self.assertIs(original.analyze(state=1), original)
            self.assertGreater(obs['open_shell_ipr'], 1/plus.cell.vol)
            for key in ('attachment_ipr', 'detachment_ipr'):
                self.assertTrue(np.all(obs[key] >= 1/plus.cell.vol))
            if ds == 1:
                np.testing.assert_allclose(obs['transferred_charge'], 1., atol=1e-12)
                # Independent particle/hole densities from the S+1 amplitude.
                x = original.xy[1][0]
                phi = eval_ao(plus.cell, plus.cell.get_uniform_grids(), kpt=plus.kpt) @ plus.mo_coeff
                hole = np.sum(abs(phi[:, plus.mo_occ == 2] @ x.conj())**2, axis=1)
                particle = np.sum(abs(phi[:, plus.mo_occ == 0] @ x.T)**2, axis=1)
                for label, rho in [('attachment_ipr', particle), ('detachment_ipr', hole)]:
                    ipr = (rho @ rho) * len(rho) / (rho.sum()**2 * plus.cell.vol)
                    self.assertAlmostEqual(obs[label][0], ipr, delta=1e-12)

    def test_boundaries_and_all_electron(self):
        td = run_td(self.mfs[0], 0)
        for target in (0, 1, 4, -1, 1.5):
            with self.assertRaises(ValueError):
                td.transition_velocity_dipole(1, target)
        with self.assertRaises(NotImplementedError):
            td.oscillator_strength(gauge='length')
        with self.assertRaises(ValueError):
            td.localization(mesh=[0, 4, 4])
        td.e[1] = td.e[0]
        with self.assertRaisesRegex(ValueError, 'nonzero'):
            td.oscillator_strength(1, 2)
        # The OO scalar configuration has exactly the reference spatial density.
        occ = td._scf.mo_occ
        blocks = _sc_vector_slices(*(np.count_nonzero(occ == i) for i in (2, 1, 0)))
        ref = np.zeros_like(td.xy[0][0])
        ref[blocks['OO(1)']] = 1
        td.xy = [(ref, 0)]
        loc = td.localization(state=1)
        self.assertEqual(loc['transferred_charge'][0], 0.)
        self.assertTrue(np.isnan(loc['attachment_ipr'][0]) and np.isnan(loc['detachment_ipr'][0]))
        cell = gto.M(atom=ATOM, unit='Bohr', spin=2, a=8*np.eye(3), basis='sto-3g', verbose=0)
        mf = dft.ROKS(cell, xc='PBE').density_fit().average_occ().run()
        td = run_td(mf, 1)
        self.assertEqual(td.transition_velocity_dipole().shape, (0, 3))
        self.assertEqual(td.oscillator_strength().shape, (0,))
        td = run_td(mf, 0)
        c = mf.mo_coeff
        dm = c @ transition_dm(td, 0, 1).T @ c.T
        expected = -np.einsum('xpq,qp->x', cell.pbc_intor('int1e_ipovlp', comp=3), dm)
        np.testing.assert_allclose(td.transition_velocity_dipole(1, 2)[0], expected, atol=1e-12)


class ChargedSupercells(unittest.TestCase):
    @staticmethod
    def cell(length, charge):
        return gto.M(atom=ATOM + '; H 3.1 .7 1.5', a=length*np.eye(3), unit='Bohr',
                     spin=2, charge=charge, basis='gth-szv', pseudo='gth-pade',
                     precision=1e-9, verbose=0)

    def test_electrostatics_and_channels(self):
        cell = self.cell(10, 1)
        cell.nelectron = 6
        with self.assertRaisesRegex(ValueError, 'supercell charge'):
            dft.ROKS(cell).average_occ()
        for charge in (-1, 1):
            with self.subTest(charge=charge):
                cell = self.cell(10, charge)
                mf = dft.ROKS(cell, kpt=cell.get_abs_kpts([.125, .25, 0]), xc='PBE'
                              ).density_fit().average_occ().run(conv_tol=1e-11)
                self.assertTrue(mf.converged)
                self.assertEqual(sum(mf.nelec), 5-charge)
                dm = mf.make_rdm1()
                n = np.einsum('pq,qp->', dm.sum(axis=0), mf.get_ovlp())
                np.testing.assert_allclose(n, 5-charge, atol=1e-10, rtol=0)
                self.assertEqual(get_coulG(cell, Gv=np.zeros((1, 3)))[0], 0.)
                hs = dft.ROKS(cell, kpt=mf.kpt, xc=mf.xc).density_fit(with_df=mf.with_df)
                hs.grids = mf.grids
                high_spin = hs.energy_tot(dm=dm, vhf=hs.get_veff(dm=dm))
                self.assertAlmostEqual(mf.e_tot, high_spin, delta=1e-10)
                for ds in GENERATORS:
                    td = run_td(mf, ds)
                    a = td.get_ab()
                    raw, _ = GENERATORS[ds](td)
                    np.testing.assert_allclose(raw(np.eye(len(a))).T, a, rtol=0, atol=1e-11)
                    if ds == -1:
                        q = trace_mode(*(np.count_nonzero(mf.mo_occ == i) for i in (2, 1, 0)))
                        self.assertLess(np.linalg.norm(a @ q), 1e-11)
                    np.testing.assert_allclose(td.e_tot, high_spin + td.e, atol=1e-10, rtol=0)
                with self.assertRaisesRegex(NotImplementedError, 'single k point'):
                    dft.KROKS(cell).average_occ()

    def test_fixed_charge_box_sequence(self):
        # Keep geometry, basis, grids' physical resolution and charge state fixed.
        lengths = np.array([10, 14, 18, 22, 26])
        energies = []
        for length in lengths:
            cell = self.cell(length, -1)
            mf = dft.ROKS(cell, xc='PBE').density_fit().average_occ().run(
                conv_tol=1e-11, conv_tol_grad=1e-8)
            self.assertTrue(mf.converged)
            td = run_td(mf, 1)
            # The two S+1 roots share one particle orbital and have distinct holes.
            character = abs(np.stack([x.ravel() for x, _ in td.xy]))
            np.testing.assert_array_equal(character.argmax(axis=1), [1, 0])
            self.assertGreater(character.max(axis=1).min(), .99)
            loc = td.localization(mesh=[length*3]*3)
            print(f'H5- L={length} Bohr  E_HS={mf.e_tot:.9f} Ha  roots={td.e} Ha  '
                  f'open-shell IPR={loc["open_shell_ipr"]:.7f} Bohr^-3')
            energies.append(td.e)
        energies = np.array(energies)
        fit = np.polyfit(lengths[-3:].astype(float)**-3, energies[-3:], 1)
        print(f'H5- cubic fit to the three largest cells: roots(L=infinity)={fit[1]} Ha')
        self.assertLess(abs(energies[-1] - energies[-2]).max(), 1e-4)
        self.assertLess(abs(fit[1] - energies[-1]).max(), 3e-4)
