# Copyright 2026 The NEST Developers. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

import copy
import runpy
import subprocess
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import expm
from pyscf import gto as molgto, lib
from pyscf.pbc import dft, gto
from pyscf.pbc.lib.kpts import KPoints
from pyscf.pbc.tools import k2gamma

from nest import aocscf
from nest.aocscf import pbc


@pytest.fixture(scope='module', autouse=True)
def single_thread():
    previous = lib.num_threads()
    lib.num_threads(1)
    yield
    lib.num_threads(previous)


def make_cell(spin):
    return gto.M(
        a=np.eye(3) * 7,
        unit='Bohr',
        atom='H .2 .3 .4; H 1.6 .4 .3; H .6 2 .5; H 2.2 2.4 .8',
        basis='gth-szv',
        pseudo='gth-pade',
        mesh=[11] * 3,
        spin=spin,
        precision=1e-8,
        verbose=0,
    )


def make_mf(nk=1, spin_cell=2, xc='LDA,VWN', backend='FFTDF'):
    cell = make_cell(nk * spin_cell)
    mf = dft.ROKS(cell) if nk == 1 else dft.KROKS(cell, cell.make_kpts([nk, 1, 1]))
    mf.xc = xc
    if backend != 'FFTDF':
        method = mf.density_fit if backend == 'GDF' else mf.mix_density_fit
        mf = method(auxbasis='weigend')
        mf.grids.level = 0
        mf.small_rho_cutoff = 0
    return mf.average_occ()


def reference(mf, polarized):
    cell = mf.cell
    if isinstance(mf, aocscf.KAverageOccupationROKS):
        ref = (dft.KROKS if polarized else dft.krks.KRKS)(cell, mf.kpts)
    else:
        ref = (dft.ROKS if polarized else dft.rks.RKS)(cell, mf.kpt)
    ref.xc, ref.nlc, ref.exxdiv = mf.xc, mf.nlc, mf.exxdiv
    # copy.copy(GDF) uses its serialization state and drops the temporary
    # integral-output handle before a first build. A lib.view retains it.
    ref.with_df = lib.view(mf.with_df, type(mf.with_df))
    ref._numint = copy.copy(mf._numint)
    ref.grids, ref.nlcgrids = copy.deepcopy(mf.grids), copy.deepcopy(mf.nlcgrids)
    return ref


def frozen_orbitals(mf):
    _, mf.mo_coeff = mf.eig(mf.get_hcore(), mf.get_ovlp())
    occ = np.array([2.0, 1.0, 1.0, 0.0])
    if isinstance(mf, aocscf.KAverageOccupationROKS):
        occ = np.tile(occ, (len(mf.kpts), 1))
    mf.mo_occ = occ
    return mf.make_rdm1()


@pytest.fixture(scope='module', params=[1, 2])
def converged_mf(request):
    mf = make_mf(request.param)
    mf.conv_tol, mf.conv_tol_grad = 1e-11, 1e-7
    mf.max_cycle = 100
    mf.run()
    assert mf.converged
    return mf


def test_factory_registration_and_molecular_dispatch():
    for nk, cls in [(1, aocscf.PBCAverageOccupationROKS), (2, aocscf.KAverageOccupationROKS)]:
        cell = make_cell(nk * 2)
        original = dft.ROKS(cell) if nk == 1 else dft.KROKS(cell, cell.make_kpts([nk, 1, 1]))
        original.scf_summary['sentinel'] = 1
        original.converged, original.e_tot = True, -1
        mf = aocscf.average_occ(original)
        assert isinstance(mf, cls)
        assert mf.average_occ() is mf
        assert aocscf.average_occ(mf) is mf
        assert mf.cell is original.cell and mf.with_df is original.with_df
        assert mf.grids is original.grids and mf._numint is original._numint
        assert mf.scf_summary == original.scf_summary
        assert mf.scf_summary is not original.scf_summary
        assert mf.e_tot is None and mf.e_avg_occ is None and not mf.converged
        assert original.e_tot == -1 and original.converged
        direct = cls(cell) if nk == 1 else cls(cell, original.kpts)
        assert direct.e_avg_occ is None
    mol = molgto.M(atom='H 0 0 0', basis='sto-3g', spin=1, verbose=0)
    assert isinstance(aocscf.average_occ(mol.ROKS()), aocscf.AverageOccupationROKS)
    with pytest.raises(TypeError):
        aocscf.average_occ(dft.RKS(make_cell(0)))


def test_scf_energies_stationarity_and_restart(converged_mf):
    mf = converged_mf
    dm = mf.make_rdm1()
    total = dm.sum(axis=0)
    summary = mf.scf_summary.copy()
    assert abs(mf.e_avg_occ - reference(mf, False).energy_tot(dm=total)) < 1e-11
    assert abs(mf.e_tot - reference(mf, True).energy_tot(dm=dm)) < 1e-11
    assert abs(mf.e_tot - mf.e_avg_occ) > 1e-4
    assert mf.scf_summary == summary
    potential = mf.get_veff(dm=dm)
    assert np.array_equal(potential[0], potential[1])
    assert potential.ecoul is not None and potential.exc is not None
    h, s, c, occ = mf.get_hcore(), mf.get_ovlp(), mf.mo_coeff, mf.mo_occ
    f = h + potential[0]
    if isinstance(mf, aocscf.PBCAverageOccupationROKS):
        f, s, c, occ, total = [f], [s], [c], [occ], [total]
    for fk, sk, ck, ok, dk in zip(f, s, c, occ, total):
        np.testing.assert_allclose(ck.conj().T @ sk @ ck, np.eye(len(ok)), atol=1e-12)
        mask = ok[:, None] != ok[None, :]
        assert np.max(abs((ck.conj().T @ fk @ ck)[mask])) < 1e-6
        assert np.max(abs(dk - dk.conj().T)) < 1e-13
    restart = mf.copy()
    restart.scf_summary = mf.scf_summary.copy()
    restart.run()
    assert restart.converged
    assert abs(restart.e_tot - mf.e_tot) < 1e-9
    assert abs(restart.e_avg_occ - mf.e_avg_occ) < 1e-9


@pytest.mark.parametrize('nk', [1, 2])
@pytest.mark.parametrize('xc', ['PBE', 'PBE0'])
def test_closed_shell_limit(nk, xc):
    mf = make_mf(nk, spin_cell=0, xc=xc)
    mf.conv_tol = 1e-10
    mf.run()
    assert mf.converged
    dm = mf.make_rdm1()
    np.testing.assert_allclose(dm[0], dm[1], atol=1e-13)
    assert abs(mf.e_tot - mf.e_avg_occ) < 1e-10
    ref = reference(mf, False).run()
    assert ref.converged
    assert abs(ref.e_tot - mf.e_avg_occ) < 1e-8


def test_bands_physical_operator(converged_mf):
    mf = converged_mf
    multi_k = isinstance(mf, aocscf.KAverageOccupationROKS)
    for scaled in [np.array([0.13, 0.07, 0.02]), np.array([[0.13, 0.07, 0.02], [0.21, 0.04, 0.03]])]:
        points = mf.cell.get_abs_kpts(scaled)
        energy, coeff = mf.get_bands(points)
        if points.ndim == 1:
            assert energy.ndim == 1 and coeff.ndim == 2
            energy, coeff = [energy], [coeff]
        points = points.reshape(-1, 3)
        potential = mf.get_veff(dm=mf.make_rdm1(), kpts_band=points)[0]
        for index, point in enumerate(points):
            if multi_k:
                h, s = mf.get_hcore(kpts=[point])[0], mf.get_ovlp(kpts=[point])[0]
            else:
                h, s = mf.get_hcore(kpt=point), mf.get_ovlp(kpt=point)
            c, e = coeff[index], energy[index]
            np.testing.assert_allclose((h + potential[index]) @ c, (s @ c) * e, atol=1e-11)
            np.testing.assert_allclose(c.conj().T @ s @ c, np.eye(len(e)), atol=1e-12)


@pytest.mark.parametrize('nk', [1, 3])
@pytest.mark.parametrize('xc', ['LDA,VWN', 'PBE', 'TPSS', 'PBE0', 'HSE06'])
def test_response_density_finite_difference(nk, xc):
    mf = make_mf(nk, xc=xc)
    if nk == 1:
        # PySCF single-Gamma RKS assumes real density matrices. Exercise the
        # general complex single-k path here; test real Gamma probes below.
        mf.kpt = mf.cell.get_abs_kpts([0.17, 0.03, 0.02])
    dm = frozen_orbitals(mf)
    mf.get_veff(dm=dm)
    if nk > 1:
        assert np.max(abs(dm.imag)) > 1e-3
    rng = np.random.default_rng(12)
    delta = rng.normal(size=dm.shape) + 1j * rng.normal(size=dm.shape)
    delta = (delta + delta.conj().swapaxes(-1, -2)) * 0.01
    eps = 1e-5
    fd = (mf.get_veff(dm=dm + eps * delta) - mf.get_veff(dm=dm - eps * delta)) / (2 * eps)
    for with_j in [True, False]:
        response = mf.gen_response(hermi=1, with_j=with_j)
        target = fd.copy()
        if not with_j:
            points = mf.kpt if nk == 1 else mf.kpts
            coulomb = mf.get_j(mf.cell, delta.sum(axis=0), 1, points)
            target -= np.asarray((coulomb, coulomb))
        np.testing.assert_allclose(response(delta), target, atol=2e-8, rtol=2e-6)
        batch = np.stack((delta, delta * 0.37), axis=1)
        batched = response(batch)
        np.testing.assert_allclose(batched[:, 0], response(delta), atol=1e-13)
        np.testing.assert_allclose(batched[:, 1], response(delta * 0.37), atol=1e-13)


def test_gamma_real_density_response():
    mf = make_mf(xc='PBE0')
    dm = frozen_orbitals(mf)
    mf.get_veff(dm=dm)
    delta = np.random.default_rng(4).normal(size=dm.shape) * 0.01
    delta += delta.swapaxes(-1, -2)
    eps = 1e-5
    fd = (mf.get_veff(dm=dm + eps * delta) - mf.get_veff(dm=dm - eps * delta)) / (2 * eps)
    np.testing.assert_allclose(mf.gen_response(hermi=1)(delta), fd, atol=1e-8)
    np.testing.assert_allclose(mf.get_veff(dm=dm.astype(complex)), mf.get_veff(dm=dm), atol=1e-13)
    delta = delta.astype(complex)
    delta[0, 0, 1] += 0.01j
    delta[0, 1, 0] -= 0.01j
    with pytest.raises(NotImplementedError, match='Complex Gamma'):
        mf.get_veff(dm=dm + delta)
    with pytest.raises(NotImplementedError, match='Complex Gamma'):
        mf.gen_response(hermi=1)(delta)


def test_response_spin_layouts(converged_mf):
    mf = converged_mf
    c, occ = mf.mo_coeff, np.asarray(mf.mo_occ)
    spin_occ = (occ > 0, occ == 2)
    dm = mf.make_rdm1() * 0.01
    shared = mf.gen_response(hermi=1)(dm)
    for coeffs, occs in [(tuple((c, c)), spin_occ), (np.array((c, c)), np.array(spin_occ))]:
        np.testing.assert_allclose(mf.gen_response(coeffs, occs, hermi=1)(dm), shared, atol=1e-13)
    with pytest.raises(ValueError, match='shared'):
        mf.gen_response((c, c * 1.1), spin_occ)
    with pytest.raises(ValueError, match='density shape'):
        mf.gen_response()(np.zeros((3,) + dm.shape[1:]))
    with pytest.raises(NotImplementedError, match='anti-Hermitian'):
        mf.gen_response(hermi=2)


def test_density_two_k_lists_and_incremental_arguments():
    mf = make_mf(2, xc='PBE0')
    dm = frozen_orbitals(mf)
    v = mf.get_veff(dm=dm)
    for density in [(dm[0] + dm[1]).tolist(), dm.tolist(), list(dm)]:
        np.testing.assert_allclose(mf.get_veff(dm=density), v, atol=1e-12)
    np.testing.assert_allclose(mf.get_veff(dm=dm, dm_last=dm, vhf_last=v), v, atol=1e-12)


def test_occupation_boundaries():
    mf = make_mf(2, spin_cell=0)
    mf.nelec = (2, 2)
    with pytest.raises(ValueError, match='expected'):
        mf.get_occ(np.array([[-1.0, 0.0], [0.0, 1.0]]))
    with pytest.raises(NotImplementedError, match='Ragged'):
        mf.get_occ([np.array([-1.0, 0.0]), np.array([-0.5])])
    mf = make_mf()
    frozen_orbitals(mf)
    for bad in [np.array([1.999999, 1, 1, 0]), np.array([np.nan, 1, 1, 0])]:
        with pytest.raises(NotImplementedError, match='exact integer'):
            mf.make_rdm1(mo_occ=bad)


@pytest.mark.parametrize('nk', [1, 2])
@pytest.mark.parametrize('backend', ['GDF', 'MDF'])
def test_df_order_and_frozen_energies(nk, backend):
    mf = make_mf(nk, xc='PBE0', backend=backend)
    dm = frozen_orbitals(mf)
    ref = reference(mf, True)
    original = ref.copy()
    before = original.average_occ()
    assert before.with_df is original.with_df
    fft = make_mf(nk, xc=mf.xc)
    method = fft.density_fit if backend == 'GDF' else fft.mix_density_fit
    after = method(auxbasis='weigend')
    after.grids.level = 0
    after.small_rho_cutoff = 0
    after.mo_coeff, after.mo_occ = mf.mo_coeff, mf.mo_occ
    energy = before.energy_tot(dm=dm)
    assert abs(after.energy_tot(dm=dm) - energy) < 1e-10
    assert abs(energy - reference(mf, False).energy_tot(dm=dm.sum(axis=0))) < 1e-10
    hs_energy, summary = pbc._high_spin_energy_and_summary(mf)
    assert abs(hs_energy - ref.energy_tot(dm=dm)) < 1e-10
    assert summary is not mf.scf_summary
    after.conv_tol = 1e-10
    after.conv_tol_grad = 1e-6
    after.max_cycle = 100
    after.run()
    assert after.converged
    dm = after.make_rdm1()
    assert abs(after.e_tot - reference(after, True).energy_tot(dm=dm)) < 1e-10
    assert abs(after.e_avg_occ - reference(after, False).energy_tot(dm=dm.sum(axis=0))) < 1e-10
    delta = np.random.default_rng(2).normal(size=dm.shape) * 0.01
    delta += delta.swapaxes(-1, -2)
    eps = 1e-5
    fd = (after.get_veff(dm=dm + eps * delta) - after.get_veff(dm=dm - eps * delta)) / (2 * eps)
    np.testing.assert_allclose(after.gen_response(hermi=1)(delta), fd, atol=2e-8)
    energy, coeff = after.get_bands(after.cell.get_abs_kpts([0.13, 0.07, 0.02]))
    assert np.all(np.isfinite(energy)) and coeff.shape == (4, 4)


@pytest.mark.parametrize('xc', ['LDA,VWN', 'PBE0'])
def test_primitive_supercell_same_density(xc):
    mf = make_mf(3, xc=xc)
    if xc == 'PBE0':
        # Exchange uses shifted Fourier meshes. At mesh=11 the primitive and
        # supercell truncations differ by 5e-5 Ha; converge this before testing
        # the mapping, rather than relaxing the energy tolerance.
        mf.cell.mesh = mf.with_df.mesh = mf.grids.mesh = [31] * 3
    dm = frozen_orbitals(mf)
    supercell, phase = k2gamma.get_phase(mf.cell, mf.kpts, kmesh=[3, 1, 1])
    supercell.spin = mf.cell.spin
    nao = dm.shape[-1]
    super_dm = np.einsum('Rk,skij,Tk->sRiTj', phase, dm, phase.conj()).reshape(2, 3 * nao, 3 * nao)
    assert np.max(abs(super_dm.imag)) < 1e-12
    super_dm = super_dm.real
    gamma = dft.ROKS(supercell, xc=xc).average_occ()
    ea = mf.energy_tot(dm=dm)
    eb = gamma.energy_tot(dm=super_dm) / 3
    np.testing.assert_allclose(ea, eb, atol=1e-8, rtol=0)
    hs_a = reference(mf, True).energy_tot(dm=dm)
    hs_b = reference(gamma, True).energy_tot(dm=super_dm) / 3
    np.testing.assert_allclose(hs_a, hs_b, atol=1e-8, rtol=0)


def test_unsupported_configurations(converged_mf):
    for method in ['newton', 'nuc_grad_method', 'Gradients']:
        with pytest.raises(NotImplementedError):
            getattr(converged_mf, method)()
    cell = make_cell(2)
    cell.dimension = 0
    with pytest.raises(NotImplementedError, match='three-dimensional'):
        dft.ROKS(cell).average_occ()
    cell = make_cell(2)
    cell.charge = 1
    with pytest.raises(NotImplementedError, match='single k point'):
        dft.KROKS(cell).average_occ()
    base = dft.ROKS(make_cell(2))
    with pytest.raises(NotImplementedError, match='sfx2c1e'):
        base.sfx2c1e().average_occ()
    with pytest.raises(NotImplementedError, match='multigrid'):
        base.multigrid_numint().average_occ()
    with pytest.raises(NotImplementedError, match='Newton'):
        base.newton().average_occ()
    averaged = base.average_occ()
    averaged.sigma = 0.01
    with pytest.raises(NotImplementedError, match='smearing'):
        averaged.kernel()


def test_unconverged_energy_reporting():
    mf = make_mf()
    mf.max_cycle = 1
    mf.conv_tol = 1e-15
    mf.run()
    assert not mf.converged
    dm = mf.make_rdm1()
    assert abs(mf.e_avg_occ - reference(mf, False).energy_tot(dm=dm.sum(axis=0))) < 1e-10
    assert abs(mf.e_tot - reference(mf, True).energy_tot(dm=dm)) < 1e-10


def test_irreducible_kpoints_rejected():
    from pyscf.pbc.lib.kpts import KPoints

    cell = make_cell(4)
    kpts = KPoints(cell, cell.make_kpts([2, 1, 1]))
    with pytest.raises(NotImplementedError, match='IBZ'):
        aocscf.KAverageOccupationROKS(cell, kpts)


@pytest.mark.parametrize('mode', ['gamma', 'twist', 'multi'])
@pytest.mark.parametrize('xc', ['LDA,VWN', 'PBE', 'PBE0'])
def test_default_response_hermitian(mode, xc):
    mf = make_mf(3 if mode == 'multi' else 1, xc=xc)
    if mode == 'twist':
        mf.kpt = mf.cell.get_abs_kpts([0.17, 0.03, 0.02])
    dm = frozen_orbitals(mf)
    trial = np.random.default_rng(123).normal(size=dm.shape)
    if mode != 'gamma':
        trial = trial + 1j * np.random.default_rng(124).normal(size=dm.shape)
    delta = (trial + trial.conj().swapaxes(-1, -2)) * 0.01
    eps = 1e-5
    fd = (mf.get_veff(dm=dm + eps * delta) - mf.get_veff(dm=dm - eps * delta)) / (2 * eps)
    for with_j in (True, False):
        response = mf.gen_response(with_j=with_j)  # Exercise default hermi=0.
        target = fd.copy()
        if not with_j:
            points = mf.kpts if mode == 'multi' else mf.kpt
            j = mf.get_j(mf.cell, delta.sum(axis=0), 1, points)
            target -= np.asarray((j, j))
        np.testing.assert_allclose(response(delta), target, atol=2e-8, rtol=2e-6)
        np.testing.assert_allclose(response(delta), mf.gen_response(hermi=1, with_j=with_j)(delta), atol=1e-12)
        batch = np.stack((delta, delta * 0.37), axis=1)
        np.testing.assert_allclose(response(batch)[:, 1], response(delta * 0.37), atol=1e-12)


@pytest.mark.parametrize('mode', ['twist', 'multi'])
@pytest.mark.parametrize('xc', ['LDA,VWN', 'PBE', 'PBE0'])
def test_default_response_complex_extension(mode, xc):
    mf = make_mf(3 if mode == 'multi' else 1, xc=xc)
    if mode == 'twist':
        mf.kpt = mf.cell.get_abs_kpts([0.17, 0.03, 0.02])
    dm = frozen_orbitals(mf)
    rng = np.random.default_rng(123)
    x = (rng.normal(size=dm.shape) + 1j * rng.normal(size=dm.shape)) * 0.01
    adjoint = x.conj().swapaxes(-1, -2)
    h, a = (x + adjoint) / 2, (x - adjoint) / (2j)
    eps = 1e-5

    def fd(delta):
        return (mf.get_veff(dm=dm + eps * delta) - mf.get_veff(dm=dm - eps * delta)) / (2 * eps)

    # Nonlinear get_veff takes real XC densities. Its direct finite difference
    # on a general complex X is not the complex-linear response oracle.
    target = fd(h) + 1j * fd(a)
    for with_j in (True, False):
        response = mf.gen_response(with_j=with_j)
        expected = target.copy()
        if not with_j:
            points = mf.kpts if mode == 'multi' else mf.kpt
            j = mf.get_j(mf.cell, x.sum(axis=0), 0, points)
            expected -= np.asarray((j, j))
        np.testing.assert_allclose(response(x), expected, atol=2e-8, rtol=2e-6)
        np.testing.assert_allclose(response(x), response(h) + 1j * response(a), atol=1e-12)


@pytest.mark.parametrize('nk', [1, 2])
def test_unsupported_reverse_decorators(nk):
    mf = make_mf(nk)
    for name in ('sfx2c1e', 'x2c1e', 'x2c', 'multigrid_numint', 'smearing'):
        with pytest.raises(NotImplementedError):
            getattr(mf, name)()


@pytest.mark.parametrize('nk', [1, 2])
def test_band_input_boundaries(nk):
    mf = make_mf(nk)
    for bad in (
        np.zeros((3, 2)),
        np.zeros((1, 1, 3)),
        [],
        np.zeros((0, 3)),
        [0.0, 0.0],
        [np.nan, 0.0, 0.0],
        [np.inf, 0.0, 0.0],
        [1j, 0.0, 0.0],
    ):
        with pytest.raises(ValueError, match='kpts_band'):
            mf.get_bands(bad)
    points = KPoints(mf.cell, mf.cell.make_kpts([2, 1, 1]))
    with pytest.raises(NotImplementedError, match='IBZ'):
        mf.get_bands(points)


def test_explicit_sampling_boundaries():
    mf = make_mf(2)
    dm = frozen_orbitals(mf)
    points = KPoints(mf.cell, mf.kpts)
    with pytest.raises(NotImplementedError, match='IBZ'):
        mf.get_veff(dm=dm, kpts=points)
    for bad in (np.zeros((3, 2)), np.full((2, 3), np.nan), np.zeros((0, 3))):
        with pytest.raises(ValueError, match='kpts'):
            mf.get_veff(dm=dm, kpts=bad)


def test_bands_canonical_padding(monkeypatch):
    from pyscf.pbc.scf.hf import INVALID_ORBITAL_ENERGY

    mf = make_mf(2)
    h = np.asarray([np.diag([1.0, 2.0, 3.0, 4.0])] * 2)
    s = np.asarray([np.diag([1.0, 1.0, 1.0, 1e-12]), np.eye(4)])
    monkeypatch.setattr(mf, 'get_hcore', lambda *a, **kw: h)
    monkeypatch.setattr(mf, 'get_ovlp', lambda *a, **kw: s)
    monkeypatch.setattr(mf, 'get_veff', lambda *a, **kw: np.zeros((2, 2, 4, 4)))
    e, c = mf.get_bands(np.zeros((2, 3)), dm_kpts=np.zeros((2, 2, 4, 4)))
    assert e.shape == (2, 4) and c.shape == (2, 4, 4)
    assert e[0, -1] == INVALID_ORBITAL_ENERGY
    np.testing.assert_array_equal(c[0, :, -1], 0)
    for k, rank in enumerate([3, 4]):
        valid = c[k, :, :rank]
        np.testing.assert_allclose(valid.conj().T @ s[k] @ valid, np.eye(rank), atol=1e-12)
        np.testing.assert_allclose(h[k] @ valid, (s[k] @ valid) * e[k, :rank], atol=1e-12)


@pytest.mark.parametrize('nk', [1, 2])
@pytest.mark.parametrize('backend', ['FFTDF', 'GDF', 'MDF'])
def test_response_cold_grid_without_full_potential(nk, backend, monkeypatch):
    mf = make_mf(nk, xc='PBE0', backend=backend)
    dm = frozen_orbitals(mf)
    # Match the explicitly unpruned periodic Becke grids used in the DF tests.
    ref = reference(mf, False)
    delta = dm * 0.01

    def unavailable(*args, **kwargs):
        raise AssertionError('Grid initialization must not evaluate a full potential')

    with monkeypatch.context() as patch:
        patch.setattr(mf, 'get_veff', unavailable)
        cold = mf.gen_response(hermi=1)(delta)
    total = dm.sum(axis=0)
    ref.get_veff(dm=total)
    expected = ref.gen_response(mf.mo_coeff, mf.mo_occ, hermi=1)(delta.sum(axis=0))
    np.testing.assert_allclose(cold, np.asarray((expected, expected)), atol=2e-10)


@pytest.mark.parametrize('missing_git', [True, False])
def test_validation_metadata_without_git(missing_git, tmp_path, monkeypatch):
    script = _validation_example('07_validate_periodic_systems.py')
    metadata = runpy.run_path(str(script))['environment_metadata']
    installed_source = tmp_path / 'site-packages/nest/aocscf/pbc.py'
    installed_source.parent.mkdir(parents=True)
    installed_source.write_text('# installed source snapshot\n')
    monkeypatch.setattr(pbc, '__file__', str(installed_source))

    def no_git(*args, **kwargs):
        if missing_git:
            raise FileNotFoundError('git')
        raise subprocess.CalledProcessError(128, args[0])

    monkeypatch.setattr(subprocess, 'check_output', no_git)
    result = metadata(1)
    assert result['base_git_commit'] is None
    assert result['source_path'] == str(installed_source)
    assert len(result['source_sha256']) == 64
    assert result['threads'] == 1


def test_oh_control_orbital_tracking(tmp_path):
    _validation_example('07_validate_periodic_systems.py')
    script = _validation_example('08_validate_oh_controls.py')
    control = runpy.run_path(str(script))
    validation = control['validation_module']()
    spec = dict(control['inputs'](validation)[0], max_cycle=2)
    (tmp_path / 'logs').mkdir()
    result = control['run_control'](spec, tmp_path, validation)
    assert result['status'] != 'ERROR', result.get('traceback')
    assert len(result['pi_ao_indices']) == 2
    assert result['core_pi_splitting'] is not None
    assert len(result['iterations']) == 2
    for record in result['iterations']:
        assert len(record['pi_indices']) == 2
        assert sorted(record['pi_occupations']) == [1.0, 2.0]
        assert 'pi_double_minus_single' in record
    assert 'squared_mo_overlaps' in result['iterations'][1]


def _validation_example(name, source_file=__file__):
    root = Path(source_file).resolve().parents[4]
    script = root / 'examples/aocscf' / name
    if script.is_file():
        return script
    if (root / 'pyproject.toml').is_file() and (root / 'src/nest/aocscf/pbc.py').is_file():
        pytest.fail(f'Missing repository validation example: {script}')
    pytest.skip(f'Validation examples are unavailable in this installed package: {name}')


@pytest.mark.parametrize('layout', ['installed', 'source_missing', 'source_present'])
def test_validation_example_lookup(layout, tmp_path):
    root = tmp_path / 'project'
    source = root / 'src/nest/aocscf/tests/test_pbc_aocscf.py'
    if layout != 'installed':
        (root / 'src/nest/aocscf').mkdir(parents=True)
        (root / 'src/nest/aocscf/pbc.py').write_text('# source\n')
        (root / 'pyproject.toml').write_text('[project]\nname="nest"\n')
    if layout == 'source_present':
        script = root / 'examples/aocscf/07_validate_periodic_systems.py'
        script.parent.mkdir(parents=True)
        script.write_text('# example\n')
        assert _validation_example(script.name, source) == script
    elif layout == 'source_missing':
        with pytest.raises(pytest.fail.Exception, match='Missing repository'):
            _validation_example('07_validate_periodic_systems.py', source)
    else:
        with pytest.raises(pytest.skip.Exception, match='installed package'):
            _validation_example('07_validate_periodic_systems.py', source)


def _gamma_response_reference(array_gamma):
    if array_gamma:
        mf = aocscf.KAverageOccupationROKS(make_cell(2), np.zeros((1, 3)))
    else:
        mf = make_mf()
    frozen_orbitals(mf)
    return mf


@pytest.mark.parametrize('array_gamma', [False, True])
def test_response_rejects_complex_gamma_reference_before_grids(array_gamma, monkeypatch):
    mf = _gamma_response_reference(array_gamma)
    rotation = np.zeros((4, 4), dtype=complex)
    rotation[0, 2] = rotation[2, 0] = 0.1j
    coeff = np.asarray(mf.mo_coeff) @ expm(rotation)
    total = mf.make_rdm1(coeff, mf.mo_occ).sum(axis=0)
    assert np.max(abs(total.imag)) > 1e-4

    def unexpected(*args, **kwargs):
        raise AssertionError('Invalid Gamma reference must be rejected before grid initialization')

    monkeypatch.setattr(mf, 'initialize_grids', unexpected)
    with pytest.raises(NotImplementedError, match='Complex Gamma'):
        mf.gen_response(mo_coeff=coeff)


@pytest.mark.parametrize('array_gamma', [False, True])
def test_response_real_gamma_reference_from_complex_coefficients(array_gamma, monkeypatch):
    mf = _gamma_response_reference(array_gamma)
    coeff = np.asarray(mf.mo_coeff, dtype=complex) * np.exp(0.2j)
    density = mf.make_rdm1(coeff, mf.mo_occ).sum(axis=0)
    assert np.max(abs(density.imag)) < 1e-12
    initialize = mf.initialize_grids
    captured = []

    def initialize_real(cell, total, points, *args, **kwargs):
        assert not np.iscomplexobj(total)
        np.testing.assert_allclose(total, density.real, atol=1e-13)
        captured.append(total.copy())
        return initialize(cell, total, points, *args, **kwargs)

    monkeypatch.setattr(mf, 'initialize_grids', initialize_real)
    delta = mf.make_rdm1().real * 0.01
    complex_phase = mf.gen_response(mo_coeff=coeff, hermi=1)(delta)
    ordinary = mf.gen_response(hermi=1)(delta)
    assert len(captured) == 2
    np.testing.assert_allclose(complex_phase, ordinary, atol=1e-12)
