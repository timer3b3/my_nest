"""Finite differences of the independently reconverged periodic high-spin e_tot."""

import numpy as np
import pytest
from pyscf import lib
from pyscf.pbc import df, dft, gto

from nest import aocscf
from nest.grad.tests.test_pbc_nttda_grad import CH2, H4, TWIST

DIRECTION = np.array([[.37, -.21, .45], [-.51, .33, .18], [.22, .47, -.39],
                      [.13, -.62, .28], [.23, .48, -.15]])


@pytest.fixture(scope='module', autouse=True)
def one_thread():
    with lib.with_omp_threads(1):
        yield


def reference(geometry, xc, mode, *, spin=None, charge=0, all_electron=False,
              direct=False, exxdiv='ewald', mesh=15):
    multi = mode in ('array-one', 'array-gamma', 'k2', 'k3')
    nk = {'k2': 2, 'k3': 3}.get(mode, 1)
    cell = gto.M(a=8*np.eye(3), unit='Bohr', atom=geometry, charge=charge,
                 basis='sto-3g' if all_electron else 'gth-szv',
                 pseudo=None if all_electron else 'gth-pade', mesh=[mesh]*3,
                 spin=2*nk if spin is None else spin, precision=1e-10, verbose=0)
    if multi:
        kpts = cell.get_abs_kpts([TWIST]) if mode == 'array-one' else cell.make_kpts([nk, 1, 1])
        mf = dft.kroks.KROKS(cell, kpts=kpts, xc=xc, exxdiv=exxdiv)
    else:
        kpt = cell.get_abs_kpts(TWIST) if mode == 'twist' else np.zeros(3)
        mf = dft.roks.ROKS(cell, kpt=kpt, xc=xc, exxdiv=exxdiv)
    mf = mf.average_occ()
    if direct:
        mf._is_mem_enough = lambda: False
    mf.run(conv_tol=1e-13, conv_tol_grad=1e-10, max_cycle=180)
    assert mf.converged
    return mf


def displaced_energy(center, geometry, displacement, xc, mode, **kw):
    shifted = [(symbol, coords + delta) for (symbol, coords), delta in zip(geometry, displacement)]
    mf = reference(shifted, xc, mode, **kw)
    multi = isinstance(center, aocscf.KAverageOccupationROKS)
    kpts = center.kpts if multi else center.kpt[None]
    occ = np.asarray(center.mo_occ).reshape(len(kpts), -1)
    np.testing.assert_array_equal(occ, np.asarray(mf.mo_occ).reshape(occ.shape))
    # Follow occupied subspaces rather than phases or ordering inside a degenerate block.
    cross = gto.intor_cross('int1e_ovlp', center.cell, mf.cell, kpts=kpts)
    left = np.asarray(center.mo_coeff).reshape(len(kpts), center.cell.nao, -1)
    right = np.asarray(mf.mo_coeff).reshape(left.shape)
    for c0, s, c1, f in zip(left, cross, right, occ):
        for n in (1, 2):
            mask = f == n
            if mask.any():
                overlap = c0[:, mask].conj().T @ s @ c1[:, mask]
                assert np.linalg.svd(overlap, compute_uv=False).min() > .99
    return mf.e_tot


@pytest.mark.parametrize('xc,mode,geometry,kw', [
    ('PBE', 'gamma', H4, {}), ('HF', 'gamma', H4, {}),
    ('PBE0', 'twist', CH2, {}), ('PBE0', 'twist', H4, {'direct': True}),
    ('PBE0', 'twist', H4, {'all_electron': True, 'exxdiv': None}),
    ('PBE', 'twist', H4 + [('H', [3.1, .7, 1.5])], {'charge': -1}),
    ('PBE0', 'array-one', H4, {}),
    ('PBE', 'k2', H4, {'spin': 0}), ('PBE0', 'gamma', H4, {'spin': 0}),
    ('LDA,VWN', 'k3', H4, {}), ('PBE0', 'k3', H4, {}),
    ('TPSS', 'k3', H4, {}), ('HSE06', 'k3', H4, {}), ('CAM-B3LYP', 'k3', H4, {}),
    ('PBE', 'k3', CH2, {}), ('PBE', 'k3', H4, {'spin': 2}),
    ('PBE0', 'k3', H4, {'spin': 0}),
])
def test_reconverged_direction(xc, mode, geometry, kw):
    mf = reference(geometry, xc, mode, **kw)
    if kw.get('direct'):
        # A change in available memory after the SCF must not switch its
        # exchange zero mode when rebuilding the Fock or the Hessian.
        mf._is_mem_enough = lambda: True
    driver = mf.Gradients()
    grad = driver.kernel()
    if kw.get('direct'):
        assert mf._eri is None
        # The independent dense NT-TDA reference selects its own ERI path.
        mf._is_mem_enough = lambda: False
    if kw.get('spin') == 0:
        np.testing.assert_allclose(driver.z, 0, atol=1e-10)
    else:
        assert np.linalg.norm(driver.z) > 1e-6
    if mode == 'twist' and not kw.get('all_electron'):
        dense = mf.NTTDA().Gradients().kernel(state=0)
        np.testing.assert_allclose(grad, dense, atol=1e-10, rtol=0)
    if kw.get('spin') == 2 and mode == 'k3':
        assert len(set(np.sum(mf.mo_occ == 1, axis=1))) > 1
    direction = DIRECTION[:len(geometry)]
    predicted = (grad * direction).sum()
    # For this HSE06 grid the larger displacement is outside the local
    # linear regime of the polarized XC energy. Verify two successive steps.
    steps = (1e-4, 5e-5) if xc == 'HSE06' else (2e-4, 1e-4)
    for step in steps:
        minus, plus = [displaced_energy(mf, geometry, sign * step * direction, xc, mode, **kw)
                       for sign in (-1, 1)]
        fd = (plus - minus) / (2 * step)
        print(f'{mode} {xc} {kw} h={step:g} E-={minus:.14f} E+={plus:.14f} '
              f'analytical={predicted:.10f} FD={fd:.10f} error={abs(predicted-fd):.3e}')
        assert abs(predicted - fd) < 3e-6


@pytest.mark.parametrize('mode', ['twist', 'k3'])
def test_all_cartesian_components(mode):
    mf = reference(H4, 'PBE0', mode)
    order = [3, 1, 0, 2]
    grad = mf.nuc_grad_method().kernel(atmlst=order)
    finite = np.empty_like(grad)
    step = 1e-4
    for row, atom in enumerate(order):
        for axis in range(3):
            displacement = np.zeros_like(grad)
            displacement[atom, axis] = step
            minus, plus = [displaced_energy(mf, H4, sign * displacement, 'PBE0', mode) for sign in (-1, 1)]
            finite[row, axis] = (plus - minus) / (2 * step)
    print(f'H4/PBE0 {mode} max Cartesian error={abs(grad-finite).max():.3e}')
    np.testing.assert_allclose(grad, finite, rtol=0, atol=3e-6)


def test_ewald_nuclear_gradient():
    from nest.grad.pbc_ewald import ewald_nuc_grad

    cell = gto.M(a=8*np.eye(3), unit='Bohr', atom=H4, basis='gth-szv', pseudo='gth-pade',
                 mesh=[15]*3, precision=1e-10, verbose=0)
    coords = cell.atom_coords()
    step = 1e-5
    grad = ewald_nuc_grad(cell)
    for atom, axis in np.ndindex(grad.shape):
        delta = np.zeros_like(coords)
        delta[atom, axis] = step
        minus, plus = [cell.set_geom_(coords + sign*delta, unit='Bohr', inplace=False).energy_nuc()
                       for sign in (-1, 1)]
        np.testing.assert_allclose(grad[atom, axis], (plus-minus)/(2*step), atol=1e-8, rtol=0)


def test_boundaries(monkeypatch):
    mf = reference(H4, 'PBE', 'gamma')
    driver = mf.Gradients()
    with pytest.raises(ValueError, match='atom index'):
        driver.kernel(atmlst=[mf.cell.natm])
    driver.grid_response = True
    with pytest.raises(NotImplementedError, match='fixed UniformGrids'):
        driver.kernel()
    driver.grid_response = False
    with monkeypatch.context() as patch:
        patch.setattr(mf.grids, 'mesh', [11]*3)
        with pytest.raises(ValueError, match='meshes must match'):
            driver.kernel()
    with monkeypatch.context() as patch:
        patch.setattr(mf, 'mo_coeff', mf.mo_coeff[:, :-1])
        with pytest.raises(NotImplementedError, match='full-rank'):
            driver.kernel()
    with monkeypatch.context() as patch:
        patch.setattr(mf, 'grids', dft.gen_grid.BeckeGrids(mf.cell))
        with pytest.raises(NotImplementedError, match='UniformGrids'):
            driver.kernel()
    mf.with_df = df.GDF(mf.cell)
    with pytest.raises(NotImplementedError, match='FFTDF'):
        driver.kernel()
    mf.converged = False
    with pytest.raises(RuntimeError, match='converged SCF'):
        driver.kernel()


def test_gamma_gauge_invariance():
    mf = reference(H4, 'PBE', 'gamma')
    grad = mf.Gradients().kernel()
    # Complex phases leave every spin subspace and its density unchanged.
    mf.mo_coeff = mf.mo_coeff * np.exp(1j * np.arange(mf.cell.nao))
    np.testing.assert_allclose(mf.Gradients().kernel(), grad, atol=1e-10, rtol=0)


@pytest.mark.parametrize('mode', ['gamma', 'array-gamma'])
@pytest.mark.parametrize('xc', ['PBE0', 'HF'])
def test_gamma_unitary_response(mode, xc, monkeypatch):
    mf = reference(H4, xc, mode)
    expected_gradient = mf.Gradients().kernel()
    density = np.asarray(mf.make_rdm1())
    occ = np.asarray(mf.mo_occ)
    mixed = np.asarray(mf.mo_coeff).astype(complex)
    # Independent unitary transformations within each 2/1/0 occupation block.
    rng = np.random.default_rng(157)
    for occupation in np.unique(occ):
        indices = np.flatnonzero(occ.reshape(-1) == occupation)
        shape = (len(indices), len(indices))
        unitary, _ = np.linalg.qr(rng.normal(size=shape) + 1j * rng.normal(size=shape))
        mixed[..., indices] = mixed[..., indices] @ unitary
    mf.mo_coeff = mixed
    gen_response = type(mf).gen_response

    def check_response(reference_mf, mo_coeff, mo_occ, **kwargs):
        assert np.isrealobj(mo_coeff) and mo_coeff.shape == mixed.shape
        np.testing.assert_array_equal(mo_occ, occ)
        np.testing.assert_allclose(mf.make_rdm1(mo_coeff, mo_occ), density, atol=1e-12, rtol=0)
        return gen_response(reference_mf, mo_coeff=mo_coeff, mo_occ=mo_occ, **kwargs)

    monkeypatch.setattr(type(mf), 'gen_response', check_response)
    np.testing.assert_allclose(mf.Gradients().kernel(), expected_gradient, atol=1e-10, rtol=0)


def test_high_symmetry_open_shell():
    mf = reference([('N', (0., 0., 0.))], 'PBE', 'gamma', spin=3)
    driver = mf.Gradients()
    gradient = driver.kernel()
    assert np.count_nonzero(mf.mo_occ == 1) == 3
    assert driver.g_hs.size > 0 and np.max(np.abs(driver.g_hs)) < 1e-14
    assert np.all(np.isfinite(driver.z))
    np.testing.assert_allclose(gradient, 0., atol=1e-10, rtol=0)


def test_complex_orbital_response():
    from scipy.linalg import expm
    from nest.aocscf.pbc import _high_spin_reference
    from nest.grad.pbc_aocscf import _OrbitalResponse

    mf = reference(H4, 'PBE0', 'k3')
    c, occ = np.asarray(mf.mo_coeff), np.asarray(mf.mo_occ)
    dm = np.asarray(mf.make_rdm1())
    hs = _high_spin_reference(mf)
    hcore = mf.get_hcore()

    def to_mo(orbitals, matrix):
        return orbitals.conj().swapaxes(-1, -2) @ matrix @ orbitals

    f0 = to_mo(c, hcore + mf.get_veff(dm=dm)[0])
    spin_fock = to_mo(c, hcore + hs.get_veff(dm=dm))
    resp = _OrbitalResponse(mf, mf.kpts, c, occ, f0, spin_fock)
    rng = np.random.default_rng(37)
    u, v = rng.normal(size=(2, resp.g_hs.size))
    u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
    av = resp.matvec(v)
    assert abs(u @ av - v @ resp.matvec(u)) < 1e-10
    k, p, q = resp.index
    rot = np.zeros_like(c, dtype=complex)
    vr, vi = np.split(v, 2)
    rot[k, p, q] = vr + 1j * vi
    rot[k, q, p] = -rot[k, p, q].conj()
    residual, energies = [], []
    step = 1e-5
    for sign in (-1, 1):
        orbitals = c @ np.stack([expm(sign*step*r) for r in rot])
        dm = mf.make_rdm1(orbitals, occ)
        fock = to_mo(orbitals, hcore + mf.get_veff(dm=dm)[0])
        residual.append(resp.pack(resp.gaps * fock[k, p, q]))
        energies.append(hs.energy_tot(dm=dm, h1e=hcore, vhf=hs.get_veff(dm=dm)))
    np.testing.assert_allclose(av, (residual[1] - residual[0]) / (2*step), atol=1e-8, rtol=0)
    assert abs(resp.g_hs @ v - (energies[1] - energies[0]) / (2*step)) < 1e-8


def test_supercell_mapping():
    from pyscf.pbc.tools.k2gamma import get_phase

    # Keep the grid spacing fixed on folding. The shifted exchange cutoffs
    # converge to the same result as the translation-equivalent supercell.
    errors = []
    for mesh in (15, 31):
        mf = reference(H4, 'PBE0', 'k3', mesh=mesh)
        sc, phase = get_phase(mf.cell, mf.kpts, kmesh=[3, 1, 1])
        sc.spin, sc.mesh = mf.cell.spin, [3*mesh, mesh, mesh]
        dm = np.einsum('Rk,skij,Tk->sRiTj', phase, mf.make_rdm1(), phase.conj()).reshape(2, sc.nao, sc.nao)
        assert abs(dm.imag).max() < 1e-10
        other = dft.ROKS(sc, xc='PBE0').average_occ()
        other.run(dm0=dm.real, conv_tol=1e-13, conv_tol_grad=1e-10)
        assert other.converged
        np.testing.assert_allclose(other.make_rdm1(), dm.real, atol=2e-3, rtol=0)
        diff = other.Gradients().kernel().reshape(3, 4, 3) - mf.Gradients().kernel()
        errors.append(abs(diff).max())
    assert errors[-1] < min(errors[0], 1e-6)


def test_all_electron_molecular_limit():
    from pyscf import dft as molecular_dft, gto as molecular_gto

    mol = molecular_gto.M(atom=H4, basis='sto-3g', spin=2, unit='Bohr', verbose=0)
    ref = molecular_dft.ROKS(mol, xc='PBE').average_occ()
    ref.grids.level = 6
    ref.run(conv_tol=1e-13, conv_tol_grad=1e-10)
    assert ref.converged
    molecular = ref.Gradients().kernel()
    errors = []
    for length in (10, 14, 18):
        cell = gto.M(atom=H4, a=length*np.eye(3), unit='Bohr', basis='sto-3g',
                     spin=2, mesh=[5*length+1]*3, precision=1e-9, verbose=0)
        mf = dft.ROKS(cell, xc='PBE').average_occ().run(conv_tol=1e-13, conv_tol_grad=1e-10)
        assert mf.converged
        errors.append(abs(mf.Gradients().kernel() - molecular).max())
    assert errors[2] < errors[1] < errors[0]
    assert errors[2] < 1e-4
