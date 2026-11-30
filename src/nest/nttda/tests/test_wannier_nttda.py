"""Acceptance of the local R=0 projection in periodic guide §8.1."""

import unittest

import numpy as np
from scipy.linalg import block_diag, null_space
from pyscf.pbc import dft, gto

from nest.nttda import WannierNTTDA
from nest.nttda.get_ab import _assemble_a
from nest.nttda.pbc_get_ab import _reference_matrices
from nest.nttda.tests.test_kpbc_nttda import explicit_cell, primitive
from nest.nttda.tests.test_pbc_nttda import ATOM, trace_mode


def physical_spectrum(a, ds, nc=1, no=2, nv=1):
    if ds == -1:
        keep = null_space(trace_mode(nc, no, nv)[None])
        a = keep.conj().T @ a @ keep
    return np.linalg.eigvalsh(a)


def rotation(rng, n):
    return np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))[0]


class PeriodicDefect(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The trial H4 center is embedded in a six-AO cell. An occupied
        # environment band contributes to the reference density at both k points.
        cell = gto.M(
            atom=ATOM + '; H 4.7 2.3 3.4; H 5.9 2.4 3.7',
            a=9 * np.eye(3),
            unit='Bohr',
            basis='gth-szv',
            pseudo='gth-pade',
            spin=4,
            precision=1e-10,
            mesh=[23] * 3,
            verbose=0,
        )
        cls.twist = [0.12, 0.06, -0.09]
        kpts = cell.make_kpts([2, 1, 1], wrap_around=True) + cell.get_abs_kpts(cls.twist)
        cls.mf = dft.KROKS(cell, kpts=kpts, xc='PBE0', exxdiv=None).average_occ()
        cls.mf.run(conv_tol=1e-12, conv_tol_grad=5e-9)
        if not cls.mf.converged:
            raise AssertionError('Defect test reference failed to converge')
        # Unsorted input also exercises reordering of four kernel indices.
        cls.trials = np.eye(6)[:, [3, 1, 0, 2]]
        cls.occ = np.array([0, 1, 2, 1])
        cls.td = WannierNTTDA.from_trials(cls.mf, cls.trials, cls.occ)

    def test_supercell_projection_and_zeet(self):
        td = self.td
        self.assertEqual(td.local_spin, 1)
        np.testing.assert_array_equal(td.wannier_occ, self.occ)
        _, sc = explicit_cell(self.mf, self.twist, True, False)
        c, o, v = [np.flatnonzero(sc.mo_occ == n) for n in (2, 1, 0)]
        f0, _, kernel = _reference_matrices(sc, c, o, v)
        # Build individual onsite WFs in the explicit BvK MO basis. These
        # integrals are computed in the real-space supercell, without a Q sum.
        nk, _, nw = td.u.shape
        w = td.u.reshape(-1, nw)[np.r_[c, o, v]] / np.sqrt(nk)
        local_f = w.conj().T @ f0 @ w
        local_k = np.einsum('pa,qb,rc,sd,pqrs->abcd', w.conj(), w, w, w.conj(), kernel, optimize=True)
        op = np.flatnonzero(self.occ == 1)
        local_z = 0.5 * local_k[:, :, op, op].sum(axis=-1)
        expected = (local_f, local_z, local_k)
        actual = td.reference_matrices()
        for calc, exact in zip(actual, expected):
            np.testing.assert_allclose(calc, exact, atol=2e-10, rtol=0)
        print('Explicit BvK errors in F0, Fz and K:', [np.max(abs(a - b)) for a, b in zip(actual, expected)])
        order = np.argsort(-self.occ, kind='stable')
        ix = np.ix_(order, order)
        for ds in (-1, 0, 1):
            td.deltaS = ds
            a = td.get_ab()
            oracle = _assemble_a(ds, 1, 2, 1, local_f[ix], local_z[ix], local_k[np.ix_(order, order, order, order)])
            np.testing.assert_allclose(a, oracle, atol=2e-10, rtol=0)
            np.testing.assert_allclose(a, a.conj().T, atol=1e-12, rtol=0)
            if ds == -1:
                q = td.zeet_vector()
                np.testing.assert_allclose(q, trace_mode(1, 2, 1), atol=1e-15)
                residual = np.linalg.norm(a @ q)
                wrong = _assemble_a(
                    ds, 1, 2, 1, local_f[ix], local_z[ix] / nk, local_k[np.ix_(order, order, order, order)]
                )
                self.assertGreater(np.linalg.norm(wrong @ q), 1e-4)
                print(f'Local raw ZEET={residual:.3e}; extra 1/N gives {np.linalg.norm(wrong @ q):.3e}')
                self.assertLess(residual, 1e-11)
            e, xy = td.kernel(nstates=100)
            x = np.array([p for p, _ in xy]).T
            np.testing.assert_allclose(e, physical_spectrum(oracle, ds), atol=2e-10, rtol=0)
            np.testing.assert_allclose(x.conj().T @ x, np.eye(len(e)), atol=1e-12)
            np.testing.assert_allclose(a @ x, x * e, atol=1e-11)
            if ds == -1:
                np.testing.assert_allclose(q @ x, 0, atol=1e-12)
            print(
                f'Explicit supercell ds={ds:+d} n={len(e)} max spectrum error={max(abs(e - physical_spectrum(oracle, ds))):.3e}'
            )

    def test_bloch_gauge(self):
        # Independent complex U(2) changes at each k, including mixing the
        # retained closed/virtual bands with their omitted partners.
        td = self.td
        rng = np.random.default_rng(67)
        changes = np.stack([block_diag(*(rotation(rng, 2) for _ in range(3))) for _ in self.mf.kpts])
        rotated = self.mf.copy()
        rotated.mo_coeff = np.asarray(self.mf.mo_coeff) @ changes
        rotated_u = changes.conj().transpose(0, 2, 1) @ td.u
        other = rotated.WannierNTTDA(rotated_u)
        trials = WannierNTTDA.from_trials(rotated, self.trials, self.occ)
        np.testing.assert_allclose(trials.u, rotated_u, atol=1e-12, rtol=0)
        for calc, exact in zip(trials.reference_matrices(), td.reference_matrices()):
            np.testing.assert_allclose(calc, exact, atol=1e-11, rtol=0)
        for ds in (-1, 0, 1):
            a = td.set(deltaS=ds).get_ab()
            b = other.set(deltaS=ds).get_ab()
            e1 = td.kernel(nstates=30)[0]
            e2 = other.kernel(nstates=30)[0]
            print(
                f'Bloch gauge ds={ds:+d} max matrix error={abs(a - b).max():.3e}, max spectrum error={max(abs(e1 - e2)):.3e}'
            )
            np.testing.assert_allclose(a, b, atol=1e-11, rtol=0)
            np.testing.assert_allclose(e1, e2, atol=1e-11, rtol=0)

    def test_local_occupation_closure(self):
        td = self.td
        mix = rotation(np.random.default_rng(917), 4)
        # A k-independent redefinition of the same onsite subspace is allowed.
        mixed = self.mf.WannierNTTDA(td.u @ mix)
        self.assertEqual(mixed.local_spin, 1)
        for ds in (-1, 0, 1):
            e = td.set(deltaS=ds).kernel(nstates=100)[0]
            np.testing.assert_allclose(mixed.set(deltaS=ds).kernel(nstates=100)[0], e, atol=1e-11)
        # Each k separately spans an invariant subspace, but the onsite
        # occupation mixes with another lattice center after this twist.
        bad = td.u.copy()
        bad[1] = bad[1] @ mix
        with self.assertRaisesRegex(ValueError, 'closed'):
            self.mf.WannierNTTDA(bad)
        with self.assertRaisesRegex(ValueError, 'orthonormal'):
            self.mf.WannierNTTDA(2 * td.u)
        with self.assertRaisesRegex(ValueError, 'Rank-deficient'):
            WannierNTTDA.from_trials(self.mf, self.trials[:, [1, 1]], [1, 1])
        with self.assertRaisesRegex(ValueError, 'singly occupied'):
            self.mf.WannierNTTDA(td.u[:, :, [0, 2]])
        doublet = self.mf.WannierNTTDA(td.u[:, :, :3])
        self.assertEqual(doublet.local_spin, 0.5)
        with self.assertRaisesRegex(ValueError, 'local spin'):
            doublet.get_ab()
        for ds in (0, 1):
            self.assertGreater(len(doublet.set(deltaS=ds).kernel()[0]), 0)


def decoupled_reference(copies, nk, eri_site, site_fock):
    """Solve a periodic AO model with exactly zero inter-defect hopping and ERIs.

    Each defect has four orthonormal site orbitals. Replace only the AO model
    integrals; PySCF performs the average-occupation SCF and NEST builds and
    solves the complete Wannier response using its normal entry point.
    """
    nat = 4 * copies
    cell = gto.M(
        atom=[('H', (2 * i, 0, 0)) for i in range(nat)],
        a=np.diag([3 * nat, 8, 8]),
        unit='Bohr',
        basis='gth-szv',
        pseudo='gth-pade',
        spin=2 * copies * nk,
        mesh=[9] * 3,
        verbose=0,
    )
    mf = dft.KROKS(cell, kpts=cell.make_kpts([nk, 1, 1]), xc='HF', exxdiv=None).average_occ()
    eri = np.zeros((nat,) * 4)
    for copy in range(copies):
        site = slice(4 * copy, 4 * copy + 4)
        eri[site, site, site, site] = eri_site

    def jk(dm):
        j = np.einsum('pqrs,...sr->...pq', eri, dm)
        k = np.einsum('prsq,...rs->...pq', eri, dm)
        return j, k

    def get_jk(cell=None, dm=None, hermi=1, kpts=None, kpts_band=None, **kwargs):
        j, k = jk(np.asarray(dm).mean(axis=-3))
        return tuple(np.repeat(v[..., None, :, :], nk, axis=-3) for v in (j, k))

    def ao2mo(mos, kpts, compact=False):
        return np.einsum(
            'pa,qb,rc,sd,pqrs->abcd', mos[0].conj(), mos[1], mos[2].conj(), mos[3], eri, optimize=True
        ).reshape(mos[0].shape[1] * mos[1].shape[1], -1)

    d0 = np.diag(np.tile([2.0, 1.0, 1.0, 0.0], copies))
    j, k = jk(d0)
    h = block_diag(*([site_fock] * copies)) - j + 0.5 * k
    mf.get_hcore = lambda *args, **kwargs: np.repeat(h[None], nk, axis=0)
    mf.get_ovlp = lambda *args, **kwargs: np.repeat(np.eye(nat)[None], nk, axis=0)
    mf.get_jk = get_jk
    mf.with_df.ao2mo = ao2mo
    dm0 = np.stack([np.diag(d0.diagonal() > 0), np.diag(d0.diagonal() == 2)]).astype(float)
    mf.set(conv_tol=1e-12).kernel(dm0=np.repeat(dm0[:, None], nk, axis=1))
    if not mf.converged:
        raise AssertionError('Decoupled AO model failed to converge')
    return mf


class GammaReduction(unittest.TestCase):
    def test_real_identity_frame(self):
        mf = primitive(1, 2, 'TPSS', np.zeros(3))
        mf.mo_coeff = np.real_if_close(np.asarray(mf.mo_coeff))
        self.assertTrue(np.isrealobj(mf.mo_coeff))
        td = mf.WannierNTTDA(np.eye(mf.cell.nao)[None])
        self.assertLess(np.linalg.norm(td.get_ab() @ td.zeet_vector()), 1e-11)
        for ds in (-1, 0, 1):
            roots = td.set(deltaS=ds).kernel(nstates=100)[0]
            gamma = mf.NTTDA().set(deltaS=ds).kernel(q=0, nstates=100)[0][0]
            np.testing.assert_allclose(roots, gamma, atol=1e-11, rtol=0)


class DefectReplication(unittest.TestCase):
    def test_independent_centers(self):
        rng = np.random.default_rng(37)
        factors = rng.normal(scale=0.12, size=(3, 4, 4))
        factors += factors.transpose(0, 2, 1).copy()
        eri = np.einsum('Lpq,Lrs->pqrs', factors, factors)
        f = np.diag([-2.0, -0.3, 0.4, 2.5])
        k = -eri.transpose(0, 3, 1, 2)
        z = 0.5 * np.einsum('pquu->pq', k[:, :, 1:3, 1:3])
        oracle = {d: _assemble_a(d, 1, 2, 1, f, z, k) for d in (-1, 0, 1)}
        isolated = {}
        for copies, nk in ((1, 1), (1, 3), (2, 3)):
            mf = decoupled_reference(copies, nk, eri, f)
            for center in range(copies):
                trials = np.eye(mf.cell.nao)[:, 4 * center : 4 * center + 4]
                td = WannierNTTDA.from_trials(mf, trials, [2, 1, 1, 0])
                self.assertEqual(td.local_spin, 1)
                np.testing.assert_allclose(td.reference_matrices()[2], k, atol=1e-12, rtol=0)
                maxerr = max_shift = 0.0
                for ds in (-1, 0, 1):
                    a = td.set(deltaS=ds).get_ab()
                    np.testing.assert_allclose(a, oracle[ds], atol=1e-11, rtol=0)
                    if ds == -1:
                        self.assertLess(np.linalg.norm(a @ td.zeet_vector()), 1e-11)
                    roots = td.kernel(nstates=100)[0]
                    error = abs(roots - physical_spectrum(oracle[ds], ds)).max()
                    self.assertLess(error, 1e-11)
                    maxerr = max(maxerr, error)
                    if copies == nk == 1:
                        isolated[ds] = roots
                    max_shift = max(max_shift, abs(roots - isolated[ds]).max())
                self.assertLess(max_shift, 1e-11)
                print(
                    f'Decoupled sites={copies}, nk={nk}, center={center}, BvK spin={mf.cell.spin / 2:g}, '
                    f'local spin={td.local_spin:g}, max spectrum error={maxerr:.3e}, shift from isolated={max_shift:.3e}'
                )


if __name__ == '__main__':
    unittest.main()
