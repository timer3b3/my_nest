"""Independent primitive-cell and explicit-supercell tests of guide §8.2."""

import unittest
from unittest.mock import patch

import numpy as np
from scipy.linalg import null_space
from pyscf.pbc import dft, gto
from pyscf.pbc.dft.gen_grid import UniformGrids
from pyscf.pbc.tools.k2gamma import get_phase

from nest.nttda import KPBCNTTDA
from nest.nttda.kpbc import _Mesh, _assemble_block, _reference
from nest.nttda.pbc_get_ab import _reference_matrices
from nest.nttda.tests.test_pbc_nttda import ATOM, physical_basis


def integration_backend(mf, gdf):
    if gdf:
        mf = mf.density_fit()
        mf.with_df.mesh = mf.cell.mesh
        mf.grids = UniformGrids(mf.cell)
    return mf


def primitive(nk, spin, xc, twist, average=True, gdf=False):
    cell = gto.M(
        atom=ATOM,
        unit='Bohr',
        a=np.eye(3) * 8,
        basis='gth-szv',
        pseudo='gth-pade',
        spin=spin,
        mesh=[23] * 3,
        precision=1e-11,
        verbose=0,
    )
    kpts = cell.make_kpts([nk, 1, 1], wrap_around=True) + cell.get_abs_kpts(twist)
    kmf = dft.KROKS(cell, kpts=kpts, xc=xc, exxdiv=None)
    kmf = integration_backend(kmf, gdf)
    if average:
        kmf = kmf.average_occ()
    kmf.run(conv_tol=1e-12, conv_tol_grad=3e-9)
    if not kmf.converged:
        raise AssertionError('Primitive-cell SCF failed to converge')
    return kmf


def explicit_cell(kmf, twist, average, gdf):
    """Recompute the SCF in a real-space supercell at the equivalent boundary twist."""
    nk, nao, nmo = np.shape(kmf.mo_coeff)
    scell, phase = get_phase(kmf.cell, kmf.kpts, kmesh=[nk, 1, 1])
    mo = np.einsum('Rk,kai->Raki', phase, kmf.mo_coeff).reshape(nk * nao, nk * nmo)
    occ = np.asarray(kmf.mo_occ).ravel()
    scf = dft.ROKS(scell, kpt=kmf.cell.get_abs_kpts(twist), xc=kmf.xc, exxdiv=kmf.exxdiv)
    scf = integration_backend(scf, gdf)
    if average:
        scf = scf.average_occ()
    dm = scf.make_rdm1(mo, occ)
    if not np.any(twist):
        np.testing.assert_allclose(dm.imag, 0, atol=1e-12)
        dm = dm.real
    scf.set(conv_tol=1e-13, conv_tol_grad=3e-9).kernel(dm0=dm)
    if not scf.converged:
        raise AssertionError('Explicit-supercell SCF failed to converge')
    # A common Bloch orbital gauge permits an elementwise check with integrals
    # built directly in the supercell. Keep the independent SCF for its spectrum.
    aligned = scf.copy()
    aligned.mo_coeff, aligned.mo_occ = mo, occ
    return scf, aligned


def supercell_basis(occ, ds):
    c, o, v = (np.flatnonzero(occ == n) for n in (2, 1, 0))

    def pairs(holes, particles, cv0=False):
        return [(h, p, cv0) for h in holes for p in particles]

    if ds == -1:
        return pairs(np.r_[c, o], np.r_[o, v])
    if ds == 1:
        return pairs(c, v)
    return pairs(c, o) + pairs(c, v) + [(-1, -1, False)] + pairs(o, v) + pairs(c, v, True)


class MomentumBlocks(unittest.TestCase):
    def compare_supercell(self, nk, spin, xc, twist, average=True, gdf=False):
        kmf = primitive(nk, spin, xc, twist, average, gdf)
        canon, aligned = explicit_cell(kmf, twist, average, gdf)
        self.assertAlmostEqual(nk * kmf.e_tot, canon.e_tot, delta=3e-9)
        td = kmf.NTTDA()
        self.assertIsInstance(td, KPBCNTTDA)
        occ = np.asarray(kmf.mo_occ)
        nmo = occ.shape[1]
        c, o, v = [np.flatnonzero(occ.ravel() == n) for n in (2, 1, 0)]
        f0, fz, spin_kernel = _reference(kmf, td._mesh, occ, False)
        sc_f0, sc_fz, _ = _reference_matrices(aligned, c, o, v)
        order = np.r_[c, o, v]
        for bvk, supercell in ((f0, sc_f0), (fz, sc_fz)):
            np.testing.assert_allclose(bvk[np.ix_(order, order)], supercell, rtol=0, atol=2e-10)
        scaled = kmf.cell.get_scaled_kpts(kmf.kpts)
        for ds in (-1, 0, 1):
            with self.subTest(ds=ds):
                td.deltaS = ds
                unprojected = td.get_ab(None)
                energies, xy = td.kernel(nstates=1000)
                sc_raw = aligned.NTTDA().set(deltaS=ds).get_ab()
                sc_labels = supercell_basis(occ.ravel(), ds)
                sc_td = canon.NTTDA().set(deltaS=ds)
                sc_a = sc_td.get_ab()
                physical = physical_basis(sc_td, len(sc_a))
                sc_physical = np.linalg.eigvalsh(physical.conj().T @ sc_a @ physical)
                self.assertEqual(set(energies), set(range(nk)))
                visited = []
                for iq, q in enumerate(td.qpts):
                    basis = td.basis(q)
                    ids = []
                    for name, pairs in basis.items():
                        if name == 'scalar':
                            self.assertEqual(len(pairs), int(iq == 0))
                        else:
                            delta = scaled[pairs[:, 1] // nmo] - scaled[pairs[:, 0] // nmo] - q
                            np.testing.assert_allclose(delta, np.rint(delta), atol=1e-12)
                        ids.extend(sc_labels.index((h, p, name == 'cv0')) for h, p in pairs)
                    visited.extend(ids)
                    a = unprojected[iq]
                    sc_block = sc_raw[np.ix_(ids, ids)]
                    np.testing.assert_allclose(a, a.conj().T, atol=1e-12, rtol=0)
                    np.testing.assert_allclose(a, sc_block, atol=2e-10, rtol=0)
                    outside = np.setdiff1d(np.arange(len(sc_raw)), ids)
                    np.testing.assert_allclose(sc_raw[np.ix_(ids, outside)], 0, atol=2e-10, rtol=0)
                    if ds == -1 and iq == 0:
                        rotation = td.zeet_vector()
                        expected = np.array([float(sc_labels[t][0] == sc_labels[t][1]) for t in ids]) / np.sqrt(spin)
                        np.testing.assert_allclose(rotation, expected, atol=1e-15)
                        residual = np.linalg.norm(a @ rotation)
                        self.assertLess(residual, 1e-11)
                        wrong = _assemble_block(-1, spin / 2, basis, f0, fz / nk, spin_kernel)
                        self.assertGreater(np.linalg.norm(wrong @ rotation), 1e-4)
                        print(f'{xc} nk={nk} S={spin / 2:g} raw ZEET={residual:.3e}', flush=True)
                        keep = null_space(expected[None])
                        sc_block = keep.conj().T @ sc_block @ keep
                    roots = energies[iq]
                    expected = np.linalg.eigvalsh(sc_block)
                    np.testing.assert_allclose(roots, expected, atol=2e-10, rtol=0)
                    vectors = np.stack([x for x, _ in xy[iq]]).T
                    np.testing.assert_allclose(a @ vectors, vectors * roots, atol=1e-11, rtol=0)
                    np.testing.assert_allclose(vectors.conj().T @ vectors, np.eye(len(roots)), atol=1e-12)
                    np.testing.assert_allclose(td.e_tot[iq], canon.e_tot + roots, atol=3e-9, rtol=0)
                    print(
                        f'{xc} ds={ds:+d} Q={q} n={len(roots)} '
                        f'max block spectrum error={max(abs(roots - expected)):.3e}',
                        flush=True,
                    )
                self.assertEqual(sorted(visited), list(range(len(sc_raw))))
                union = np.sort(np.concatenate(list(energies.values())))
                np.testing.assert_allclose(union, sc_physical, atol=3e-9, rtol=0)
                print(
                    f'{xc} ds={ds:+d} reconverged supercell max error={max(abs(union - sc_physical)):.3e}', flush=True
                )
        q = td.qpts[-1]
        selected, _ = td.kernel(q=q + [1, -2, 0], nstates=1)
        self.assertEqual(list(selected), [nk - 1])
        np.testing.assert_allclose(selected[nk - 1], energies[nk - 1][:1], atol=1e-12)

    def test_three_cell_pbe0(self):
        self.compare_supercell(3, 6, 'PBE0', np.zeros(3))

    def test_unequal_open_shells(self):
        self.compare_supercell(3, 2, 'PBE', [0.12, 0.06, -0.09])

    def test_screened_gdf(self):
        self.compare_supercell(2, 4, 'HSE06', np.zeros(3), gdf=True)

    def test_range_separated_roks(self):
        self.compare_supercell(2, 4, 'CAM-B3LYP', [0.12, 0.06, -0.09], average=False)

    def test_one_point_reduction(self):
        twist = [0.12, 0.06, -0.09]
        kmf = primitive(1, 2, 'TPSS', twist)
        _, aligned = explicit_cell(kmf, twist, True, False)
        for ds in (-1, 0, 1):
            td = kmf.NTTDA().set(deltaS=ds)
            energies, _ = td.kernel(nstates=100)
            single = aligned.NTTDA().set(deltaS=ds)
            a = single.get_ab()
            physical = physical_basis(single, len(a))
            expected = np.linalg.eigvalsh(physical.conj().T @ a @ physical)
            np.testing.assert_allclose(energies[0], expected, atol=1e-10, rtol=0)

    def test_mesh_and_domain(self):
        # A permuted shifted 2x2 mesh, with equivalent points in other zones.
        k = np.array([[0, 0.5, 0], [0.5, 0, 0], [0, 0, 0], [-0.5, 0.5, 0]]) + [0.23, 0.41, -0.16]
        mesh = _Mesh(k)
        for iq, q in enumerate(mesh.qpts):
            diff = k[mesh.plus[iq]] - k - q
            np.testing.assert_allclose(diff, np.rint(diff), atol=1e-12)
        for invalid in (k[:3], k[[0, 1, 1, 3]]):
            with self.assertRaisesRegex(ValueError, 'mesh'):
                _Mesh(invalid)
        for invalid in ([0.25, 0, 0], -1, 4):
            with self.assertRaisesRegex(ValueError, 'Q'):
                mesh.qindex(invalid)
        mf = primitive(2, 2, 'PBE', [0.12, 0.06, -0.09])
        td = mf.NTTDA()
        # Changing MO phases and choosing an equivalent index/coordinate keep
        # the physical roots. Exercise the regular PySCF .run(q=...) entry.
        e, _ = td.set(deltaS=-1).kernel(q=1, nstates=3)
        phased = mf.copy()
        phase = np.random.default_rng(19).uniform(-np.pi, np.pi, np.shape(mf.mo_occ))
        phased.mo_coeff = np.asarray(mf.mo_coeff) * np.exp(1j * phase[:, None, :])
        trial = phased.NTTDA().run(deltaS=-1, q=[-0.5, 0, 0], nstates=3)
        self.assertEqual(list(trial.e), [1])
        np.testing.assert_allclose(e[1], trial.e[1], atol=1e-12, rtol=0)
        td.deltaS = 2
        with self.assertRaisesRegex(ValueError, 'deltaS'):
            td.get_ab()
        with patch.object(mf, 'converged', False), self.assertRaisesRegex(RuntimeError, 'convergence'):
            mf.NTTDA()


if __name__ == '__main__':
    unittest.main()
