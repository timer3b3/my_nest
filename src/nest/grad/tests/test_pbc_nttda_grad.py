"""Finite differences of independently reconverged single-k excitation energies."""
import unittest

import numpy as np
from pyscf.pbc import dft, gto

from nest.grad.nttda import _aligned_amplitudes
from nest.nttda import PBCNTTDA


H4 = [('H', r) for r in [[.2, .3, .4], [1.6, .4, .3], [.6, 2., .5], [2.2, 2.4, .8]]]
CH2 = [('C', [1.9, 2., 2.1]), ('H', [3.8, 2.2, 1.9]), ('H', [1.3, 3.7, 2.3])]
TWIST = [.17, .23, .11]


def reference(geometry, xc, twist, average, charge=0):
    cell = gto.M(atom=geometry, a=8*np.eye(3), unit='Bohr', mesh=[17]*3, spin=2, charge=charge,
                 basis='gth-szv', pseudo='gth-pade', precision=1e-10, verbose=0)
    mf = dft.ROKS(cell, kpt=cell.get_abs_kpts(twist), xc=xc)
    if average:
        mf = mf.average_occ()
    mf.run(conv_tol=1e-13, conv_tol_grad=1e-10, max_cycle=150)
    if not mf.converged:
        raise AssertionError('Displaced periodic SCF failed to converge')
    return mf


def response(mf, sector, frozen=None):
    td = PBCNTTDA(mf, frozen=frozen)
    td.deltaS = sector
    td.conv_tol = 1e-10
    td.kernel(nstates=2)
    if not np.all(td.converged):
        raise AssertionError('Displaced NT-TDA failed to converge')
    return td


class SingleKGradients(unittest.TestCase):
    def check_displacements(self, geometry, xc, twist, average, sectors, steps, frozen=None, charge=0):
        # An asymmetric distortion excites the orbital response and moves GTH centers.
        direction = np.array([[.37, -.21, .45], [-.51, .33, .18], [.22, .47, -.39], [.13, -.62, .28], [.23, .48, -.15]])
        direction = direction[:len(geometry)]
        mf = reference(geometry, xc, twist, average, charge)
        center = [response(mf, ds, frozen) for ds in sectors]
        analytic = []
        for td in center:
            grad = td.nuc_grad_method()
            total = grad.kernel(state=1)
            analytic.append([np.sum(direction * v) for v in (grad.de_reference, grad.de_excitation, total)])
        for step in steps:
            displaced = []
            for sign in (-1, 1):
                geom = [(sym, xyz + sign*step*d) for (sym, xyz), d in zip(geometry, direction)]
                other = reference(geom, xc, twist, average, charge)
                energies = []
                overlap = gto.intor_cross('int1e_ovlp', mf.cell, other.cell, kpts=mf.kpt)
                for td in center:
                    shifted = response(other, td.deltaS, frozen)
                    aligned = _aligned_amplitudes(td, shifted, overlap)
                    self.assertGreater(abs(np.vdot(td.xy[0][0].ravel(), aligned[0])), .999)
                    # Check isolation and continuation of the lowest energy in this sector.
                    if len(td.e) > 1:
                        gap = min(np.diff(td.e)[0], np.diff(shifted.e)[0])
                        self.assertGreater(gap, 10 * abs(shifted.e[0] - td.e[0]))
                    energies.append([other.e_tot, shifted.e[0], other.e_tot + shifted.e[0]])
                displaced.append(np.asarray(energies))
            finite = (displaced[1] - displaced[0]) / (2*step)
            for ds, expected, actual in zip(sectors, finite, analytic):
                print(f'{xc} k={twist} DeltaS={ds:+d} h={step:g} '
                      f'analytic={np.array(actual)} FD={expected} maxerr={max(abs(expected-actual)):.2e}',
                      flush=True)
                np.testing.assert_allclose(actual, expected, rtol=0, atol=3e-6)

    def test_gamma_pbe(self):
        self.check_displacements(H4, 'PBE', [0.]*3, True, (-1, 0, 1), (4e-4, 2e-4))

    def test_complex_pbe0(self):
        self.check_displacements(H4, 'PBE0', TWIST, True, (-1, 0, 1), (2e-4,))

    def test_nonlocal_roks(self):
        self.check_displacements(CH2, 'PBE', TWIST, False, (1,), (2e-4,))

    def test_frozen_closed_shell(self):
        self.check_displacements(CH2, 'PBE', TWIST, False, (0,), (2e-4,), frozen=1)

    def test_hf_and_lda(self):
        for xc in ('HF', 'LDA,VWN'):
            with self.subTest(xc=xc):
                self.check_displacements(H4, xc, [0.]*3, True, (1,), (2e-4,))

    def test_charged_cell(self):
        self.check_displacements(H4 + [('H', [3.1, .7, 1.5])], 'PBE', TWIST,
                                 True, (1,), (2e-4,), charge=-1)

    def test_meta_gga(self):
        self.check_displacements(H4, 'TPSS', TWIST, True, (1,), (2e-4,))

    def test_all_cartesian_components(self):
        mf = reference(H4, 'PBE0', TWIST, True)
        td = response(mf, -1)
        grad = td.Gradients()
        atoms = [3, 0, 2, 1]
        analytic = grad.kernel(state=2, atmlst=atoms)
        finite = np.empty_like(analytic)
        step = 2e-4
        for row, atom in enumerate(atoms):
            for axis in range(3):
                energies = []
                for sign in (-1, 1):
                    geometry = H4.copy()
                    geometry[atom] = ('H', H4[atom][1] + sign*step*np.eye(3)[axis])
                    other = reference(geometry, 'PBE0', TWIST, True)
                    shifted = response(other, -1)
                    overlap = gto.intor_cross('int1e_ovlp', mf.cell, other.cell, kpts=mf.kpt)
                    aligned = _aligned_amplitudes(td, shifted, overlap)
                    self.assertGreater(abs(np.vdot(td.xy[1][0].ravel(), aligned[1])), .999)
                    energies.append(other.e_tot + shifted.e[1])
                finite[row, axis] = (energies[1] - energies[0]) / (2*step)
        print(f'PBE0 complex root 2, all 12 components: maxerr={abs(finite-analytic).max():.2e}', flush=True)
        np.testing.assert_allclose(analytic, finite, rtol=0, atol=3e-6)

    def test_boundaries(self):
        mf = reference(H4, 'PBE', [0.]*3, True)
        td = PBCNTTDA(mf)
        with self.assertRaisesRegex(ValueError, 'converged'):
            td.Gradients().kernel(state=1)
        from pyscf.pbc import df
        mf.with_df = df.GDF(mf.cell)
        with self.assertRaisesRegex(NotImplementedError, 'FFTDF'):
            td.Gradients().kernel(state=0)

    def test_screened_exchange(self):
        mf = reference(H4, 'HSE06', TWIST, True)
        td = response(mf, 0)
        grad = td.Gradients()
        if mf._numint.libxc.max_deriv_order(mf.xc) < 3:
            with self.assertRaisesRegex(NotImplementedError, 'third XC derivative'):
                grad.kernel(state=1)
        else:
            self.check_displacements(H4, 'HSE06', TWIST, True, (0,), (2e-4,))
        analytic = grad.kernel(state=0, atmlst=[2])[0, 0]
        step = 2e-4
        energies = []
        for sign in (-1, 1):
            geometry = H4.copy()
            geometry[2] = ('H', np.array(H4[2][1]) + [sign*step, 0., 0.])
            energies.append(reference(geometry, 'HSE06', TWIST, True).e_tot)
        fd = (energies[1] - energies[0]) / (2*step)
        print(f'HSE06 E_HS atom 2 x: analytic={analytic:.10f} FD={fd:.10f}', flush=True)
        self.assertAlmostEqual(analytic, fd, delta=3e-6)

    def test_long_range_exchange(self):
        self.check_displacements(H4, 'CAM-B3LYP', TWIST, True, (0,), (2e-4,))


if __name__ == '__main__':
    unittest.main()
