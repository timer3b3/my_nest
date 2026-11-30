"""Finite Born–von Kármán algebra for the two multi-k derivations in the guide."""
import unittest

import numpy as np

from nest.nttda.get_ab import _assemble_a
from nest.nttda.tests.test_pbc_nttda import trace_mode


def transform_kernel(kernel, c):
    return np.einsum('pa,qb,rc,sd,pqrs->abcd', c.conj(), c, c, c.conj(), kernel, optimize=True)


class SpinNormalization(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Each cell has one closed, two open and one virtual orbital. A local
        # interaction and band-dependent nearest-neighbor hopping conserve spin.
        n = cls.n = 3
        rng = np.random.default_rng(91)
        l = rng.normal(size=(3, 4, 4))
        l += l.swapaxes(1, 2).copy()
        eri = np.einsum('Lpr,Lsq->pqrs', l, l)
        cls.local = -eri
        size = 4*n
        cls.site = np.zeros((size,)*4)
        cls.fock = np.diag(np.repeat([-2., -.3, .2, 3.], n))
        for r in range(n):
            orbitals = np.arange(4)*n + r
            cls.site[np.ix_(orbitals, orbitals, orbitals, orbitals)] = cls.local
            neighbor = np.arange(4)*n + (r+1) % n
            cls.fock[orbitals, neighbor] = cls.fock[neighbor, orbitals] = [.1, .2, -.3, .4]
        cls.c = np.kron(np.eye(4), np.fft.ifft(np.eye(n))*np.sqrt(n))
        cls.bloch = transform_kernel(cls.site, cls.c)

    def test_local_wannier_projection(self):
        n = self.n
        # Evaluate the three independent momentum sums from the reduced kernel.
        local = np.zeros_like(self.local, dtype=complex)
        blocks = self.bloch.reshape(4, n, 4, n, 4, n, 4, n)
        for k1, k2, k3 in np.ndindex(n, n, n):
            k4 = (k3 - k1 + k2) % n
            local += n * blocks[:, k1, :, k2, :, k3, :, k4] / n**3
        np.testing.assert_allclose(local, self.local, atol=1e-12)
        f0 = self.fock[::n, ::n]
        fz = .5*np.einsum('pquu->pq', local[:, :, 1:3, 1:3])
        a = _assemble_a(-1, 1, 2, 1, f0, fz, local)
        q = trace_mode(1, 2, 1)
        self.assertLess(np.linalg.norm(a @ q), 1e-11)

    def test_extended_momentum_blocks(self):
        n = self.n
        def assemble(f, k, spin_factor=1):
            fz = .5*np.einsum('pquu->pq', k[:, :, n:3*n, n:3*n])
            return _assemble_a(-1, n, 2*n, n, f, spin_factor*fz, k)
        f = self.c.conj().T @ self.fock @ self.c
        a = assemble(f, self.bloch)
        k = np.tile(np.arange(n), 3)
        momentum = ((k[None, :] - k[:, None]) % n).ravel()
        self.assertLess(np.max(abs(a[momentum[:, None] != momentum])), 1e-11)
        eigs = np.concatenate([np.linalg.eigvalsh(a[np.ix_(momentum == Q, momentum == Q)])
                               for Q in range(n)])
        np.testing.assert_allclose(np.sort(eigs), np.linalg.eigvalsh(assemble(self.fock, self.site)),
                                   atol=1e-11, rtol=0)
        q = trace_mode(n, 2*n, n)
        self.assertAlmostEqual(np.linalg.norm(q), 1.)
        self.assertFalse(np.any(q[momentum != 0]))
        self.assertLess(np.linalg.norm(a @ q), 1e-11)
        self.assertGreater(np.linalg.norm(assemble(f, self.bloch, 1/n) @ q), 1e-3)
        # A rotation modulated at Q=1 is not conserved in this hopping model.
        wave = q.reshape(3*n, 3, n)
        self.assertGreater(np.linalg.norm(a @ np.roll(wave, 1, axis=2).ravel()), 1e-3)


if __name__ == '__main__':
    unittest.main()
