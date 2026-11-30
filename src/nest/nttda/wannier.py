# Copyright 2026 The NEST Developers. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
"""Single-center Wannier NT-TDA on a full k mesh (periodic guide §8.1)."""

from operator import index

import numpy as np
from pyscf import lib
from pyscf.pbc import dft

from nest.nttda.get_ab import _assemble_a
from nest.nttda.kpbc import (
    _Mesh,
    _exchange_quartets,
    _grid_kernel,
    _k_occupations,
    _scalar_fock,
    _solve_block,
    _spin_grid,
)
from nest.nttda.pbc_get_ab import _pair_features


def _wannier_frame(u, occ):
    """Check closure of the R=0 space and resolve its integer occupation sectors."""
    if u.ndim != 3 or u.shape[:2] != occ.shape or not 0 < u.shape[2] <= u.shape[1]:
        raise ValueError('Wannier coefficients must have shape (nk, nmo, nwann) with 0 < nwann <= nmo')
    if u.dtype.kind not in 'fciu' or not np.all(np.isfinite(u)):
        raise ValueError('Wannier coefficients must be finite numbers')
    gram = u.conj().transpose(0, 2, 1) @ u
    if not np.allclose(gram, np.eye(u.shape[2]), rtol=0, atol=1e-8):
        raise ValueError('Wannier columns must be orthonormal at every k point')
    occupied = occ[:, :, None] * u
    density = (u.conj().transpose(0, 2, 1) @ occupied).mean(axis=0)
    if np.max(np.linalg.norm(occupied - u @ density, axis=1)) > 1e-8:
        raise ValueError('The R=0 Wannier space must be closed under the occupation operator at every k')
    local = np.rint(density.diagonal().real).astype(int)
    if not np.allclose(density, np.diag(local), rtol=0, atol=1e-8):
        # The space is closed but its supplied axes mix occupations. Resolve it
        # by projecting these axes, fixing a reproducible frame within degenerate shells.
        frame, labels = [], []
        for occupation in (2, 1, 0):
            rows = u[0, occ[0] == occupation]
            projector = rows.conj().T @ rows
            rank = round(projector.trace().real)
            for _ in range(rank):
                diagonal = projector.diagonal().real
                pivot = np.flatnonzero(diagonal >= diagonal.max() - 1e-12)[0]
                axis = projector[:, pivot] / np.linalg.norm(projector[:, pivot])
                frame.append(axis)
                labels.append(occupation)
                projector = projector - np.outer(axis, axis.conj())
        u = u @ np.column_stack(frame)
        local = np.array(labels)
    if 1 not in local:
        raise ValueError('The selected center has no singly occupied Wannier orbital')
    return u, local


class WannierNTTDA(lib.StreamObject):
    """Three local spin channels of one defect in the R=0 Wannier subspace.

    u[k,n,a] maps orthonormal SCF Bloch bands to aligned Wannier columns.
    Columns may be rectangular and in any occupation order. The full SCF
    density enters the reference and XC kernel. Only the selected center's
    open shell enters the reconstructed spin splitting and coupling coefficients.
    """

    deltaS = -1
    nstates = 3
    nobeta = False
    _keys = {'cell', 'deltaS', 'nstates', 'nobeta', 'e', 'xy', 'converged', 'u'}

    def __init__(self, mf, u):
        self._scf = mf
        self.cell = mf.cell
        self.verbose, self.stdout = mf.verbose, mf.stdout
        self.u = np.array(u, copy=True)
        self.occupation_frame()
        _Mesh(self.cell.get_scaled_kpts(mf.kpts))
        self.e = self.xy = self.converged = None

    @classmethod
    def from_trials(cls, mf, trials, occupations):
        """Project localized AO trial columns separately into closed/open/virtual bands.

        trials has shape (nao, nwann) or (nk, nao, nwann) in PySCF's Bloch AO
        convention. At each k the polar factor of C_sector† S trials fixes
        the gauge. The projections must have full column rank in each sector.
        """
        occ = _k_occupations(mf)
        nk, nmo = occ.shape
        local = np.asarray(occupations)
        if local.ndim != 1 or not len(local) or not np.all(np.isin(local, (2, 1, 0))):
            raise ValueError('Trial occupations must be a nonempty vector of 2/1/0 values')
        trials = np.asarray(trials)
        shape = (nk, mf.cell.nao, len(local))
        if trials.shape == shape[1:]:
            trials = np.broadcast_to(trials, shape)
        if trials.shape != shape or trials.dtype.kind not in 'fciu' or not np.all(np.isfinite(trials)):
            raise ValueError('Expected finite AO trial coefficients of shape (nao, nwann) or (nk, nao, nwann)')
        u = np.zeros((nk, nmo, len(local)), dtype=complex)
        for k, (c, s, t) in enumerate(zip(mf.mo_coeff, mf.get_ovlp(), trials)):
            st = s @ t
            norms = np.einsum('ia,ia->a', t.conj(), st).real
            if np.any(norms <= 0):
                raise ValueError(f'Zero-norm AO trial at k index {k}')
            overlaps = c.conj().T @ (st / np.sqrt(norms))
            for occupation in np.unique(local):
                bands = np.flatnonzero(occ[k] == occupation)
                cols = np.flatnonzero(local == occupation)
                sub = np.ix_(bands, cols)
                left, singular, right = np.linalg.svd(overlaps[sub], full_matrices=False)
                if len(singular) < len(cols) or singular[-1] <= 1e-10 * max(1.0, singular[0]):
                    raise ValueError(f'Rank-deficient trial projection at k index {k}, occupation {occupation}')
                u[k][sub] = left @ right
        return cls(mf, u)

    def occupation_frame(self):
        """Return the occupation-adapted MO-to-Wannier coefficients and occupations.

        Preserve input order for already resolved orbitals. For mixed columns
        spanning a closed space, return closed/open/virtual columns in that order.
        """
        return _wannier_frame(self.u, _k_occupations(self._scf))

    @property
    def wannier_occ(self):
        return self.occupation_frame()[1]

    @property
    def local_spin(self):
        return np.count_nonzero(self.wannier_occ == 1) * 0.5

    def reference_matrices(self):
        """Return F0, reconstructed Fz and K[p,q,r,s] in the occupation_frame() order."""
        u, occ = self.occupation_frame()
        ref = self._scf.copy()
        ref.exxdiv = None
        mesh = _Mesh(ref.cell.get_scaled_kpts(ref.kpts))
        # Rotate all four legs before forming integrals; cost depends on the
        # active dimension rather than the number of bands in the full crystal.
        w = np.asarray(ref.mo_coeff) @ u
        nk, _, nw = w.shape
        f0 = (w.conj().transpose(0, 2, 1) @ _scalar_fock(ref, self.nobeta) @ w).mean(axis=0, dtype=complex)
        # The primitive kernels include 1/nk. The four R=0 Wannier legs
        # supply another 1/nk**2. Accumulate directly in the onsite tensor.
        if 16 * nw**4 > ref.max_memory * 1e6:
            raise MemoryError('Single-center four-orbital spin kernel exceeds max_memory')
        kernel = np.zeros((nw,) * 4, dtype=complex)
        for _, _, _, exchange in _exchange_quartets(ref, mesh, w):
            kernel -= exchange
        for xctype, phi, fspin in _spin_grid(ref, w, nw**2):
            for targets in mesh.plus:
                # Sum Bloch pairs coherently before the bra/ket contraction.
                pairs = sum(_pair_features(phi[kp], phi[kq], xctype) for kq, kp in enumerate(targets))
                kernel += _grid_kernel(pairs, fspin).reshape(kernel.shape)
        kernel /= nk**2
        o = np.flatnonzero(occ == 1)
        fz = 0.5 * kernel[:, :, o, o].sum(axis=-1)
        return f0, fz, kernel

    def _spaces(self):
        occ = self.wannier_occ
        c, o, v = (np.flatnonzero(occ == n) for n in (2, 1, 0))
        if self.deltaS not in (-1, 0, 1):
            raise ValueError('deltaS must be -1, 0 or 1')
        if self.deltaS == -1 and len(o) < 2:
            raise ValueError('deltaS=-1 requires local spin S >= 1')
        if self.deltaS == 1 and not (len(c) and len(v)):
            raise ValueError('No local closed-to-virtual excitations for deltaS=1')
        return c, o, v

    def zeet_vector(self):
        """Local normalized OO identity in the native spin-lowering amplitude layout."""
        if self.deltaS != -1:
            raise ValueError('The local lowering vector belongs to deltaS=-1')
        nc, no, nv = map(len, self._spaces())
        q = np.zeros((nc + no, no + nv))
        q[nc:, :no] = np.eye(no) / np.sqrt(no)
        return q.ravel()

    def get_ab(self):
        """Unprojected local matrix in the molecular NT-TDA amplitude ordering."""
        spaces = self._spaces()
        ids = np.concatenate(spaces)
        f0, fz, kernel = self.reference_matrices()
        pair = np.ix_(ids, ids)
        return _assemble_a(self.deltaS, *map(len, spaces), f0[pair], fz[pair], kernel[np.ix_(ids, ids, ids, ids)])

    def kernel(self, nstates=None):
        """Local excitation energies (Ha) and (flattened normalized X, 0) roots."""
        nstates = index(self.nstates if nstates is None else nstates)
        if nstates < 1:
            raise ValueError('nstates must be positive')
        a = self.get_ab()
        rotation = self.zeet_vector() if self.deltaS == -1 else None
        self.e, self.xy = _solve_block(a, nstates, rotation)
        self.converged = np.ones(len(self.e), dtype=bool)
        return self.e, self.xy


dft.kroks.KROKS.WannierNTTDA = lib.class_as_method(WannierNTTDA)
