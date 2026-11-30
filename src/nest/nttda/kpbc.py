# Copyright 2026 The NEST Developers. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
"""Momentum-resolved NT-TDA for finite, full-mesh collinear KROKS crystals."""

from operator import index

import numpy as np
from scipy.linalg import block_diag, eigh, null_space
from pyscf import lib
from pyscf.dft.numint import BLKSIZE
from pyscf.pbc import dft

from nest.aocscf.pbc import _occupation_array
from nest.nttda.nttda import _exchange_terms
from nest.nttda.pbc import _check_periodic_settings
from nest.nttda.pbc_get_ab import _exchange_integrals, _pair_features


class _Mesh:
    """Transfers in reciprocal-lattice coordinates, including shifted k meshes."""

    def __init__(self, scaled):
        self.scaled = np.array(scaled, copy=True)
        self.qpts = scaled - scaled[0]
        self.qpts -= np.floor(self.qpts + 1e-9)
        delta = scaled[:, None] - scaled[None, :]
        nk = len(scaled)
        self.plus = np.empty((nk, nk), dtype=int)
        self.transfer = np.full((nk, nk), -1, dtype=int)
        for iq, q in enumerate(self.qpts):
            diff = delta - q
            matches = np.max(abs(diff - np.rint(diff)), axis=2) < 1e-8
            if not np.all(matches.sum(axis=0) == 1) or not np.all(matches.sum(axis=1) == 1):
                raise ValueError('NTTDA requires a complete equal-weight mesh closed under k + Q')
            self.plus[iq] = matches.argmax(axis=0)
            self.transfer[matches] = iq
        if np.any(self.transfer < 0):
            raise ValueError('Momentum transfers do not cover the input mesh')

    def qindex(self, q):
        if np.ndim(q) == 0:
            iq = index(q)
            if 0 <= iq < len(self.qpts):
                return iq
        elif np.shape(q) == (3,) and np.isrealobj(q):
            diff = self.qpts - q
            matches = np.flatnonzero(np.max(abs(diff - np.rint(diff)), axis=1) < 1e-8)
            if len(matches) == 1:
                return matches[0]
        raise ValueError('Q must be a mesh index or a commensurate fractional reciprocal vector')


def _exchange_quartets(mf, mesh, mo):
    """Yield the weighted BvK exchange (pr|sq) for each allowed quartet."""
    nk, _, n = mo.shape
    for scale, omega in _exchange_terms(mf):
        with _exchange_integrals(mf, omega) as integrals:
            for iq, targets in enumerate(mesh.plus):
                for kq, kp in enumerate(targets):
                    for ks, kr in enumerate(targets):
                        quartet = [kp, kr, ks, kq]
                        eri = integrals.ao2mo(tuple(mo[quartet]), mf.kpts[quartet], compact=False)
                        yield iq, kq, ks, (scale / nk) * eri.reshape((n,) * 4).transpose(0, 3, 1, 2)


def _spin_grid(mf, mo, pair_width):
    """Active Bloch functions and the BvK spin kernel evaluated on the full SCF density."""
    nk, _, n = mo.shape
    ni = mf._numint
    xctype = ni._xc_type(mf.xc)
    if xctype == 'HF':
        return
    nvar = {'LDA': 1, 'GGA': 4, 'MGGA': 5}[xctype]
    scratch = 80 * nvar * (pair_width + nk * mf.cell.nao) * BLKSIZE
    nblocks = max(1, int(mf.max_memory * 1e6 / scratch))
    for ao, _, mask, weights, _ in ni.block_loop(
        mf.cell, mf.grids, mf.cell.nao, deriv=int(xctype != 'LDA'), kpts=mf.kpts, blksize=min(nblocks, 32) * BLKSIZE
    ):
        rho = 0.5 * ni.eval_rho2(mf.cell, ao, mf.mo_coeff, mf.mo_occ, mask, xctype, with_lapl=False)
        f = ni.eval_xc_eff(mf.xc, (rho, rho), deriv=2, xctype=xctype, spin=1)[2]
        fspin = 0.5 / nk * weights * (f[0, :, 0] - f[0, :, 1] - f[1, :, 0] + f[1, :, 1])
        phi = [(a @ c).reshape(-1, len(weights), n) for a, c in zip(ao, mo)]
        yield xctype, phi, fspin


def _grid_kernel(pairs, fspin):
    pairs = pairs.reshape(*pairs.shape[:2], -1)
    width = pairs.shape[-1]
    weighted = np.einsum('xyg,ygb->xgb', fspin, pairs.conj(), optimize=True)
    return pairs.reshape(-1, width).T @ weighted.reshape(-1, width)


class _SpinKernel:
    """K[p,q,r,s] with k_p-k_q = k_r-k_s. Store only allowed quartets."""

    def __init__(self, mf, mesh, mo):
        nk, _, self.nmo = mo.shape
        self.mesh = mesh
        n = self.nmo
        width = nk * n**2
        if 16 * nk * width**2 > mf.max_memory * 1e6:
            raise MemoryError('Momentum-resolved four-orbital spin kernel exceeds max_memory')
        self.blocks = np.zeros((nk, width, width), dtype=np.complex128)
        blocks = self.blocks.reshape(nk, nk, n, n, nk, n, n)
        for iq, kq, ks, exchange in _exchange_quartets(mf, mesh, mo):
            blocks[iq, kq, :, :, ks] -= exchange
        for xctype, phi, fspin in _spin_grid(mf, mo, width):
            for iq, targets in enumerate(mesh.plus):
                pairs = np.stack([_pair_features(phi[kp], phi[kq], xctype) for kq, kp in enumerate(targets)], axis=2)
                self.blocks[iq] += _grid_kernel(pairs, fspin)

    def __call__(self, p, q, r, s):
        n = self.nmo
        transfer = self.mesh.transfer[p // n, q // n]
        other = self.mesh.transfer[r // n, s // n]
        # Within each transfer the ket k point selects an (nmo,nmo) pair block.
        row = (q // n) * n**2 + (p % n) * n + q % n
        col = (s // n) * n**2 + (r % n) * n + s % n
        return np.where(transfer == other, self.blocks[transfer, row, col], 0.0)


def _scalar_fock(ref, nobeta):
    dm = ref.make_rdm1()
    if nobeta:
        avg = np.asarray(dm).mean(axis=0)
        dm = np.stack([avg, avg])
    va, vb = ref.get_veff(dm=dm)
    return ref.get_hcore() + 0.5 * (va + vb)


def _reference(mf, mesh, occ, nobeta):
    ref = mf.copy()
    ref.exxdiv = None
    mo = np.asarray(ref.mo_coeff)
    kernel = _SpinKernel(ref, mesh, mo)
    fock = _scalar_fock(ref, nobeta)
    f0 = block_diag(*(c.conj().T @ f @ c for c, f in zip(mo, fock)))
    open_mo = np.flatnonzero(occ.ravel() == 1)
    n = mo.shape[-1]
    fz_blocks = []
    for k in range(len(mo)):
        ids = k * n + np.arange(n)
        fz_blocks.append(0.5 * kernel(ids[:, None, None], ids[None, :, None], open_mo, open_mo).sum(axis=-1))
    return f0, block_diag(*fz_blocks), kernel


def _basis(occ, mesh, iq, ds):
    """Each row is (hole, particle) with flattened k-major MO indices."""
    c, o, v = (np.flatnonzero(occ.ravel() == f) for f in (2, 1, 0))
    n = occ.shape[1]

    def pairs(holes, particles):
        h, p = np.where(mesh.transfer[particles[None, :] // n, holes[:, None] // n] == iq)
        return np.column_stack((holes[h], particles[p]))

    if ds == 1:
        return {'cv': pairs(c, v)}
    if ds == -1:
        return {'cv': pairs(c, v), 'co': pairs(c, o), 'ov': pairs(o, v), 'oo': pairs(o, o)}
    scalar = np.full((int(iq == 0), 2), -1, dtype=int)
    cv = pairs(c, v)
    return {'cv': cv, 'co': pairs(c, o), 'ov': pairs(o, v), 'cv0': cv, 'scalar': scalar}


def _assemble_block(ds, spin, basis, f0, fz, kernel):
    """Evaluate the spin-tensor elements directly for the pairs in one Q block."""
    fp, fm = f0 + fz, f0 - fz
    s = spin

    def elements(row, col):
        h, p = basis[row].T[:, :, None]
        j, b = basis[col].T[:, None, :]
        if col == 'scalar':
            # There is one scalar reference amplitude at zero momentum.
            scalar = {
                'cv': 2 * np.sqrt((s + 1) / (2 * s)) * fz[h, p],
                'co': -fm[h, p],
                'ov': fp[h, p],
                'cv0': -np.sqrt(2) * f0[h, p],
                'scalar': 0.0,
            }
            return np.broadcast_to(np.conj(scalar[row]), (len(basis[row]), len(basis[col])))
        same_h, same_p = (h == j), (p == b)
        direct = kernel(p, h, b, j)

        def permuted():
            return kernel(p, b, h, j)

        if row == col == 'cv':
            if ds == 1:
                return same_h * fp[p, b] - same_p * fm[j, h] + direct
            if ds == 0:
                return same_h * (f0[p, b] - fz[p, b] / s) - same_p * (f0[j, h] + fz[j, h] / s) + direct
            return same_h * (fm[p, b] - fz[p, b] / s) - same_p * (fp[j, h] + fz[j, h] / s) + direct
        if row == 'cv':
            if col == 'co':
                return (same_h * fm[p, b] + direct) * np.sqrt((2 * s + 1) / (2 * s) if ds == -1 else (s + 1) / (2 * s))
            if col == 'ov':
                return (direct - same_p * fp[j, h]) * np.sqrt((2 * s + 1) / (2 * s) if ds == -1 else (s + 1) / (2 * s))
        if row == col == 'co':
            if ds == -1:
                return (
                    same_h * fm[p, b]
                    - same_p * (fp[j, h] + 2 * fz[j, h] / (2 * s - 1))
                    + direct
                    + permuted() / (2 * s - 1)
                )
            return same_h * fm[p, b] - same_p * fm[j, h] + direct - permuted()
        if row == col == 'ov':
            if ds == -1:
                return (
                    same_h * (fm[p, b] - 2 * fz[p, b] / (2 * s - 1))
                    - same_p * fp[j, h]
                    + direct
                    + permuted() / (2 * s - 1)
                )
            return same_h * fp[p, b] - same_p * fp[j, h] + direct - permuted()
        if row == 'co' and col == 'ov':
            if ds == -1:
                return (2 * s * direct - permuted()) / (2 * s - 1)
            return permuted()
        if row == 'oo':
            if col == 'oo':
                return same_h * fm[p, b] - same_p * fp[j, h] + direct
            if col == 'cv':
                return (direct - (h == p) * fz[j, b] / s) * np.sqrt((2 * s + 1) / (2 * s - 1))
            if col == 'co':
                return (direct - same_p * fp[j, h]) * np.sqrt(2 * s / (2 * s - 1)) + (h == p) * fm[j, b] / np.sqrt(
                    2 * s * (2 * s - 1)
                )
            if col == 'ov':
                return (direct + same_h * fm[p, b]) * np.sqrt(2 * s / (2 * s - 1)) - (h == p) * fp[j, b] / np.sqrt(
                    2 * s * (2 * s - 1)
                )
        if row == 'cv0':
            if col == 'cv0':
                return same_h * f0[p, b] - same_p * f0[j, h] + direct - 2 * permuted()
            if col == 'cv':
                return (same_p * fz[j, h] - same_h * fz[p, b]) * np.sqrt((s + 1) / s)
            if col == 'co':
                return (same_h * fm[p, b] + direct - 2 * permuted()) / np.sqrt(2)
            if col == 'ov':
                return (same_p * fp[j, h] - direct + 2 * permuted()) / np.sqrt(2)
        raise ValueError(f'Unknown spin-tensor block {row}/{col}')

    # The orientation here matches the primitive spin-tensor equations.
    chunks = {}
    for i, row in enumerate(basis):
        for col in list(basis)[i:]:
            if col in ('oo', 'cv0') and row != col:
                chunks[col, row] = elements(col, row)
                chunks[row, col] = chunks[col, row].conj().T
            else:
                chunks[row, col] = elements(row, col)
                if row != col:
                    chunks[col, row] = chunks[row, col].conj().T
    return np.block([[chunks[row, col] for col in basis] for row in basis])


def _k_occupations(mf):
    if not isinstance(mf, dft.kroks.KROKS):
        raise TypeError('Multi-k periodic NTTDA requires a KROKS reference')
    _check_periodic_settings(mf)
    occ = _occupation_array(mf, mf.mo_occ)
    mo = np.asarray(mf.mo_coeff)
    if mo.ndim != 3 or mo.shape != (len(mf.kpts), mf.cell.nao, occ.shape[1]):
        raise ValueError('KROKS coefficient dimensions must match k points, AOs and occupations')
    if mo.dtype not in (np.float64, np.complex128):
        raise ValueError('Multi-k NTTDA requires double-precision orbitals')
    no = np.count_nonzero(occ == 1)
    if not no or no != mf.cell.spin:
        raise ValueError('Requires highest-weight BvK occupations with n_open == cell.spin > 0')
    return occ


def _solve_block(a, nstates, rotation=None):
    """Diagonalize on the physical subspace; return vectors in the original basis."""
    physical = None
    if rotation is not None:
        physical = null_space(rotation[None, :])
        a = physical.conj().T @ a @ physical
    count = min(nstates, len(a))
    e, x = eigh(a, subset_by_index=(0, count - 1)) if count else (np.empty(0), np.empty((0, 0)))
    if physical is not None:
        x = physical @ x
    return e, [(v, 0) for v in x.T]


class KPBCNTTDA(lib.StreamObject):
    """Dense Q-resolved NT-TDA for full equal-weight grids of restricted open-shell orbitals.

    qpts contains fractional reciprocal vectors. get_ab(q) is unprojected.
    kernel returns dictionaries of eigenvalues and (X, 0) indexed by Q index.
    X uses the normalized BvK basis returned by basis(q).
    """

    deltaS = -1
    nobeta = False
    nstates = 3
    q = None
    _keys = {'cell', 'deltaS', 'nobeta', 'nstates', 'q', 'e', 'xy', 'converged'}

    def __init__(self, mf):
        if not isinstance(mf, dft.kroks.KROKS):
            raise TypeError('Multi-k periodic NTTDA requires a KROKS reference')
        _check_periodic_settings(mf)
        self._scf = mf
        self.cell = mf.cell
        self.verbose, self.stdout = mf.verbose, mf.stdout
        self.e = self.xy = self.converged = None
        self._kmesh = _Mesh(self.cell.get_scaled_kpts(mf.kpts))

    @property
    def _mesh(self):
        scaled = self.cell.get_scaled_kpts(self._scf.kpts)
        if not np.array_equal(scaled, self._kmesh.scaled):
            self._kmesh = _Mesh(scaled)
        return self._kmesh

    @property
    def qpts(self):
        return self._mesh.qpts.copy()

    def _occupations(self):
        mf = self._scf
        occ = _k_occupations(mf)
        no = np.count_nonzero(occ == 1)
        if self.deltaS not in (-1, 0, 1):
            raise ValueError('deltaS must be -1, 0 or 1')
        if self.deltaS == -1 and no < 2:
            raise ValueError('deltaS=-1 requires BvK spin S >= 1')
        if self.deltaS == 1 and not (np.any(occ == 2) and np.any(occ == 0)):
            raise ValueError('No closed-to-virtual excitations for deltaS=1')
        return occ

    def basis(self, q=0):
        """Ordered sector -> (hole, particle) indices. Each MO index is k*nmo+band."""
        return _basis(self._occupations(), self._mesh, self._mesh.qindex(q), self.deltaS)

    def zeet_vector(self):
        """Normalized global lowering direction in the raw deltaS=-1, Q=0 basis."""
        if self.deltaS != -1:
            raise ValueError('The global lowering vector belongs to deltaS=-1')
        pairs = np.concatenate(list(self.basis(0).values()))
        q = (pairs[:, 0] == pairs[:, 1]).astype(float)
        return q / np.linalg.norm(q)

    def get_ab(self, q=0):
        """Raw matrix for a Q index/fractional vector, or all raw blocks for q=None."""
        occ = self._occupations()
        mesh = self._mesh
        qs = range(len(mesh.qpts)) if q is None else [mesh.qindex(q)]
        reference = _reference(self._scf, mesh, occ, self.nobeta)
        spin = 0.5 * np.count_nonzero(occ == 1)
        blocks = {iq: _assemble_block(self.deltaS, spin, _basis(occ, mesh, iq, self.deltaS), *reference) for iq in qs}
        return blocks if q is None else blocks[qs[0]]

    def kernel(self, q=None, nstates=None):
        """Solve selected Q blocks, removing only the Q=0 global rotation."""
        nstates = index(self.nstates if nstates is None else nstates)
        if nstates < 1:
            raise ValueError('nstates must be positive')
        if q is None:
            q = self.q
        if q is None:
            blocks = self.get_ab(None)
        else:
            iq = self._mesh.qindex(q)
            blocks = {iq: self.get_ab(iq)}
        energies, amplitudes = {}, {}
        for iq, a in blocks.items():
            rotation = self.zeet_vector() if self.deltaS == -1 and iq == 0 else None
            energies[iq], amplitudes[iq] = _solve_block(a, nstates, rotation)
        self.e, self.xy = energies, amplitudes
        self.converged = {iq: np.ones(len(e), dtype=bool) for iq, e in energies.items()}
        return self.e, self.xy

    @property
    def e_tot(self):
        """Total excited energy of the finite BvK crystal, in Hartree."""
        if self.e is None:
            return None
        ref_energy = len(self.qpts) * self._scf.e_tot
        return {iq: ref_energy + e for iq, e in self.e.items()}


dft.kroks.KROKS.NTTDA = lib.class_as_method(KPBCNTTDA)
