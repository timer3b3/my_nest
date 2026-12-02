# Copyright 2026 The NEST Developers. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.
"""Dense fixed-lattice nuclear derivatives of single-k FFTDF NT-TDA energies."""

import operator

import numpy as np
from scipy.linalg import null_space
from pyscf.pbc import df, tools
from pyscf.pbc.df import ft_ao
from pyscf.pbc.dft.gen_grid import UniformGrids
from pyscf.pbc.dft.numint import eval_ao
from pyscf.pbc.gto import pseudo

from nest.aocscf.pbc import PBCAverageOccupationROKS
from nest.grad.pbc_ewald import ewald_nuc_grad
from nest.nttda.get_ab import _assemble_a
from nest.nttda.nttda import _exchange_terms
from nest.nttda.pbc import _check_reference


def _pairs(left, right, xctype):
    """Polarized bilinear form of the density, its gradient, and kinetic density."""
    bra = left.conj()[..., None]
    ket = right[:, :, None, :]
    values = bra * ket[0]
    values[1:] += bra[0] * ket[1:]
    if xctype == 'MGGA':
        values = np.concatenate((values, .5 * (bra[1:] * ket[1:]).sum(axis=0, keepdims=True)))
    return values


def _plus_adjoint(a):
    return a + a.conj().T


class _Derivatives:
    def __init__(self, td, excited):
        self.excited = excited
        self.td = td
        mf = self.mf = td._scf
        cell = self.cell = mf.cell
        if type(mf.with_df) is not df.FFTDF or not isinstance(mf.grids, UniformGrids):
            raise NotImplementedError('Single-k gradients require FFTDF and UniformGrids')
        self.mesh = mf.with_df.mesh
        if not np.array_equal(self.mesh, mf.grids.mesh):
            raise NotImplementedError('FFTDF and XC gradients require matching uniform meshes')
        if cell.dimension != 3 or cell._ecp or mf.exxdiv not in (None, 'ewald') or mf.disp:
            raise NotImplementedError('Gradients require 3D Coulomb/GTH cells without dispersion and exxdiv=None/ewald')
        self.c = mf.mo_coeff
        if self.c.shape[0] != self.c.shape[1]:
            raise NotImplementedError('Single-k gradients require a full-rank AO overlap')
        self.occ = mf.mo_occ
        self.spin = np.array([self.occ > 0, self.occ == 2], dtype=float)
        self.blocks = _check_reference(td, td.deltaS if excited else 0)
        self.order = np.concatenate(self.blocks)
        self.avg = isinstance(mf, PBCAverageOccupationROKS)
        # Rotations across a frozen/active boundary of equal occupation are
        # determined by canonicalization of the corresponding Roothaan block.
        active = td.get_frozen_mask()
        rotate = (self.occ[:, None] != self.occ) | (active[:, None] != active)
        self.rot = np.where(np.tril(rotate, -1))
        self.complex = np.iscomplexobj(self.c) or np.any(mf.kpt)
        self.xctype = mf._numint._xc_type(mf.xc)
        if excited and self.xctype != 'HF' and mf._numint.libxc.max_deriv_order(mf.xc) < 3:
            raise NotImplementedError(f'{mf.xc} excited-state gradients require an analytic third XC derivative (kxc)')
        coords = cell.get_uniform_grids(self.mesh)
        self.dv = cell.vol / len(coords)
        if (not np.array_equal(mf.grids.coords, coords)
                or not np.allclose(mf.grids.weights, self.dv, rtol=1e-14, atol=0)):
            raise NotImplementedError('Single-k gradients require the regular FFT quadrature coordinates and weights')
        self.ao = eval_ao(cell, coords, kpt=mf.kpt, deriv=1 if self.xctype in ('HF', 'LDA') else 2)
        self.phi = self.ao[:1 if self.xctype in ('HF', 'LDA') else 4] @ self.c
        self.b = _pairs(self.phi, self.phi, self.xctype)
        self.h = self.c.conj().T @ mf.get_hcore() @ self.c
        self.ip_overlap, self.ip_kin = [
            -cell.pbc_intor(name, comp=3, kpts=mf.kpt)
            for name in ('int1e_ipovlp', 'int1e_ipkin')]
        self.slices = [slice(i, j) for i, j in cell.aoslice_by_atom()[:, 2:]]
        self.gv = cell.get_Gv(self.mesh)
        si = cell.get_SI(mesh=self.mesh)
        coul = tools.get_coulG(cell, mesh=self.mesh)
        vloc = pseudo.get_vlocG(cell, self.gv) if cell._pseudo else cell.atom_charges()[:, None] * coul
        self.ion_g = -si * vloc
        self.ion_r = tools.ifft(self.ion_g.sum(axis=0), self.mesh).real
        self.projectors = self._nonlocal_projectors(si)
        self._coulomb_potentials(coul)
        if self.xctype != 'HF':
            self._xc_cache()

    def _nonlocal_projectors(self, si):
        cell, mf = self.cell, self.mf
        projectors = []
        if any(proj[1] for pp in cell._pseudo.values() for proj in pp[5:]):
            if any(cell.atom_symbol(i) not in cell._pseudo for i in range(cell.natm)):
                raise NotImplementedError('Mixed GTH and all-electron nonlocal gradients')
            self.aog = ft_ao.ft_ao(cell, self.gv, kpt=mf.kpt) / cell.vol
            hs, projs = pseudo.pp.get_gth_projG(cell, self.gv + mf.kpt)
            for atom, (h_atom, p_atom) in enumerate(zip(hs, projs)):
                for h, p in zip(h_atom, p_atom):
                    if h.size:
                        projector = np.asarray(p) * si[atom].conj()
                        projectors.append((atom, projector, h @ (projector @ self.aog)))
        return projectors

    def _coulomb_potentials(self, coul):
        cell, mf = self.cell, self.mf
        pair_g = tools.fft(self.b[0].reshape(len(coul), -1).T.copy(), self.mesh)

        def potential(kernel):
            v = tools.ifft(pair_g * kernel, self.mesh).T * self.dv
            return v if np.iscomplexobj(self.b) else v.real.copy()

        self.jpot = potential(coul)
        self.ewald = 0.
        terms = _exchange_terms(mf)
        self.kpot = None
        if terms:
            kernel = np.zeros_like(coul)
            incore = mf._eri is not None or cell.incore_anyway or mf._is_mem_enough()
            for weight, omega in terms:
                with cell.with_range_coulomb(omega or 0):
                    base = tools.get_coulG(cell, mesh=self.mesh)
                    kernel += weight * base
                    if mf.exxdiv == 'ewald' and (omega or not incore):
                        exx = tools.get_coulG(cell, exx='ewald', mf=mf.with_df, mesh=self.mesh)
                        self.ewald += weight * (exx[0] - base[0]) / cell.vol
            self.kpot = potential(kernel)
        self.metric = self.dv * self.b[0].sum(axis=0)

    def _xc_cache(self):
        """Store only the spin contractions used by F0, F_alpha/beta and K_ref."""
        def eval_xc(density, order):
            return self.mf._numint.eval_xc_eff(self.mf.xc, density, deriv=order,
                                               xctype=self.xctype, spin=1)

        def spin_kernel(t):
            return .5 * (t[0, :, 0] - t[0, :, 1] - t[1, :, 0] + t[1, :, 1])

        rho = np.einsum('xgpp,sp->sxg', self.b, self.spin).real
        cache = []
        for start in range(0, rho.shape[-1], 256):
            r = rho[..., start:start+256]
            avg = np.repeat(.5 * r.sum(axis=0, keepdims=True), 2, axis=0)
            _, v, f, k = eval_xc(avg, 3 if self.excited else 2)
            _, vh, fh = eval_xc(r, 2)[:3]
            parts = (v[0], f[0].mean(axis=1), vh, fh)
            if self.excited:
                parts += (spin_kernel(f), spin_kernel(k).mean(axis=2))
            cache.append(parts)
        joined = [np.concatenate(parts, axis=-1) for parts in zip(*cache)]
        self.va, self.fa, self.vh, self.fh = joined[:4]
        if self.excited:
            self.fr, self.kr = joined[4:]

    def nuclear_direction(self, atom, axis):
        """Overlap transport, explicit grid-orbital and core derivatives for one coordinate."""
        c, sl = self.c, self.slices[atom]
        def left_derivative(ip):
            return _plus_adjoint(c[sl].conj().T @ ip[axis, sl] @ c)
        u = -.5 * left_derivative(self.ip_overlap)
        # Spatial derivatives ordered as x,y,z and xx,xy,xz,yy,yz,zz.
        indices = ((1, 4, 5, 6), (2, 5, 7, 8), (3, 6, 8, 9))[axis][:len(self.phi)]
        dphi = -self.ao[list(indices), :, sl] @ c[sl]
        dv = tools.ifft(-1j * self.gv[:, axis] * self.ion_g[atom], self.mesh).real
        dh = left_derivative(self.ip_kin)
        dh = dh + (self.phi[0].conj().T * dv) @ self.phi[0]
        dh += _plus_adjoint((dphi[0].conj().T * self.ion_r) @ self.phi[0])
        for center, projector, hp in self.projectors:
            # Differentiate the Gaussian Fourier phase and the ionic structure factor.
            freq = -1j * (self.gv[:, axis] + self.mf.kpt[axis])
            dp = (projector * freq) @ self.aog[:, sl] @ c[sl]
            if center == atom:
                dp += ((projector * (1j * self.gv[:, axis])) @ self.aog) @ c
            partial = np.einsum('mip,miq->pq', dp.conj(), hp @ c)
            dh += _plus_adjoint(partial) if np.iscomplexobj(dh) else _plus_adjoint(partial).real
        return u, dphi, dh

    def xc_direction(self, db):
        b = self.b
        dr = np.einsum('xgpp,sp->sxg', db, self.spin).real
        dt = dr.sum(axis=0)
        def integrate(v, pair):
            return self.dv * np.einsum('...xg,xgpq->...pq', v, pair, optimize=True)
        dva = np.einsum('xyg,yg->xg', self.fa, dt, optimize=True)
        dvh = np.einsum('sxtyg,tyg->sxg', self.fh, dr, optimize=True)
        avg = integrate(self.va, db) + integrate(dva, b)
        hs = integrate(self.vh, db) + integrate(dvh, b)
        dexc = self.dv * np.sum(self.vh * dr)
        if not self.excited:
            return avg, hs, None, dexc
        dfr = np.einsum('xyzg,zg->xyg', self.kr, dt, optimize=True)

        def inner(left, f, right):
            n = self.occ.size**2
            r = right.conj().reshape(*right.shape[:2], n)
            weighted = np.einsum('xyg,ygn->xgn', f, r, optimize=True)
            return left.reshape(-1, n).T @ weighted.reshape(-1, n)
        kernel = _plus_adjoint(inner(db, self.fr, b)) + inner(b, dfr, b)
        return avg, hs, self.dv * kernel, dexc

    def direction(self, u, x, dphi=0., dh=0.):
        """Differentiate the SCF residual and both energies along the same tangent."""
        phi = self.phi
        dp = phi @ u + dphi
        db = _pairs(dp, phi, self.xctype) + _pairs(phi, dp, self.xctype)
        dh = dh + _plus_adjoint(self.h @ u)
        n = self.occ.size
        dpair = db[0].reshape(-1, n*n)
        def eri(pot):
            half = dpair.T @ pot
            return (half + half.T).reshape((n,) * 4)
        dj = np.einsum('pqrr,r->pq', eri(self.jpot), self.occ)
        dk = np.zeros((2, n, n), dtype=dh.dtype)
        kernel = np.zeros((n,)*4, dtype=dh.dtype)
        if self.kpot is not None:
            exchange = eri(self.kpot)
            dk = np.einsum('prrq,sr->spq', exchange, self.spin)
            kernel -= exchange.transpose(0, 3, 1, 2)
        va, vh, dexc = 0., np.zeros_like(dk), 0.
        if self.xctype != 'HF':
            va, vh, dkernel, dexc = self.xc_direction(db)
            if dkernel is not None:
                kernel += dkernel.reshape(kernel.shape)
        # The response uses exxdiv=None. Only the SCF residual and E_HS
        # below receive the derivative of the FFT exchange zero mode.
        df0 = dh + dj - dk.mean(axis=0) + (va if self.avg or self.td.nobeta else np.mean(vh, axis=0))
        if self.ewald:
            dm = db[0].sum(axis=0) * self.dv
            for s, occupations in enumerate(self.spin):
                dk[s] += self.ewald * _plus_adjoint((dm * occupations) @ self.metric)
        hs = dh + dj - dk + vh
        de_ref = np.dot((dh + .5*dj).diagonal(), self.occ)
        de_ref += dexc - .5 * np.einsum('spp,sp->', dk, self.spin)
        i, j = self.rot
        if self.avg:
            r = (dh + dj - dk.mean(axis=0) + va)[i, j]
        else:
            gap = self.occ[j] - self.occ[i]
            numerator = (hs[:, i, j] * (self.spin[:, j] - self.spin[:, i])).sum(axis=0)
            r = np.divide(numerator, gap, where=gap != 0, out=hs[:, i, j].mean(axis=0))
        residual = np.r_[r.real, r.imag] if self.complex else r.real
        domega = 0.
        if x is not None:
            o = self.blocks[1]
            fz = .5 * kernel[:, :, o, o].sum(axis=-1)
            idx = self.order
            da = _assemble_a(self.td.deltaS, *map(len, self.blocks), df0[np.ix_(idx, idx)],
                             fz[np.ix_(idx, idx)], kernel[np.ix_(idx, idx, idx, idx)])
            domega = np.vdot(x, da @ x).real
        return residual, np.array([de_ref.real, domega])


class Gradients:
    """Gradient of E_HS + omega in Ha/Bohr. State 0 selects E_HS alone."""

    def __init__(self, td):
        self.base = td
        self.de = self.de_reference = self.de_excitation = None

    def kernel(self, state=1, atmlst=None):
        """Return (len(atmlst), 3) Cartesian derivatives in the requested atom order.

        State indices start at one. After a successful call, de_reference and
        de_excitation contain the relaxed high-spin and excitation contributions.
        """
        td = self.base
        state = operator.index(state)
        x = None
        if state:
            if state < 0 or td.e is None or state > len(td.e) or not td.converged[state-1]:
                raise ValueError('Select a converged 1-based NT-TDA root or state=0')
            x = np.asarray(td.xy[state-1][0]).ravel()
        d = _Derivatives(td, excited=x is not None)
        if x is not None:
            a = td.get_ab()
            # Remove the redundant OO direction before testing physical root isolation.
            if td.deltaS == -1:
                nc, no, nv = map(len, d.blocks)
                q = np.zeros((nc + no, no + nv))
                q[nc:, :no] = np.eye(no) / np.sqrt(no)
                physical = null_space(q.reshape(1, -1))
                spectrum = np.linalg.eigvalsh(physical.conj().T @ a @ physical)
            else:
                spectrum = np.linalg.eigvalsh(a)
            tol = max(1e-8, td.conv_tol * 5)
            energy = td.e[state-1]
            if np.linalg.norm(a @ x - energy*x) > tol or np.count_nonzero(abs(spectrum-energy) < tol) != 1:
                raise ValueError('An isolated converged eigenstate is required for a single-root gradient')
        h, g = [], []
        for phase in ((1., 1j) if d.complex else (1.,)):
            for i, j in zip(*d.rot):
                u = np.zeros_like(d.h, dtype=complex if d.complex else float)
                u[i, j], u[j, i] = phase, -np.conj(phase)
                r, e = d.direction(u, x)
                h.append(r)
                g.append(e)
        # Each row of h contains the residual derivative for one rotation.
        if h and np.linalg.cond(h) > 1e12:
            raise ValueError('Singular orbital response in single-k gradient')
        z = np.linalg.solve(h, g) if h else np.zeros((0, 2))
        atoms = list(range(d.cell.natm)) if atmlst is None else [operator.index(i) for i in atmlst]
        if any(i < 0 or i >= d.cell.natm for i in atoms):
            raise ValueError('Invalid atom index in atmlst')
        result = np.zeros((len(atoms), 3, 2))
        for row, atom in enumerate(atoms):
            for axis in range(3):
                u, dp, dh = d.nuclear_direction(atom, axis)
                r, e = d.direction(u, x, dp, dh)
                result[row, axis] = e - r @ z
        self.de_reference = result[..., 0] + ewald_nuc_grad(d.cell)[atoms]
        self.de_excitation = result[..., 1]
        self.de = self.de_reference + self.de_excitation
        return self.de
