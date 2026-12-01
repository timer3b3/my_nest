"""Fixed-lattice nuclear derivatives of the periodic AOCSCF high-spin energy.

Orbitals are stationary for the average energy. One adjoint solve gives the
derivative of the reported energy through L = E_HS - z.T @ grad(E_avg).
AO densities use the orbital occupations at each k point. Brillouin-zone
averages enter the grid densities, traces and packed orbital gradients.
"""

import operator
from contextlib import nullcontext

import numpy as np
from pyscf import lib
from pyscf.lib import logger
from pyscf.pbc import df, tools
from pyscf.pbc.df import ft_ao
from pyscf.pbc.dft.gen_grid import UniformGrids
from pyscf.pbc.dft.numint import KNumInt
from pyscf.pbc.gto import pseudo
from pyscf.pbc.gto.ewald_methods import ewald_nuc_grad
from pyscf.pbc.lib.kpts_helper import is_zero
from scipy.sparse.linalg import LinearOperator, gmres

from nest.aocscf import pbc
from nest.nttda.nttda import _exchange_terms


def _grid_blocks(ni, cell, grids, kpts, deriv, max_memory):
    """Yield AO derivatives with an explicit k axis and the quadrature weights."""
    multi = isinstance(ni, KNumInt)
    points = {'kpts': kpts} if multi else {'kpt': kpts[0]}
    for ao, _, _, weight, _ in ni.block_loop(cell, grids, cell.nao_nr(), deriv=deriv, max_memory=max_memory, **points):
        ao = np.asarray(ao)
        yield (ao if multi else ao[None]), weight


def _eval_rho_kpts(ao_kpts: np.ndarray, dm_kpts: np.ndarray, xctype: str) -> np.ndarray:
    """Cell-averaged density, Cartesian gradient and kinetic energy density."""
    nk = len(dm_kpts)
    ngrids = ao_kpts.shape[2]
    ncomp = {'LDA': 1, 'GGA': 4, 'MGGA': 5}[xctype]
    rho = np.zeros((ncomp, ngrids), dtype=float)
    w_k = 1.0 / nk
    for k in range(nk):
        ao0 = ao_kpts[k, 0]  # (ng, nao)
        dm = dm_kpts[k]  # (nao, nao), Hermitian
        c0 = ao0 @ dm  # sum_mu phi_mu D_{mu,nu}
        rho[0] += w_k * np.einsum('gi,gi->g', c0, ao0.conj()).real
        if xctype in ('GGA', 'MGGA'):
            for a in range(3):
                rho[a + 1] += 2.0 * w_k * np.einsum('gi,gi->g', c0, ao_kpts[k, a + 1].conj()).real
        if xctype == 'MGGA':
            for a in range(3):
                ca = ao_kpts[k, a + 1]
                rho[4] += 0.5 * w_k * np.einsum('gi,gi->g', ca @ dm, ca.conj()).real
    return rho


def _accum_vxc_ip1_kpts(vmat: np.ndarray, ao_kpts: np.ndarray, wv: np.ndarray, xctype: str) -> None:
    """Accumulate the weighted XC potential differentiated on the bra AO."""
    nk = ao_kpts.shape[0]
    hess_idx = ((4, 5, 6), (5, 7, 8), (6, 8, 9))
    for k in range(nk):
        ao = ao_kpts[k]
        ao0 = ao[0]
        if xctype == 'LDA':
            aow = ao0 * wv[0, :, None]
            for a in range(3):
                vmat[a, k] -= ao[a + 1].conj().T @ aow
        else:
            # 1) -(d_a phi_mu^*) * (w0*phi_nu + sum_b w_b * d_b phi_nu)
            aow0 = ao0 * wv[0, :, None]
            for b in range(3):
                aow0 += ao[b + 1] * wv[b + 1, :, None]
            for a in range(3):
                vmat[a, k] -= ao[a + 1].conj().T @ aow0
                # 2) -(sum_b w_b * d_a d_b phi_mu^*) * phi_nu
                d2_w = (
                    ao[hess_idx[a][0]] * wv[1, :, None]
                    + ao[hess_idx[a][1]] * wv[2, :, None]
                    + ao[hess_idx[a][2]] * wv[3, :, None]
                )
                vmat[a, k] -= d2_w.conj().T @ ao0
            if xctype == 'MGGA':
                # 3) -0.5 * sum_b w4 * (d_a d_b phi_mu^*) * (d_b phi_nu)
                w_tau = 0.5 * wv[4, :, None]
                for a in range(3):
                    for b in range(3):
                        vmat[a, k] -= ao[hess_idx[a][b]].conj().T @ (ao[b + 1] * w_tau)


def _grad_local_ion_fft(cell, mesh, kpts, dm_eff_kpts, grids, ni, max_memory):
    """Differentiate the FFT ionic potential and its AO matrix elements."""
    nk = len(kpts)
    gv = cell.get_Gv(mesh)
    si = cell.get_SI(mesh=mesh)
    if cell._pseudo:
        vloc_g = pseudo.get_vlocG(cell, gv)  # (natm, ngrids)
    else:
        coul_g = tools.get_coulG(cell, mesh=mesh, Gv=gv)
        vloc_g = cell.atom_charges()[:, None] * coul_g[None, :]
    v_ion_g = -np.einsum('ag,ag->g', si, vloc_g)
    v_ion_r = tools.ifft(v_ion_g, mesh).real

    ngrids = len(v_ion_r)
    rho_eff_r = np.zeros(ngrids, dtype=float)
    nao = cell.nao_nr()
    dtype = np.result_type(dm_eff_kpts, complex if np.any(kpts) else float)
    v_loc_ip1 = np.zeros((3, nk, nao, nao), dtype=dtype)

    p1 = 0
    for ao_k, weight in _grid_blocks(ni, cell, grids, kpts, deriv=1, max_memory=max_memory):
        p0, p1 = p1, p1 + weight.size
        rho_eff_r[p0:p1] = _eval_rho_kpts(ao_k, dm_eff_kpts, 'LDA')[0]
        vr_blk = v_ion_r[p0:p1]
        for k in range(nk):
            aow = ao_k[k, 0] * vr_blk[:, None]
            for a in range(3):
                v_loc_ip1[a, k] -= ao_k[k, a + 1].conj().T @ aow

    #    sum_r rho_eff(r) * ifft(+1j * G_a * SI[A,G] * vloc[A,G])
    #  = (1 / ngrids) * Re sum_G fft(rho_eff)(G)^* * (1j * G_a * SI[A,G] * vloc[A,G])
    rho_eff_g = tools.fft(rho_eff_r, mesh)
    de = np.einsum('g,ga,Ag->Aa', rho_eff_g.conj(), 1j * gv, si * vloc_g, optimize=True).real / ngrids

    return de + _atom_traces(cell, v_loc_ip1, dm_eff_kpts)


def _grad_nonlocal_fft(cell, mesh, kpts, dm_eff_kpts):
    """Differentiate both finite-mesh projector phases in FFTDF.get_pp."""
    de = np.zeros((cell.natm, 3))
    if not any(channel[1] for pp in cell._pseudo.values() for channel in pp[5:]):
        return de
    if any(cell.atom_symbol(i) not in cell._pseudo for i in range(cell.natm)):
        raise NotImplementedError('Mixed all-electron and nonlocal GTH projectors')

    gv = cell.get_Gv(mesh)
    si = cell.get_SI(mesh=mesh)
    ao_grad = np.zeros((cell.nao_nr(), 3))
    for kpt, dm in zip(kpts, dm_eff_kpts):
        aog = ft_ao.ft_ao(cell, gv, kpt=kpt) / cell.vol
        hs, projs = pseudo.pp.get_gth_projG(cell, gv + kpt)
        for center, (h_atom, p_atom) in enumerate(zip(hs, projs)):
            for h, p in zip(h_atom, p_atom):
                if not h.size:
                    continue
                projector = np.asarray(p) * si[center].conj()
                hbd = (h @ (projector @ aog)) @ dm  # (m, radial, nao)
                for axis in range(3):
                    dcenter = (projector * (1j * gv[:, axis])) @ aog
                    de[center, axis] += 2 * np.vdot(dcenter, hbd).real
                    dao = (projector * (-1j * (gv[:, axis] + kpt[axis]))) @ aog
                    ao_grad[:, axis] += 2 * np.einsum('miu,miu->u', dao.conj(), hbd).real
    for atom, (start, stop) in enumerate(cell.aoslice_by_atom()[:, 2:]):
        de[atom] += ao_grad[start:stop].sum(axis=0)
    return de / len(kpts)


def _exchange_ip1(mf, rsh_df, dm_batch, kpts, omega, full_range_incore):
    """Match the grid or analytic-overlap exchange zero mode used by SCF."""
    analytic_zero = full_range_incore and omega is None and mf.exxdiv == 'ewald'
    exxdiv = None if analytic_zero else mf.exxdiv
    vk = rsh_df.get_k_e1(dm_batch, kpts, exxdiv=exxdiv)
    if analytic_zero:
        cell = mf.cell
        s = cell.pbc_intor('int1e_ovlp', hermi=1, kpts=kpts[0])
        sip = -cell.pbc_intor('int1e_ipovlp', comp=3, kpts=kpts[0])
        xi = tools.pbc.madelung(cell, kpts[0])
        vk[:, :, 0] += xi * np.einsum('xij,sjl,lm->xsim', sip, dm_batch[:, 0], s, optimize=True)
    return vk


def _atom_traces(cell, ip, dm):
    """Add the ket derivative and average the one-sided traces over k."""
    return np.asarray(
        [
            np.einsum('xkij,kji->x', ip[:, :, start:stop], dm[:, :, start:stop]).real
            for start, stop in cell.aoslice_by_atom()[:, 2:]
        ]
    ) * (2.0 / len(dm))


def _grad_jk(mf, kpts, dm_spin, dm_z, full_range_incore):
    cell, mydf = mf.cell, mf.with_df
    dm_total = dm_spin.sum(axis=0)
    j_total, j_z = mydf.get_j_e1(np.stack((dm_total, dm_z)), kpts).swapaxes(0, 1)
    grad = _atom_traces(cell, j_total, dm_total - dm_z) - _atom_traces(cell, j_z, dm_total)
    batch = np.stack((*dm_spin, dm_z))
    for weight, omega in _exchange_terms(mf):
        ctx = nullcontext(mydf) if omega is None else mydf.range_coulomb(omega)
        with ctx as rsh_df:
            ka, kb, kz = _exchange_ip1(mf, rsh_df, batch, kpts, omega, full_range_incore).swapaxes(0, 1)
        grad -= weight * (_atom_traces(cell, ka, dm_spin[0]) + _atom_traces(cell, kb, dm_spin[1]))
        grad += 0.5 * weight * (_atom_traces(cell, ka + kb, dm_z) + _atom_traces(cell, kz, dm_total))
    return grad


def _grad_xc(mf, kpts, dm_spin, dm_z, xctype, max_memory):
    ni, cell = mf._numint, mf.cell
    if xctype == 'HF':
        return np.zeros((cell.natm, 3))
    densities = (*dm_spin, dm_z)
    ip = np.zeros((3, 3, *dm_z.shape), dtype=np.result_type(dm_z, *dm_spin))
    deriv = 1 if xctype == 'LDA' else 2
    for ao, weight in _grid_blocks(ni, cell, mf.grids, kpts, deriv, max_memory):
        rho_a, rho_b, rho_z = (_eval_rho_kpts(ao, dm, xctype) for dm in densities)
        pol = ni.eval_xc_eff(mf.xc, (rho_a, rho_b), spin=1, deriv=1, xctype=xctype)[1]
        unpol, kernel = ni.eval_xc_eff(mf.xc, rho_a + rho_b, spin=0, deriv=2, xctype=xctype)[1:3]
        # Varying -v_unpol[rho_total] * rho_z shifts both polarized
        # potentials by -fxc_unpol * rho_z and couples -v_unpol to d(rho_z).
        response = np.einsum('xyg,yg->xg', kernel, rho_z)
        for mat, potential in zip(ip, (pol[0] - response, pol[1] - response, -unpol)):
            _accum_vxc_ip1_kpts(mat, ao, potential * weight, xctype)
    return sum(_atom_traces(cell, mat, dm) for mat, dm in zip(ip, densities))


def _adjoint(mat):
    return mat.conj().swapaxes(-1, -2)


def _real_gamma_orbitals(coeff, occ):
    """Choose a real gauge within each equal-occupation Gamma subspace."""
    if not np.iscomplexobj(coeff):
        return coeff
    result = np.empty(coeff.shape)
    for c, f, out in zip(coeff, occ, result):
        for n in np.unique(f):
            block = c[:, f == n]
            density = pbc._gamma_real_density(block @ block.conj().T, np.zeros(3))
            vals, vecs = np.linalg.eigh(density)
            size = block.shape[1]
            out[:, f == n] = vecs[:, -size:] * np.sqrt(vals[-size:])
    return result


class _OrbitalResponse:
    """Stationary average-energy Hessian in nonredundant real rotation coordinates."""

    def __init__(self, mf, kpts, coeff, occ, fock, spin_fock):
        self.coeff, self.occ, self.fock = coeff, occ, fock
        self.index = k, p, q = np.where(occ[:, None, :] > occ[:, :, None])
        self.complex = not is_zero(kpts)
        self.scale = 2.0 / len(kpts)
        self.gaps = occ[k, q] - occ[k, p]
        self.g_avg = self.pack(self.gaps * fock[self.index])
        spin_occ = np.stack((occ > 0, occ == 2)).astype(float)
        self.g_hs = self.pack(sum((n[k, q] - n[k, p]) * f[self.index] for n, f in zip(spin_occ, spin_fock)))
        self.w_hs = 0.5 * sum((n[:, :, None] + n[:, None, :]) * f for n, f in zip(spin_occ, spin_fock))
        self.multi = pbc._is_kmf(mf)
        self.vind = None
        if self.g_hs.size and np.any(occ == 1):
            self.vind = mf.gen_response(
                mo_coeff=coeff if self.multi else coeff[0],
                mo_occ=occ if self.multi else occ[0],
                hermi=1, with_j=True, with_nlc=False,
            )

    def pack(self, vals):
        parts = np.concatenate((vals.real, vals.imag)) if self.complex else vals.real
        return self.scale * parts

    def intermediates(self, vector):
        """Anti-Hermitian rotation, [rotation, f] in MO/AO bases, and its induced MO potential."""
        k, p, q = self.index
        vals = vector
        if self.complex:
            real, imag = np.split(vector, 2)
            vals = real + 1j * imag
        rotation = np.zeros_like(self.fock, dtype=vals.dtype)
        rotation[k, p, q], rotation[k, q, p] = vals, -vals.conj()
        dm_mo = rotation * (self.occ[:, None, :] - self.occ[:, :, None])
        dm_ao = self.coeff @ dm_mo @ _adjoint(self.coeff)
        probe = dm_ao if self.multi else dm_ao[0]
        response = self.vind(np.stack((0.5 * probe, 0.5 * probe)))[0]
        return rotation, dm_mo, dm_ao, _adjoint(self.coeff) @ response @ self.coeff

    def matvec(self, vector):
        rotation, _, _, potential = self.intermediates(vector)
        derivative = self.fock @ rotation - rotation @ self.fock + potential
        return self.pack(self.gaps * derivative[self.index])

    def relaxed_densities(self, tol, max_cycle):
        z = np.zeros_like(self.g_hs)
        w = self.w_hs
        dm_z = np.zeros_like(self.fock)
        if self.vind is not None and np.any(self.g_hs):
            k, p, q = self.index
            diag = self.scale * self.gaps * (self.fock[k, p, p] - self.fock[k, q, q]).real
            floor = max(1e-8, 1e-6 * max(abs(diag)))
            diag = np.copysign(np.maximum(abs(diag), floor), diag)
            if self.complex:
                diag = np.tile(diag, 2)
            shape = (len(z), len(z))
            op = LinearOperator(shape, matvec=self.matvec, dtype=float)
            pre = LinearOperator(shape, matvec=lambda x: x / diag, dtype=float)
            z, info = gmres(op, self.g_hs, M=pre, rtol=tol, atol=0, restart=40, maxiter=max_cycle)
            if info:
                raise RuntimeError(f'Periodic AOCSCF Z-vector GMRES failed (info={info})')
            _, dm_mo, dm_z, v = self.intermediates(z)
            # Symmetric overlap transport supplies two anticommutators to
            # the energy-weighted density: {f, Pi[D_z]} and {F_avg, [Z,f]}.
            w = w - 0.5 * ((self.occ[:, :, None] + self.occ[:, None, :]) * v + self.fock @ dm_mo + dm_mo @ self.fock)
        return z, dm_z, self.coeff @ w @ _adjoint(self.coeff)


class Gradients(lib.StreamObject):
    """Analytic derivatives of the relaxed high-spin e_tot in Ha/Bohr per input cell."""

    def __init__(self, mf):
        self.base = mf
        self.verbose, self.stdout, self.max_memory = mf.verbose, mf.stdout, mf.max_memory
        self.conv_tol, self.max_cycle = 1e-10, 80
        self.grid_response = False
        self.atmlst = self.de = self.z = self.g_avg_occ = self.g_hs = None

    def _validate(self):
        mf, cell = self.base, self.base.cell
        pbc._check_supported(mf)
        if not mf.converged or mf.mo_coeff is None or mf.mo_occ is None:
            raise RuntimeError('Periodic AOCSCF gradients require converged SCF orbitals')
        if self.grid_response or type(mf.with_df) is not df.FFTDF or not isinstance(mf.grids, UniformGrids):
            raise NotImplementedError('Periodic AOCSCF gradients require FFTDF and fixed UniformGrids')
        mesh = mf.with_df.mesh
        if not np.array_equal(mf.grids.mesh, mesh):
            raise ValueError('FFTDF and XC meshes must match')
        coords = cell.get_uniform_grids(mesh)
        for grids in (mf.grids, mf.with_df.grids):
            if not np.array_equal(coords, grids.coords) or not np.allclose(
                grids.weights, cell.vol / len(coords), atol=0, rtol=1e-14
            ):
                raise ValueError('Expected the regular FFT coordinates and weights')
        if cell._ecp or mf.rsjk or mf.do_disp() or mf.do_nlc() or mf.exxdiv not in (None, 'ewald'):
            raise NotImplementedError(
                'Gradients require Coulomb/GTH, standard FFT J/K, no dispersion or NLC, and exxdiv=None/ewald'
            )
        if any(name in mf.__dict__ for name in ('get_j', 'get_k', 'get_jk', 'get_hcore')):
            raise NotImplementedError('Custom J/K and core Hamiltonians require their own nuclear derivatives')

    def kernel(self, atmlst=None):
        """Return Cartesian derivatives in the requested atom order (Ha/Bohr)."""
        self._validate()
        mf, cell = self.base, self.base.cell
        multi = pbc._is_kmf(mf)
        incore = not multi and mf._eri is not None
        if not multi and not incore:
            # Use the converged SCF's FFT exchange in the Fock and Hessian;
            # allocating ERIs now would change its Ewald overlap convention.
            mf = lib.view(mf, type(mf))
            mf._is_mem_enough = lambda: False
        kpts = mf.kpts if multi else mf.kpt[None]
        c = np.asarray(mf.mo_coeff) if multi else mf.mo_coeff[None]
        occ = pbc._occupation_array(mf, mf.mo_occ).reshape(len(kpts), -1)
        if c.shape[-2] != c.shape[-1] or not np.allclose(
            _adjoint(c) @ mf.get_ovlp() @ c, np.eye(c.shape[-1]), atol=1e-7, rtol=0
        ):
            raise NotImplementedError('Periodic AOCSCF gradients require full-rank orthonormal orbitals')
        if is_zero(kpts):
            c = _real_gamma_orbitals(c, occ)
        atoms = self.atmlst if atmlst is None else atmlst
        atoms = list(range(cell.natm)) if atoms is None else [operator.index(a) for a in atoms]
        if any(a < 0 or a >= cell.natm for a in atoms):
            raise ValueError('Invalid atom index in atmlst')
        xctype = mf._numint._xc_type(mf.xc)
        if xctype not in ('HF', 'LDA', 'GGA', 'MGGA') or mf._numint.libxc.needs_laplacian(mf.xc):
            raise NotImplementedError(f'Unsupported periodic gradient functional {mf.xc}')
        dm_spin = np.stack([(c * n[:, None, :]) @ _adjoint(c) for n in (occ > 0, occ == 2)])
        dm = dm_spin if multi else dm_spin[:, 0]
        hcore = mf.get_hcore()
        fock = _adjoint(c) @ (hcore + mf.get_veff(dm=dm)[0]) @ c
        high_spin = pbc._high_spin_reference(mf)
        v_hs = np.asarray(high_spin.get_veff(cell, dm))
        if not multi:
            v_hs = v_hs[:, None]
        spin_fock = _adjoint(c) @ (hcore + v_hs) @ c
        response = _OrbitalResponse(mf, kpts, c, occ, fock, spin_fock)
        if np.max(abs(response.g_avg), initial=0) > 1e-6:
            logger.warn(mf, 'Average-occupation orbital gradient exceeds 1e-6; tighten SCF convergence')
        z, dm_z, weighted = response.relaxed_densities(self.conv_tol, self.max_cycle)
        dm_eff = dm_spin.sum(axis=0) - dm_z
        grad = ewald_nuc_grad(cell)
        for intor, density in [('int1e_ipkin', dm_eff), ('int1e_ipovlp', -weighted)]:
            ip = -np.asarray(cell.pbc_intor(intor, comp=3, kpts=kpts)).swapaxes(0, 1)
            grad += _atom_traces(cell, ip, density)
        mesh = mf.with_df.mesh
        grad += _grad_local_ion_fft(cell, mesh, kpts, dm_eff, mf.grids, mf._numint, self.max_memory)
        grad += _grad_nonlocal_fft(cell, mesh, kpts, dm_eff)
        grad += _grad_jk(mf, kpts, dm_spin, dm_z, incore)
        grad += _grad_xc(mf, kpts, dm_spin, dm_z, xctype, self.max_memory)
        self.g_avg_occ, self.g_hs, self.z = response.g_avg, response.g_hs, z
        self.de = grad[atoms]
        return self.de
