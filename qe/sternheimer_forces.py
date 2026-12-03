"""Matrix-free single-k AOC and NT-TDA forces using QE NCPP factors.

All intermediates use Bohr and Hartree. The reported forces use Ry/Bohr.
"""
from hse_derivatives import xc_root_derivatives

import argparse
import json
import logging
import os
import re
import subprocess
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy import fft
from scipy.sparse.linalg import LinearOperator, cg
from pyscf.dft import numint,libxc


class RootOverlap:
    def __init__(self):
        self.reference = None
        self.trial = None
        self.overlap = None

    def evaluate(self, factors, bands, blocks, scalar):
        c = factors.coeff[:,bands]
        self.trial = (factors.m,c,blocks,scalar)
        if self.reference is None:
            return
        mill,old,previous,amplitude = self.reference
        if not np.array_equal(mill,factors.m):
            raise ValueError('Root following requires a common plane-wave basis')
        overlap = old.conj().T@c
        score = np.conj(amplitude)*scalar
        for left,right in zip(previous,blocks):
            score += np.vdot(left,overlap@right@overlap.conj().T)
        self.overlap = float(abs(score))
        if self.overlap<.7:
            raise ValueError(f'Lost target root, overlap {self.overlap:.5f}')


class Factors:
    def __init__(self, file, budget):
        with file.open('rb') as stream:
            def read(dtype, *shape):
                return np.fromfile(stream,dtype,int(np.prod(shape))).reshape(shape,order='F')
            version,n,nb,ng,nat,nsp,nkb,*shape,gamma = read('=i4',11).tolist()
            if version not in (1,2):
                raise ValueError('Unexpected QE force factor format')
            if 16.*n*(2 if gamma else 1)*(nb+nkb)>budget*1e6:
                raise MemoryError('Saved orbitals and projectors exceed the memory budget')
            self.shape = tuple(shape)
            self.volume = read('=f8',1)[0]
            cell = read('=f8',3,3).T
            self.positions = read('=f8',3,nat).T
            self.types = read('=i4',nat)-1
            self.occ = read('=i4',nb)
            nh = read('=i4',nat)
            if nh.sum()!=nkb:
                raise ValueError('Inconsistent KB projector counts')
            mill = read('=i4',3,n).T
            kg = read('=f8',3,n).T
            mg = read('=i4',3,ng).T
            mp = np.any(mill!=0,axis=1) if gamma else np.zeros(n,bool)
            md = np.any(mg!=0,axis=1) if gamma else np.zeros(ng,bool)

            def expand(x, mask):
                return np.concatenate((x,x[mask].conj())) if gamma else x

            self.m = np.r_[mill,-mill[mp]] if gamma else mill
            self.kg = np.r_[kg,-kg[mp]] if gamma else kg
            self.mg = np.r_[mg,-mg[md]] if gamma else mg
            self.g = self.mg@(2*np.pi*np.linalg.inv(cell).T)
            self.eps = read('=f8',nb)/2
            self.coeff = expand(read('=c16',n,nb),mp)
            order = np.argsort(-self.occ,kind='stable')
            self.band_index = np.argsort(order)
            self.occ,self.eps,self.coeff = self.occ[order],self.eps[order],self.coeff[:,order]
            self.ewald = read('=f8',3,nat).T
            self.vloc, self.core = [], []
            for _ in range(nsp):
                self.vloc.append(expand(read('=f8',ng),md)/2)
                self.core.append(expand(read('=f8',ng),md))
            self.beta = np.empty((len(self.m),nkb),complex,order='F')
            self.projectors = []
            offset = 0
            for width in nh:
                sector = slice(offset,offset+width)
                self.beta[:,sector] = expand(read('=c16',n,width),mp)
                self.projectors.append((sector,read('=f8',width,width)/2))
                offset += width
            self.exchange = None
            if version==2 and read('=i4',1)[0]:
                self.exchange = expand(read('=f8',ng),md)/2
            if stream.read(1):
                raise ValueError('Trailing bytes in QE force factors')


class AOCResponse:
    def __init__(self, f, xc, batch, budget):
        self.f,self.batch,self.budget,self.xc = f,batch,budget,xc
        self.c = f.coeff[:,f.occ>0]
        self.c_adjoint = self.c.conj().T
        self.beta_adjoint = f.beta.conj().T
        self.occ = f.occ[f.occ>0]
        self.eps = f.eps[f.occ>0]
        if not np.array_equal(self.occ,np.sort(self.occ)[::-1]):
            raise ValueError('Expected contiguous closed and open shells')
        self.nc = int(sum(self.occ==2))
        self.m,self.mg = tuple(f.m.T),tuple(f.mg.T)
        if f.exchange is not None:
            self.exchange_kernel = np.zeros(f.shape)
            self.exchange_kernel[self.mg] = f.exchange
        size = int(np.prod(f.shape))
        # Budget includes the occupied grid cache, FFT batches, Krylov vectors,
        # projector storage and Cartesian XC fields, all of which coexist.
        need = 16*(size*(len(self.occ)+4*batch+34)+self.c.size*18+f.beta.size*2)
        if need>budget*1e6:
            raise MemoryError(f'Matrix-free AOC workspace estimate {need/1e6:.0f} MB')
        self.kinetic = .5*np.sum(f.kg**2,axis=1)
        g2 = np.sum(f.g**2,axis=1)
        self.hartree = np.divide(4*np.pi,g2,out=np.zeros_like(g2),where=g2>0)
        ion = np.zeros(len(g2),complex)
        core = np.zeros_like(ion)
        for atom,t in enumerate(f.types):
            phase = np.exp(-1j*(f.g@f.positions[atom]))
            ion += f.vloc[t]*phase
            core += f.core[t]*phase
        self.real_c = np.empty((*f.shape,len(self.occ)),complex)
        spin = np.zeros((2,*f.shape))
        for group in self.groups():
            phi = self.inverse(self.c[:,group])
            self.real_c[...,group] = phi
            dens = abs(phi)**2
            spin[0] += np.sum(dens,axis=-1)
            spin[1] += dens@(self.occ[group]==2)
        self.rho = spin.sum(axis=0)
        self.core_present = bool(np.any(core))
        core_r = self.field(core)
        self.core_r = core_r
        densities = np.array([self.features(r+.5*core_r) for r in spin])
        avg = np.repeat(densities.mean(axis=0,keepdims=True),2,axis=0)
        ni = numint.NumInt()
        potentials = np.zeros_like(densities)
        va = np.zeros_like(densities[0])
        fc = np.empty((4,4,size))
        # Libxc uses Cartesian gradients. All quadrature fields here are real.
        for i in range(0,size,8192):
            sl = slice(i,min(i+8192,size))
            p = densities[:,:,sl]
            _,v,fx,_ = ni.eval_xc_eff(xc,avg[:,:,sl],deriv=2,spin=1)
            potentials[:,:,sl] = ni.eval_xc_eff(xc,p,deriv=1,spin=1)[1]
            va[:,sl] = v[0]
            fc[:,:,sl] = fx[0].mean(axis=1)
        self.fc = fc
        self.polarized = [self.variation(p) for p in potentials]
        self.average = self.variation(va)
        self.hlocal = self.field(ion + self.hartree*self.spectrum(self.rho)) + self.average

    def groups(self, size=None):
        if size is None: size=len(self.occ)
        for begin in range(0,size,self.batch):
            yield slice(begin,min(begin+self.batch,size))

    def spectrum(self, field):
        return fft.fftn(field,norm='forward')[self.mg]

    def field(self, spectrum):
        packed = np.zeros(self.f.shape,complex)
        packed[self.mg] = spectrum
        return fft.ifftn(packed,norm='forward').real

    def features(self, rho):
        spectrum = self.spectrum(rho)
        return np.array([rho.ravel(),*[self.field(1j*g*spectrum).ravel() for g in self.f.g.T]])

    def variation(self, derivatives):
        divergence = sum(1j*g*self.spectrum(p.reshape(self.f.shape)) for g,p in zip(self.f.g.T,derivatives[1:]))
        return derivatives[0].reshape(self.f.shape)-self.field(divergence)

    def inverse(self, x):
        buf = np.zeros((*self.f.shape,x.shape[1]),complex)
        buf[self.m] = x
        return fft.ifftn(buf,axes=(0,1,2),norm='forward')/np.sqrt(self.f.volume)

    def forward(self, x):
        return fft.fftn(x,axes=(0,1,2),norm='forward')[self.m]*np.sqrt(self.f.volume)

    def multiply(self, potential):
        out = np.empty_like(self.c)
        for group in self.groups():
            out[:,group] = self.forward(potential[...,None]*self.real_c[...,group])
        return out

    def convolution(self, fields):
        spectrum = fft.fftn(fields,axes=(0,1,2),norm='forward')
        spectrum *= self.exchange_kernel[...,None]
        return fft.ifftn(spectrum,axes=(0,1,2),norm='forward',overwrite_x=True)

    def exchange_action(self, left_r, right_r, x, weights):
        # Apply -sum_i w_i |L_i> v(<R_i|x>) with the same zero mode as QE.
        result = np.empty_like(x)
        ids = np.flatnonzero(weights)
        for batch in self.groups(x.shape[1]):
            x_r = self.inverse(x[:,batch])
            y = np.zeros_like(x_r)
            for i in ids:
                potential = self.convolution(right_r[...,i,None].conj()*x_r)
                y -= weights[i]*left_r[...,i,None]*potential
            result[:,batch] = self.forward(y)
        return result

    def grids(self, coeff):
        fields = np.empty((*self.f.shape,coeff.shape[1]),complex)
        for group in self.groups(coeff.shape[1]):
            fields[...,group] = self.inverse(coeff[:,group])
        return fields

    def hamiltonian(self, x):
        f = self.f
        out = self.kinetic[:,None]*x
        if f.beta.shape[1]:
            overlaps = self.beta_adjoint@x
            for sl,d in f.projectors:
                overlaps[sl] = d@overlaps[sl]
            out += f.beta@overlaps
        for group in self.groups(x.shape[1]):
            out[:,group] += self.forward(self.hlocal[...,None]*self.inverse(x[:,group]))
        if f.exchange is not None:
            out += self.exchange_action(self.real_c,self.real_c,x,self.occ*.5)
        return out

    def project(self, x, weight=1.):
        # Closed-to-open rotations occur exactly once. sqrt(2) weights an
        # occupied/empty rotation involving a doubly occupied orbital.
        s = self.c_adjoint@x
        out = x-self.c@s
        out[:,:self.nc] *= weight
        out[:,:self.nc] += self.c[:,self.nc:]@s[self.nc:,:self.nc]
        return out

    def density_response(self, weighted):
        out = np.zeros(self.f.shape)
        for group in self.groups():
            out += 2*np.einsum('...i,...i->...',self.real_c[...,group].conj(),self.inverse(weighted[:,group])).real
        return out

    def xc_response(self, rho):
        return self.variation(np.einsum('xyg,yg->xg',self.fc,self.features(rho),optimize=True))

    def root_terms(self, data, tol, maxiter, exe):
        """Differentiate the native spin root at fixed orbitals and density."""
        indices,wf,wk,energy = data
        f = self.f
        coeff = f.coeff[:,indices]
        na = len(indices)
        ngrid = int(np.prod(f.shape))
        need = 16*ngrid*(10*na+len(self.occ)+60)
        if need>self.budget*1e6:
            raise MemoryError(f'Root derivative FFT workspace estimate {need/1e6:.0f} MB')
        weight = wk.reshape(na**2,na**2)
        weight = .5*(weight+weight.conj().T)
        dm = .5*(wf.T+wf.conj())
        orbitals = np.empty((4,ngrid,na),complex)
        grad = np.empty_like(orbitals)
        for group in self.groups(na):
            orbitals[0,:,group] = self.inverse(coeff[:,group]).reshape(ngrid,-1)
            for axis in range(3):
                orbitals[axis+1,:,group] = self.inverse(1j*f.kg[:,axis,None]*coeff[:,group]).reshape(ngrid,-1)
        field = np.empty((4,ngrid))
        ni = numint.NumInt()
        rho = self.features(self.rho+self.core_r)/2
        for start in range(0,ngrid,128):
            region = slice(start,min(start+128,ngrid))
            phi = orbitals[:,region]
            avg = np.stack([rho[:,region],rho[:,region]])
            _,_,fx,third = xc_root_derivatives(ni,self.xc,avg,exe)
            fs = .5*(fx[0,:,0]-fx[0,:,1]-fx[1,:,0]+fx[1,:,1])
            pairs = phi.conj()[:,:,:,None]*phi[0,:,None,:]
            pairs[1:] += phi[0].conj()[None,:,:,None]*phi[1:,:,None,:]
            pairs = pairs.reshape(4,-1,na**2)
            dual = pairs.conj()@weight.T
            contraction = np.einsum('xgp,ygp->xyg',pairs,dual,optimize=True).real
            field[:,region] = np.einsum('xyg,xyzg->zg',contraction,third,optimize=True)
            contracted = np.einsum('xyg,ygp->xgp',fs,dual,optimize=True).reshape(4,-1,na,na)
            hermitian = contracted+contracted.swapaxes(-2,-1).conj()
            grad[:,region] = np.einsum('xgpq,gq->xgp',hermitian,phi[0],optimize=True)
            grad[0,region] += np.einsum('xgpq,xgq->gp',hermitian[1:],phi[1:],optimize=True)
        local = self.variation(field)
        full = f.coeff
        source = np.zeros_like(full)
        for group in self.groups(na):
            grid = grad[:,:,group].reshape((4,*f.shape,-1))
            g = self.forward(grid[0])
            for axis in range(3):
                g -= 1j*f.kg[:,axis,None]*self.forward(grid[axis+1])
            source[:,indices[group]] = g
            del grid
        del grad
        if f.exchange is not None:
            # Exchange permutes the middle indices of the pair metric. Its
            # nuclear dependence at fixed lattice enters through the orbitals.
            we = -wk.transpose(0,2,1,3).reshape(na**2,na**2)
            we = .5*(we+we.conj().T)
            phi = orbitals[0]
            pair_weight = we.reshape(na,na,na,na)
            exchange_grid = np.zeros_like(phi)
            for r in range(na):
                for part in self.groups(na):
                    weights = pair_weight[:,:,r,part]
                    if not np.any(weights):
                        continue
                    pair = phi[:,r,None]*phi[:,part].conj()
                    conv = self.convolution(pair.reshape((*f.shape,-1))).reshape(ngrid,-1)
                    # One FFT per pair block. Tile the remaining real-space
                    # contraction to avoid an ngrid x na x na temporary.
                    for start in range(0,ngrid,2048):
                        region = slice(start,min(start+2048,ngrid))
                        for group in self.groups(na):
                            u = np.einsum('gi,pqi->gpq',conv[region],weights[group],optimize=True)
                            u += np.einsum('gi,qpi->gpq',conv[region].conj(),weights[:,group].conj(),optimize=True)
                            exchange_grid[region,group] += np.einsum('gpq,gq->gp',u,phi[region],optimize=True)
                    del pair, conv
            for group in self.groups(na):
                source[:,indices[group]] += self.forward(exchange_grid[:,group].reshape((*f.shape,-1)))
            del exchange_grid, phi
        del orbitals
        source[:,indices] += (coeff*f.eps[indices])@dm
        # Equal-occupation rotations do not change the SCF density. Their
        # orbital response still contributes when a finite active window ends.
        full_adjoint = full.conj().T
        amplitudes = full_adjoint@source
        delta = f.eps[:,None]-f.eps
        allowed = (f.occ[:,None]==f.occ) & (abs(delta)>1e-8)
        amplitudes = np.divide(amplitudes,delta,out=np.zeros_like(amplitudes),where=allowed)
        equal = full@amplitudes
        for i in indices[f.occ[indices]==0]:
            g = source[:,i]
            b = g-full@(full_adjoint@g)
            if np.linalg.norm(b)<1e-13:
                continue
            def complement(y):
                return y-full@(full_adjoint@y)
            def action(v):
                x = complement(v.view(complex))
                y = self.hamiltonian(x[:,None])[:,0]-f.eps[i]*x
                return np.ascontiguousarray(complement(y)).view(float)
            def precondition(v):
                x = v.view(complex)/np.maximum(.25,self.kinetic-f.eps[i])
                return np.ascontiguousarray(complement(x)).view(float)
            dimension = 2*len(g)
            op = LinearOperator((dimension,dimension),matvec=action,dtype=float)
            pre = LinearOperator((dimension,dimension),matvec=precondition,dtype=float)
            result,info = cg(op,np.ascontiguousarray(b).view(float),M=pre,rtol=tol,atol=1e-14,maxiter=maxiter)
            if info:
                raise ValueError(f'Unconverged virtual Sternheimer equation for band {i+1}: {info}')
            equal[:,i] += complement(result.view(complex))
        # Store half of a Hermitian relaxed density as dyads L R† + R L†.
        extra = [(coeff@dm*.5,coeff),(-equal[:,indices],coeff)]
        density = np.zeros(f.shape)
        for left,right in extra:
            for group in self.groups(na):
                density += 2*np.sum((self.inverse(left[:,group])*self.inverse(right[:,group]).conj()).real,axis=-1)
        xc = self.xc_response(density)
        potential = local+xc+self.field(self.hartree*self.spectrum(density))
        source[:,:len(self.occ)] += self.multiply(potential)*self.occ
        if f.exchange is not None:
            for left,right in extra:
                l,r = self.grids(left),self.grids(right)
                weights = np.full(left.shape[1],.5)
                source[:,:len(self.occ)] += self.occ*(self.exchange_action(l,r,self.c,weights)+
                                                       self.exchange_action(r,l,self.c,weights))

        return source, extra, density,local+xc

    def solve(self, tol, maxiter, root=None):
        nc,c = self.nc,self.c
        up,down = self.polarized
        source = self.multiply(up-self.average)
        closed = self.multiply(down-self.average)
        source[:,:nc] += closed[:,:nc]
        del closed
        if self.f.exchange is not None:
            spin_difference = 1.-self.occ*.5
            # On a closed column the alpha and beta corrections cancel exactly.
            source[:,nc:] += self.exchange_action(self.real_c,self.real_c,c[:,nc:],spin_difference)
        if root is not None:
            source += root[:,:len(self.occ)]
            cv = self.f.coeff[:,len(self.occ):]
            source -= cv@(root[:,len(self.occ):].conj().T@c)
        s = self.c_adjoint@source
        rhs = source-c@s
        rhs[:,:nc] /= np.sqrt(2)
        rhs[:,:nc] += c[:,nc:]@(s[nc:,:nc]-s[:nc,nc:].conj().T)
        diag = np.maximum(.25,self.kinetic[:,None]-self.eps)
        shape = c.shape

        def packed(x):
            return np.ascontiguousarray(x).view(float).ravel()

        def action(v):
            x = self.project(v.view(complex).reshape(shape))
            # x is projected. Only the closed-to-open components need the
            # unit weight when scaling the closed-to-empty components.
            weighted = x.copy()
            weighted[:,:nc] *= np.sqrt(2)
            weighted[:,:nc] += (1-np.sqrt(2))*c[:,nc:]@(self.c_adjoint[nc:]@x[:,:nc])
            drho = self.density_response(weighted)
            potential = self.field(self.hartree*self.spectrum(drho))+self.xc_response(drho)
            result = self.project(self.hamiltonian(x)-x*self.eps)
            result += self.project(self.multiply(potential),np.sqrt(2))
            if self.f.exchange is not None:
                z = self.grids(weighted)
                w = np.full(len(self.occ),.5)
                ex = self.exchange_action(z,self.real_c,self.c,w)+self.exchange_action(self.real_c,z,self.c,w)
                result += self.project(ex,np.sqrt(2))
            return packed(result)

        def precondition(v):
            return packed(self.project(v.view(complex).reshape(shape)/diag))

        dim = 2*c.size
        op = LinearOperator((dim,dim),matvec=action,dtype=float)
        pre = LinearOperator((dim,dim),matvec=precondition,dtype=float)
        calls = 0
        def count(_):
            nonlocal calls
            calls += 1
            if calls % 10 == 0:
                logging.getLogger(__name__).info("AOC adjoint iteration %d",calls)
        b = packed(rhs)
        solution,info = cg(op,b,M=pre,rtol=tol,atol=1e-14,maxiter=maxiter,callback=count)
        residual = np.linalg.norm(op@solution-b)
        if info or residual>max(tol*np.linalg.norm(b)*1.01,2e-14):
            raise ValueError(f'Unconverged Sternheimer solve, info={info}, residual={residual:g}')
        weighted = self.project(solution.view(complex).reshape(shape),np.sqrt(2))
        return weighted,calls,residual

    def forces(self, weighted, extra=(), extra_density=0., core_extra=0.):
        f,c = self.f,self.c
        drho = self.density_response(weighted)
        relaxed = self.spectrum(self.rho+extra_density-drho).conj()
        core_field = None
        if self.core_present:
            core_field = self.spectrum(.5*(self.polarized[0]+self.polarized[1])+core_extra-self.xc_response(drho)).conj()
        forces = f.ewald.copy()
        proj = self.beta_adjoint@c
        zproj = self.beta_adjoint@weighted
        for axis in range(3):
            dp = self.beta_adjoint@(1j*f.kg[:,axis,None]*c)
            dz = self.beta_adjoint@(1j*f.kg[:,axis,None]*weighted)
            for atom,(sl,d) in enumerate(f.projectors):
                t = f.types[atom]
                phase = -1j*f.g[:,axis]*np.exp(-1j*(f.g@f.positions[atom]))
                local = np.dot(relaxed,phase*f.vloc[t])
                if core_field is not None:
                    local += np.dot(core_field,phase*f.core[t])
                p = proj[sl]
                nonlocal_part = np.sum((dp[sl].conj()*self.occ-dz[sl].conj())*(d@p))
                nonlocal_part -= np.vdot(zproj[sl],d@dp[sl])
                forces[atom,axis] -= 2*(f.volume*local.real+2*nonlocal_part.real)
        for left,right in extra:
            bl,br = self.beta_adjoint@left,self.beta_adjoint@right
            for axis in range(3):
                dl = self.beta_adjoint@(1j*f.kg[:,axis,None]*left)
                dr = self.beta_adjoint@(1j*f.kg[:,axis,None]*right)
                for atom,(sl,d) in enumerate(f.projectors):
                    forces[atom,axis] -= 4*(np.vdot(dl[sl],d@br[sl])+np.vdot(bl[sl],d@dr[sl])).real
        return forces


def calculate(save, exe, memory, batch, tol, maxiter, state=0, ds=0, nc=None, nv=None, follower=None, response_ranks=1):
    if response_ranks < 1:
        raise ValueError('The native response requires at least one MPI rank')
    xml = ET.parse(save/'data-file-schema.xml').find('output')
    xc = xml.findtext('dft/functional').strip().upper()
    xc = {'XC-000I-000I-101L-130L-000I-000I':'PBE','XC-000I-000I-000I-406L-000I-000I':'PBE0',
          'XC-000I-000I-000I-428L-000I-000I':'HSE06','XC-000I-000I-000I-433L-000I-000I':'CAM-B3LYP'}.get(xc,xc)
    if xc not in ('PBE','PBE0','HSE06','CAM-B3LYP'):
        raise ValueError(f'Unsupported matrix-free force functional: {xc}')
    if state and xc != 'HSE06' and libxc.max_deriv_order(xc)<3:
        raise ValueError(f'{xc} excited-state forces require analytic third XC derivatives')
    if not (save/'aocscf_meta.xml').is_file():
        raise ValueError('A converged AOC restart is required')
    if xc == 'HSE06' and ET.parse(save/'aocscf_meta.xml').findtext('polarized_xc_integral') != 'libxc-spin-grid':
        raise ValueError('Recompute the HSE06 AOC reference with the spin-resolved Libxc energy integral')
    with tempfile.TemporaryDirectory() as path:
        path=Path(path)
        inp=path/'force.in'
        prefix=save.stem.replace("'","''")
        outdir=str(save.parent).replace("'","''")
        inp.write_text(f"&nttda_input prefix='{prefix}',outdir='{outdir}',solver='force_factors',max_memory_mb={memory} /\n")
        p=subprocess.run([exe,'-in',inp.name],cwd=path,capture_output=True,text=True)
        if p.returncode:
            raise RuntimeError(p.stdout[-1500:]+p.stderr[-500:])
        factors=Factors(path/'force-factors.bin',memory)
        data = None
        if state:
            nc = sum(factors.occ==2) if nc is None else nc
            nv = sum(factors.occ==0) if nv is None else nv
            inp.write_text(f"&nttda_input prefix='{prefix}',outdir='{outdir}',solver='active_bands',"
                           f"delta_s={ds},nroots={state},nclosed_active={nc},nvirtual_active={nv},"
                           f"max_memory_mb={memory},root_dual_file='dual.bin' /\n")
            command = [exe,'-in',inp.name]
            env = None
            if response_ranks>1:
                command = ['mpirun','-np',str(response_ranks),*command]
                env = dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
            run=subprocess.run(command,cwd=path,env=env,capture_output=True,text=True)
            if run.returncode:
                if 'force target root is degenerate' in run.stdout:
                    raise ValueError('Select an isolated physical root')
                if re.search(r'active (?:closed|virtual) boundary degenerate',run.stdout):
                    raise ValueError('Trial geometry has a degenerate active boundary')
                raise RuntimeError(run.stdout[-1500:]+run.stderr[-500:])
            bands=np.fromstring(re.search(r'NEST active restart bands =([^\n]+)',run.stdout)[1],sep=' ',dtype=int)-1
            bands = factors.band_index[bands]
            with (path/'dual.bin').open('rb') as stream:
                version,na,channel,index=np.fromfile(stream,'=i4',4)
                if (version,na,channel,index)!=(2,len(bands),ds,state):
                    raise ValueError('Invalid native root derivatives')
                energy=np.fromfile(stream,'=f8',1)[0]
                wf=np.fromfile(stream,'=c16',na**2).reshape((na,na),order='F')
                wk=np.fromfile(stream,'=c16',na**4).reshape((na,)*4,order='F')
                if follower is not None:
                    count=int(np.fromfile(stream,'=i4',1)[0])
                    blocks=np.zeros((5,na,na),complex)
                    scalar=0j
                    for _ in range(count):
                        kind,h,p=np.fromfile(stream,'=i4',3)
                        value=np.fromfile(stream,'=c16',1)[0]
                        if kind==6:
                            scalar=value
                        else:
                            blocks[kind-1,p-1,h-1]=value
                    follower.evaluate(factors,bands,blocks,scalar)
                data=bands,wf,wk,energy
    log = logging.getLogger(__name__)
    log.info("Building %s response for %d plane waves and %d occupied bands",xc,len(factors.m),sum(factors.occ>0))
    solver=AOCResponse(factors,xc,batch,memory)
    log.info("Evaluating analytic source for state %d",state)
    source,extra,density,core = (None,(),0.,0.) if data is None else solver.root_terms(data,tol,maxiter,exe)
    orbital_residual=np.linalg.norm(solver.hamiltonian(solver.c)-solver.c*solver.eps,axis=0).max()
    log.info("Solving occupied orbital adjoint")
    weighted,calls,residual=solver.solve(tol,maxiter,source)
    force=solver.forces(weighted,extra,density,core)
    return dict(state=state,delta_s=ds,excitation_Ry=0. if data is None else energy,force_Ry_per_Bohr=force.tolist(),summed_force_norm=np.linalg.norm(force.sum(axis=0)),
                max_occupied_fock_residual_Ha=float(orbital_residual),iterations=calls,adjoint_residual_Ha=residual,plane_waves=len(factors.m),occupied_bands=len(solver.occ))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('save',type=Path)
    p.add_argument('--nttda',type=Path,required=True)
    p.add_argument('--max-memory-mb',type=float,default=4096)
    p.add_argument('--batch',type=int,default=4)
    p.add_argument('--state',type=int,default=0)
    p.add_argument('--delta-s',choices=(-1,0,1),type=int,default=0)
    p.add_argument('--closed',type=int)
    p.add_argument('--virtual',type=int)
    p.add_argument('--fft-workers',type=int,default=1)
    p.add_argument('--response-ranks',type=int,default=1,help='MPI ranks for the native active-band root derivative')
    p.add_argument('--tol',type=float,default=1e-9)
    p.add_argument('--maxiter',type=int,default=160)
    a=p.parse_args()
    with fft.set_workers(a.fft_workers):
        print(json.dumps(calculate(a.save.resolve(),a.nttda.resolve(),a.max_memory_mb,a.batch,a.tol,a.maxiter,a.state,a.delta_s,a.closed,a.virtual,response_ranks=a.response_ranks),indent=2))
