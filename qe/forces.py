"""Dense single-k fixed-lattice adjoint for QE AOC and finite-band NT-TDA roots.

Uses QE's G+k basis and per-ion local/KB derivatives. All algebra below is
in Hartree except for the returned forces (Ry/Bohr) and excitation (Ry).
"""
from hse_derivatives import xc_root_derivatives

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.linalg import null_space
from pyscf.dft import numint, libxc
from nest.grad.pbc_nttda import _pairs
from nest.nttda.get_ab import _assemble_a


def load_data(path, budget):
    with path.open('rb') as stream:
        def read(dtype, *shape):
            return np.fromfile(stream, dtype, int(np.prod(shape))).reshape(shape, order='F')
        version, n, nb, ngm, nat, *shape = map(int, read('=i4', 8))
        if version not in (1, 2):
            raise ValueError('Unsupported native integral format')
        size = int(np.prod(shape))
        if 16.*(24*min(size,2048)*n*n+24.*n**4+3*nat*n*n) + 24*ngm*nat > budget*1e6:
            raise MemoryError('Dense analytic response exceeds max_memory_mb')
        volume = read('=f8', 1)[0]
        occ = read('=i4', nb)
        miller, kg = read('=i4', 3, n), read('=f8', 3, n)
        mg, vk = read('=i4', 3, ngm), read('=f8', ngm)/2
        coeff, energies = read('=c16', n, nb), read('=f8', nb)/2
        ewald = read('=f8', 3, nat).T/2
        deriv = read('=c16', n,n,3,nat).transpose(3,2,0,1)/2
        h = read('=c16', n,n)/2
        core = read('=c16', ngm,nat) if version==2 else np.zeros((ngm,nat),complex)
        if stream.read(1):
            raise ValueError('Native integral file contains trailing data')
    return tuple(shape), volume, occ, miller, kg, mg, vk, coeff, energies, ewald, deriv, h, core


class RootFollower:
    """Compare spin-channel transition amplitudes in a common plane-wave basis."""
    def __init__(self, min_overlap=0.7):
        self.reference = None
        self.trial = None
        self.overlap = None
        self.min_overlap = min_overlap

    def select(self, vectors, requested, ds, orbitals, miller, nc, no):
        order = np.lexsort(miller[::-1])
        c = orbitals[order, :nc]
        o = orbitals[order, nc:nc+no]
        v = orbitals[order, nc+no:]
        if ds==0:
            blocks = [(c,o),(c,v),None,(o,v),(c,v)]
        elif ds==1:
            blocks = [(c,v)]
        else:
            blocks = [(np.column_stack((c,o)),np.column_stack((o,v)))]

        def fingerprint(vector):
            parts = []
            start = 0
            for block in blocks:
                if block is None:
                    parts.append(vector[start:start+1])
                    start += 1
                else:
                    hole, particle = block
                    stop = start+hole.shape[1]*particle.shape[1]
                    x = vector[start:stop].reshape(hole.shape[1],particle.shape[1])
                    parts.append((particle @ x.T @ hole.conj().T).ravel())
                    start = stop
            return np.concatenate(parts)

        index = requested-1
        if self.reference is not None:
            scores = [abs(np.vdot(self.reference,fingerprint(x))) for x in vectors.T]
            index = int(np.argmax(scores))
            self.overlap = float(scores[index])
            if self.overlap < self.min_overlap:
                raise ValueError(f'Lost target root, largest overlap {self.overlap:.5f}')
        self.trial = fingerprint(vectors[:,index])
        return index+1


def calculate(save, exe, ds, state, budget, follower=None):
    if not np.isfinite(budget) or budget<=0 or state<0:
        raise ValueError('Require a positive memory budget and a nonnegative state index')
    xml = ET.parse(save/'data-file-schema.xml').find('output')
    xc = xml.findtext('dft/functional').strip().upper()
    xc = {'XC-000I-000I-101L-130L-000I-000I':'PBE',
          'XC-000I-000I-000I-406L-000I-000I':'PBE0', 'PZ':'LDA_X,LDA_C_PZ', 'XC-000I-000I-000I-428L-000I-000I':'HSE06',
          'XC-000I-000I-000I-433L-000I-000I':'CAM-B3LYP'}.get(xc,xc)
    if xc not in ('PBE','PBE0','LDA_X,LDA_C_PZ','HSE06','CAM-B3LYP'):
        raise ValueError(f'Unsupported force functional {xc}')
    if state and xc != 'HSE06' and libxc.max_deriv_order(xc)<3:
        raise ValueError(f'{xc} excited forces require Libxc kxc')
    if not (save/'aocscf_meta.xml').is_file():
        raise ValueError('A converged AOCSCF restart is required')
    if xc == 'HSE06' and ET.parse(save/'aocscf_meta.xml').findtext('polarized_xc_integral') != 'libxc-spin-grid':
        raise ValueError('Recompute the HSE06 AOC reference with the spin-resolved Libxc energy integral')
    prefix = save.name.removesuffix('.save').replace("'","''")
    outdir = str(save.parent).replace("'","''")
    with tempfile.TemporaryDirectory() as stage:
        stage = Path(stage)
        inp = stage/'force.in'
        inp.write_text(f"&nttda_input\n prefix='{prefix}',outdir='{outdir}',solver='force_data',max_memory_mb={budget}\n/\n")
        proc = subprocess.run([exe,'-in',inp.name],cwd=stage,capture_output=True,text=True)
        if proc.returncode:
            raise RuntimeError(proc.stdout[-1500:]+proc.stderr[-500:])
        shape,vol,occ,mill,kg,mg,vk,c,eps,ewald,dh,h,core = load_data(stage/'force-data.bin',budget)
    n, nb = c.shape
    lattice = np.array([np.fromstring(a.text, sep=' ') for a in xml.find('atomic_structure/cell')])
    reciprocal = 2*np.pi*np.linalg.inv(lattice).T
    size = int(np.prod(shape))
    dv = vol/size
    xc_type = libxc.xc_type(xc)
    ni = numint.NumInt()
    c = np.column_stack((c, null_space(c.conj().T)))
    occ = np.pad(occ, (0,n-nb))
    spin = np.array([occ>0, occ==2],float)
    nclosed,nopen = (int(sum(occ==i)) for i in (2,1))
    if not np.array_equal(occ,np.sort(occ)[::-1]):
        raise ValueError('Force driver requires contiguous closed/open/virtual sectors')

    # A pair of plane waves carries a single momentum. Contract the exact
    # reciprocal Coulomb integrals once, independently of the XC grid size.
    delta = mill.T[None,:,:]-mill.T[:,None,:]
    match = (delta[:,:,None,None,:]==delta[None,None,:,:,:]).all(axis=-1)
    g2 = np.sum((delta@reciprocal)**2,axis=-1)
    j_pw = match * np.divide(4*np.pi/vol,g2,out=np.zeros_like(g2),where=g2>0)[:,:,None,None]
    vk_by_g = dict(zip(map(tuple,mg.T),vk))
    v_pairs = np.array([vk_by_g.get(tuple(d),0.) for d in delta.reshape(-1,3)]).reshape(n,n)
    k_pw = (match*(-v_pairs)[:,:,None,None]/vol).transpose(0,2,1,3)

    def transform(tensor, coeff):
        return np.einsum('ip,jq,kr,ls,ijkl->pqrs',coeff.conj(),coeff,coeff,coeff.conj(),tensor,optimize=True)

    def grid_features(coeff, region):
        coords = np.array(np.unravel_index(np.arange(region.start,region.stop),shape)).T
        base = np.exp((2j*np.pi)*(coords/shape@mill))/np.sqrt(vol)
        phi = [base@coeff]
        if xc_type=='GGA':
            phi.extend((base*(1j*axis))@coeff for axis in kg)
        return _pairs(np.asarray(phi),np.asarray(phi),xc_type)

    core_atoms = np.flatnonzero(np.any(core,axis=0))
    if 16.*(24*min(size,2048)*n*n+24.*n**4)+8.*size*(8+12*len(core_atoms)) > budget*1e6:
        raise MemoryError('XC quadrature and ionic core fields exceed the memory budget')
    core_total = 0.
    core_derivatives = {}
    if len(core_atoms):
        g = mg.T@reciprocal
        def fields(values):
            factors = [np.ones(len(values))]
            if xc_type=='GGA':
                factors.extend(1j*g.T)
            packed = np.zeros(shape,complex)
            result = []
            for factor in factors:
                packed[tuple(mg)] = values*factor
                result.append(np.fft.ifftn(packed,norm='forward').real.ravel().copy())
            return np.array(result)
        core_total = fields(core.sum(axis=1))
        for atom in core_atoms:
            for axis in range(3):
                core_derivatives[atom,axis] = fields(-1j*g[:,axis]*core[:,atom])

    def xc_tiles(coeff, order):
        for start in range(0,size,2048):
            region = slice(start,min(size,start+2048))
            b = grid_features(coeff,region)
            rho = np.einsum('xgpp,sp->sxg',b,spin).real
            if len(core_atoms):
                rho += .5*core_total[:,region]
            avg = np.repeat(rho.sum(axis=0,keepdims=True)/2,2,axis=0)
            derivatives = (xc_root_derivatives(ni,xc,avg,exe) if order == 3 else
                           ni.eval_xc_eff(xc,avg,deriv=order,spin=1))
            yield region,b,rho,derivatives

    def integrate(b, field):
        return dv*np.einsum('xgpq,xg->pq',b,field,optimize=True)

    def metric(left, form, right):
        return dv*np.einsum('xgpq,xyg,ygrs->pqrs',left,form,right.conj(),optimize=True)

    def fixed_fock(coeff):
        j = transform(j_pw,coeff)
        k = transform(k_pw,coeff)
        f = coeff.conj().T@h@coeff + np.einsum('pqrr,r->pq',j+.5*k,occ)
        return j,k,f

    if n>nb:
        _,_,f = fixed_fock(c)
        for _,b,_,(_,v,_,_) in xc_tiles(c,1):
            f += integrate(b,v[0])
        tail,rot = np.linalg.eigh(f[nb:,nb:])
        c[:,nb:] = c[:,nb:]@rot
        eps = np.r_[eps,tail]

    direct,coul,f0 = fixed_fock(c)
    charge = direct+.5*coul
    kernel = coul.copy()
    ref = np.array([np.einsum('pqrr,r->pq',coul,s-occ/2) for s in spin])
    core_matrices = {idx:np.zeros((n,n),complex) for idx in core_derivatives}
    core_explicit = np.zeros_like(ewald)
    for region,b,rho,(_,v,fx,_) in xc_tiles(c,2):
        pol = ni.eval_xc_eff(xc,rho,deriv=1,spin=1)[1]
        fc = fx[0].mean(axis=1)
        fs = .5*(fx[0,:,0]-fx[0,:,1]-fx[1,:,0]+fx[1,:,1])
        f0 += integrate(b,v[0])
        charge += metric(b,fc,b)
        if state:
            kernel += metric(b,fs,b)
        for s in range(2):
            ref[s] += integrate(b,pol[s]-v[0])
        for idx,dc in core_derivatives.items():
            local = dc[:,region]
            core_matrices[idx] += integrate(b,np.einsum('xyg,yg->xg',fc,local))
            core_explicit[idx] += dv*np.sum(pol.mean(axis=0)*local)

    def sector(f,k):
        z = .5*k[:,:,nclosed:nclosed+nopen,nclosed:nclosed+nopen].trace(axis1=2,axis2=3)
        return _assemble_a(ds,nclosed,nopen,nb-nclosed-nopen,f,z,k)

    def active(k):
        return k[:nb,:nb,:nb,:nb]

    x = None
    energy = 0.
    dk_density = np.zeros((n,n),complex)
    if state:
        a = sector(np.diag(eps[:nb]).astype(complex),active(kernel))
        basis = np.eye(len(a))
        if ds==-1:
            q = np.zeros((nclosed+nopen,nb-nclosed))
            q[nclosed:,:nopen] = np.eye(nopen)
            basis = null_space(q.reshape(1,-1))
        roots,vec = np.linalg.eigh(basis.conj().T@a@basis)
        if not 1<=state<=len(roots):
            raise ValueError('Requested state exceeds finite-band dimension')
        if follower is not None:
            state = follower.select(basis@vec,state,ds,c[:,:nb],mill,nclosed,nopen)
        if sum(abs(roots-roots[state-1])<1e-7)!=1:
            raise ValueError('Select an isolated physical root')
        x = basis@vec[:,state-1]
        energy = 2*roots[state-1]
        # The spin assembly is real-linear. Evaluate its exact dual on real
        # and imaginary unit tensor components to contract kxc one time.
        weight = np.empty((nb,)*4,complex)
        unit = np.zeros_like(weight)
        zero = np.zeros((nb,nb),complex)
        for idx in np.ndindex(weight.shape):
            unit[idx]=1
            real = np.vdot(x,sector(zero,unit)@x).real
            unit[idx]=1j
            imag = np.vdot(x,sector(zero,unit)@x).real
            unit[idx]=0
            weight[idx]=real-1j*imag
        for region,b,_,(_,_,_,dks) in xc_tiles(c,3):
            ba=b[:,:,:nb,:nb].reshape(b.shape[0],b.shape[1],nb*nb)
            contraction = np.einsum('xgp,ygp->xyg',ba@weight.reshape(nb*nb,nb*nb),ba.conj(),optimize=True)
            field = np.einsum('xyg,xyzg->zg',contraction,dks,optimize=True).real
            dk_density += integrate(b,field)
            for idx,dc in core_derivatives.items():
                core_explicit[idx] += dv*np.sum(field*dc[:,region])

    mask = np.arange(n)<nb
    ii,jj = np.where(np.tril((occ[:,None]!=occ)|(state and (mask[:,None]!=mask)), -1))
    coords = len(ii)
    if np.any(abs(eps[ii]-eps[jj])<1e-8):
        raise ValueError('Degenerate orbital boundary in analytic gradient')
    def pack(matrix):
        selected = matrix[ii,jj]
        return np.r_[selected.real,selected.imag]

    jac = np.empty((2*coords,2*coords))
    rhs = np.empty(2*coords)
    for col in range(2*coords):
        i,j = ii[col%coords],jj[col%coords]
        val = 1 if col<coords else 1j
        u = np.zeros((n,n),complex)
        u[i,j],u[j,i] = val,-val.conjugate()
        dm = u*occ-occ[:,None]*u
        df0 = np.einsum('pqrs,rs->pq',charge,dm)+(eps[:,None]-eps)*u
        jac[:,col] = pack(df0)
        rhs[col] = sum(np.sum((u*s-s[:,None]*u)*f.T).real for f,s in zip(ref,spin))
        if state:
            ua = u[:,:nb]
            dk = np.einsum('ap,aqrs->pqrs',ua.conj(),kernel[:,:nb,:nb,:nb])
            dk += np.einsum('aq,pars->pqrs',ua,kernel[:nb,:,:nb,:nb])
            dk += np.einsum('ar,pqas->pqrs',ua,kernel[:nb,:nb,:,:nb])
            dk += np.einsum('as,pqra->pqrs',ua.conj(),kernel[:nb,:nb,:nb,:])
            rhs[col] += np.vdot(x,sector(df0[:nb,:nb],dk)@x).real + np.sum(dk_density.T*dm).real
    adjoint = np.linalg.solve(jac.T,rhs)
    forces = 2*ewald.copy()
    for atom in range(len(ewald)):
        for axis in range(3):
            pert = c.conj().T@dh[atom,axis]@c
            explicit = np.dot(occ,pert.diagonal().real)+core_explicit[atom,axis]
            if (atom,axis) in core_matrices:
                pert += core_matrices[atom,axis]
            if state:
                explicit += np.vdot(x,sector(pert[:nb,:nb],np.zeros((nb,)*4,complex))@x).real
            forces[atom,axis] -= 2*(explicit-adjoint@pack(pert))
    return dict(delta_s=ds,state=state,excitation_Ry=energy,force_Ry_per_Bohr=forces.tolist(),
                adjoint_residual=float(np.linalg.norm(jac.T@adjoint-rhs)),
                reconstructed_fock_max_error_Ha=float(np.max(abs(f0-np.diag(eps)))),
                plane_waves=int(n),bands=int(nb))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('save',type=Path)
    parser.add_argument('--nttda',type=Path,required=True)
    parser.add_argument('--delta-s',type=int,choices=[-1,0,1],default=0)
    parser.add_argument('--state',type=int,default=0,help='zero for AOC, otherwise a one-based physical root')
    parser.add_argument('--max-memory-mb',type=float,default=1024)
    args = parser.parse_args()
    result = calculate(args.save.resolve(),args.nttda.resolve(),args.delta_s,args.state,args.max_memory_mb)
    print(json.dumps(result,indent=2))
