"""Compare every onsite kernel element after folding the same Bloch orbitals into a doubled cell."""
import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path
from xml.etree import ElementTree as ET

import h5py
import numpy as np


def run(case,exe,save,seed,solver):
    case.mkdir(parents=True,exist_ok=False)
    inp=case/'response.in'
    inp.write_text(f"&nttda_input\n prefix='h4',outdir='{save}',solver='{solver}',wannier_seed='{seed}',wannier_kernel_file='kernel.bin'\n/\n")
    with (case/'response.out').open('w') as f:
        subprocess.run([exe,'-in',inp.name],cwd=case,stdout=f,stderr=subprocess.STDOUT,check=True)
    with (case/'kernel.bin').open('rb') as f:
        n,nw=np.fromfile(f,'=i4',2)
        u=np.fromfile(f,'=c16',n*nw).reshape((n,nw),order='F')
        k=np.fromfile(f,'=c16').reshape((nw,)*4,order='F')
    return u,k


def write_mat(path,matrix):
    nr,nw=matrix.shape
    with path.open('w') as f:
        f.write(f'folded fixed-orbital frame\n1 {nw} {nr}\n\n0 0 0\n')
        for v in matrix.T.flat:
            f.write(f'{v.real:.17e} {v.imag:.17e}\n')


def compare(ref,work,exe):
    prim=ref/'k2'
    u,k=run(work/'direct',exe,prim/'scratch',prim/'center','wannier')
    uref,kref=run(work/'four-index',exe,prim/'scratch',prim/'center','wannier_reference')
    np.testing.assert_allclose(u,uref,rtol=0,atol=1e-13)
    source=prim/'scratch/h4.save'
    save=work/'scratch/h4.save'
    shutil.copytree(ref/'folded/scratch/h4.save',save)
    bands=ET.parse(source/'data-file-schema.xml').findall('output/band_structure/ks_energies')
    energies=np.concatenate([np.fromstring(ks.findtext('eigenvalues'),sep=' ') for ks in bands])
    occ=np.concatenate([np.fromstring(ks.findtext('occupations'),sep=' ') for ks in bands])
    order=np.argsort(energies)
    with h5py.File(save/'wfc1.hdf5','r+') as folded:
        lookup={tuple(g):i for i,g in enumerate(folded['MillerIndices'][:])}
        coeff=np.zeros((len(order),len(lookup)),complex)
        for ik in range(2):
            with h5py.File(source/f'wfc{ik+1}.hdf5') as f:
                g=f['MillerIndices'][:]
                g[:,0]=2*g[:,0]+ik
                columns=[lookup[tuple(v)] for v in g]
                rows=f['evc'][:].view(complex)
                nb=len(rows)
                coeff[ik*nb:(ik+1)*nb,columns]=rows
        folded['evc'][:]=np.ascontiguousarray(coeff[order]).view(float)
    xml=save/'data-file-schema.xml'
    text=xml.read_text()
    for name,values in [('eigenvalues',energies),('occupations',occ)]:
        text,count=re.subn(rf'(<{name} size="\d+">).*?(</{name}>)',
                           lambda m:m[1]+' '.join(map(str,values[order]))+m[2],text,flags=re.S)
        assert count==1
    xml.write_text(text)
    write_mat(work/'fold_u.mat',np.eye(u.shape[1]))
    write_mat(work/'fold_u_dis.mat',u[order])
    ufold,kfold=run(work/'supercell',exe,save.parent,work/'fold','wannier')
    # Canonicalization within occupation sectors is free to choose orbital phases.
    align=ufold.conj().T@u[order]
    np.testing.assert_allclose(align.conj().T@align,np.eye(len(align)),atol=1e-11)
    kfold=np.einsum('ia,jb,kc,ld,ijkl->abcd',align.conj(),align,align,align.conj(),kfold,optimize=True)
    result=dict(primitive_reference_max_Ry=float(abs(k-kref).max()),supercell_max_Ry=float(abs(k-kfold).max()),
                orbitals=u.shape[1],elements=k.size)
    (work/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    assert max(result['primitive_reference_max_Ry'],result['supercell_max_Ry'])<1e-9,result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('reference','work','nttda'): p.add_argument(key,type=Path)
    args=p.parse_args()
    compare(args.reference.resolve(),args.work.resolve(),args.nttda.resolve())
