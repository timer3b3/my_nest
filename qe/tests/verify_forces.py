"""Compare all Cartesian components against independently reconverged QE displacements."""
import argparse
import concurrent.futures
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np


def compare(case, pw, nttda, workers, delta_s=0, root=1, analytic_file=None, output=None, window=None, step=1e-4):
    inp = (case/'scf.in').read_text()
    center = (case/'scf.out').read_text()
    if 'JOB DONE.' not in center or 'convergence NOT achieved' in center or 'Calculation (EXX) stopped' in center:
        raise ValueError(f'Unconverged central SCF in {case}')
    prefix = re.search(r"prefix\s*=\s*'([^']+)'",inp,re.I)[1]
    save = case/'scratch'/(prefix+'.save')
    lines = inp.splitlines()
    first = 1+next(i for i,x in enumerate(lines) if x.lower().strip()=='atomic_positions bohr')
    nat = int(re.search(r'\bnat\s*=\s*(\d+)',inp,re.I)[1])
    pseudo = re.search(r"pseudo_dir\s*=\s*'([^']+)'",inp,re.I)[1]
    if not np.isfinite(step) or step<=0:
        raise ValueError("The displacement must be a positive finite length in Bohr")
    solver = "solver='bands'" if window is None else f"solver='active_bands',nclosed_active={window[0]},nvirtual_active={window[1]}"

    def displace(spec):
        atom,axis,sign = spec
        with tempfile.TemporaryDirectory(dir=case) as tmp:
            tmp = Path(tmp)
            local = lines.copy()
            point = local[first+atom].split()
            point[axis+1] = f'{float(point[axis+1])+sign*step:.15g}'
            local[first+atom] = ' '.join(point)
            inp = ('\n'.join(local)+'\n').replace(pseudo,str((case/pseudo).resolve()))
            inp = re.sub(r"starting(?:wfc|pot)\s*=\s*'[^']+'\s*,?","",inp,flags=re.I)
            inp = re.sub(r'&electrons\s*',"&electrons\n startingwfc='file',startingpot='file',\n",inp,flags=re.I)
            shutil.copytree(save,tmp/'scratch'/save.name)
            # Do not accept a copied metadata file as evidence of a successful SCF.
            (tmp/'scratch'/save.name/'aocscf_meta.xml').unlink()
            (tmp/'scf.in').write_text(inp)
            for exe,tag in [(pw,'scf'),(nttda,'bands')]:
                if tag=='bands':
                    (tmp/'bands.in').write_text(f"&nttda_input\n prefix='{prefix}',outdir='./scratch',{solver},delta_s=2,nroots={root+1}\n/\n")
                with (tmp/(tag+'.out')).open('w') as stream:
                    p=subprocess.run([exe,'-in',tag+'.in'],cwd=tmp,stdout=stream,stderr=subprocess.STDOUT)
                text=(tmp/(tag+'.out')).read_text()
                if p.returncode or 'JOB DONE.' not in text or 'convergence NOT achieved' in text or 'Calculation (EXX) stopped' in text:
                    raise RuntimeError(f'{spec} {tag}: {text[-1200:]}')
            energy=float(ET.parse(tmp/'scratch'/save.name/'aocscf_meta.xml').findtext('high_spin_energy'))
            spectra = {}
            for channel,index,value in re.findall(r'deltaS=\s*(-?\d+) root=\s*(\d+) energy \(Ry\)=\s*(\S+)',text):
                spectra.setdefault(channel,[]).append(float(value))
            roots = spectra[str(delta_s)]
            if len(roots)<root or sum(abs(value-roots[root-1])<2e-7 for value in roots)!=1:
                raise ValueError(f'Unresolved target root at displacement {spec}')
            return atom,axis,sign,energy,roots[root-1],spectra
    fd=np.zeros((2,nat,3))
    records=[]
    spectra=[]
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        for a,axis,sign,hs,w,channels in pool.map(displace,[(a,i,s) for a in range(nat) for i in range(3) for s in (-1,1)]):
            fd[:,a,axis]-=sign*np.array([hs,hs+w])/(2*step)
            records.append((a,axis,sign,hs,w))
            spectra.append(channels)
    result={'step_Bohr':step,'delta_s':delta_s,'root':root,'displaced_energies_Ry':records,
            'displaced_spectra_Ry':spectra,'active_window':window}
    return validate(case,fd,result,delta_s,root,analytic_file,output)


def validate(case,fd,result,delta_s,root,analytic_file,output):
    for state,fd_force in enumerate(fd):
        path = analytic_file if state and analytic_file else case/f'analytic-{state}.json'
        source = json.loads(path.read_text())
        if state and (source['delta_s'],source['state'])!=(delta_s,root):
            raise ValueError('Analytic and finite-difference states differ')
        analytic = np.array(source['force_Ry_per_Bohr'])
        result[str(state)] = dict(max_force_error=float(abs(analytic-fd_force).max()),
                                  summed_force_norm=float(np.linalg.norm(analytic.sum(axis=0))),
                                  summed_fd_force_norm=float(np.linalg.norm(fd_force.sum(axis=0))),fd=fd_force.tolist())
    (output or case/'finite-difference.json').write_text(json.dumps(result,indent=2)+'\n')
    for state, threshold in [('0',1e-6),('1',5e-6)]:
        row = result[state]
        if row['max_force_error'] >= threshold or row['summed_force_norm'] >= 1e-9:
            raise AssertionError(f"State {state}: FD error {row['max_force_error']:.5g}, net force {row['summed_force_norm']:.5g} Ry/Bohr")


def saved_spectrum(case, source, ds, root, analytic, output):
    result = json.loads(source.read_text())
    records = result['displaced_energies_Ry']
    nat = len(records)//6
    fd=np.zeros((2,nat,3))
    seen=set()
    for (atom,axis,sign,energy,_),channels in zip(records,result['displaced_spectra_Ry'],strict=True):
        values=channels[str(ds)]
        if len(values)<root or sum(abs(x-values[root-1])<2e-7 for x in values)!=1:
            raise ValueError('Saved spectrum does not resolve the requested root')
        seen.add((atom,axis,sign))
        fd[:,atom,axis]-=sign*np.array([energy,energy+values[root-1]])/(2*result['step_Bohr'])
    if seen!={(a,i,s) for a in range(nat) for i in range(3) for s in (-1,1)}:
        raise ValueError('Incomplete displacement set')
    report=dict(step_Bohr=result['step_Bohr'],delta_s=ds,root=root,spectra_source=str(source.name))
    validate(case,fd,report,ds,root,analytic,output)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('case',type=Path)
    p.add_argument('pw',type=Path)
    p.add_argument('nttda',type=Path)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--step',type=float,default=1e-4,help='central displacement in Bohr')
    p.add_argument('--delta-s',choices=(-1,0,1),type=int,default=0)
    p.add_argument('--root',type=int,default=1)
    p.add_argument('--analytic',type=Path,help='force JSON for the selected root')
    p.add_argument('--output',type=Path)
    p.add_argument('--window',nargs=2,type=int,metavar=('CLOSED','VIRTUAL'))
    p.add_argument('--saved-spectra',type=Path,help='reuse all independently displaced SCFs for another root')
    a=p.parse_args()
    if a.root<1: p.error('Root indices start at one')
    if a.saved_spectra:
        if not a.output or a.output.resolve()==a.saved_spectra.resolve():
            p.error('Use a separate output for a comparison based on saved spectra')
        saved_spectrum(a.case.resolve(),a.saved_spectra,a.delta_s,a.root,a.analytic,a.output)
    else:
        compare(a.case.resolve(),a.pw.resolve(),a.nttda.resolve(),a.workers,a.delta_s,a.root,a.analytic,a.output,a.window,a.step)
