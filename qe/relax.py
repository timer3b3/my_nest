"""Relax a fixed-cell NCPP structure on an isolated finite-band QE energy surface."""
import argparse
import json
import logging
import os
import re
import shutil
import subprocess
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

from sternheimer_forces import RootOverlap, calculate as sternheimer


def complete_windows(save, nc, nv):
    """At the initial geometry, include complete shells at both window edges."""
    points = ET.parse(save/'data-file-schema.xml').findall('output/band_structure/ks_energies')
    if len(points)!=1:
        raise ValueError('Single-k geometry optimization requires one k point')
    e = 2*np.fromstring(points[0].findtext('eigenvalues'),sep=' ')
    occ = np.fromstring(points[0].findtext('occupations'),sep=' ')

    def width(levels, requested):
        count = len(levels) if requested is None else requested
        if not 0 <= count <= len(levels):
            raise ValueError('Requested orbital window exceeds the saved bands')
        while 0 < count < len(levels) and abs(levels[count]-levels[count-1]) < 1e-8:
            count += 1
        return count

    return width(np.sort(e[np.isclose(occ,1)])[::-1],nc), width(np.sort(e[np.isclose(occ,0)]),nv)


def relax(case, work, pw, nttda, ds, state, tolerance, steps, max_step, memory,
          solver, nc, nv, ranks, fft_workers, seed):
    template = (case/'scf.in').read_text()

    def setting(name):
        match = re.search(r"\b"+name+r"\s*=\s*'([^']+)'",template,re.I)
        if not match:
            raise ValueError(f'Input must specify {name} in single quotes')
        return match[1]

    prefix = setting('prefix')
    initial = seed.resolve() if seed else (case/setting('outdir')/(prefix+'.save')).resolve()
    pseudo = (case/setting('pseudo_dir')).resolve()
    if not (initial/'aocscf_meta.xml').is_file():
        raise ValueError('A converged AOC restart is needed to start the relaxation')
    xml = ET.parse(initial/'data-file-schema.xml').find('output')
    if xml.findtext('convergence_info/scf_conv/convergence_achieved').strip().lower()!='true':
        raise ValueError('The central SCF did not converge')
    atoms = xml.findall('atomic_structure/atomic_positions/atom')
    xyz = np.array([np.fromstring(a.text,sep=' ') for a in atoms])
    lines = template.splitlines()
    card = next(i for i,line in enumerate(lines) if re.match(r'^\s*ATOMIC_POSITIONS\b',line,re.I))
    unit = lines[card].lower().split('!')[0].split()[1].strip('{}()')
    cell = np.array([np.fromstring(v.text,sep=' ') for v in xml.find('atomic_structure/cell')])
    flags = np.ones(xyz.shape,dtype=int)
    for i,atom in enumerate(atoms):
        row = lines[card+1+i].split('!')[0].split()
        if row[0]!=atom.get('name') or len(row) not in (4,7):
            raise ValueError('Input atom order/position card disagrees with QE restart')
        xyz[i] = [float(value) for value in row[1:4]]
        if len(row)==7:
            flags[i] = [int(x) for x in row[4:]]
    if unit=='crystal':
        xyz = xyz@cell
    elif unit=='angstrom':
        from scipy.constants import physical_constants
        xyz /= physical_constants['Bohr radius'][0]*1e10
    elif unit=='alat':
        xyz *= float(xml.find('atomic_structure').get('alat'))
    elif unit!='bohr':
        raise ValueError(f'Unsupported QE position units {unit}')
    if not np.isin(flags,[0,1]).all() or not flags.any():
        raise ValueError('Geometric degrees of freedom require QE 0/1 flags')
    free = flags.astype(bool)
    work.mkdir(parents=True,exist_ok=False)
    if solver=='dense':
        from forces import RootFollower, calculate
    follower = (RootOverlap() if solver=='sternheimer' else RootFollower()) if state else None
    pw_command = ['mpirun','-np',str(ranks),str(pw)] if ranks>1 else [str(pw)]
    pw_env = dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')

    def evaluate(folder, coords, previous):
        nonlocal nc, nv
        folder.mkdir()
        save = folder/'scratch'/initial.name
        shutil.copytree(previous,save)
        (save/'aocscf_meta.xml').unlink()
        rows = ['ATOMIC_POSITIONS bohr']
        for atom,pos,mask in zip(atoms,coords,flags):
            rows.append(atom.get('name')+' '+' '.join(f'{x:.15g}' for x in pos)+' '+' '.join(map(str,mask)))
        inp = '\n'.join(lines[:card]+rows+lines[card+1+len(atoms):])+'\n'
        for key,value in [('outdir','./scratch'),('pseudo_dir',str(pseudo))]:
            inp = re.sub(r"\b"+key+r"\s*=\s*'[^']*'",lambda _:f"{key}='{value}'",inp,flags=re.I)
        inp = re.sub(r"starting(?:wfc|pot)\s*=\s*'[^']+'\s*,?",'',inp,flags=re.I)
        inp = re.sub(r'&electrons\b',"&electrons\n startingwfc='file',startingpot='file',",inp,flags=re.I)
        (folder/'scf.in').write_text(inp)
        with (folder/'scf.out').open('w') as log:
            run = subprocess.run([*pw_command,'-in','scf.in'],cwd=folder,env=pw_env,stdout=log,stderr=subprocess.STDOUT)
        txt = (folder/'scf.out').read_text()
        if run.returncode or 'JOB DONE.' not in txt or 'Calculation (EXX) stopped' in txt or 'convergence NOT achieved' in txt:
            raise RuntimeError(f'SCF failed in {folder}')
        if solver=='sternheimer':
            if state and folder==work/'start':
                nc, nv = complete_windows(save,nc,nv)
            from scipy import fft
            with fft.set_workers(fft_workers):
                data = sternheimer(save,nttda,memory,8,1e-8,260,state,ds,nc,nv,follower,response_ranks=ranks)
        else:
            data = calculate(save,nttda,ds,state,memory,follower)
        if solver=='sternheimer' and state:
            data['active_window'] = [nc,nv]
        ehs = float(ET.parse(save/'aocscf_meta.xml').findtext('high_spin_energy'))
        force = np.array(data['force_Ry_per_Bohr'])
        data.update(energy_Ry=ehs+data['excitation_Ry'],positions_Bohr=coords.tolist(),
                    max_free_force=float(np.max(np.abs(force[free]))),
                    root_overlap=follower.overlap if follower else None)
        (folder/'result.json').write_text(json.dumps(data,indent=2)+'\n')
        return data, -force[free], save

    data, gradient, previous = evaluate(work/'start',xyz,initial)
    history = []
    hessian_inv = np.eye(gradient.size)
    for step in range(steps+1):
        if follower:
            follower.reference = follower.trial
        converged = data['max_free_force']<=tolerance
        history.append(dict(step=step,case=str(previous.parents[1].relative_to(work)),
                            energy_Ry=data['energy_Ry'],max_free_force=data['max_free_force'],
                            state=data['state'],overlap=data['root_overlap']))
        report = dict(converged=converged,force_tolerance_Ry_per_Bohr=tolerance,history=history)
        (work/'relaxation.json').write_text(json.dumps(report,indent=2)+'\n')
        if converged:
            return
        if step==steps:
            raise RuntimeError('Maximum geometry steps reached')
        direction = -hessian_inv@gradient
        direction *= min(1.,max_step/max(abs(direction)))
        for backtrack in range(12):
            new_xyz = xyz.copy()
            new_xyz[free] += direction
            trial = work/f'step-{step+1:03d}-{backtrack:02d}'
            try:
                nxt,g,new_save = evaluate(trial,new_xyz,previous)
            except ValueError as error:
                if not any(msg in str(error) for msg in ('target root','isolated physical root','degenerate active boundary')):
                    raise
                (trial/'rejected.txt').write_text(str(error)+'\n')
            else:
                if nxt['energy_Ry'] <= data['energy_Ry']+1e-4*np.dot(gradient,direction):
                    break
            shutil.rmtree(trial/'scratch')
            direction *= .5
        else:
            raise RuntimeError('Line search failed to lower the selected energy surface')
        y = g-gradient
        curvature = np.dot(y,direction)
        if curvature>1e-12*np.linalg.norm(y)*np.linalg.norm(direction):
            update = np.eye(g.size)-np.outer(direction,y)/curvature
            hessian_inv = update@hessian_inv@update.T+np.outer(direction,direction)/curvature
        else:
            hessian_inv = np.eye(g.size)
        # Only scratch copies created inside this new work directory are retired.
        shutil.rmtree(previous.parent)
        xyz,data,gradient,previous = new_xyz,nxt,g,new_save


if __name__=='__main__':
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('case','new_work_dir','pw','nttda'):
        p.add_argument(arg,type=Path)
    p.add_argument('--delta-s',choices=(-1,0,1),type=int,default=0)
    p.add_argument('--state',type=int,default=0)
    p.add_argument('--force-tol',type=float,default=1e-4)
    p.add_argument('--max-steps',type=int,default=80)
    p.add_argument('--max-step-bohr',type=float,default=.15)
    p.add_argument('--seed',type=Path,help='electronic restart for the initial SCF')
    p.add_argument('--solver',choices=('sternheimer','dense'),default='dense')
    p.add_argument('--closed',type=int)
    p.add_argument('--virtual',type=int)
    p.add_argument('--mpi-ranks',type=int,default=1)
    p.add_argument('--fft-workers',type=int,default=1)
    p.add_argument('--max-memory-mb',type=float,default=1024)
    a=p.parse_args()
    if min(a.force_tol,a.max_step_bohr,a.max_memory_mb,a.mpi_ranks,a.fft_workers)<=0 or min(a.max_steps,a.state)<0:
        p.error('Invalid convergence, state or step parameter')
    relax(a.case.resolve(),a.new_work_dir.resolve(),a.pw.resolve(),a.nttda.resolve(),a.delta_s,
          a.state,a.force_tol,a.max_steps,a.max_step_bohr,a.max_memory_mb,
          a.solver,a.closed,a.virtual,a.mpi_ranks,a.fft_workers,a.seed)
