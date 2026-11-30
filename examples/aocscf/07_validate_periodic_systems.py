#!/usr/bin/env python
# Copyright 2026 The NEST Developers. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

"""Reproducible validation of periodic AOCSCF on crystals and radical cells.

Run with the nest Conda interpreter. Outputs contain inputs, diagnostics,
environment/source hashes and per-case SCF logs. The chosen small basis and
meshes are numerical implementation checks, not converged material predictions.
"""

import argparse
import copy
import hashlib
import json
import platform
import subprocess
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pyscf
import scipy
from pyscf import lib
from pyscf.pbc import dft, gto
from pyscf.pbc.tools import k2gamma
from scipy.linalg import expm

from nest import aocscf  # noqa: F401
from nest.aocscf import pbc


def inputs():
    diamond_a, silicon_a = 3.567, 5.431
    fcc = np.array([[0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]])
    diamond = dict(
        a=(fcc * diamond_a).tolist(),
        atom=[['C', [0, 0, 0]], ['C', [diamond_a / 4] * 3]],
        unit='Angstrom',
        pseudo='gth-pade',
        basis='gth-szv',
    )
    silicon = dict(
        a=(fcc * silicon_a).tolist(),
        atom=[['Si', [0, 0, 0]], ['Si', [silicon_a / 4] * 3]],
        unit='Angstrom',
        pseudo='gth-pade',
        basis='gth-szv',
    )
    oxygen = dict(
        a=(np.eye(3) * 7).tolist(),
        atom='O 3.5 3.5 2.895; O 3.5 3.5 4.105',
        unit='Angstrom',
        pseudo='gth-pbe',
        basis='gth-szv',
    )
    hydroxyl = dict(
        a=(np.eye(3) * 6).tolist(), atom='O 3 3 2.515; H 3 3 3.485', unit='Angstrom', pseudo='gth-pbe', basis='gth-szv'
    )
    oxygen_array = dict(oxygen, a=(np.eye(3) * 5).tolist(), atom='O 2.5 2.5 1.895; O 2.5 2.5 3.105')
    h4 = dict(
        a=(np.eye(3) * 7).tolist(),
        atom='H .2 .3 .4; H 1.6 .4 .3; H .6 2 .5; H 2.2 2.4 .8',
        unit='Bohr',
        pseudo='gth-pade',
        basis='gth-szv',
    )

    def case(name, system, xc, kmesh, spin, mesh, backend='FFTDF', **extra):
        return dict(
            name=name, cell=system, xc=xc, kmesh=kmesh, spin_per_cell=spin, mesh=[mesh] * 3, backend=backend, **extra
        )

    return [
        case('diamond_gamma_pbe', diamond, 'PBE', [1, 1, 1], 0, 25),
        case('diamond_k3_pbe', diamond, 'PBE', [3, 1, 1], 0, 25),
        case('diamond_k3_pbe0', diamond, 'PBE0', [3, 1, 1], 0, 25),
        case('silicon_k3_pbe', silicon, 'PBE', [3, 1, 1], 0, 25),
        case('o2_gamma_pbe', oxygen, 'PBE', [1, 1, 1], 2, 65),
        case('o2_gamma_pbe0', oxygen, 'PBE0', [1, 1, 1], 2, 65),
        case('oh_gamma_pbe', hydroxyl, 'PBE', [1, 1, 1], 1, 61),
        case('oh_twist_pbe', hydroxyl, 'PBE', [1, 1, 1], 1, 61, twist=[0.17, 0.03, 0.02]),
        case('o2_array_k3_pbe', oxygen_array, 'PBE', [3, 1, 1], 2, 51),
        case('h4_k3_tpss', h4, 'TPSS', [3, 1, 1], 2, 21),
        case('h4_k3_hse06', h4, 'HSE06', [3, 1, 1], 2, 21),
        case('o2_gamma_gdf_pbe', oxygen, 'PBE', [1, 1, 1], 2, 35, backend='GDF'),
        case('oh_gamma_mdf_pbe0', hydroxyl, 'PBE0', [1, 1, 1], 1, 31, backend='MDF'),
    ]


def reference(mf, polarized):
    multi = isinstance(mf, pbc.KAverageOccupationROKS)
    cls = (dft.KROKS if polarized else dft.krks.KRKS) if multi else (dft.ROKS if polarized else dft.rks.RKS)
    points = mf.kpts if multi else mf.kpt
    ref = cls(mf.cell, points)
    ref.xc, ref.nlc, ref.exxdiv = mf.xc, mf.nlc, mf.exxdiv
    ref.with_df = lib.view(mf.with_df, type(mf.with_df))
    ref._numint = copy.copy(mf._numint)
    ref.grids, ref.nlcgrids = copy.deepcopy(mf.grids), copy.deepcopy(mf.nlcgrids)
    ref.conv_tol, ref.conv_tol_grad, ref.max_cycle = mf.conv_tol, mf.conv_tol_grad, mf.max_cycle
    ref.stdout, ref.verbose = mf.stdout, 3
    return ref


def environment_metadata(threads):
    """Record the loaded implementation, tolerating installed wheels without Git."""
    source = Path(pbc.__file__).resolve()
    root = source.parents[3]
    commit = None
    try:
        checkout = Path(
            subprocess.check_output(
                ['git', 'rev-parse', '--show-toplevel'],
                cwd=root,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        ).resolve()
        if checkout == root and (root / 'src/nest/aocscf/pbc.py').resolve() == source:
            commit = subprocess.check_output(
                ['git', 'rev-parse', 'HEAD'],
                cwd=root,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return dict(
        generated_at=datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat(),
        python=platform.python_version(),
        pyscf=pyscf.__version__,
        numpy=np.__version__,
        scipy=scipy.__version__,
        threads=threads,
        base_git_commit=commit,
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        source_path=str(source),
    )


def make_mf(spec, log):
    nk = int(np.prod(spec['kmesh']))
    cell = gto.M(
        **spec['cell'],
        mesh=spec['mesh'],
        spin=spec['spin_per_cell'] * nk,
        precision=1e-8,
        dimension=3,
        verbose=4,
        output=str(log),
        max_memory=3000,
    )
    if nk == 1:
        kpt = cell.get_abs_kpts(spec.get('twist', [0.0, 0.0, 0.0]))
        mf = dft.ROKS(cell, kpt=kpt, xc=spec['xc'])
    else:
        mf = dft.KROKS(cell, cell.make_kpts(spec['kmesh']), xc=spec['xc'])
    if spec['backend'] != 'FFTDF':
        method = mf.density_fit if spec['backend'] == 'GDF' else mf.mix_density_fit
        mf = method(auxbasis='weigend')
        mf.grids.level = 1
        mf.small_rho_cutoff = 0
    if spec.get('method', 'AOCSCF') == 'AOCSCF':
        mf = mf.average_occ()
    mf.conv_tol, mf.conv_tol_grad, mf.max_cycle = 1e-10, 1e-6, spec.get('max_cycle', 150)
    mf.level_shift = spec.get('level_shift', 0.0)
    mf.diis_space = spec.get('diis_space', 8)
    mf.chkfile = None
    return mf


def response_diagnostics(mf, dm):
    multi = isinstance(mf, pbc.KAverageOccupationROKS)
    c = np.asarray(mf.mo_coeff)
    occ = np.asarray(mf.mo_occ)
    cs, os = (c, occ) if multi else (c[None], occ[None])
    rng = np.random.default_rng(20261123)
    rotations, delta = [], [[], []]
    complex_probe = multi or np.max(abs(mf.kpt)) > 1e-9
    for ck, ok in zip(cs, os):
        trial = rng.normal(size=(len(ok), len(ok)))
        if complex_probe:
            trial = trial + 1j * rng.normal(size=trial.shape)
        kappa = (trial - trial.conj().T) * 0.01
        rotations.append(kappa)
        for spin, fs in enumerate([(ok > 0).astype(float), (ok == 2).astype(float)]):
            delta[spin].append(ck @ (kappa * fs[None, :] - fs[:, None] * kappa) @ ck.conj().T)
    delta = np.asarray(delta)
    if not multi:
        delta = delta[:, 0]
    with_j = mf.gen_response(hermi=1)
    without_j = mf.gen_response(hermi=1, with_j=False)
    result = {}
    points = mf.kpts if multi else mf.kpt
    j = mf.get_j(mf.cell, delta.sum(axis=0), 1, points)
    pred = with_j(delta)
    for eps in (1e-4, 1e-5, 1e-6):
        cp = np.asarray([ck @ expm(eps * k) for ck, k in zip(cs, rotations)])
        cm = np.asarray([ck @ expm(-eps * k) for ck, k in zip(cs, rotations)])
        if not multi:
            cp, cm = cp[0], cm[0]
        dp, dminus = mf.make_rdm1(cp, occ), mf.make_rdm1(cm, occ)
        fd = (mf.get_veff(dm=dp) - mf.get_veff(dm=dminus)) / (2 * eps)
        result[str(eps)] = dict(
            with_j=float(np.max(abs(fd - pred))),
            without_j=float(np.max(abs(fd - np.asarray((j, j)) - without_j(delta)))),
        )
    spin_occ = (occ > 0, occ == 2)
    spin_error = float(np.max(abs(mf.gen_response((c, c), spin_occ, hermi=1)(delta) - pred)))
    batch = np.stack((delta, delta * 0.37), axis=1)
    batch_error = float(np.max(abs(with_j(batch)[:, 0] - pred)))
    return dict(
        finite_difference=result,
        spin_layout_error=spin_error,
        batch_error=batch_error,
        perturbation_imag=float(np.max(abs(delta.imag))),
    )


def run_case(spec, directory, extra=True):
    start = time.perf_counter()
    mf = make_mf(spec, directory / 'logs' / f'{spec["name"]}.log')
    record = dict(input=spec)
    try:
        mf.run()
        record.update(
            converged=bool(mf.converged),
            cycles=int(mf.cycles),
            e_avg_occ=float(mf.e_avg_occ),
            e_high_spin=float(mf.e_tot),
            nao=int(mf.cell.nao_nr()),
        )
        if not mf.converged:
            record['status'] = 'SCF_NOT_CONVERGED'
            return record
        dm = mf.make_rdm1()
        total = dm.sum(axis=0)
        avg = reference(mf, False)
        hs = reference(mf, True)
        record['avg_reference_error'] = abs(float(avg.energy_tot(dm=total)) - mf.e_avg_occ)
        record['hs_reference_error'] = abs(float(hs.energy_tot(dm=dm)) - mf.e_tot)
        multi = isinstance(mf, pbc.KAverageOccupationROKS)
        nk = len(mf.kpts) if multi else 1
        s, h = np.asarray(mf.get_ovlp()), np.asarray(mf.get_hcore())
        ne = np.einsum('...ij,...ji->...', total, s).sum().real / nk
        spin = np.einsum('...ij,...ji->...', dm[0] - dm[1], s).sum().real / nk
        record.update(
            electrons_per_cell=float(ne),
            magnetization_per_cell=float(spin),
            electron_count_error=float(abs(ne - mf.cell.tot_electrons(nk) / nk)),
            spin_count_error=float(abs(spin - spec['spin_per_cell'])),
            density_imag=float(np.max(abs(dm.imag))),
            density_hermiticity=float(np.max(abs(dm - dm.conj().swapaxes(-1, -2)))),
        )
        v = mf.get_veff(dm=dm)
        cs, os, fs, ss = (
            (mf.mo_coeff, mf.mo_occ, h + v[0], s) if multi else ([mf.mo_coeff], [mf.mo_occ], [h + v[0]], [s])
        )
        orth, stationarity = [], []
        for ck, ok, fk, sk in zip(cs, os, fs, ss):
            orth.append(float(np.max(abs(ck.conj().T @ sk @ ck - np.eye(len(ok))))))
            mask = ok[:, None] != ok[None, :]
            stationarity.append(float(np.max(abs((ck.conj().T @ fk @ ck)[mask]))) if mask.any() else 0.0)
        record.update(
            orthogonality_error=max(orth),
            stationary_block_error=max(stationarity),
            equal_spin_potential_error=float(np.max(abs(v[0] - v[1]))),
        )
        if extra:
            band = mf.cell.get_abs_kpts([0.13, 0.07, 0.02])
            e, c = mf.get_bands(band)
            if multi:
                hb, sb = mf.get_hcore(kpts=[band])[0], mf.get_ovlp(kpts=[band])[0]
            else:
                hb, sb = mf.get_hcore(kpt=band), mf.get_ovlp(kpt=band)
            vb = mf.get_veff(dm=dm, kpts_band=np.asarray([band]))[0][0]
            record['band_residual'] = float(np.max(abs((hb + vb) @ c - (sb @ c) * e)))
            record['response'] = response_diagnostics(mf, dm)
        if spec['spin_per_cell'] == 0:
            avg.run()
            record['independent_rks_converged'] = bool(avg.converged)
            record['independent_rks_energy_error'] = float(abs(avg.e_tot - mf.e_avg_occ))
            record['closed_shell_hs_avg_gap'] = float(abs(mf.e_tot - mf.e_avg_occ))
        limits = dict(
            reference=max(record['avg_reference_error'], record['hs_reference_error']) < 1e-8,
            counts=max(record['electron_count_error'], record['spin_count_error']) < 1e-7,
            stationarity=record['stationary_block_error'] < 3e-6,
            orthogonality=record['orthogonality_error'] < 1e-10,
        )
        if extra:
            errors = record['response']['finite_difference']['1e-05']
            limits.update(bands=record['band_residual'] < 1e-9, response=max(errors.values()) < 2e-7)
        if spec['spin_per_cell'] == 0:
            limits['closed_shell'] = (
                record['independent_rks_converged'] and record['independent_rks_energy_error'] < 1e-8
            )
        record.update(checks=limits, status='PASS' if all(limits.values()) else 'CHECK_FAILED')
    except Exception as error:
        import traceback

        record.update(status='ERROR', exception=repr(error), traceback=traceback.format_exc())
    finally:
        record['wall_seconds'] = time.perf_counter() - start
        mf.cell.stdout.flush()
        mf.cell.stdout.close()
    return record


def supercell_check(directory, xc='PBE0'):
    spec = next(c for c in inputs() if c['name'] == 'h4_k3_hse06')
    spec = dict(spec, name='h4_mapping_' + xc.lower(), xc=xc, mesh=[31] * 3)
    mf = make_mf(spec, directory / 'logs' / f'{spec["name"]}.log')
    try:
        # Map a converged primitive-cell state, without independently optimizing
        # the larger symmetry-breaking variational space of the supercell.
        mf.run()
        if not mf.converged:
            raise RuntimeError('Primitive SCF failed for the mapping check')
        dm = mf.make_rdm1()
        cell, phase = k2gamma.get_phase(mf.cell, mf.kpts, kmesh=spec['kmesh'])
        cell.spin = mf.cell.spin
        nao = dm.shape[-1]
        super_dm = np.einsum('Rk,skij,Tk->sRiTj', phase, dm, phase.conj()).reshape(2, 3 * nao, 3 * nao)
        imag = float(np.max(abs(super_dm.imag)))
        if imag > 1e-10:
            raise RuntimeError(f'Mapped Gamma density not real: {imag}')
        gamma = dft.ROKS(cell, xc=xc).average_occ()
        super_dm = super_dm.real
        avg_diff = float(mf.e_avg_occ - gamma.energy_tot(dm=super_dm) / 3)
        hs_diff = float(mf.e_tot - reference(gamma, True).energy_tot(dm=super_dm) / 3)
        return dict(
            status='PASS' if max(abs(avg_diff), abs(hs_diff)) < 1e-8 else 'CHECK_FAILED',
            xc=xc,
            primitive_input=spec,
            avg_difference=avg_diff,
            hs_difference=hs_diff,
            mapped_imaginary=imag,
            primitive_converged=bool(mf.converged),
        )
    finally:
        mf.cell.stdout.flush()
        mf.cell.stdout.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cases', nargs='*')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--convergence', action='store_true')
    parser.add_argument('--mapping', action='store_true')
    parser.add_argument(
        '--stabilization', action='store_true', help='Also record the OH/PBE level-shift convergence attempt'
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'logs').mkdir(exist_ok=True)
    lib.num_threads(args.threads)
    result_file = args.output / 'results.json'
    results = (
        json.loads(result_file.read_text()) if result_file.exists() else dict(cases=[], convergence=[], mapping=[])
    )
    environment = environment_metadata(args.threads)
    if (
        results.get('environment', {}).get('source_sha256', environment['source_sha256'])
        != environment['source_sha256']
    ):
        raise RuntimeError('Output contains another source revision; use a fresh output directory')
    results['environment'] = environment

    def encode_numpy(value):
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f'Unexpected result value: {type(value)}')

    def save():
        result_file.write_text(json.dumps(results, ensure_ascii=False, indent=2, default=encode_numpy))

    for spec in inputs():
        if args.cases and spec['name'] not in args.cases:
            continue
        print('START', spec['name'], flush=True)
        record = run_case(spec, args.output)
        results['cases'] = [r for r in results['cases'] if r['input']['name'] != spec['name']] + [record]
        save()
        print(
            'DONE',
            spec['name'],
            record['status'],
            round(record['wall_seconds'], 2),
            record.get('e_avg_occ'),
            record.get('exception', ''),
            flush=True,
        )
    if args.convergence:
        for name, meshes in [('diamond_k3_pbe', [21, 31, 41]), ('o2_gamma_pbe', [35, 55, 75])]:
            if args.cases and name not in args.cases:
                continue
            results['convergence'] = [
                r
                for r in results['convergence']
                if not r['input']['name'].startswith(name + '_mesh') or r['input']['mesh'][0] in meshes
            ]
            base = next(s for s in inputs() if s['name'] == name)
            for mesh in meshes:
                spec = dict(base, name=f'{name}_mesh{mesh}', mesh=[mesh] * 3)
                print('START', spec['name'], flush=True)
                record = run_case(spec, args.output, extra=False)
                results['convergence'] = [r for r in results['convergence'] if r['input']['name'] != spec['name']] + [
                    record
                ]
                save()
                print('DONE', spec['name'], record['status'], round(record['wall_seconds'], 2), flush=True)
    if args.mapping:
        for xc in ['LDA,VWN', 'PBE0']:
            print('START mapping', xc, flush=True)
            record = supercell_check(args.output, xc)
            results['mapping'] = [r for r in results['mapping'] if r['xc'] != xc] + [record]
            save()
            print('DONE mapping', xc, record['status'], flush=True)
    if args.stabilization:
        base = next(s for s in inputs() if s['name'] == 'oh_gamma_pbe')
        spec = dict(base, name='oh_gamma_pbe_levelshift', level_shift=0.3, diis_space=12, max_cycle=200)
        print('START', spec['name'], flush=True)
        record = run_case(spec, args.output)
        (args.output / 'stabilization_oh.json').write_text(json.dumps(record, indent=2, default=encode_numpy))
        print('DONE', spec['name'], record['status'], flush=True)
    save()


if __name__ == '__main__':
    main()
