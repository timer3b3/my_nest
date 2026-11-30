#!/usr/bin/env python
# Copyright 2026 The NEST Developers. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

"""Controlled OH calculations with orbital tracking, plus a bent NH2 doublet.

The paired cases vary method, functional, backend, or box symmetry. Rectangular
boxes also change periodic-image and quadrature errors; inspect the measured
core-Hamiltonian pi splitting instead of assuming degeneracy was removed.
"""

import argparse
import copy
import hashlib
import importlib.util
import json
import time
import traceback
from pathlib import Path

import numpy as np
from pyscf import lib
from scipy.linalg import eigh

from nest.aocscf import pbc


def validation_module():
    path = Path(__file__).with_name('07_validate_periodic_systems.py')
    spec = importlib.util.spec_from_file_location('periodic_validation', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def inputs(validation):
    base = copy.deepcopy(next(s for s in validation.inputs() if s['name'] == 'oh_gamma_pbe'))
    rectangle = copy.deepcopy(base['cell'])
    rectangle['a'] = np.diag([6.0, 6.2, 6.0]).tolist()
    nh2 = dict(
        a=(np.eye(3) * 6).tolist(),
        unit='Angstrom',
        basis='gth-szv',
        pseudo='gth-pbe',
        atom='N 3 3 3; H 2.24 3 3.60; H 3.76 3 3.60',
    )
    return [
        dict(base, name='C01_oh_fft_pbe_avg'),
        dict(base, name='C02_oh_fft_pbe_roks', method='ROKS'),
        dict(base, name='C03_oh_fft_pbe0_avg', xc='PBE0'),
        dict(base, name='C04_oh_rect_pbe_avg', cell=rectangle, mesh=[61, 63, 61]),
        dict(base, name='C05_oh_rect_pbe_roks', cell=rectangle, mesh=[61, 63, 61], method='ROKS'),
        dict(base, name='C06_oh_mdf_pbe_avg', backend='MDF'),
        dict(base, name='C07_oh_mdf_pbe0_avg', backend='MDF', xc='PBE0'),
        dict(base, name='C08_nh2_fft_pbe_avg', cell=nh2),
    ]


def make_tracker(mf, history, is_oh):
    s, h = mf.get_ovlp(), mf.get_hcore()
    eig, vec = eigh(s)
    sqrt_s = (vec * np.sqrt(eig)) @ vec.conj().T
    labels = mf.cell.ao_labels()
    pi_aos = (
        [
            i
            for i, label in enumerate(labels)
            if 'O ' in label and (label.strip().endswith('px') or label.strip().endswith('py'))
        ]
        if is_oh
        else []
    )
    previous = [None]
    if is_oh and len(pi_aos) != 2:
        raise RuntimeError(f'Expected two oxygen pi AO labels, found {pi_aos}: {labels}')
    averages = isinstance(mf, pbc.PBCAverageOccupationROKS)

    def callback(env):
        c, occ, dm = env['mo_coeff'], env['mo_occ'], env['dm']
        v = np.asarray(env['vhf'])
        fspin = h + v
        physical = fspin[0] if averages else 0.5 * (fspin[0] + fspin[1])
        fm = c.conj().T @ physical @ c
        entry = dict(
            cycle=int(env['cycle'] + 1),
            energy=float(env['e_tot']),
            energy_change=float(env['e_tot'] - env['last_hf_e']),
            gradient=float(env['norm_gorb']),
            ao_density_change=float(env['norm_ddm']),
            orthogonal_density_change=float(
                np.linalg.norm(np.asarray([sqrt_s @ x @ sqrt_s for x in dm - env['dm_last']]))
            ),
            occupations=occ.tolist(),
            scf_eigenvalues=np.asarray(env['mo_energy']).tolist(),
            physical_fock_diagonal=np.diag(fm).real.tolist(),
        )
        indices = np.array([], dtype=int)
        if pi_aos:
            weights = np.sum(abs((sqrt_s @ c)[pi_aos]) ** 2, axis=0)
            indices = np.flatnonzero(weights > 0.8)
            entry.update(pi_indices=indices.tolist(), pi_weights=weights.tolist(), pi_occupations=occ[indices].tolist())
            double, single = [i for i in indices if occ[i] == 2], [i for i in indices if occ[i] == 1]
            if len(double) == len(single) == 1:
                entry['pi_double_minus_single'] = float((fm[double[0], double[0]] - fm[single[0], single[0]]).real)
                entry['beta_pi_double_minus_single'] = float(
                    (
                        c[:, double[0]].conj() @ fspin[1] @ c[:, double[0]]
                        - c[:, single[0]].conj() @ fspin[1] @ c[:, single[0]]
                    ).real
                )
            if previous[0] is not None:
                old_c, old_occ, old_pi = previous[0]
                overlaps = abs(old_c.conj().T @ s @ c) ** 2
                entry['squared_mo_overlaps'] = overlaps.tolist()
                old_double = [i for i in old_pi if old_occ[i] == 2]
                if len(old_double) == len(single) == 1:
                    entry['old_pi_double_to_new_single_overlap'] = float(overlaps[old_double[0], single[0]])
        previous[0] = (c.copy(), occ.copy(), indices.copy())
        history.append(entry)

    horth = (vec / np.sqrt(eig)).conj().T @ h @ (vec / np.sqrt(eig))
    core_split = None
    if len(pi_aos) == 2:
        # Orthogonal AO pi subspace, not SCF orbital energies.
        inv_sqrt = (vec / np.sqrt(eig)) @ vec.conj().T
        block = (inv_sqrt @ h @ inv_sqrt)[np.ix_(pi_aos, pi_aos)]
        core_split = float(np.ptp(np.linalg.eigvalsh(block)))
    return callback, dict(
        ao_labels=labels,
        pi_ao_indices=pi_aos,
        core_pi_splitting=core_split,
        core_eigenvalues=np.linalg.eigvalsh(horth).tolist(),
    )


def run_control(spec, directory, validation):
    start = time.perf_counter()
    mf = validation.make_mf(spec, directory / 'logs' / f'{spec["name"]}.log')
    record, history = dict(input=spec), []
    try:
        callback, details = make_tracker(mf, history, spec['name'].startswith('C0') and 'oh_' in spec['name'])
        record.update(details)
        mf.run(callback=callback)
        record.update(
            converged=bool(mf.converged),
            cycles=int(mf.cycles),
            e_reported=float(mf.e_tot),
            e_avg_occ=getattr(mf, 'e_avg_occ', None),
            status='SCF_CONVERGED' if mf.converged else 'SCF_NOT_CONVERGED',
        )
        dm, s = mf.make_rdm1(), mf.get_ovlp()
        count = np.einsum('sij,ji->s', dm, s).real
        record['electron_counts'] = count.tolist()
        record['count_error'] = float(np.max(abs(count - np.asarray(mf.nelec))))
        record['same_density_reference_error'] = float(abs(validation.reference(mf, True).energy_tot(dm=dm) - mf.e_tot))
        if getattr(mf, 'e_avg_occ', None) is not None:
            record['average_reference_error'] = float(
                abs(validation.reference(mf, False).energy_tot(dm=dm.sum(axis=0)) - mf.e_avg_occ)
            )
        final_c, occ = mf.mo_coeff, np.asarray(mf.mo_occ)
        record['orthogonality_error'] = float(np.max(abs(final_c.conj().T @ s @ final_c - np.eye(len(occ)))))
        if isinstance(mf, pbc.PBCAverageOccupationROKS):
            f = mf.get_hcore() + mf.get_veff(dm=dm)[0]
            fm = final_c.conj().T @ f @ final_c
            mask = occ[:, None] != occ[None, :]
            record['stationary_block_error'] = float(np.max(abs(fm[mask])))
            if mf.converged:
                record['response'] = validation.response_diagnostics(mf, dm)
                checks = [
                    record['stationary_block_error'] < 3e-6,
                    max(record['response']['finite_difference']['1e-05'].values()) < 2e-7,
                ]
            else:
                checks = []
        else:
            checks = []
        if mf.converged:
            checks += [
                record['count_error'] < 1e-7,
                record['same_density_reference_error'] < 1e-8,
                record.get('average_reference_error', 0.0) < 1e-8,
                record['orthogonality_error'] < 1e-10,
            ]
            record['status'] = 'PASS' if all(checks) else 'CHECK_FAILED'
        inversions = [x['pi_double_minus_single'] for x in history if 'pi_double_minus_single' in x]
        swaps = [
            x['old_pi_double_to_new_single_overlap'] for x in history if 'old_pi_double_to_new_single_overlap' in x
        ]
        record['trajectory_summary'] = dict(
            recorded_cycles=len(history),
            inversion_positive_count=sum(x > 1e-6 for x in inversions),
            pi_double_minus_single_min=min(inversions, default=None),
            pi_double_minus_single_max=max(inversions, default=None),
            near_exchange_count=sum(x > 0.9 for x in swaps),
            max_old_double_to_new_single_overlap=max(swaps, default=None),
        )
    except Exception as error:
        record.update(status='ERROR', exception=repr(error), traceback=traceback.format_exc())
    finally:
        record['iterations'] = history
        record['wall_seconds'] = time.perf_counter() - start
        mf.cell.stdout.flush()
        mf.cell.stdout.close()
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--cases', nargs='*')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'logs').mkdir(exist_ok=True)
    lib.num_threads(1)
    validation = validation_module()
    path = args.output / 'oh_controls.json'
    data = json.loads(path.read_text()) if path.exists() else dict(cases=[])
    environment = validation.environment_metadata(1)
    environment['control_script_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if data.get('environment', {}).get('source_sha256', environment['source_sha256']) != environment['source_sha256']:
        raise RuntimeError('Output contains another source revision; use a fresh output directory')
    data['environment'] = environment
    for spec in inputs(validation):
        if args.cases and spec['name'] not in args.cases:
            continue
        print('START', spec['name'], flush=True)
        record = run_control(spec, args.output, validation)
        data['cases'] = [r for r in data['cases'] if r['input']['name'] != spec['name']] + [record]
        path.write_text(json.dumps(data, indent=2, default=lambda x: x.item()))
        print(
            'DONE',
            spec['name'],
            record['status'],
            record.get('cycles'),
            record.get('e_avg_occ'),
            record.get('exception', ''),
            flush=True,
        )


if __name__ == '__main__':
    main()
