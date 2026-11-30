"""Fixed-geometry PBC-NT-TDA solid benchmarks. Run once per case; see review report."""

import argparse
import json
from functools import cache
from itertools import product
from pathlib import Path

import numpy as np
import scipy
from scipy.linalg import null_space
from scipy.constants import physical_constants
import pyscf
from pyscf.pbc import dft, gto
from pyscf.pbc.tools.k2gamma import get_phase

import nest
from nest.nttda import WannierNTTDA

EV = physical_constants['Hartree energy in eV'][0]
FCC = (np.ones((3, 3)) - np.eye(3)) / 2
SPINS = (-1, 0, 1)


def reference(system, size, mesh, basis):
    if system == 'can':
        a = 5.0  # trial cubic lattice constant, Angstrom
        lattice = a * FCC
        atoms = [('Ca', [0, 0, 0]), ('N', [a / 2, 0, 0])]
        basis = {'Ca': 'gth-szv-molopt-sr', 'N': basis}
        # Avoid high-symmetry degeneracies in this two-point electronic test.
        scaled = [[0.137, 0.083, -0.043], [-0.363, 0.083, -0.043]]
    else:
        a = 3.567 if system == 'nv' else 4.36
        lattice = size * a * FCC
        atoms = []
        # Carbon neighbors of the vacant origin are in the home-cell trial frame.
        for label, sign in [('A', 1), ('B', -1)]:
            for r in product(range(size), repeat=3):
                zero = not any(r)
                if zero and (system == 'sic' or label == 'A'):
                    continue
                pos = sign * (np.array(r) @ FCC) + (0.25 if label == 'B' else 0)
                symbol = 'Si' if label == 'A' and system == 'sic' else 'C'
                if system == 'nv' and zero:
                    symbol = 'N'
                atoms.append((symbol, a * pos))
        scaled = [[0, 0, 0]] if system == 'nv' else [[0.25] * 3, [-0.25] * 3]
    nk = len(scaled)
    spin = 2 if system == 'can' else 2 * nk
    cell = gto.M(
        atom=atoms,
        a=lattice,
        unit='Angstrom',
        charge=-int(system == 'nv'),
        spin=spin,
        basis=basis,
        pseudo='gth-pbe',
        mesh=[mesh] * 3,
        precision=1e-9,
        max_memory=1200,
        verbose=3,
    )
    if system == 'nv':
        mf = dft.ROKS(cell, xc='PBE', exxdiv=None).average_occ()
    else:
        mf = dft.KROKS(cell, kpts=cell.get_abs_kpts(scaled), xc='PBE', exxdiv=None).average_occ()
    return mf, scaled


def sic_frontier_guess(mf):
    """Prepare a symmetry-balanced density on the time-reversed pair, then release its occupations."""
    seed = mf.copy()
    nclosed = mf.nelec[1] // len(mf.kpts)

    def fill(energies, mo_coeff=None):
        occupations = np.zeros_like(energies)
        for k, order in enumerate(np.argsort(energies, axis=1)):
            occupations[k, order[:nclosed]] = 2
            occupations[k, order[nclosed : nclosed + 2]] = 1
        return occupations

    seed.get_occ = fill
    seed.set(conv_tol=1e-10, conv_tol_grad=3e-7, max_cycle=40).kernel()
    if not seed.converged:
        raise RuntimeError('SiC frontier density preparation did not converge')
    return seed.make_rdm1()


def scf_record(mf, scaled, *, folded, dm0=None):
    history = []

    def record(env):
        history.append([float(env[key]) for key in ('e_tot', 'norm_gorb', 'norm_ddm')])

    mf.callback = record
    mf.set(conv_tol=1e-13 if folded else 1e-10, conv_tol_grad=1e-9 if folded else 3e-7, max_cycle=150).kernel(dm0=dm0)
    if not mf.converged:
        raise RuntimeError('SCF failed to converge')
    return dict(
        scf_converged=True,
        cycles=len(history),
        scf_history_E_grad_ddm=history,
        reference_Ha=mf.e_tot,
        average_Ha=mf.e_avg_occ,
        natm=mf.cell.natm,
        nao=mf.cell.nao,
        electrons_per_cell=mf.cell.nelectron,
        bvk_spin=mf.cell.spin / 2,
        occupations=np.asarray(mf.mo_occ).tolist(),
        kpts_scaled=scaled,
        orbital_energies_Ha=np.asarray(mf.mo_energy).tolist(),
        lattice_A=mf.cell.a.tolist(),
        atoms_A=[(mf.cell.atom_symbol(i), pos.tolist()) for i, pos in enumerate(mf.cell.atom_coords(unit='Angstrom'))],
    )


def trace_mode(nc, no, nv):
    q = np.zeros((nc + no, no + nv))
    q[nc:, :no] = np.eye(no) / np.sqrt(no)
    return q.ravel()


def physical_roots(a, q):
    if q is not None:
        frame = null_space(q[None])
        a = frame.conj().T @ a @ frame
    return np.linalg.eigvalsh(a)


def diagnostics(a, e, xy, q=None):
    x = np.stack([v.ravel() for v, _ in xy], axis=1)
    err = float(np.max(np.linalg.norm(a @ x - x * e, axis=0)))
    herm = float(np.max(abs(a - a.conj().T)))
    result = dict(energies_eV=(e * EV).tolist(), dimension=len(a), max_eigen_residual_Ha=err, hermiticity_Ha=herm)
    if err > 2e-7 or herm > 1e-10:
        raise AssertionError(result)
    if q is not None:
        result['raw_ZEET_Ha'] = float(np.linalg.norm(a @ q))
        result['rotation_overlap'] = float(abs(q @ x).max())
        if result['raw_ZEET_Ha'] > 1e-11 or result['rotation_overlap'] > 1e-8:
            raise AssertionError(result)
    return result


def nv_response(mf):
    occ, en = mf.mo_occ, mf.mo_energy
    closed, virtual = np.where(occ == 2)[0], np.where(occ == 0)[0]
    # Include complete near-degenerate shells at both window boundaries.
    c = closed[en[closed] >= np.sort(en[closed])[-3] - 1e-5]
    v = virtual[en[virtual] <= np.sort(en[virtual])[2] + 1e-5]
    o = np.where(occ == 1)[0]
    frozen = np.setdiff1d(np.arange(len(occ)), np.r_[c, o, v]).tolist()
    result = dict(active_indices=[c.tolist(), o.tolist(), v.tolist()])
    for ds in SPINS:
        td = mf.NTTDA(frozen=frozen).set(deltaS=ds, conv_tol=1e-9, max_cycle=180)
        a = td.get_ab()
        q = trace_mode(len(c), len(o), len(v)) if ds == -1 else None
        # Dense checks use an independent MO-integral matrix. Solve all active
        # roots in a complete initial space to avoid cutting degenerate multiplets.
        e, xy = td.kernel(x0=np.eye(len(a)), nstates=len(a) - int(q is not None))
        if not np.all(td.converged):
            raise AssertionError('Unconverged response roots')
        data = diagnostics(a, e, xy, q)
        data['dense_spectrum_error_Ha'] = float(max(abs(e - physical_roots(a, q))))
        if data['dense_spectrum_error_Ha'] > 1e-8:
            raise AssertionError(data)
        if ds == 0:
            scalar = len(c) * (len(o) + len(v))
            weights = np.array([abs(x[scalar]) ** 2 for x, _ in xy])
            ref = int(weights.argmax())
            targets = np.where(e > e[ref] + 1e-7)[0]
            f = td.oscillator_strength(ref=ref + 1, state=targets + 1)
            data.update(
                reference_root=ref + 1,
                reference_weight=float(weights[ref]),
                targets=(targets + 1).tolist(),
                gaps_eV=((e[targets] - e[ref]) * EV).tolist(),
                oscillator_strength=f.tolist(),
            )
            loc = td.localization(state=[ref + 1])
            data['open_shell_ipr_Bohr-3'] = float(loc['open_shell_ipr'])
        result[str(ds)] = data
    return result


def divacancy_trials(cell):
    """p orbitals pointing from the six first neighbors towards the two vacancies."""
    pos = cell.atom_coords(unit='Angstrom')
    orbitals = []
    neighbor_aos = []
    for element, center in [('C', np.zeros(3)), ('Si', np.full(3, 4.36 / 4))]:
        ids = [
            i
            for i in range(cell.natm)
            if cell.atom_symbol(i) == element and abs(np.linalg.norm(pos[i] - center) - 4.36 * np.sqrt(3) / 4) < 1e-6
        ]
        if len(ids) != 3:
            raise ValueError(f'Expected three {element} dangling bonds')
        columns = np.zeros((cell.nao, 3))
        for j, i in enumerate(ids):
            direction = center - pos[i]
            direction /= np.linalg.norm(direction)
            start, stop = cell.aoslice_by_atom()[i, 2:]
            neighbor_aos.extend(range(start, stop))
            # Use the first radial p shell in the contracted AO basis.
            labels = cell.ao_labels(fmt=False)[start:stop]
            for d, axis in enumerate('xyz'):
                idx = next(l for l, label in enumerate(labels) if label[2].endswith('p') and label[3] == axis)
                columns[start + idx, j] = direction[d]
        orbitals.append(columns)
    sym = np.array([[1, 1, 1], [2, -1, -1], [0, 1, -1]]).T
    return np.column_stack((orbitals[0] @ sym, orbitals[1].sum(axis=1))), neighbor_aos


def sic_response(mf, edge_window=False, closed_edge=False):
    trials, ids = divacancy_trials(mf.cell)
    occupations = [2, 1, 1, 0]
    if edge_window or closed_edge:
        # Restrict the trial functions to three frontier closed/virtual bands
        # per sector (including complete degenerate shells), retaining all open bands.
        projected = []
        for c, occ, en, s in zip(mf.mo_coeff, mf.mo_occ, mf.mo_energy, mf.get_ovlp()):
            lower = np.sort(en[occ == 2])[-3]
            upper = np.sort(en[occ == 0])[2]
            if closed_edge:
                upper = np.inf
            win = (occ == 1) | ((occ == 2) & (en >= lower - 1e-5)) | ((occ == 0) & (en <= upper + 1e-5))
            bands = c[:, win]
            projected.append(bands @ (bands.conj().T @ s @ trials))
        trials = np.array(projected)
    td = WannierNTTDA.from_trials(mf, trials, occupations)
    rng = np.random.default_rng(2026)
    other = mf.copy()
    rotated = []
    for c, occ in zip(mf.mo_coeff, mf.mo_occ):
        u = np.zeros((len(occ), len(occ)), dtype=complex)
        for n in (2, 1, 0):
            ii = np.flatnonzero(occ == n)
            shape = (len(ii), len(ii))
            u[np.ix_(ii, ii)] = np.linalg.qr(rng.normal(size=shape) + 1j * rng.normal(size=shape))[0]
        rotated.append(c @ u)
    other.mo_coeff = np.array(rotated)
    td2 = WannierNTTDA.from_trials(other, trials, occupations)
    # Each gauge has a fixed SCF density, Wannier frame and scalar potential.
    # Reuse its integrals across spin channels while exercising both public solvers.
    for solver in (td, td2):
        solver.reference_matrices = cache(solver.reference_matrices)
    # In the orthonormal Bloch AO basis, Fourier-transform to the home cell
    # and count the weight on its six first-neighbor atoms (out of all BvK atoms).
    wf = []
    for s, c, u in zip(mf.get_ovlp(), mf.mo_coeff, td.u):
        val, vec = np.linalg.eigh(s)
        wf.append((vec * np.sqrt(val)) @ vec.conj().T @ c @ u)
    local_weight = (abs(np.mean(wf, axis=0)[ids]) ** 2).sum(axis=0)
    result = dict(local_spin=td.local_spin, home_neighbor_lowdin_weights=local_weight.tolist())
    for ds in SPINS:
        a = td.set(deltaS=ds).get_ab()
        b = td2.set(deltaS=ds).get_ab()
        e, xy = td.kernel(nstates=len(a))
        q = td.zeet_vector() if ds == -1 else None
        data = diagnostics(a, e, xy, q)
        if ds == 0:
            # One closed, two open, one virtual: first two amplitudes are CO;
            # the scalar reference follows the CO and CV amplitudes.
            data['closed_to_open_weights'] = [float(np.linalg.norm(x[:2]) ** 2) for x, _ in xy]
            data['scalar_weights'] = [float(abs(x[3]) ** 2) for x, _ in xy]
        data['gauge_matrix_error_Ha'] = float(np.max(abs(b - a)))
        data['gauge_spectrum_error_Ha'] = float(np.max(abs(physical_roots(b, q) - e)))
        if max(data['gauge_matrix_error_Ha'], data['gauge_spectrum_error_Ha']) > 1e-11:
            raise AssertionError(data)
        result[str(ds)] = data
    return result


def can_response(mf):
    td = mf.NTTDA()
    # Fold the converged periodic density into a doubled cell at the same twist.
    scell, phase = get_phase(mf.cell, mf.kpts, kmesh=[2, 1, 1])
    scell.mesh = np.asarray(mf.cell.mesh) * [2, 1, 1]
    sc = dft.ROKS(scell, kpt=mf.kpts[0], xc=mf.xc, exxdiv=None).average_occ()
    mo = np.einsum('Rk,kai->Raki', phase, mf.mo_coeff).reshape(scell.nao, -1)
    occ = np.asarray(mf.mo_occ).ravel()
    sc.set(conv_tol=1e-13, conv_tol_grad=1e-9, max_cycle=150).kernel(dm0=sc.make_rdm1(mo, occ))
    if not sc.converged:
        raise RuntimeError('Explicit CaN supercell did not converge')
    result = dict(q_scaled=td.qpts.tolist(), supercell_energy_difference_Ha=float(sc.e_tot - 2 * mf.e_tot))
    pop = np.zeros(mf.cell.nao)
    for s, c, occ in zip(mf.get_ovlp(), mf.mo_coeff, mf.mo_occ):
        val, vec = np.linalg.eigh(s)
        open_ao = (vec * np.sqrt(val)) @ vec.conj().T @ c[:, occ == 1]
        pop += (abs(open_ao) ** 2).sum(axis=1) / len(mf.kpts)
    result['spin_population_per_formula'] = {
        mf.cell.atom_symbol(i): float(pop[start:stop].sum())
        for i, (_, _, start, stop) in enumerate(mf.cell.aoslice_by_atom())
    }
    if abs(result['supercell_energy_difference_Ha']) > 3e-9:
        raise AssertionError(result)
    for ds in SPINS:
        raw = td.set(deltaS=ds).get_ab(q=None)
        es, xy = td.kernel(nstates=max(map(len, raw.values())))
        blocks = {}
        for iq, a in raw.items():
            q = td.zeet_vector() if ds == -1 and iq == 0 else None
            blocks[str(iq)] = diagnostics(a, es[iq], xy[iq], q)
        sc_a = sc.NTTDA().set(deltaS=ds).get_ab()
        counts = [np.count_nonzero(sc.mo_occ == n) for n in (2, 1, 0)]
        sc_e = physical_roots(sc_a, trace_mode(*counts) if ds == -1 else None)
        union = np.sort(np.concatenate(list(es.values())))
        err = float(np.max(abs(sc_e - union)))
        if err > 3e-9:
            raise AssertionError(f'CaN folded spectrum differs by {err} Ha')
        result[str(ds)] = dict(blocks=blocks, supercell_spectrum_error_Ha=err)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('system', choices=['nv', 'sic', 'can'])
    p.add_argument('--size', type=int, default=2, help='Primitive cells per defect-supercell edge')
    p.add_argument('--mesh', type=int, default=25)
    p.add_argument('--basis', choices=['gth-szv', 'gth-dzvp'], default='gth-szv')
    windows = p.add_mutually_exclusive_group()
    windows.add_argument('--edge-window', action='store_true', help='Restrict SiC closed and virtual trial sectors')
    windows.add_argument('--closed-edge', action='store_true', help='Restrict only the SiC closed trial sector')
    p.add_argument('--frontier-seed', action='store_true', help='Prepare a balanced SiC density before ordinary SCF')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if args.mesh < 3 or (args.system != 'can' and args.size < 2):
        p.error('Use a mesh of at least 3 and a defect supercell of at least two primitive cells per edge')
    if (args.edge_window or args.closed_edge or args.frontier_seed) and args.system != 'sic':
        p.error('Trial windows and the frontier seed are defined only for sic')
    mf, scaled = reference(args.system, args.size, args.mesh, args.basis)
    data = dict(
        system=args.system,
        mesh=args.mesh,
        size=args.size if args.system != 'can' else 1,
        basis=mf.cell.basis,
        xc=mf.xc,
        pseudopotential=mf.cell.pseudo,
        EV_per_Ha=EV,
        versions=dict(nest=nest.__version__, pyscf=pyscf.__version__, numpy=np.__version__, scipy=scipy.__version__),
    )
    dm0 = sic_frontier_guess(mf) if args.frontier_seed else None
    data.update(scf_record(mf, scaled, folded=args.system == 'can', dm0=dm0))
    print('SCF complete', data['reference_Ha'], 'occupations', data['occupations'], flush=True)
    if args.system == 'sic':
        data['frontier_seed'] = args.frontier_seed
        data['edge_window'] = args.edge_window
        data['closed_edge'] = args.closed_edge
        data['response'] = sic_response(mf, args.edge_window, args.closed_edge)
    else:
        data['response'] = {'nv': nv_response, 'can': can_response}[args.system](mf)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    print('Verified', args.out)


if __name__ == '__main__':
    main()
