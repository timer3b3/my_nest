# NEST

### Noncollinear Electronic Structure Theory

NEST is an open-source framework for developing methods based on noncollinear electronic structure theory.
It is built on top of the PySCF electronic structure package.

## Framework

```text
                                 PySCF
                                   │
                                   ▼
                                 NEST
                    (Multicollinear Framework)
                                   │
        ┌──────────────────────────┼──────────────────────────┐
        │                          │                          │
        ▼                          ▼                          ▼
       GKS                        UKS                        ROKS
        │                          │                          │
        ▼                          ▼                          ▼
Noncollinear TDDFT         Noncollinear SF-TDDFT      Noncollinear Tensor TDA
                                   ├── Gradients            ├── Gradients
                                   ├── Oscillator strengths ├── Oscillator strengths
                                   ├── NADC                 ├── NADC (in progress)
                                   └── SOC                  └── SOC
```

## Features

- Noncollinear DFT

  A general framework for extending collinear density functionals to noncollinear systems using the multicollinear approach.

- Periodic average-occupation SCF (PBC-AOCSCF)

  Single-k ROKS for three-dimensional cells with integer charge, and full
  equal-weight multi-k KROKS for neutral cells, with integer 2/1/0 occupations.
  The orbitals minimize the spin-averaged energy, stored as `e_avg_occ`; `e_tot` reports the high-spin energy on those
  orbitals. Includes average-potential bands and q=0 density response, with FFTDF,
  GDF and MDF backends. For full-rank orbitals on matching FFTDF and uniform XC
  meshes, `mf.nuc_grad_method().kernel()` returns the fixed-lattice nuclear
  gradient of `e_tot` in Ha/Bohr per input cell. The gradient supports Coulomb
  and GTH potentials, HF, LDA, GGA, kinetic-energy-density meta-GGA and hybrid
  functionals including range-separated exchange. Periodic Newton/SGM, smearing,
  irreducible k-point symmetry, X2C and multigrid are not supported.
  Gamma-point calculations use real densities; general nonzero k points support
  complex orbitals and density probes.

- Noncollinear TDDFT

  A general TDDFT framework applicable to both two-component and four-component noncollinear theories.

- Noncollinear Spin-Flip TDDFT (SF-TDDFT)

  Within the noncollinear TDDFT formalism, SF-TDDFT and conventional spin-conserving TDDFT naturally emerge as two decoupled sectors for collinear reference states.
   
  - Analytic gradients
  - Oscillator strengths
  - Analytic nonadiabatic derivative couplings (NADC)
  - Spin–orbit coupling (SOC)

- Noncollinear Tensor TDA (NT-TDA)

  NT-TDA is a spin-consistent extension of noncollinear TDDFT that provides a unified treatment of spin-conserving and spin-flip excitations. For an open-shell reference state with total spin S, it can describe target states with total spins S−1 (except for S = 1/2), S, and S+1. All resulting states are free from spin contamination.

  - Molecular analytic gradients for ΔS = −1 and 0 on ROKS and average-occupation ROKS (AOCSCF) references
  - Single-k periodic analytic nuclear gradients for isolated roots in all three spin channels on fixed 3D lattices. Use a matching FFTDF/UniformGrids mesh and a functional providing third XC derivatives. For a converged periodic NT-TDA object, `td.nuc_grad_method().kernel(state=1)` returns the gradient of the first excited-state total energy in Ha/Bohr. State zero selects the high-spin reference. The dense implementation targets small cells.
  - Finite-difference gradients for all three spin channels
  - Oscillator strengths
  - NADC *(in progress)*
  - SOC


## Authors

### Scientific Lead

**Yunlong Xiao**  
Associate Professor, Peking University  
Theory and project direction.  
Email: xiaoyl@pku.edu.cn

### Current Software Lead

**Tai Wang**  
Ph.D. Student, Peking University  
Software development and maintenance.  
Email: wtpeter@pku.edu.cn

### Benchmarking

**Hao Yang**  
Undergraduate Student, Peking University  
Benchmark calculations and validation.

### Module Contributors

| Module | Contributors |
|---------|--------------|
| MCfun (Multicollinear Approach) | Zhichen Pu, Hao Li |
| Noncollinear DFT | Zhichen Pu, Qiming Sun |
| Noncollinear TDDFT | Hao Li, Qiming Sun |
| Noncollinear SF-TDA / SF-TDDFT | Hao Li, Tai Wang |
| Analytic Nuclear Gradients | Hao Li, Tai Wang, Yu Jing |
| Analytic Nonadiabatic Derivative Couplings (NADC) | Yu Jing, Tai Wang |
| Oscillator Strengths | Tai Wang |
| Noncollinear Tensor TDA (NT-TDA) | Tai Wang, Wenxian Qin |
| Spin–Orbit Coupling (SOC) | Tai Wang |
    
## Installation

From the repository root, install NEST and its runtime dependencies in editable
mode:

```bash
python -m pip install -e .
```

Install the test and lint tools for development:

```bash
python -m pip install -e ".[dev]"
```

Importing a feature module registers its methods on the corresponding PySCF
mean-field objects:

```python
from pyscf import gto
from nest import nttda, sftda

mol = gto.M(atom="H 0 0 0; H 0 0 1", spin=2)
uks = mol.UKS(xc="HF")
roks = mol.ROKS(xc="HF")
sf = uks.SFTDA()
nt = roks.NTTDA()
```

See [`examples`](examples) for complete calculations.

For periodic AOCSCF, importing `nest.aocscf` registers the same entry point:

```python
from pyscf.pbc import dft
from nest import aocscf

# cell is a built neutral 3D Cell; kpts is a full equal-weight k-point mesh.
# For multi-k calculations, cell.spin is the BvK total Nalpha - Nbeta.
mf = dft.KROKS(cell, kpts).average_occ().run()
print(mf.e_avg_occ, mf.e_tot)  # energies per input cell
bands, orbitals = mf.get_bands(kpts_band)  # average-potential bands
```

`mf.energy_tot()` continues to evaluate the average-occupation functional, even
after SCF. Degeneracies that cause the native KROHF occupation assignment to
violate the requested electron counts are rejected explicitly. See the
[periodic example](examples/aocscf/06_periodic_average_occupation_scf.py) for a
complete cell definition and spin convention.

For single-k periodic NT-TDA, import `nest.nttda` and use a single wave vector.
For example, for a neutral triplet cell:

```python
from nest import aocscf, nttda
from pyscf.pbc import dft

kpt = cell.get_abs_kpts([0.17, 0.23, 0.11])
mf = dft.ROKS(cell, kpt=kpt, xc="HSE06").density_fit().average_occ().run()
for ds in (-1, 0, 1):
    td = mf.NTTDA().set(deltaS=ds, nstates=3).run()
    print(ds, td.e)  # excitation energies in Hartree
```

Single-k ROKS and average-occupation references support GDF, MDF and FFTDF.
The tested functionals include PBE0, HSE06 and CAM-B3LYP. Use `td.get_ab()`
for the full unprojected matrix in small cells.

For a channel with at least two computed roots, `td.transition_velocity_dipole(ref=1, state=2)`
returns $i\langle 1|\mathbf v|2\rangle$ in atomic units, and `td.oscillator_strength(1, 2)`
returns the dimensionless velocity-gauge strength. Both indices select NT-TDA roots
in this channel and start at 1. The operator includes the GTH nonlocal commutator.
Downward transitions give signed strengths.

`td.analyze()` reports the reference open-shell inverse participation ratio (IPR)
and each root's attachment and detachment IPR. `td.localization(state=[1, 2], mesh=[41]*3)`
returns the same data numerically. Attachment and detachment are the positive and
negative parts of the spin-summed one-body density change from the high-spin reference.
The real-space IPR in Bohr$^{-3}$ equals $1/V$ for a uniform density over volume $V$.
A localized density approaches a finite IPR as the cell grows. A zero density has
undefined IPR (`NaN`).

Single-k charged calculations use PySCF's three-dimensional Ewald electrostatics
with a uniform compensating background. Compare vertical excitations at fixed
charge and geometry across increasing supercell sizes. The leading monopole
energy shift is common to both states. For a localized excitation in cubic cells,
test a fit against $1/L^3$ using the largest cells and track the same root by its
orbital character and IPR. The H₅⁻ benchmark and its numerical tolerances are in
the [periodic property tests](src/nest/nttda/tests/test_pbc_properties.py).

For a converged neutral, collinear highest-weight KROKS or periodic
average-occupation KROKS reference on a full equal-weight mesh, use
`kmf.NTTDA()` for momentum-resolved spectra. Shifted meshes and k-dependent
integer occupations are supported. The spin used in the coupling coefficients
is the total spin of the finite Born–von Kármán crystal.

```python
import numpy as np

td = kmf.NTTDA().set(deltaS=-1)  # also supports 0 and +1
energies, xy = td.kernel(nstates=4)
for iq, q in enumerate(td.qpts):
    print(q, energies[iq])  # fractional reciprocal coordinates, energies in Ha
raw = td.get_ab(q=0)
residual = np.linalg.norm(raw @ td.zeet_vector())
```

`td.kernel(q=iq)` selects one transfer. `td.basis(iq)` gives the sector and
orbital-pair ordering of each normalized amplitude. Excitation energies refer
to the high-spin reference, and `td.e_tot[iq]` includes the extensive reference
energy `len(kmf.kpts)*kmf.e_tot`. The implementation diagonalizes dense Q blocks
and stores the momentum-conserving spin kernel for small finite meshes.

For a local defect on the same full mesh, use `kmf.WannierNTTDA(U)` with
orthonormal MO-to-Wannier columns of shape `(nk, nmo, nwann)` aligned to one
center. Alternatively, project localized AO trial columns into specified
occupation sectors. For a triplet center with one closed, two open and one
virtual trial orbital:

```python
from nest.nttda import WannierNTTDA

td = WannierNTTDA.from_trials(kmf, trials, [2, 1, 1, 0])
raw = td.set(deltaS=-1).get_ab()
residual = np.linalg.norm(raw @ td.zeet_vector())
for ds in (-1, 0, 1):
    energies, xy = td.set(deltaS=ds).kernel(nstates=4)
    print(ds, td.local_spin, energies)  # onsite excitation energies in Ha
```

The local spin is half the number of singly occupied Wannier orbitals. The
solver projects the scalar Fock operator and all four indices of the response
kernel onto the chosen center. The full SCF density supplies the environment.

The [solid benchmarks](examples/nttda/08_periodic_solids.py) exercise all three
spin channels for a charged diamond NV center, a neutral divacancy in 3C-SiC,
and a finite rocksalt CaN ferromagnetic reference. Run a case with, for example,
`python examples/nttda/08_periodic_solids.py nv --mesh 33 --out nv.json`.
Each successful run records its structure, occupations, SCF iterations, spectra,
and numerical checks in the output JSON.

Band coordinates must be nonempty, real and finite, with shape `(3,)` or
`(nband, 3)`. Bands use PySCF's canonical overlap policy; removed columns are
zero padded with `INVALID_ORBITAL_ENERGY`, independently of instance `eig`
overrides. Unsupported X2C, multigrid and smearing decorators fail immediately.
The default `gen_response(hermi=0)` is the complex-linear extension of the
Hermitian-density derivative; Gamma probes must remain real. For GDF/MDF,
the validated Becke-grid settings explicitly disable density pruning with
`small_rho_cutoff = 0`.

The [controlled OH calculations](examples/aocscf/08_validate_oh_controls.py)
compare methods, functionals, backends and box symmetry while recording
orbital overlaps. Integer-occupation OH/PBE can fail to converge, including
ordinary ROKS under the tested settings; always check `mf.converged` before
using either reported energy.

## License

NEST is released under the Apache License 2.0.

## Citation

If you use NEST in your research, please cite the relevant publication(s) listed below.

### Noncollinear DFT

- Multicollinear approach (PRR, 2023) https://doi.org/10.1103/PhysRevResearch.5.013036
- Matrix representation (WIREs, 2026) https://doi.org/10.1002/wcms.70063
- Nonlocal functionals (JCP, 2025) https://doi.org/10.1063/5.0260762

### Noncollinear TDDFT

- Noncollinear TDDFT and noncollinear SF-TDDFT (JCTC, 2023) https://doi.org/10.1021/acs.jctc.3c00059
- Real-time noncollinear TDDFT (JCTC, 2024) https://doi.org/10.1021/acs.jctc.4c01218

### Noncollinear SF-TDDFT

- Analytic gradients (JCTC, 2025) https://doi.org/10.1021/acs.jctc.5c00115
- Zero-excitation-energy theorem (JCTC, 2025) https://doi.org/10.1021/acs.jctc.5c00714
- Conical intersections and spin crossings (JCTC, 2025) https://doi.org/10.1021/acs.jctc.5c01272
- Analytic nonadiabatic derivative couplings (JCTC, 2026) https://doi.org/10.1021/acs.jctc.6c00556

### Noncollinear Tensor TDA (NT-TDA)

- NT-TDA (JCTC, 2026) https://doi.org/10.1021/acs.jctc.6c01470
