# Periodic NEST for Quantum ESPRESSO 7.6

This directory integrates periodic average-occupation SCF into QE's `pw.x` and builds the `nttda.x` response executable. This version runs on CPUs with MPI. The supported reference uses norm-conserving pseudopotentials and integer orbital occupations. For fixed-cell forces and geometry optimization, see [the Sternheimer driver](sternheimer_forces.py) and [the relaxation driver](relax.py).

## Build

From the NEST repository root, apply the integration to a writable QE 7.6 source checkout with its dependencies available. Configure MPI, HDF5 and Libxc for your toolchain.

```sh
python qe/prepare.py /path/to/q-e-7.6
cmake -S /path/to/q-e-7.6 -B build-qe \
  -DQE_ENABLE_NEST=ON -DQE_ENABLE_MPI=ON \
  -DQE_ENABLE_HDF5=ON -DQE_ENABLE_LIBXC=ON
cmake --build build-qe --target qe_pw_exe nttda --parallel
```

The regression driver expects the patched SCF binary under the name `pw-nest.x`. For a CMake build, prepare a binary directory and run the H₄ suite as follows. Use a fresh results directory.

```sh
mkdir -p build-qe/nest-bin
ln -s ../bin/pw.x build-qe/nest-bin/pw-nest.x
ln -s ../bin/nttda.x build-qe/nest-bin/nttda.x
python qe/tests/verify_native.py build-qe/nest-bin build-qe/h4-regression
```

The suite generates its hydrogen pseudopotential and checks the response energies, spin channels, Wannier rotations and supercell folding. [Regression driver](tests/verify_native.py)

On arm64 macOS, [build-macos.sh](build-macos.sh) also supports the pinned conda-forge QE 7.6 OpenMPI build. Run `bash qe/build-macos.sh /path/to/q-e-7.6 /path/to/bin` in the activated environment. For HSE06 excited-state forces, use the matching [private Libxc build and derivative adapter](xc/ORIGIN.md).
