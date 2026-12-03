#!/bin/bash
# Build against the arm64 conda-forge QE 7.6 static libraries and module ABI.
set -euo pipefail
if [[ $# != 2 ]]; then echo "usage: build-macos.sh QE-7.6-SOURCE OUTPUT-DIR" >&2; exit 2; fi
: "${CONDA_PREFIX:?Activate nest-macos first}"
if [[ ! -f "$CONDA_PREFIX/conda-meta/qe-7.6-mpi_openmpi_h7d45502_104.json" ]]; then
  echo "Expected the osx-arm64 QE 7.6 OpenMPI build mpi_openmpi_h7d45502_104" >&2; exit 1
fi
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$2"
output=$(cd "$2" && pwd)
build=$(mktemp -d "${TMPDIR:-/tmp}/nest-qe-build.XXXXXXXX")
trap 'rm -rf "$build"' EXIT
"$CONDA_PREFIX/bin/python" "$here/prepare.py" "$1" --stage "$build/source"
src="$build/source/PW/src"
cd "$build"
inc=(-I. -I"$CONDA_PREFIX/include")
for d in "$CONDA_PREFIX"/include/qe/*; do inc+=(-I"$d"); done
flags=(-cpp -D__MPI -D__MPI_MODULE -D__HDF5 -D__SCALAPACK -D__ELPA -D__FFTW3 -O2 -ffree-line-length-none)
libs=(-lqe_pw -lqe_kssolver_davidson -lqe_kssolver_cg -lqe_kssolver_paro -lqe_kssolver_rmmdiis
      -lqe_kssolver_dense -lqe_kssolver_direct -lqe_device_lapack -lqe_modules -lqe_dftd3
      -lqe_upflib -lqe_xclib -lqe_libbeef -lqe_lax -lqe_fftx -lqe_fftx_c -lqe_xml
      -lqe_utilx -lqe_utilx_c -lqe_modules_c -lqe_devxlib -lmbd -lhdf5_fortran -lhdf5 -lelpa
      -lscalapack -lfftw3_omp -lfftw3 -lgomp -framework Accelerate)
link=(-L"$CONDA_PREFIX/lib" -Wl,-rpath,"$CONDA_PREFIX/lib")
mpif90 "${flags[@]}" "${inc[@]}" -c source/Modules/{input_parameters,read_namelists,qexsd_copy}.f90 \
    "$src"/{exx_base,diag_direct,electrons,weights,sum_band,run_pwscf,mesh,aoc_pw,pwscf,spin_blocks,properties,wannier,davidson,pw_response,response,nttda_main}.f90
mpicc -O2 -I"$CONDA_PREFIX/include" -c "$src/spin_xc.c"
mpif90 -o pw-nest.x pwscf.o qexsd_copy.o diag_direct.o electrons.o exx_base.o run_pwscf.o weights.o sum_band.o read_namelists.o input_parameters.o aoc_pw.o mesh.o \
    "${link[@]}" "${libs[@]}"
mpif90 -o nttda.x nttda_main.o qexsd_copy.o exx_base.o mesh.o response.o pw_response.o davidson.o wannier.o properties.o spin_blocks.o spin_xc.o "${link[@]}" -lqe_pp -lxc "${libs[@]}"
install -m 755 pw-nest.x nttda.x "$output"
