#!/usr/bin/env bash
# Run the decoupled-crystal check against the active Conda QE 7.6 libraries.
set -euo pipefail
: "${CONDA_PREFIX:?Activate the QE environment first}"
src=$(cd "$(dirname "$0")/.." && pwd -P)
build=$(mktemp -d "${TMPDIR:-/tmp}/nest-replication.XXXXXXXX")
trap 'rm -rf "$build"' EXIT
cd "$build"
includes=()
for d in "$CONDA_PREFIX"/include/qe/*/; do includes+=("-I$d"); done
mpif90 -ffree-line-length-none "${includes[@]}" "$src/src/spin_blocks.f90" "$src/src/wannier.f90" \
    "$src/tests/verify_wannier_replication.f90" -L"$CONDA_PREFIX/lib" -Wl,-rpath,"$CONDA_PREFIX/lib" \
    -lqe_modules -lqe_utilx -lqe_utilx_c -llapack -lblas -o check.x
./check.x
