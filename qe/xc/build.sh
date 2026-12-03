#!/usr/bin/env bash
# Build a private Libxc and matching HSE06 derivative adapter beside nttda.x.
set -eo pipefail
out=${1:?Usage: build.sh OUTPUT-DIRECTORY LIBXC-7.1.2-SOURCE}
upstream=${2:?Pass a pristine Libxc 7.1.2 source directory}
here=$(cd "$(dirname "$0")" && pwd -P)
mkdir -p "$out"
out=$(cd "$out" && pwd -P)
stage=$(mktemp -d "${TMPDIR:-/tmp}/nest-wpbeh.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT
cp -R "$upstream/." "$stage/source"
kernel=src/maple2c/gga_exc/gga_x_wpbeh.c
python - "$stage/source/$kernel" <<'PY'
from pathlib import Path
from hashlib import sha256
import sys
if sha256(Path(sys.argv[1]).read_bytes()).hexdigest() != '96a61241ab576a8bd14607d9ee1631ef7660b5679bff6c8cfae4a5ccaa09ec76':
    raise SystemExit('Expected the pristine Libxc 7.1.2 WPBEH kernel')
PY
(cd "$stage/source" && patch -p1 < "$here/libxc-7.1.2-wpbeh.patch")
cmake -S "$stage/source" -B "$stage/build" -DBUILD_SHARED_LIBS=ON -DBUILD_TESTING=OFF \
    -DMAXORDER=3 -DENABLE_FORTRAN=OFF -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$out/libxc" -DCMAKE_INSTALL_LIBDIR=lib
cmake --build "$stage/build" --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
cmake --install "$stage/build"
case $(uname -s) in
    Darwin) runtime_path='@loader_path/libxc/lib' ;;
    *) runtime_path='$ORIGIN/libxc/lib' ;;
esac
"${CXX:-c++}" -std=c++17 -O1 -fPIC -shared "$here/wpbeh_derivative.cpp" \
    "-DNEST_WPBEH_KERNEL=\"$stage/source/$kernel\"" -I"$out/libxc/include" \
    -L"$out/libxc/lib" -Wl,-rpath,"$runtime_path" -lxc -o "$out/libnest_wpbeh.so"
