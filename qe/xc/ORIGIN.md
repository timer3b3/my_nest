# HSE06 exchange derivatives

The generator, private build and derivative adapter target Libxc 7.1.2. The patch covers the polarized and unpolarized WPBEH routines. The generated upstream kernel has SHA-256 `96a61241ab576a8bd14607d9ee1631ef7660b5679bff6c8cfae4a5ccaa09ec76`. The archive used for validation has SHA-256 `c517ce61820ea8114664a4280b6a6bc74a4f22f1fd1ea4ddecd6df0caeeae4f4`. [Upstream source](https://gitlab.com/libxc/libxc/-/blob/7.1.2/src/maple2c/gga_exc/gga_x_wpbeh.c) · [MPL-2.0](COPYING)

The `t10` term contains a logarithm of the ratio `a/(a+D)`. At small positive `a`, writing the argument of `log1p` as `-D/(a+D)` loses the significant digits of that ratio. The patch evaluates `log(a) - log(a+D)` in that region and differentiates the ratio analytically. It also carries the small-gradient expansion through to the positive sigma floor already supplied by Libxc's GGA dispatcher. This retains the Cartesian Hessian's uniform-density limit. The second change affects the gradient derivatives at the upstream reduced-gradient clamp.

The adapter applies forward differentiation to the patched polarized exchange Hessian. Standard Libxc supplies the PBE correlation term. Build in an activated environment containing a C++ compiler, Python, CMake and QE linked to Libxc 7.1.2.

```sh
bash qe/xc/build.sh /path/to/qe/bin /path/to/libxc-7.1.2
export DYLD_LIBRARY_PATH="/path/to/qe/bin/libxc/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"  # macOS
# Linux using the PySCF wheel in NEST_timer
export LD_PRELOAD="/path/to/qe/bin/libxc/lib/libxc.so.15${LD_PRELOAD:+:$LD_PRELOAD}"
export LD_LIBRARY_PATH="/path/to/qe/bin/libxc/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

The macOS build used the activated `nest-macos` environment, `PATH="$CONDA_PREFIX/bin:/usr/bin:/bin:/usr/sbin:/sbin"` and `CMAKE_GENERATOR=Ninja`. After setting the library path, run `python qe/tests/verify_hse_derivatives.py /path/to/qe/bin /tmp/nest-hse-derivatives.json` from the NEST repository root to check the installed adapter against the loaded Libxc.

Use the private library for the initial SCF, each displaced SCF, the NT-TDA calculation and the Python force driver. Retain this build choice with HSE06 force results. Existing upstream-library HSE06 spectra have their original provenance.
