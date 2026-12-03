"""Run native H4 regression cases with fresh, independently inspectable QE restarts."""
import argparse
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from xml.etree import ElementTree as ET

import h5py
import numpy as np

from make_h_upf import write_upf

HERE = Path(__file__).resolve().parent
ROOT_LINE = re.compile(r"NEST deltaS=\s*(-?\d+) root=\s*(\d+) energy \(Ry\)=\s*(\S+)")
# Independent PySCF/Libxc integral and FFT actions on the H4/PBE 60 Ry restart.
REFERENCE = np.array([
    [-.21978187093283008, .026466594270859754, .12008076852955797],
    [-.0029094384552651904, .04342507562497361, .28888072979807544],
    [1.0592500891959482, 1.3805671736908052, 1.5137063196457643],
])


def tpss_start(source, case):
    """Initialize QE's tau in Ry from the converged PBE orbitals."""
    dest = case / "scratch/h4.save"
    dest.mkdir(parents=True)
    for name in ("wfc1.hdf5", "charge-density.hdf5"):
        shutil.copy2(source / name, dest / name)
    out = ET.parse(source / "data-file-schema.xml").find("output")
    grid = out.find("basis_set/fft_grid")
    shape = tuple(int(grid.get(f"nr{i}")) for i in range(1, 4))
    cell = np.array([np.fromstring(a.text, sep=" ") for a in out.find("atomic_structure/cell")])
    occ = 2 * np.fromstring(out.findtext("band_structure/ks_energies/occupations"), sep=" ")
    with h5py.File(source / "wfc1.hdf5") as wfc:
        miller = wfc["MillerIndices"][:]
        coeff = wfc["evc"][:].view(complex)
    g = 2 * np.pi * miller @ np.linalg.inv(cell).T
    tau = np.zeros(shape)
    packed = np.zeros(shape, complex)
    for i in np.flatnonzero(occ):
        for axis in range(3):
            packed[tuple(miller.T)] = 1j*g[:, axis]*coeff[i]
            tau += occ[i]*abs(np.fft.ifftn(packed, norm="forward"))**2 / abs(np.linalg.det(cell))
    shutil.copy2(dest / "charge-density.hdf5", dest / "ekin-density.hdf5")
    with h5py.File(dest / "ekin-density.hdf5", "r+") as f:
        spectrum = np.fft.fftn(tau, norm="forward")[tuple(f["MillerIndices"][:].T)]
        f["rhotot_g"][:] = np.ascontiguousarray(spectrum).view(float)


def run_suite(bindir, work):
    work.mkdir(parents=True, exist_ok=False)
    (work / "pseudo").mkdir()
    write_upf(work / "pseudo/H.gth-pbe.UPF")
    template = (HERE / "h4.in").read_text()
    env = dict(os.environ, OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    results = {}

    def run(case, exe, name, inp, failure=None):
        folder = work / case
        folder.mkdir(exist_ok=True)
        path = folder / (name + ".in")
        path.write_text(inp)
        with (folder / (name + ".out")).open("w") as log:
            proc = subprocess.run([str(bindir / exe), "-in", path.name], env=env, cwd=folder,
                                  stdout=log, stderr=subprocess.STDOUT, timeout=300)
        text = (folder / (name + ".out")).read_text()
        if failure:
            if proc.returncode == 0 or failure not in text:
                raise RuntimeError(f"{folder}/{name}.out did not reject the input as expected")
        elif proc.returncode or "JOB DONE." not in text:
            raise RuntimeError(f"Failed run in {folder}/{name}.out")
        return text

    def write_rotation(path, mats):
        nk, nr, nw = mats.shape
        with path.open("w") as out:
            out.write(f"occupation-frame regression\n{nk} {nw} {nr}\n")
            for ik, matrix in enumerate(mats):
                out.write(f"\n{ik/nk} 0 0\n")
                for z in matrix.T.flat:
                    out.write(f"{z.real: .14f} {z.imag: .14f}\n")

    def scf(case, inp):
        run(case, "pw-nest.x", "scf", inp)
        save = work / case / "scratch/h4.save"
        meta = {e.tag: float(e.text) for e in ET.parse(save / "aocscf_meta.xml").getroot()}
        out = ET.parse(save / "data-file-schema.xml").find("output")
        assert out.findtext("convergence_info/scf_conv/convergence_achieved").strip() == "true"
        np.testing.assert_allclose(meta["average_energy"], 2*float(out.findtext("total_energy/etot")), rtol=0, atol=1e-10)
        np.testing.assert_allclose(meta["average_energy"] + meta["xc_correction"] + meta["exchange_correction"],
                                   meta["high_spin_energy"], rtol=0, atol=1e-10)
        results[case] = meta
        return meta

    def solve(case, solver="bands", q=0, channels=2, extra="", tag=None):
        inp = (f"&nttda_input\n prefix='h4', outdir='./scratch', solver='{solver}', delta_s={channels},"
               f" q(1)={q}, nroots=3, {extra}\n/\n")
        tag = tag or (solver if q == 0 else solver + "-qhalf")
        text = run(case, "nttda.x", tag, inp)
        rows = sorted((int(s), int(j), float(v)) for s, j, v in ROOT_LINE.findall(text))
        ds = (-1, 0, 1) if channels == 2 else (channels,)
        assert [(s, j) for s, j, _ in rows] == [(s, j) for s in ds for j in (1, 2, 3)]
        values = np.array([v for _, _, v in rows]).reshape(len(ds), 3)
        assert np.isfinite(values).all()
        results[case][tag] = values.tolist()
        return values

    base = scf("h4", template)
    np.testing.assert_allclose([base["average_energy"], base["high_spin_energy"]], [-3.937407791524, -4.016879944073],
                               rtol=0, atol=2e-7)
    dense = solve("h4")
    np.testing.assert_allclose(dense, REFERENCE, rtol=0, atol=2e-7)
    projected = solve("h4", "projected_pw")
    np.testing.assert_allclose(projected, dense, rtol=0, atol=5e-7)
    with_props = solve("h4", "projected_pw", extra="properties=.true.", tag="properties")
    np.testing.assert_allclose(with_props, projected, atol=1e-10, rtol=0)
    folder = work / "h4"
    shutil.copy2(HERE / "h4.win", folder / "h4.win")
    for exe, args in [("wannier90.x", ["-pp","h4"]), ("pw2wannier90.x", ["-in","w90.in"]), ("wannier90.x", ["h4"])]:
        (folder / "w90.in").write_text("&inputpp prefix='h4',outdir='./scratch',seedname='h4',write_amn=.false. /\n")
        with (folder / (exe + ".log")).open("a") as log:
            subprocess.run([exe,*args], cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=90, check=True)
    onsite = solve("h4", "wannier", extra="wannier_seed='h4'")
    np.testing.assert_allclose(onsite, dense, rtol=0, atol=2e-9)
    full = solve("h4", "plane_wave")
    assert np.all(full < projected + 5e-7)
    scf("occupied-only", template.replace("nbnd=9", "nbnd=3"))
    np.testing.assert_allclose(solve("occupied-only", "plane_wave"), full, rtol=0, atol=2e-6)
    tiny = template.replace("nbnd=9", "nbnd=3").replace("ecutwfc=60, ecutrho=240", "ecutwfc=2.24, ecutrho=8.96")
    scf("complete", tiny.replace("conv_thr=1.0d-12", "conv_thr=1.0d-16, diagonalization='cg'"))
    exact = solve("complete", "complete_bands")
    np.testing.assert_allclose(solve("complete", "plane_wave"), exact, atol=1e-9, rtol=0)
    explicit = scf("explicit", template.replace("occupations='fixed'", "occupations='from_input'") +
                   "\nOCCUPATIONS\n2 1 1 0 0 0 0 0 0\n")
    np.testing.assert_allclose(explicit["high_spin_energy"], base["high_spin_energy"], rtol=0, atol=2e-7)
    low = template.replace("ecutwfc=60, ecutrho=240", "ecutwfc=20, ecutrho=80")
    closed = scf("closed", low.replace("aoc_magnetization=2", "aoc_magnetization=0"))
    assert closed["average_energy"] == closed["high_spin_energy"]
    scf("gamma", low.partition("K_POINTS")[0] + "K_POINTS gamma\n")
    scf("complex-gamma", low)
    np.testing.assert_allclose(solve("gamma"), solve("complex-gamma"), rtol=0, atol=3e-6)
    for name, dft in [("pz", "PZ"), ("pbe0", "PBE0"), ("hse", "HSE")]:
        params = f"input_dft='{dft}',"
        if name != "pz":
            params += "\n nqx1=1, nqx2=1, nqx3=1,"
        if name == "pbe0":
            params += "\n exxdiv_treatment='none', x_gamma_extrapolation=.false.,"
        meta = scf(name, low.replace("input_dft='PBE',", params))
        if name != "hse":
            ref = solve(name)
            red = solve(name, "projected_pw")
            np.testing.assert_allclose(red, ref, atol=2e-6, rtol=0)
            actual = solve(name, "plane_wave")
            assert np.all(actual < red + 2e-6)
        if name == "pbe0":
            text = (work / name / "bands.out").read_text()
            exx = float(re.search(r"reconstructed open-shell EXX correction \(Ry\) =\s*(\S+)", text)[1])
            np.testing.assert_allclose(exx, meta["exchange_correction"], atol=2e-9, rtol=0)
    tpss_start(work / "h4/scratch/h4.save", work / "tpss")
    scf("tpss", template.replace("'PBE'", "'TPSS'").replace("startingwfc='random', mixing_beta=0.4",
            "startingwfc='file', startingpot='file', diago_david_ndim=8, mixing_beta=0.2"))
    tpss = solve("tpss")
    red = solve("tpss", "projected_pw")
    np.testing.assert_allclose(red, tpss, atol=3e-6, rtol=0)
    assert np.all(solve("tpss", "plane_wave") < red + 3e-6)
    scf("twist", low.replace("0 0 0 1", "0.125 0.25 0 1"))
    twist = solve("twist")
    np.testing.assert_allclose(solve("twist", "projected_pw"), twist, rtol=0, atol=2e-6)
    two = low.partition("K_POINTS")[0].replace("nbnd=9", "nbnd=7")
    scf("k2", two + "K_POINTS crystal\n2\n0 0 0 1\n0.5 0 0 1\n")
    combined = np.sort(np.concatenate((solve("k2"), solve("k2", q=0.5)), axis=1), axis=1)[:, :3]
    # Local center with one excluded virtual band. Common unitary rotations
    # of the onsite axes must leave the physical spectra invariant.
    opt = np.tile(np.eye(7, 6, dtype=complex), (2, 1, 1))
    write_rotation(work / "k2/center_u_dis.mat", opt)
    rotations = np.tile(np.eye(6, dtype=complex), (2, 1, 1))
    write_rotation(work / "k2/center_u.mat", rotations)
    onsite = solve("k2", "wannier", extra="wannier_seed='center'")
    rng = np.random.default_rng(108)
    unitary, _ = np.linalg.qr(rng.normal(size=(6,6)) + 1j*rng.normal(size=(6,6)))
    write_rotation(work / "k2/rotated_u_dis.mat", opt)
    write_rotation(work / "k2/rotated_u.mat", rotations @ unitary)
    rotated = solve("k2", "wannier", extra="wannier_seed='rotated'", tag="rotated")
    np.testing.assert_allclose(rotated, onsite, rtol=0, atol=1e-9)
    folded = two.replace("nbnd=7", "nbnd=14").replace("aoc_magnetization=2", "aoc_magnetization=4")
    folded = folded.replace("ibrav=1, celldm(1)=8, nat=4", "ibrav=0, nat=8, nr1=48,nr2=24,nr3=24, nr1s=48,nr2s=24,nr3s=24")
    scf("folded", folded + "H 8.2 0.3 0.4\nH 9.6 0.4 0.3\nH 8.6 2.0 0.5\nH 10.2 2.4 0.8\n"
        "CELL_PARAMETERS bohr\n16 0 0\n0 8 0\n0 0 8\nK_POINTS crystal\n1\n0 0 0 1\n")
    np.testing.assert_allclose(solve("folded"), combined, rtol=0, atol=1e-6)
    np.testing.assert_allclose(results["folded"]["high_spin_energy"]/2, results["k2"]["high_spin_energy"], atol=2e-7, rtol=0)
    bad_mesh = low.partition("K_POINTS")[0] + "K_POINTS crystal\n2\n0 0 0 1\n0.37 0 0 1\n"
    run("bad-mesh", "pw-nest.x", "scf", bad_mesh, "do not form a BvK mesh")
    run("k2", "nttda.x", "bad-q", "&nttda_input prefix='h4',outdir='./scratch',q(1)=0.125 /\n", "Q does not permute")
    (work / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"Native regressions passed. Results in {work / 'results.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bin_dir", type=Path)
    parser.add_argument("new_work_dir", type=Path)
    args = parser.parse_args()
    run_suite(args.bin_dir.resolve(), args.new_work_dir.resolve())
