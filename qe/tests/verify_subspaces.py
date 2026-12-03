"""Measure k reversal, Bloch phase invariance and virtual-space convergence on fixed QE orbitals."""
import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import h5py
import numpy as np


def run(folder, exe, solver, label):
    inp = folder / (label + ".in")
    inp.write_text(f"&nttda_input\n prefix='h4',outdir='./scratch',solver='{solver}',tol=1.d-10\n/\n")
    log = inp.with_suffix(".out")
    with log.open("w") as stream:
        subprocess.run([exe, "-in", inp.name], cwd=folder, stdout=stream, stderr=subprocess.STDOUT, check=True)
    text = log.read_text()
    roots = np.array([float(x) for x in re.findall(r"energy \(Ry\)=\s*(\S+)", text)])
    if roots.size != 9 or "JOB DONE." not in text:
        raise ValueError(f"Incomplete spectrum in {log}")
    return roots


def copy_frame(source, destination, bands=None, phases=None):
    """Retain XML namespaces and QE ordering. Only alter the copied restart."""
    save = destination / "scratch/h4.save"
    shutil.copytree(source / "scratch/h4.save", save)
    with h5py.File(save / "wfc1.hdf5", "r+") as f:
        evc = f["evc"]
        if phases is not None:
            coeff = evc[:].view(complex)
            evc[:] = np.ascontiguousarray(coeff * phases[:, None]).view(float)
        if bands is None:
            return
        old = int(f.attrs["nbnd"])
        coeff = evc[:bands]
        attrs = dict(evc.attrs)
        del f["evc"]
        f.create_dataset("evc", data=coeff).attrs.update(attrs)
        f.attrs.modify("nbnd", bands)
    xml = save / "data-file-schema.xml"
    text = xml.read_text().replace(f"<nbnd>{old}</nbnd>", f"<nbnd>{bands}</nbnd>")
    for tag in ("eigenvalues", "occupations"):
        pattern = rf'<{tag} size="{old}">(.*?)</{tag}>'
        def shorten(match):
            values = match[1].split()[:bands]
            return f'<{tag} size="{bands}">\n' + " ".join(values) + f'\n</{tag}>'
        text, count = re.subn(pattern, shorten, text, flags=re.S)
        if count != 1:
            raise ValueError("Expected a single explicit k point")
    xml.write_text(text)


def main(work, exe):
    results = {}
    for solver in ("bands", "plane_wave"):
        rx = run(work / "kplus", exe, solver, solver)
        ry = run(work / "kminus", exe, solver, solver)
        with tempfile.TemporaryDirectory(dir=work) as tmp:
            tmp = Path(tmp)
            with h5py.File(work / "kplus/scratch/h4.save/wfc1.hdf5") as f:
                phases = np.exp(2j*np.pi*np.random.default_rng(1729).random(int(f.attrs["nbnd"])))
                results["max_imaginary_coefficient"] = float(abs(f["evc"][:].view(complex).imag).max())
            copy_frame(work / "kplus", tmp, phases=phases)
            rz = run(tmp, exe, solver, solver)
            shutil.copy2(tmp / (solver + ".out"), work / "kplus" / (solver + "-phase.out"))
        results[solver] = dict(time_reversal_Ry=float(abs(rx-ry).max()), random_phase_Ry=float(abs(rx-rz).max()))
    for cut in (40, 80):
        case = work / f"virtual-{cut}"
        full = run(case, exe, "plane_wave", "full")
        sequence = []
        for nv in (3, 6, 12, 24):
            with tempfile.TemporaryDirectory(dir=work) as tmp:
                tmp = Path(tmp)
                copy_frame(case, tmp, bands=3+nv)
                value = run(tmp, exe, "projected_pw", f"virtual-{nv}")
                shutil.copy2(tmp / f"virtual-{nv}.out", case / f"virtual-{nv}.out")
            sequence.append(value)
        results[str(cut)] = dict(nv=[3, 6, 12, 24], max_root_error_Ry=[float(abs(row-full).max()) for row in sequence],
                                 max_variational_increase_Ry=float(np.max(np.diff([*sequence, full], axis=0))))
    (work / "subspaces.json").write_text(json.dumps(results, indent=2) + "\n")
    for solver in ("bands", "plane_wave"):
        assert results[solver]["time_reversal_Ry"] < 1e-8
        assert results[solver]["random_phase_Ry"] < 1e-10
    assert results["max_imaginary_coefficient"] > 1e-2
    assert all(results[str(cut)]["max_variational_increase_Ry"] < 1e-9 for cut in (40, 80))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("nttda", type=Path)
    args = parser.parse_args()
    main(args.work.resolve(), args.nttda.resolve())
