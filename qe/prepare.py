"""Apply the NEST integration to a QE 7.6 source tree (or stage the macOS overlay)."""
import argparse
import os
import re
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
PATCH = HERE / "qe-7.6.patch"


def prepare(upstream, stage):
    upstream = upstream.resolve()
    if not re.search(r"version_number\s*=\s*'7\.6'", (upstream / "include/qe_version.h").read_text()):
        raise SystemExit("Quantum ESPRESSO 7.6 sources required")
    source = upstream
    if stage:
        source = stage.resolve()
        source.mkdir(parents=True, exist_ok=False)
        paths = re.findall(r"^--- a/(.+)$", PATCH.read_text(), re.MULTILINE)
        for rel in [*paths, "PW/src/pwscf.f90"]:
            (source / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(upstream / rel, source / rel)
    files = list((HERE / "src").glob("*"))
    for path in files:
        dest = source / "PW/src" / path.name
        if dest.exists() and dest.read_bytes() != path.read_bytes():
            raise SystemExit(f"Existing source differs: {dest}")
    patch = ["git", "-C", str(source), "apply", str(PATCH)]
    env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(source.parent))
    check = subprocess.run([*patch[:4], "--check", *patch[4:]], capture_output=True, env=env)
    if check.returncode:
        subprocess.run([*patch[:4], "--reverse", "--check", *patch[4:]], check=True, env=env)
    else:
        subprocess.run(patch, check=True, env=env)
    for path in files:
        shutil.copy2(path, source / "PW/src" / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("--stage", type=Path, help="create a fresh source overlay for the macOS Conda build")
    args = parser.parse_args()
    prepare(args.upstream, args.stage)
