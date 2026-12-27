"""Build and audit the installable vLLM plugin in a fresh, allowlisted tree."""

from __future__ import annotations

import configparser
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf8"))["project"]
DIST = PROJECT["name"] + "-" + PROJECT["version"]
TARGET = ROOT / "dist" / (DIST + "-py3-none-any.whl")
FOLDER = "specbench/_fixtures/"


def sources():
    for directory, dest, suffixes in (
        ("specbench", "specbench/", (".py", ".html", ".js", ".css")),
        ("experiments/v2", FOLDER, (".json", ".jsonl", ".csv")),
    ):
        for src in sorted((ROOT / directory).iterdir()):
            if (
                src.is_file()
                and not src.name.startswith(".")
                and src.suffix in suffixes
            ):
                if src.is_symlink():
                    raise ValueError("Symlink in wheel: " + src.name)
                yield dest + src.name, src


def check(path=TARGET):
    files = dict(sources())
    prefix = DIST + ".dist-info/"
    metadata = {
        prefix + f
        for f in ("METADATA", "WHEEL", "entry_points.txt", "top_level.txt", "RECORD")
    }
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if len(set(names)) != len(names) or set(names) != set(files) | metadata:
            raise ValueError(
                "Unexpected wheel contents: "
                + str(set(names) ^ (set(files) | metadata))
            )
        for name, src in files.items():
            if z.read(name) != src.read_bytes():
                raise ValueError("Rebuild wheel for current source: " + name)
        entry = configparser.ConfigParser()
        entry.read_string(z.read(prefix + "entry_points.txt").decode("utf8"))
        expected = {**PROJECT["entry-points"], "console_scripts": PROJECT["scripts"]}
        if {s: dict(entry[s]) for s in entry.sections()} != expected:
            raise ValueError("Entry point mismatch")
        if bad := z.testzip():
            raise ValueError("Damaged wheel: " + bad)
    return len(files)


def build():
    TARGET.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="specbench-wheel-") as tmp:
        root = Path(tmp)
        for src in [ROOT / "pyproject.toml", *(p for _, p in sources())]:
            dest = root / src.relative_to(ROOT)
            dest.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(src, dest)
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from setuptools.build_meta import build_wheel; build_wheel('wheel')",
            ],
            cwd=root,
            check=True,
            env={**os.environ, "SOURCE_DATE_EPOCH": "946684800"},
        )
        stage = TARGET.with_suffix(".whl.part")
        shutil.copyfile(root / "wheel" / TARGET.name, stage)
        n = check(stage)
        stage.replace(TARGET)
    print(n, "runtime and input files checked in", TARGET.name)


if __name__ == "__main__":
    build()
