"""Build a deterministic source + evidence archive locally. No credentials or weights."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
NAME = "SpecBench"
TOP = (
    ".gitattributes",
    ".gitignore",
    "pyproject.toml",
    "requirements.lock",
    "README.md",
    "README_V1.md",
    "PLAN.md",
)
INCLUDE = {
    "specbench": {".py", ".js", ".css", ".html"},
    "tests": {".py", ".cjs"},
    "scripts": {".sh", ".py"},
    "examples": {".py"},
    "docs": {".md", ".png"},
    "experiments": {".json", ".jsonl", ".csv"},
    "results": {".json", ".ndjson", ".csv", ".html", ".gz"},
}


def sources(root):
    for name in TOP:
        yield root / name
    for folder, suffixes in INCLUDE.items():
        for path in sorted((root / folder).rglob("*")):
            rel = path.relative_to(root)
            if any(part.startswith(".") or part == "__pycache__" for part in rel.parts):
                continue
            if path.is_symlink():
                raise ValueError("Symlink in release: " + str(rel))
            if path.is_file() and path.suffix in suffixes:
                if path.suffix == ".gz" and not path.name.endswith(
                    (".json.gz", ".jsonl.gz")
                ):
                    raise ValueError("Unknown binary: " + str(rel))
                yield path


def check_docs(root, paths):
    """Reject dangling local links, including paths present only in the working tree."""
    allowed = {p.resolve() for p in paths}
    for src in paths:
        if src.suffix != ".md":
            continue
        for url in re.findall(
            r"\[[^\]]+\]\(([^)\s]+)\)", src.read_text(encoding="utf8")
        ):
            if url.startswith(("https://", "http://", "#")):
                continue
            linked = (src.parent / url.split("#", 1)[0]).resolve()
            if linked not in allowed and not (
                linked.is_dir() and linked.is_relative_to(root)
            ):
                raise ValueError(f"Link from {src.name} not in the archive: {url}")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def create(target):
    paths = list(sources(ROOT))
    check_docs(ROOT, paths)
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as out:
        for path in paths:
            name = path.relative_to(ROOT).as_posix()
            entry = zipfile.ZipInfo(NAME + "/" + name, date_time=(1980, 1, 1, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = (0o100755 if path.suffix == ".sh" else 0o100644) << 16
            out.writestr(
                entry,
                path.read_bytes(),
                compress_type=zipfile.ZIP_DEFLATED,
                compresslevel=6,
            )
    with zipfile.ZipFile(target) as out:
        if bad := out.testzip():
            raise ValueError("Damaged file: " + bad)
        if len(set(out.namelist())) != len(paths):
            raise ValueError("Duplicate archive path")
    print(len(paths), "files", target.stat().st_size, "bytes", flush=True)


def git_checkout(folder, work, expected):
    """Catch ignored release files and text conversion before shipping.

    Work exclusively in temporary paths. Do not use the caller's repository,
    index, hooks, global ignores, or attributes.
    """
    executable = shutil.which("git")
    if not executable:
        print("Git unavailable. Checking extracted files directly.", flush=True)
        return folder
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")}
    env.update(
        GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_ATTR_NOSYSTEM="1"
    )
    dest = work / "checkout"
    repo = work / "scratch.git"

    def git(*args):
        subprocess.run(
            [executable, "-c", "core.autocrlf=true", *args],
            env=env,
            cwd=folder,
            check=True,
        )

    git("init", "--bare", "--quiet", "--template=", str(repo))
    env.update(GIT_DIR=str(repo), GIT_WORK_TREE=str(folder))
    git("add", "--all", "--", ".")
    git("checkout-index", "--all", "--prefix=" + dest.as_posix() + "/")
    changed = [
        name
        for name in expected
        if not (dest / name).is_file() or digest(folder / name) != digest(dest / name)
    ]
    if changed:
        raise ValueError(f"Git omitted or modified {len(changed)} files: {changed[:6]}")
    print(len(expected), "files byte-identical after Git checkout", flush=True)
    return dest


def verify_extracted(target, work):
    # This is the archive created just above from explicit, local, relative paths.
    with zipfile.ZipFile(target) as package:
        package.extractall(work)
        names = [p.removeprefix(NAME + "/") for p in package.namelist()]
    folder = git_checkout(work / NAME, work, names)
    for args in (
        ["unittest", "discover", "-s", "tests"],
        ["specbench.verify_v2"],
        ["specbench.verify"],
    ):
        subprocess.run(
            [sys.executable, "-X", "utf8", "-S", "-m", *args], cwd=folder, check=True
        )
    if node := shutil.which("node"):
        for script in ("tests/report.cjs", "tests/report_v2.cjs"):
            subprocess.run([node, script], cwd=folder, check=True)


def main():
    DIST.mkdir(exist_ok=True)
    if __package__:
        from . import package_wheel
    else:
        import package_wheel

    target = DIST / f"{NAME}-v{package_wheel.PROJECT['version']}.zip"
    latest = DIST / (NAME + ".zip")
    if package_wheel.TARGET.is_file():
        package_wheel.check()
    with tempfile.TemporaryDirectory(prefix="specbench-release-") as stage:
        work = Path(stage)
        archive = work / target.name
        create(archive)
        verify_extracted(archive, work)
        for dest in (target, latest):
            tmp = dest.with_suffix(".zip.part")
            shutil.copyfile(archive, tmp)
            if digest(tmp) != digest(archive):
                raise ValueError("Copy verification failed")
            tmp.replace(dest)
    entries = [target]
    if package_wheel.TARGET.is_file():
        entries.append(package_wheel.TARGET)
    checks = "".join(f"{digest(p)}  {p.name}\n" for p in entries if p.is_file())
    (DIST / "SHA256SUMS.txt").write_text(checks, encoding="ascii", newline="\n")
    print(checks, end="")


if __name__ == "__main__":
    main()
