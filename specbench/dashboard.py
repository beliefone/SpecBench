"""Generate one self-contained HTML file, with no third-party runtime."""

import argparse
import csv
import json
import os
from pathlib import Path

from .analyze import METHODS, ROOT, analyze


def generate(out):
    values = analyze(out)
    for name in ("micro", "gpu_checks", "profiles"):
        path = out / (name + ".json")
        values[name] = (
            json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        )
    file = out / "edits.csv"
    values["edits"] = []
    if file.exists():
        with file.open(encoding="utf-8-sig") as f:
            values["edits"] = list(csv.DictReader(f))
    values["labels"] = METHODS
    html = Path(__file__).with_name("template.html").read_text(encoding="utf-8")
    report = ROOT / "docs/REPORT.md"
    link = Path(os.path.relpath(report, out)).as_posix()
    html = html.replace("../docs/REPORT.md", link)
    data = json.dumps(
        values, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    (out / "report.html").write_text(html.replace("{{DATA}}", data), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=Path("results"))
    generate(cli.parse_args().out)
