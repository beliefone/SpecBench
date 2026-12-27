"""Fetch pinned model snapshots with resumable, verified weight shards."""

import argparse
import concurrent.futures
import hashlib
import os
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.request import Request, urlopen

MODELS = {
    "4B-Instruct-2507": (
        "cdbee75f17c01a7cc42f958dc650907174af0554",
        {
            "model-00001-of-00003.safetensors": (
                3957900840,
                "75311d91bb08cf0b882913da464a1e722a31fb44db35208663487efb7a3d8ed6",
            ),
            "model-00002-of-00003.safetensors": (
                3987450520,
                "0b48adbb1f60e901153d91907ba11ce63bd4b8b584482e730f48808d055dfba1",
            ),
            "model-00003-of-00003.safetensors": (
                99630640,
                "7dd39ccca5e4de123c74c14af44c9bf2eb75df33b4614382af0134528e060d5d",
            ),
        },
    ),
    "1.7B": (
        "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        {
            "model-00001-of-00002.safetensors": (
                3441185608,
                "169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5",
            ),
            "model-00002-of-00002.safetensors": (
                622329984,
                "912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9",
            ),
        },
    ),
    "0.6B": (
        "c1899de289a04d12100db370d81485cdf75e47ca",
        {
            "model.safetensors": (
                1503300328,
                "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
            )
        },
    ),
}


# SHA-256 of the exact bytes at the same upstream revisions as the shards.
# The 4B release shares the tokenizer but has a different chat template and merges.
_BASE = {
    "generation_config.json": "2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2",
    "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    "merges.txt": "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
}
CONFIG_FILES = {
    "0.6B": {
        **_BASE,
        "config.json": "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
    },
    "1.7B": {
        **_BASE,
        "config.json": "1ddb5b89ebc90dcb417a45c213d818577e65976454d29385c8f6140771d95197",
        "model.safetensors.index.json": "0d660e94b165eb912669a5249dff44b83188c4777a07ddb9611fb78d91b0578d",
    },
    "4B-Instruct-2507": {
        **_BASE,
        "config.json": "5beea1a4a34c62782bfb2f911c606741a3bab8f92d80a118fa053c28af12e8ba",
        "generation_config.json": "835fffe355c9438e7a25be099b3fccaa98350b83451f9fd2d99512e74f1ade48",
        "tokenizer_config.json": "a62ff0a2472a0fa1b8eaabcb57c59b58afa42a22831dc141400b6e0cf2b65ce3",
        "merges.txt": "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
        "model.safetensors.index.json": "d6c42883a895dfef5b0080ed2116a1bcd764f558406b98923d675978a1abf29c",
    },
}


def model_path(size):
    default = Path.home() / ".local/share/specbench"
    previous = default.with_name("specbench4070")
    if not default.exists() and previous.is_dir():
        default = previous
    root = Path(os.environ.get("LAB") or default)
    return root.expanduser().resolve() / ("Qwen3-" + size)


def verify_file(path, sha, length=None, *, full=True):
    if not path.is_file():
        raise ValueError(f"Missing model file: {path}")
    if length is not None and path.stat().st_size != length:
        raise ValueError(
            f"Unexpected file size: {path}. Move it aside before retrying."
        )
    if full and digest(path) != sha:
        raise ValueError(f"SHA-256 mismatch: {path}. Move it aside before retrying.")


def check_snapshot(size, *, hash_weights=True):
    """Read-only, even when the directory or some shards are missing."""
    root = model_path(size)
    for name, sha in CONFIG_FILES[size].items():
        verify_file(root / name, sha)
    for name, (length, sha) in MODELS[size][1].items():
        verify_file(root / name, sha, length, full=hash_weights)
    return root


def fetch_config(path, url, sha):
    if path.exists():
        verify_file(path, sha)
        return
    # A dropped connection or unexpected HTTP body must not become a cached file.
    with tempfile.TemporaryDirectory(dir=path.parent) as work:
        tmp = Path(work) / path.name
        subprocess.run(
            ["curl", "-fLsS", "--retry", "5", "--retry-all-errors", "-o", tmp, url],
            check=True,
        )
        verify_file(tmp, sha)
        tmp.replace(path)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def part(url, path, start, end, size):
    for retry in range(15):
        done = path.stat().st_size if path.exists() else 0
        if done > end - start:
            raise ValueError(
                f"Oversized partial download: {path}. Move it aside before retrying."
            )
        if done == end - start:
            return
        pos = start + done
        try:
            req = Request(url, headers={"Range": f"bytes={pos}-{end - 1}"})
            with urlopen(req, timeout=50) as r:
                if (
                    r.status != 206
                    or r.headers.get("Content-Range") != f"bytes {pos}-{end - 1}/{size}"
                ):
                    raise ValueError("server returned the wrong range")
                with path.open("ab") as out:
                    while pos < end:
                        chunk = r.read(min(128 * 1024, end - pos))
                        if not chunk:
                            raise EOFError("truncated response")
                        out.write(chunk)
                        pos += len(chunk)
            return
        except Exception as error:
            if retry == 14:
                raise
            print("retry", path.name, pos, type(error).__name__, flush=True)
            time.sleep(min(10, retry + 1))


def download(size, workers, only=None):
    rev, files = MODELS[size]
    if only is not None and only not in files:
        raise ValueError(f"Unknown shard for {size}: {only}")
    if workers < 1:
        raise ValueError("Use at least one download worker")
    root = model_path(size)
    root.mkdir(exist_ok=True, parents=True)
    url = f"https://huggingface.co/Qwen/Qwen3-{size}/resolve/{rev}/"
    for name, sha in CONFIG_FILES[size].items():
        fetch_config(root / name, url + name, sha)
    for name, (length, sha) in files.items():
        if only and name != only:
            continue
        path = root / name
        if path.exists():
            verify_file(path, sha, length)
            print("verified", path, flush=True)
            continue
        step = 32 * 1024**2
        chunks = root / ("." + name + ".pieces")
        chunks.mkdir(exist_ok=True)
        pieces = [
            (chunks / str(start), start, min(start + step, length))
            for start in range(0, length, step)
        ]
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            tasks = [
                pool.submit(part, url + name, p, a, b, length) for p, a, b in pieces
            ]
            for i, fut in enumerate(concurrent.futures.as_completed(tasks), 1):
                fut.result()
                if i % 5 == 0:
                    print(name, i, "/", len(pieces), flush=True)
        tmp = root / (name + ".joining")
        with tmp.open("wb") as out:
            for p, a, b in pieces:
                out.write(p.read_bytes())
        if tmp.stat().st_size != length or digest(tmp) != sha:
            raise ValueError(
                f"Bad assembled shard: {tmp}. Move {chunks} aside before retrying."
            )
        tmp.replace(path)
        print("verified", path, flush=True)
        for p, _, _ in pieces:
            p.unlink()
        chunks.rmdir()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("size", choices=MODELS)
    cli.add_argument("--workers", type=int, default=4)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--only", default=None, help="download one named weight shard")
    mode.add_argument(
        "--check",
        action="store_true",
        help="verify the local snapshot offline, including all SHA-256 checks",
    )
    opt = cli.parse_args()
    try:
        if opt.check:
            print("verified", check_snapshot(opt.size))
        else:
            download(opt.size, opt.workers, opt.only)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        cli.error(str(exc))
