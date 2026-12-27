#!/usr/bin/env bash
# Linux/WSL2 x86_64. Never installs into the system Python.
set -eu -o pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh
mkdir -p "$LAB/bin"
if ! command -v uv >/dev/null; then
python3 - <<'PY'
from urllib.request import urlopen, urlretrieve
import json, hashlib, zipfile, os
from pathlib import Path
root = Path(os.environ["LAB"])
d=json.load(urlopen("https://pypi.org/pypi/uv/0.14.0/json"))
w=next(x for x in d["urls"] if "manylinux" in x["filename"] and "x86_64" in x["filename"])
urlretrieve(w["url"],root/"uv.whl")
if hashlib.sha256((root/"uv.whl").read_bytes()).hexdigest()!=w["digests"]["sha256"]:
    raise ValueError("Bad uv wheel checksum")
with zipfile.ZipFile(root/"uv.whl") as z:
    (root/"bin/uv").write_bytes(z.read(next(f for f in z.namelist() if f.endswith("/uv"))))
(root/"bin/uv").chmod(0o755)
PY
fi
if [[ ! -x "$LAB/env/bin/python" ]];then
    uv venv --python 3.12 --managed-python "$LAB/env"
fi
wheel_args=()
if [[ -d "$LAB/wheels" ]]; then wheel_args+=(--find-links "$LAB/wheels"); fi
uv pip install --python "$LAB/env/bin/python" "${wheel_args[@]}" -r requirements.lock
uv pip install --no-build-isolation --no-deps -e .
uv pip check
python -c 'import torch, vllm; print(vllm.__version__,torch.__version__,torch.cuda.get_device_name()); assert (torch.ones(4,4,device="cuda")@torch.ones(4,4,device="cuda")).sum().item()==64'
python -m specbench.fetch "${1:-1.7B}" --workers 2
python -m unittest discover -s tests -v
