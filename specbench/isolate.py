"""Optional, Linux-only CanItEdit judge. Refuse to run without both isolation layers.

The benchmark driver never imports a submission. Only the guest accepts source
code. The guest communicates its verdict via a fixed exit status. Not a service
for user uploads, and not a guarantee against adversarial code.
"""

from __future__ import annotations

import ast
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

MODULES = frozenset(
    "abc collections copy functools heapq io itertools math random re string typing".split()
)
CODES = {
    42: "pass",
    43: "syntax",
    44: "restricted",
    45: "load_error",
    46: "assertion",
    47: "test_error",
    48: "resource",
}
FORBIDDEN = frozenset(
    (
        "open",
        "compile",
        "exec",
        "eval",
        "getattr",
        "setattr",
        "delattr",
        "input",
        "globals",
        "locals",
        "vars",
        "dir",
        "exit",
        "quit",
        "breakpoint",
        "memoryview",
        "help",
        "__import__",
        "__builtins__",
        "__loader__",
    )
)


def permitted(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(x.name not in MODULES for x in node.names):
                return False
        if isinstance(node, ast.ImportFrom):
            if (
                node.level
                or node.module not in MODULES
                or any(x.name.startswith("_") for x in node.names)
            ):
                return False
        if isinstance(node, ast.Name) and node.id in FORBIDDEN:
            return False
        if isinstance(node, ast.Attribute) and (
            node.attr.startswith("_")
            and node.attr
            not in {"__init__", "__next__", "__iter__", "__repr__", "__str__", "__eq__"}
        ):
            return False
    return True


def command():
    if (
        sys.platform != "linux"
        or platform.machine() != "x86_64"
        or sys.version_info[:2] != (3, 12)
    ):
        raise RuntimeError("Use the Linux x86_64 uv-managed CPython 3.12 environment")
    bwrap = shutil.which("bwrap")
    base = Path(sys.base_prefix).resolve()
    if (
        not bwrap
        or not (base / "bin/python3.12").is_file()
        or base in (Path("/usr"), Path("/usr/local"), Path("/"))
    ):
        raise RuntimeError("bubblewrap and a dedicated Python runtime are required")
    lib = Path("/usr/lib/x86_64-linux-gnu")
    args = [
        bwrap,
        "--unshare-all",
        "--unshare-user",
        "--unshare-net",
        "--disable-userns",
        "--die-with-parent",
        "--new-session",
        "--cap-drop",
        "ALL",
        "--clearenv",
        "--ro-bind",
        str(base),
        "/python",
    ]
    for soname in (
        "libpthread.so.0",
        "libdl.so.2",
        "libutil.so.1",
        "libm.so.6",
        "libc.so.6",
        "libseccomp.so.2",
    ):
        src = (lib / soname).resolve(strict=True)
        args += ["--ro-bind", str(src), "/lib/x86_64-linux-gnu/" + soname]
    loader = "/lib64/ld-linux-x86-64.so.2"
    args += [
        "--ro-bind",
        loader,
        loader,
        "--remount-ro",
        "/",
        "--",
        "/python/bin/python3.12",
        "-I",
        "-B",
        "-S",
        "-c",
        Path(__file__).read_text(encoding="utf8"),
    ]
    return args


def judge(source, tests, *, timeout=4):
    payload = json.dumps([source, tests], ensure_ascii=True).encode()
    if len(payload) > 256_000:
        return "resource"
    try:
        result = subprocess.run(
            command(),
            input=payload,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            close_fds=True,
            env={"PATH": "/usr/bin:/bin"},
        )
    except subprocess.TimeoutExpired:
        return "timeout"
    if result.returncode in (-9, 137, 152):
        return "resource"
    if result.returncode not in CODES:
        raise RuntimeError(
            f"Isolated judge failed (status {result.returncode}). Execution stopped."
        )
    return CODES[result.returncode]


def selftest():
    for src, tests, want in (
        ("def double(n): return n*2", "assert double(21)==42", "pass"),
        ("x=1", "assert x==2", "assertion"),
        ("x =", "assert True", "syntax"),
        ("import os", "assert True", "restricted"),
        ("open('no')", "assert True", "restricted"),
        ("x=1", "assert missing==1", "test_error"),
    ):
        actual = judge(src, tests)
        if actual != want:
            raise RuntimeError(f"Judge self-test failed ({actual}, expected {want})")


def _restrict():
    """Default deny including reads, writes, file opens, sockets, fork and exec."""
    import ctypes
    import resource

    api = ctypes.CDLL("libseccomp.so.2")
    for kind, n in (
        (resource.RLIMIT_AS, 192 << 20),
        (resource.RLIMIT_CPU, 2),
        (resource.RLIMIT_FSIZE, 0),
        (resource.RLIMIT_CORE, 0),
        (resource.RLIMIT_NPROC, 0),
        (resource.RLIMIT_NOFILE, 3),
    ):
        resource.setrlimit(kind, (n, n))
    c = ctypes.c_void_p
    u = ctypes.c_uint32
    api.seccomp_init.argtypes = [u]
    api.seccomp_init.restype = c
    api.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    api.seccomp_rule_add.argtypes = [c, u, ctypes.c_int, ctypes.c_uint]
    api.seccomp_load.argtypes = [c]
    ctx = api.seccomp_init(0x00050001)  # SCMP_ACT_ERRNO(EPERM)
    if not ctx:
        os._exit(51)
    for syscall in "exit exit_group brk mmap mremap munmap futex clock_gettime getrandom rt_sigreturn".split():
        nr = api.seccomp_syscall_resolve_name(syscall.encode())
        if nr < 0 or api.seccomp_rule_add(ctx, 0x7FFF0000, nr, 0):
            os._exit(52)
    if api.seccomp_load(ctx):
        os._exit(53)
    # An actual file open must be blocked, even for the mounted runtime.
    try:
        os.open("/python/bin/python3.12", os.O_RDONLY)
    except PermissionError:
        return
    os._exit(54)


def _guest():
    if (
        sys.executable != "/python/bin/python3.12"
        or not sys.flags.isolated
        or not sys.flags.no_site
    ):
        raise SystemExit("Use the launcher, never run this file directly")
    if set(os.listdir("/")) != {"python", "lib64", "lib"} or not __debug__:
        os._exit(55)
    import builtins
    import random

    for mod in MODULES:
        __import__(mod)
    random.seed(42)
    source, tests = json.load(sys.stdin)
    _restrict()
    db = vars(builtins).copy()
    for name in FORBIDDEN - {"__import__"}:
        db.pop(name, None)
    db["print"] = lambda *a, **kw: None
    scope = {"__builtins__": db, "__name__": "__main__"}
    quit_now = os._exit
    phase = 43
    try:
        trees = [ast.parse(s) for s in (source, tests)]
        if not all(permitted(t) for t in trees):
            quit_now(44)
        program, checks = [
            compile(t, "<case>", "exec", dont_inherit=True) for t in trees
        ]
        phase = 45
        exec(program, scope)
        phase = 47
        exec(checks, scope)
    except (MemoryError, RecursionError):
        quit_now(48)
    except AssertionError:
        quit_now(46 if phase == 47 else phase)
    except BaseException:
        quit_now(phase)
    quit_now(42)


if __name__ == "__main__":
    _guest()
