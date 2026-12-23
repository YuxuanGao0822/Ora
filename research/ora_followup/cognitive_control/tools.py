"""Observation-only tools. The Python child receives only the source text."""
from __future__ import annotations

import subprocess
import sys

import numpy as np


def _span(a: float, b: float, size: int) -> tuple[int, int]:
    lo, hi = sorted(round(min(1000, max(0, x)) * size / 1000) for x in (a, b))
    if hi - lo >= 64:
        return lo, hi
    lo = min(size - 64, max(0, (lo + hi - 64) // 2))
    return lo, lo + 64


def zoom(images: dict[str, np.ndarray], camera: str, bbox_2d: list) -> tuple[np.ndarray, list[int]]:
    """Return the resized RGB crop and its half-open pixel bounds on the received frame."""
    from PIL import Image

    frame = images[camera]
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = bbox_2d
    left, right = _span(x1, x2, width)
    top, bottom = _span(y1, y2, height)
    crop = Image.fromarray(frame[top:bottom, left:right])
    resized = crop.resize((width, height), Image.Resampling.BICUBIC)
    return np.array(resized), [left, top, right, bottom]


def run_python(code: str) -> tuple[str, bool]:
    """Return up to 512 characters of output and an execution-error flag."""
    try:
        child = subprocess.run(
            [sys.executable, "-IB", __file__], input=code, encoding="utf-8", errors="replace",
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=2,
            env={"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        )
    except subprocess.TimeoutExpired:
        return "TimeoutError: calculation exceeded 2 seconds", True
    output = child.stdout if not child.returncode or child.stdout else f"Python exited with {child.returncode}"
    return output[:512], child.returncode != 0


def _isolate() -> None:
    """After imports, allow memory management, pipe output and exit only (Linux)."""
    import ctypes
    import errno
    import resource

    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.restype = ctypes.c_void_p
    deny, allow = 0x00050000 | errno.EPERM, 0x7FFF0000
    ctx = ctypes.c_void_p(lib.seccomp_init(deny))
    calls = "brk mmap munmap mremap mprotect madvise futex write exit exit_group rt_sigreturn"
    for name in calls.split():
        number = lib.seccomp_syscall_resolve_name(name.encode())
        if lib.seccomp_rule_add(ctx, allow, number, 0):
            raise RuntimeError(f"Cannot configure seccomp for {name}")
    if lib.seccomp_load(ctx):
        raise RuntimeError("Cannot isolate Python tool")


def _scope() -> dict:
    import builtins
    import collections
    import fractions
    import itertools
    import math
    import statistics
    from types import SimpleNamespace

    def select(module, names):
        return SimpleNamespace(**{n: getattr(module, n) for n in names.split()})

    numeric = select(np, """
        array asarray arange linspace zeros ones full eye where clip diff unique nonzero
        concatenate stack vstack hstack column_stack meshgrid reshape transpose dot cross
        matmul sum prod cumsum mean median std var min max argmin argmax argsort sort
        all any allclose isclose average percentile round diag trace pi e inf nan int32 int64 float32 float64
    """)
    numeric.linalg = select(np.linalg, "norm solve lstsq inv det matrix_rank svd eig eigvals")
    vars(numeric).update({k: v for k, v in vars(np).items() if isinstance(v, np.ufunc) and not k.startswith("_")})
    modules = dict(
        math=math, numpy=numeric, itertools=itertools, fractions=select(fractions, "Fraction"),
        collections=select(collections, "Counter defaultdict deque OrderedDict"),
        statistics=select(statistics, " ".join(statistics.__all__)),
    )

    def load(name, globals=None, locals=None, fromlist=(), level=0):
        if level or any(n.startswith("_") for n in fromlist or ()):
            raise ImportError(f"Unsupported import: {name}")
        if name == "numpy.linalg":
            return numeric.linalg if fromlist else numeric
        if name not in modules:
            raise ImportError(f"Unsupported import: {name}")
        return modules[name]

    safe = select(builtins, """
        abs all any bool dict divmod enumerate filter float int isinstance iter len list map
        max min next pow print range reversed round set slice sorted str sum tuple zip
        Exception ArithmeticError ValueError IndexError KeyError TypeError
    """)
    return dict(__builtins__={**vars(safe), "__import__": load}, np=numeric, **modules)


def _compute(code: str) -> None:
    import ast
    import io

    class Output(io.StringIO):
        def write(self, s):
            return super().write(s[:512 - self.tell()])

    scope = _scope()
    _isolate()
    buf = Output()
    sys.stdout = sys.stderr = buf
    try:
        tree = ast.parse(code, "<tool:python>")
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
                raise ValueError("Private attributes are unavailable")
        exec(compile(tree, "<tool:python>", "exec"), scope)
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}")
        raise SystemExit(1) from None
    finally:
        print(buf.getvalue(), end="", file=sys.__stdout__, flush=True)


if __name__ == "__main__":
    _compute(sys.stdin.read())
