import numpy as np
from ._mat import ffi, lib

_ERRORS = {-1: MemoryError, -2: ValueError, -3: ValueError}

def _check(rc, name):
    if rc != 0:
        raise _ERRORS.get(rc, RuntimeError)(f"{name} failed (code {rc})")

class _Mat:
    """Non-owning Mat that points into a NumPy array (zero-copy)."""
    def __init__(self, arr):
        self.arr = arr                                  # keeps memory alive
        self.buf = ffi.from_buffer("float[]", arr)
        self.mat = ffi.new("Mat *", {
            "data": ffi.cast("float *", self.buf),
            "rows": arr.shape[0], "cols": arr.shape[1],
            "stride": arr.shape[1], "owns": 0})

def _prep(x):
    a = np.ascontiguousarray(x, dtype=np.float32)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    if a.ndim != 2:
        raise ValueError("expected a 1-D or 2-D array")
    return a

def add(a, b):
    A, B = _Mat(_prep(a)), _Mat(_prep(b))
    out = np.empty_like(A.arr)
    R = _Mat(out)
    _check(lib.mat_add(A.mat, B.mat, R.mat), "add")
    return out

def matmul(a, b, trans_a=False, trans_b=False):
    A, B = _Mat(_prep(a)), _Mat(_prep(b))
    m = A.arr.shape[1] if trans_a else A.arr.shape[0]
    n = B.arr.shape[0] if trans_b else B.arr.shape[1]
    out = np.zeros((m, n), dtype=np.float32)
    R = _Mat(out)
    _check(lib.mat_gemm(A.mat, trans_a, B.mat, trans_b, R.mat, 1.0, 0.0), "matmul")
    return out