"""NumPy-facing wrappers around the C matrix library.

Conventions
-----------
* Everything is float32 and 2-D. Other dtypes are converted (which copies), and
  1-D input is treated as a row vector, shape (1, n). Results are 2-D float32
  arrays, except the reductions, which follow NumPy (see sum / mean / max / argmax).
* Shapes must match exactly. There is no NumPy-style broadcasting: use
  add_bias to add a row vector to every row of a matrix.
* Most functions take an optional ``out=`` array (float32, C-contiguous, right
  shape) and write the result into it, which avoids allocating inside training
  loops. Elementwise functions allow ``out`` to be one of the inputs.
* Errors from the C layer become exceptions: ValueError for bad shapes or
  arguments (including a zero divisor, an invalid axis, or ``out`` overlapping
  an input where that is not allowed) and MemoryError if an allocation fails.
"""
import numpy as np
from ._mat import ffi, lib

__all__ = [
    # elementwise
    "add", "subtract", "multiply", "divide", "axpy",
    "scalar_add", "scalar_subtract", "scalar_multiply", "scalar_divide",
    "scalar_add_", "scalar_subtract_", "scalar_multiply_", "scalar_divide_",
    "sqrt", "exp", "log",
    # activations
    "sigmoid", "relu", "tanh", "d_sigmoid", "d_relu", "d_tanh", "softmax",
    # linear algebra
    "matmul", "matmul_add", "transpose", "add_bias",
    # reductions
    "sum", "mean", "max", "argmax",
    # random initialization
    "seed", "xavier", "he",
]

_ERRORS = {-1: MemoryError, -2: ValueError, -3: ValueError}
_MEANING = {
    -1: "allocation failed",
    -2: "bad argument (zero divisor, invalid axis, or the result overlaps an input)",
    -3: "incompatible shapes",
}


def _check(rc, name, *arrays):
    if rc != 0:
        detail = ""
        if arrays:
            detail = " (shapes: " + ", ".join(str(a.shape) for a in arrays) + ")"
        raise _ERRORS.get(rc, RuntimeError)(
            f"{name} failed: {_MEANING.get(rc, 'error code %d' % rc)}{detail}")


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
        raise ValueError(f"expected a 1-D or 2-D array, got {a.ndim}-D")
    if a.size == 0:
        raise ValueError("empty arrays are not supported")
    return a


def _out_for(out, shape, name):
    """Return a writable float32 array of the given shape: `out` if valid, else a new one."""
    shape = tuple(shape)
    if out is None:
        return np.empty(shape, dtype=np.float32)
    if not isinstance(out, np.ndarray) and callable(getattr(out, "numpy", None)):
        out = out.numpy()                               # a matlib.Matrix: use its buffer
    if not isinstance(out, np.ndarray):
        raise ValueError(f"{name}: out must be a NumPy array")
    if out.dtype != np.float32:
        raise ValueError(f"{name}: out must be float32, got {out.dtype}")
    if out.shape != shape:
        raise ValueError(f"{name}: out has shape {out.shape}, expected {shape}")
    if not out.flags.c_contiguous or not out.flags.writeable:
        raise ValueError(f"{name}: out must be writable and C-contiguous")
    return out


# ---------------------------------------------------------------- generic helpers

def _binary(name, fn, a, b, out):
    A, B = _Mat(_prep(a)), _Mat(_prep(b))
    R = _Mat(_out_for(out, A.arr.shape, name))
    _check(fn(A.mat, B.mat, R.mat), name, A.arr, B.arr)
    return R.arr


def _unary(name, fn, a, out):
    A = _Mat(_prep(a))
    R = _Mat(_out_for(out, A.arr.shape, name))
    _check(fn(A.mat, R.mat), name, A.arr)
    return R.arr


def _scalar(name, fn, a, x, out):
    A = _Mat(_prep(a))
    R = _Mat(_out_for(out, A.arr.shape, name))
    _check(fn(A.mat, float(x), R.mat), name, A.arr)
    return R.arr


def _inplace(name, fn, a, x):
    """In-place ops must modify the caller's array, so they never convert or copy."""
    original = a
    if not isinstance(a, np.ndarray) and callable(getattr(a, "numpy", None)):
        a = a.numpy()                                   # a matlib.Matrix: modify its buffer
    if (not isinstance(a, np.ndarray) or a.dtype != np.float32 or a.ndim != 2
            or not a.flags.c_contiguous or not a.flags.writeable):
        raise ValueError(f"{name}: needs a writable, C-contiguous, 2-D float32 array")
    if a.size == 0:
        raise ValueError("empty arrays are not supported")
    _check(fn(_Mat(a).mat, float(x)), name, a)
    return original


def _axis2(axis, name):
    """Softmax axis, NumPy style: 0 / -2 are columns, 1 / -1 are rows."""
    if axis in (0, -2):
        return 0
    if axis in (1, -1):
        return 1
    raise ValueError(f"{name}: axis must be 0, 1, -1 or -2, got {axis!r}")


# ---------------------------------------------------------------- elementwise

def add(a, b, out=None):
    """a + b (same shapes)."""
    return _binary("add", lib.mat_add, a, b, out)


def subtract(a, b, out=None):
    """a - b (same shapes)."""
    return _binary("subtract", lib.mat_subtract, a, b, out)


def multiply(a, b, out=None):
    """Elementwise a * b (same shapes). Not a matrix product: see matmul."""
    return _binary("multiply", lib.mat_elementwise_multiply, a, b, out)


def divide(a, b, out=None):
    """Elementwise a / b (same shapes)."""
    return _binary("divide", lib.mat_elementwise_divide, a, b, out)


def axpy(alpha, x, y, out=None):
    """alpha * x + y. With out=y this is the in-place update  y += alpha * x."""
    X, Y = _Mat(_prep(x)), _Mat(_prep(y))
    R = _Mat(_out_for(out, X.arr.shape, "axpy"))
    _check(lib.mat_add_scalar_multiple(X.mat, float(alpha), Y.mat, R.mat), "axpy", X.arr, Y.arr)
    return R.arr


def scalar_add(a, x, out=None):
    """a + x"""
    return _scalar("scalar_add", lib.scal_add, a, x, out)


def scalar_subtract(a, x, out=None):
    """a - x"""
    return _scalar("scalar_subtract", lib.scal_subtract, a, x, out)


def scalar_multiply(a, x, out=None):
    """a * x"""
    return _scalar("scalar_multiply", lib.scal_multiply, a, x, out)


def scalar_divide(a, x, out=None):
    """a / x (x == 0 raises ValueError)."""
    return _scalar("scalar_divide", lib.scal_divide, a, x, out)


def scalar_add_(a, x):
    """In place: a += x. `a` must be a writable C-contiguous float32 2-D array."""
    return _inplace("scalar_add_", lib.scal_add_, a, x)


def scalar_subtract_(a, x):
    """In place: a -= x."""
    return _inplace("scalar_subtract_", lib.scal_subtract_, a, x)


def scalar_multiply_(a, x):
    """In place: a *= x."""
    return _inplace("scalar_multiply_", lib.scal_multiply_, a, x)


def scalar_divide_(a, x):
    """In place: a /= x (x == 0 raises ValueError)."""
    return _inplace("scalar_divide_", lib.scal_divide_, a, x)


def sqrt(a, out=None):
    return _unary("sqrt", lib.mat_sqrt, a, out)


def exp(a, out=None):
    return _unary("exp", lib.mat_exp, a, out)


def log(a, out=None):
    return _unary("log", lib.mat_log, a, out)


# ---------------------------------------------------------------- activations

def sigmoid(a, out=None):
    return _unary("sigmoid", lib.mat_sigmoid, a, out)


def relu(a, out=None):
    return _unary("relu", lib.mat_relu, a, out)


def tanh(a, out=None):
    return _unary("tanh", lib.mat_tanh, a, out)


def d_sigmoid(a, out=None):
    """Derivative of the sigmoid, evaluated at the pre-activation input a."""
    return _unary("d_sigmoid", lib.mat_d_sigmoid, a, out)


def d_relu(a, out=None):
    """Derivative of ReLU at the pre-activation input a (0 at a == 0)."""
    return _unary("d_relu", lib.mat_d_relu, a, out)


def d_tanh(a, out=None):
    """Derivative of tanh at the pre-activation input a."""
    return _unary("d_tanh", lib.mat_d_tanh, a, out)


def softmax(a, axis=1, out=None):
    """Numerically stable softmax. axis=1 (default): each row sums to 1. axis=0: each column."""
    c_axis = _axis2(axis, "softmax")
    A = _Mat(_prep(a))
    R = _Mat(_out_for(out, A.arr.shape, "softmax"))
    _check(lib.mat_softmax(A.mat, R.mat, c_axis), "softmax", A.arr)
    return R.arr


# ---------------------------------------------------------------- linear algebra

def matmul(a, b, trans_a=False, trans_b=False, alpha=1.0, beta=0.0, out=None):
    """alpha * op(a) @ op(b) + beta * out, where op(x) is x or x.T.

    beta=0 (default) overwrites the result. A non-zero beta accumulates into
    `out`, so it needs one. `out` must not share memory with a or b.
    """
    A, B = _Mat(_prep(a)), _Mat(_prep(b))
    m = A.arr.shape[1] if trans_a else A.arr.shape[0]
    n = B.arr.shape[0] if trans_b else B.arr.shape[1]
    if out is None:
        if beta != 0.0:
            raise ValueError("matmul: beta != 0 needs an existing out array to accumulate into")
        out = np.zeros((m, n), dtype=np.float32)
    else:
        out = _out_for(out, (m, n), "matmul")
    R = _Mat(out)
    _check(lib.mat_gemm(A.mat, int(bool(trans_a)), B.mat, int(bool(trans_b)),
                        R.mat, float(alpha), float(beta)), "matmul", A.arr, B.arr)
    return out


def matmul_add(a, b, c, out=None):
    """a @ b + c. `out` may be c itself, but must not overlap a or b."""
    A, B, C = _Mat(_prep(a)), _Mat(_prep(b)), _Mat(_prep(c))
    R = _Mat(_out_for(out, (A.arr.shape[0], B.arr.shape[1]), "matmul_add"))
    _check(lib.mat_multiply_add(A.mat, B.mat, C.mat, R.mat), "matmul_add", A.arr, B.arr, C.arr)
    return R.arr


def transpose(a, out=None):
    A = _Mat(_prep(a))
    R = _Mat(_out_for(out, (A.arr.shape[1], A.arr.shape[0]), "transpose"))
    _check(lib.transpose(A.mat, R.mat), "transpose", A.arr)
    return R.arr


def add_bias(bias, a, out=None):
    """Add a row vector (1, n) or (n,) to every row of a (m, n) matrix."""
    V, M = _Mat(_prep(bias)), _Mat(_prep(a))
    R = _Mat(_out_for(out, M.arr.shape, "add_bias"))
    _check(lib.add_vector_and_matrix(V.mat, M.mat, R.mat), "add_bias", V.arr, M.arr)
    return R.arr


# ---------------------------------------------------------------- reductions

def _reduce(name, fn, a, axis):
    arr = np.ascontiguousarray(a, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"{name}: needs a 2-D array, got {arr.ndim}-D")
    if arr.size == 0:
        raise ValueError("empty arrays are not supported")
    if axis is None:
        c_axis, shape = -1, (1, 1)
    elif axis in (0, -2):
        c_axis, shape = 0, (1, arr.shape[1])
    elif axis in (1, -1):
        c_axis, shape = 1, (arr.shape[0], 1)
    else:
        raise ValueError(f"{name}: axis must be None, 0, 1, -1 or -2, got {axis!r}")
    A = _Mat(arr)
    out = np.empty(shape, dtype=np.float32)
    _check(fn(A.mat, _Mat(out).mat, c_axis), name, arr)
    return out


def _as_result(out, axis):
    """NumPy-style result: a scalar for axis=None, otherwise a 1-D array."""
    return out[0, 0] if axis is None else out.reshape(-1)


def sum(a, axis=None):                                   # noqa: A001
    """Sum over everything (axis=None), down each column (0) or across each row (1)."""
    return _as_result(_reduce("sum", lib.sum_reduce, a, axis), axis)


def mean(a, axis=None):
    return _as_result(_reduce("mean", lib.mean_reduce, a, axis), axis)


def max(a, axis=None):                                   # noqa: A001
    return _as_result(_reduce("max", lib.max_reduce, a, axis), axis)


def argmax(a, axis=None):
    """Index of the maximum; ties go to the first occurrence. axis=None gives a flat index."""
    out = _reduce("argmax", lib.argmax_reduce, a, axis)
    return int(out[0, 0]) if axis is None else out.reshape(-1).astype(np.int64)


# ---------------------------------------------------------------- random initialization

_DISTRIBUTIONS = {"normal": 0, "uniform": 1}


def seed(value):
    """Seed the library's random number generator. 0 seeds from the clock."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or not 0 <= value < 2 ** 32:
        raise ValueError("seed must be an integer in [0, 2**32); 0 seeds from the clock")
    lib.mat_seed(int(value))


def _new_shape(shape, name):
    try:
        rows, cols = (int(s) for s in shape)
    except (TypeError, ValueError):
        raise ValueError(f"{name}: shape must be (rows, cols)") from None
    if rows <= 0 or cols <= 0:
        raise ValueError(f"{name}: shape must be positive, got {(rows, cols)}")
    return rows, cols


def _distribution(distribution, name):
    code = _DISTRIBUTIONS.get(distribution)
    if code is None:
        raise ValueError(f"{name}: distribution must be 'normal' or 'uniform', got {distribution!r}")
    return code


def xavier(shape, fan_in, fan_out, distribution="normal"):
    """New (rows, cols) array with Xavier/Glorot initialization.

    normal: std = sqrt(2 / (fan_in + fan_out)).  uniform: +-sqrt(6 / (fan_in + fan_out)).
    """
    code = _distribution(distribution, "xavier")
    out = np.zeros(_new_shape(shape, "xavier"), dtype=np.float32)
    _check(lib.xavier(_Mat(out).mat, code, int(fan_in), int(fan_out)), "xavier", out)
    return out


def he(shape, fan_in, distribution="normal"):
    """New (rows, cols) array with He initialization (for ReLU layers).

    normal: std = sqrt(2 / fan_in).  uniform: +-sqrt(6 / fan_in).
    """
    code = _distribution(distribution, "he")
    out = np.zeros(_new_shape(shape, "he"), dtype=np.float32)
    _check(lib.he(_Mat(out).mat, code, int(fan_in)), "he", out)
    return out
