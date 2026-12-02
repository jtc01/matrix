"""Matrix: a Python object that owns a C ``Mat`` (64-byte-aligned float32 buffer).

    A = matlib.Matrix(3, 4)                    # zeros
    B = matlib.Matrix.from_array([[1, 2], [3, 4]])
    C = (B @ B.T + 1.0) * 0.5                  # operators run the C routines
    C.numpy()                                  # zero-copy NumPy view of the C buffer

The buffer is allocated by the C library (mat_new) and freed automatically
when the last reference goes away, including any NumPy view of it.

Operators need matching shapes (no broadcasting), exactly like the functional
API. ``+ - * /`` between two Matrix objects are elementwise; ``@`` is the
matrix product. The right-hand operand may be a Matrix, a NumPy array, a list
or a number. Results are new Matrix objects. In-place operators (``+=`` and so
on) write into the left-hand Matrix.

The functional API (matlib.add, matlib.matmul, ...) accepts a Matrix anywhere
it accepts an array, and accepts one as ``out=`` (it then returns the NumPy
view of that buffer).
"""
import numbers

import numpy as np

from ._mat import ffi, lib
from .core import _check, _prep

__all__ = ["Matrix"]

_INT_MAX = 2 ** 31 - 1


class _View:
    """Exposes a Matrix's buffer to NumPy and keeps the Matrix alive while the view exists."""

    def __init__(self, owner):
        self._owner = owner
        m = owner._ptr
        self.__array_interface__ = {
            "version": 3,
            "shape": (m.rows, m.cols),
            "typestr": np.dtype(np.float32).str,
            "data": (int(ffi.cast("uintptr_t", m.data)), False),   # False = writable
        }


def _dims(rows, cols):
    try:
        if isinstance(rows, bool) or isinstance(cols, bool):
            raise TypeError
        r, c = int(rows), int(cols)
        if r != rows or c != cols:
            raise TypeError
    except (TypeError, ValueError):
        raise ValueError(f"Matrix: rows and cols must be integers, got {rows!r}, {cols!r}") from None
    if r <= 0 or c <= 0:
        raise ValueError(f"Matrix: dimensions must be positive, got {(r, c)}")
    if r > _INT_MAX or c > _INT_MAX:
        raise ValueError(f"Matrix: dimensions must be below 2**31, got {(r, c)}")
    return r, c


def _is_number(x):
    return isinstance(x, numbers.Real)


class Matrix:
    """A 2-D float32 matrix whose memory is owned by the C library."""

    # Make `ndarray <op> Matrix` defer to Matrix.__r<op>__ instead of broadcasting.
    __array_priority__ = 1000
    __array_ufunc__ = None

    # ------------------------------------------------------------ construction

    def __init__(self, rows, cols):
        """A rows x cols matrix of zeros."""
        r, c = _dims(rows, cols)
        ptr = lib.mat_new(r, c)
        if ptr == ffi.NULL:
            raise MemoryError(f"Matrix: could not allocate {r} x {c} floats")
        self._ptr = ffi.gc(ptr, lib.mat_delete)

    @classmethod
    def zeros(cls, rows, cols):
        return cls(rows, cols)

    @classmethod
    def ones(cls, rows, cols):
        return cls.full(rows, cols, 1.0)

    @classmethod
    def full(cls, rows, cols, value):
        m = cls(rows, cols)
        lib.mat_fill(m._ptr, float(value))
        return m

    @classmethod
    def from_array(cls, x):
        """Copy a NumPy array, list or Matrix into a new Matrix (1-D input becomes a row)."""
        a = _prep(x)
        m = cls(a.shape[0], a.shape[1])
        m.numpy()[...] = a
        return m

    # ------------------------------------------------------------ properties

    @property
    def rows(self):
        return self._ptr.rows

    @property
    def cols(self):
        return self._ptr.cols

    @property
    def shape(self):
        return (self._ptr.rows, self._ptr.cols)

    @property
    def size(self):
        return self._ptr.rows * self._ptr.cols

    @property
    def T(self):
        """Transposed copy."""
        res = Matrix(self.cols, self.rows)
        _check(lib.transpose(self._ptr, res._ptr), "transpose", self)
        return res

    # ------------------------------------------------------------ NumPy interop

    def numpy(self):
        """Zero-copy float32 NumPy view of the C buffer. Writes go straight into the Matrix."""
        return np.asarray(_View(self))

    def __array__(self, dtype=None, copy=None):
        arr = self.numpy()
        if dtype is not None and np.dtype(dtype) != arr.dtype:
            return arr.astype(dtype)
        return arr.copy() if copy else arr

    def tolist(self):
        return self.numpy().tolist()

    def copy(self):
        res = Matrix(self.rows, self.cols)
        _check(lib.mat_copy(self._ptr, res._ptr), "copy", self)
        return res

    __copy__ = copy

    def __deepcopy__(self, memo):
        return self.copy()

    def __reduce__(self):
        return (Matrix.from_array, (self.numpy().copy(),))

    def fill(self, value):
        """Set every element to value. Returns self."""
        lib.mat_fill(self._ptr, float(value))
        return self

    # ------------------------------------------------------------ indexing

    def __getitem__(self, key):
        return self.numpy()[key]

    def __setitem__(self, key, value):
        self.numpy()[key] = value

    def __len__(self):
        return self.rows

    def __repr__(self):
        return "Matrix(" + np.array2string(self.numpy(), separator=", ", prefix="Matrix(") + ")"

    # ------------------------------------------------------------ arithmetic

    @staticmethod
    def _as_matrix(other):
        if isinstance(other, Matrix):
            return other
        if other is None or isinstance(other, (str, bytes)):
            return NotImplemented
        try:
            return Matrix.from_array(other)
        except TypeError:
            return NotImplemented

    def _arith(self, other, mat_fn, scal_fn, name, out=None):
        res = out if out is not None else Matrix(self.rows, self.cols)
        if _is_number(other):
            _check(scal_fn(self._ptr, float(other), res._ptr), name, self)
            return res
        o = self._as_matrix(other)
        if o is NotImplemented:
            return o
        _check(mat_fn(self._ptr, o._ptr, res._ptr), name, self, o)
        return res

    def _reflected(self, other, mat_fn, name):
        if _is_number(other):
            o = Matrix.full(self.rows, self.cols, other)
        else:
            o = self._as_matrix(other)
            if o is NotImplemented:
                return o
        res = Matrix(self.rows, self.cols)
        _check(mat_fn(o._ptr, self._ptr, res._ptr), name, o, self)
        return res

    def __add__(self, other):
        return self._arith(other, lib.mat_add, lib.scal_add, "add")

    def __sub__(self, other):
        return self._arith(other, lib.mat_subtract, lib.scal_subtract, "subtract")

    def __mul__(self, other):
        return self._arith(other, lib.mat_elementwise_multiply, lib.scal_multiply, "multiply")

    def __truediv__(self, other):
        return self._arith(other, lib.mat_elementwise_divide, lib.scal_divide, "divide")

    __radd__ = __add__
    __rmul__ = __mul__

    def __rsub__(self, other):
        return self._reflected(other, lib.mat_subtract, "subtract")

    def __rtruediv__(self, other):
        return self._reflected(other, lib.mat_elementwise_divide, "divide")

    def __iadd__(self, other):
        return self._arith(other, lib.mat_add, lib.scal_add, "add", out=self)

    def __isub__(self, other):
        return self._arith(other, lib.mat_subtract, lib.scal_subtract, "subtract", out=self)

    def __imul__(self, other):
        return self._arith(other, lib.mat_elementwise_multiply, lib.scal_multiply, "multiply", out=self)

    def __itruediv__(self, other):
        return self._arith(other, lib.mat_elementwise_divide, lib.scal_divide, "divide", out=self)

    def __neg__(self):
        res = Matrix(self.rows, self.cols)
        _check(lib.scal_multiply(self._ptr, -1.0, res._ptr), "neg", self)
        return res

    def __matmul__(self, other):
        o = self._as_matrix(other)
        if o is NotImplemented:
            return o
        return Matrix._matmul(self, o)

    def __rmatmul__(self, other):
        o = self._as_matrix(other)
        if o is NotImplemented:
            return o
        return Matrix._matmul(o, self)

    @staticmethod
    def _matmul(a, b):
        res = Matrix(a.rows, b.cols)
        _check(lib.mat_gemm(a._ptr, 0, b._ptr, 0, res._ptr, 1.0, 0.0), "matmul", a, b)
        return res

    # Matrix has no meaningful truth value or equality beyond identity; use np.array_equal.
    __hash__ = object.__hash__
