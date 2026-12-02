"""Tests for matlib.Matrix, the class that owns a C Mat. Results are checked against NumPy."""
import copy
import gc
import pickle
import sys

import numpy as np
import pytest

import matlib
from matlib import Matrix


def f32(*shape, lo=-1.0, hi=1.0, seed=0):
    return np.random.default_rng(seed).uniform(lo, hi, size=shape).astype(np.float32)


def close(actual, desired, rtol=1e-5, atol=1e-6):
    np.testing.assert_allclose(np.asarray(actual), desired, rtol=rtol, atol=atol)


# =============================================================== construction

def test_new_matrix_is_zeros():
    m = Matrix(3, 5)
    assert m.shape == (3, 5) and m.rows == 3 and m.cols == 5 and m.size == 15
    assert len(m) == 3
    np.testing.assert_array_equal(m.numpy(), np.zeros((3, 5)))


@pytest.mark.parametrize("shape", [(1, 1), (1, 7), (7, 1), (7, 13), (16, 16), (33, 65)])
def test_odd_sizes_round_trip(shape):
    a = f32(*shape, seed=1)
    m = Matrix.from_array(a)
    np.testing.assert_array_equal(m.numpy(), a)


@pytest.mark.parametrize("args", [(0, 3), (3, 0), (-1, 2), (2.5, 2), ("a", 2), (None, 2),
                                  (True, 2), (2 ** 31, 2), (2, 2 ** 40)])
def test_bad_dimensions_are_rejected(args):
    with pytest.raises(ValueError):
        Matrix(*args)


def test_absurdly_large_matrix_raises_memory_error_not_a_crash():
    with pytest.raises(MemoryError):
        Matrix(2 ** 31 - 1, 2 ** 31 - 1)


def test_full_ones_zeros():
    np.testing.assert_array_equal(Matrix.ones(2, 3).numpy(), np.ones((2, 3)))
    np.testing.assert_array_equal(Matrix.full(2, 3, 7.5).numpy(), np.full((2, 3), 7.5))
    np.testing.assert_array_equal(Matrix.zeros(2, 3).numpy(), np.zeros((2, 3)))


def test_from_array_accepts_lists_ints_float64_and_1d():
    close(Matrix.from_array([[1, 2], [3, 4]]), [[1, 2], [3, 4]])
    close(Matrix.from_array(np.arange(6).reshape(2, 3)), np.arange(6).reshape(2, 3))
    assert Matrix.from_array(np.ones((2, 2))).numpy().dtype == np.float32
    assert Matrix.from_array([1, 2, 3]).shape == (1, 3)
    close(Matrix.from_array(f32(4, 3).T), f32(4, 3).T)                 # non-contiguous input


def test_from_array_rejects_bad_input():
    for bad in (np.ones((2, 2, 2)), np.empty((0, 3)), np.empty((3, 0))):
        with pytest.raises(ValueError):
            Matrix.from_array(bad)


def test_from_array_copies():
    a = f32(3, 3)
    m = Matrix.from_array(a)
    a[0, 0] = 99
    assert m[0, 0] != 99
    m[1, 1] = -5
    assert a[1, 1] != -5


# =============================================================== NumPy view and memory ownership

def test_numpy_view_shares_memory_and_is_writable():
    m = Matrix(2, 2)
    v = m.numpy()
    assert v.dtype == np.float32 and v.flags.c_contiguous and v.flags.writeable
    v[0, 1] = 3.0
    assert m[0, 1] == 3.0
    m[1, 0] = 4.0
    assert v[1, 0] == 4.0
    assert np.shares_memory(m.numpy(), v)


def test_view_keeps_the_memory_alive_after_the_matrix_is_gone():
    m = Matrix.from_array(f32(50, 50, seed=3))
    expected = m.numpy().copy()
    v = m.numpy()
    del m
    gc.collect()
    junk = [Matrix.from_array(f32(50, 50, seed=i)) for i in range(20)]   # try to reuse freed memory
    np.testing.assert_array_equal(v, expected)
    del junk


def test_slices_of_a_view_also_keep_it_alive():
    m = Matrix.from_array(f32(10, 10, seed=4))
    sub = m.numpy()[2:5, 3:7]
    expected = sub.copy()
    del m
    gc.collect()
    [Matrix.zeros(10, 10) for _ in range(20)]
    np.testing.assert_array_equal(sub, expected)


def test_array_protocol():
    a = f32(3, 4, seed=5)
    m = Matrix.from_array(a)
    np.testing.assert_array_equal(np.asarray(m), a)
    assert np.asarray(m, dtype=np.float64).dtype == np.float64
    c = np.array(m, copy=True)
    c[0, 0] = 123
    assert m[0, 0] != 123
    np.testing.assert_array_equal(np.array(m), a)
    assert m.tolist() == a.tolist()


def test_indexing_and_iteration():
    a = f32(3, 4, seed=6)
    m = Matrix.from_array(a)
    assert m[1, 2] == a[1, 2]
    np.testing.assert_array_equal(m[1], a[1])
    np.testing.assert_array_equal(m[:, 2], a[:, 2])
    m[0] = 7.0
    assert (m.numpy()[0] == 7.0).all()
    m[:, 1] = [1, 2, 3]
    np.testing.assert_array_equal(m.numpy()[:, 1], [1, 2, 3])
    with pytest.raises(IndexError):
        m[3, 0]
    assert len(list(m)) == 3


def test_repr_mentions_values():
    r = repr(Matrix.from_array([[1, 2], [3, 4]]))
    assert r.startswith("Matrix(") and "3." in r


def test_copy_is_independent():
    m = Matrix.from_array(f32(4, 4, seed=7))
    for c in (m.copy(), copy.copy(m), copy.deepcopy(m)):
        assert isinstance(c, Matrix) and c is not m
        np.testing.assert_array_equal(c.numpy(), m.numpy())
        c[0, 0] = 1234
        assert m[0, 0] != 1234


def test_pickle_round_trip():
    m = Matrix.from_array(f32(4, 5, seed=8))
    m2 = pickle.loads(pickle.dumps(m))
    assert isinstance(m2, Matrix)
    np.testing.assert_array_equal(m2.numpy(), m.numpy())


def test_fill_returns_self():
    m = Matrix(2, 2)
    assert m.fill(2.5) is m
    assert (m.numpy() == 2.5).all()


def test_transpose():
    a = f32(3, 5, seed=9)
    m = Matrix.from_array(a)
    t = m.T
    assert isinstance(t, Matrix) and t.shape == (5, 3)
    np.testing.assert_array_equal(t.numpy(), a.T)
    np.testing.assert_array_equal(t.T.numpy(), a)


# =============================================================== operators

@pytest.mark.parametrize("shape", [(1, 1), (1, 6), (6, 1), (4, 5), (17, 9)])
def test_elementwise_operators_match_numpy(shape):
    a, b = f32(*shape, seed=1), f32(*shape, lo=0.5, hi=2.0, seed=2)
    A, B = Matrix.from_array(a), Matrix.from_array(b)
    for got, want in [(A + B, a + b), (A - B, a - b), (A * B, a * b), (A / B, a / b)]:
        assert isinstance(got, Matrix)
        close(got, want)
    np.testing.assert_array_equal(A.numpy(), a)                          # operands untouched
    np.testing.assert_array_equal(B.numpy(), b)


def test_operators_return_new_matrices():
    A = Matrix.ones(2, 2)
    R = A + A
    assert R is not A
    R[0, 0] = 99
    assert A[0, 0] == 1.0


def test_scalar_operators_and_reflected_forms():
    a = f32(3, 4, lo=0.5, hi=2.0, seed=3)
    A = Matrix.from_array(a)
    close(A + 2, a + 2)
    close(2 + A, 2 + a)
    close(A - 2.5, a - 2.5)
    close(2.5 - A, 2.5 - a)
    close(A * 3, a * 3)
    close(3 * A, 3 * a)
    close(A / 4, a / 4)
    close(4 / A, 4 / a, rtol=1e-5)
    close(A * np.float32(2), a * 2)
    close(-A, -a)


def test_array_and_list_operands():
    a, b = f32(3, 4, seed=1), f32(3, 4, lo=0.5, hi=2.0, seed=2)
    A = Matrix.from_array(a)
    close(A + b, a + b)
    close(A * b.tolist(), a * b)
    close(A - b.astype(np.float64), a - b)
    close(A / b, a / b)


def test_ndarray_on_the_left_still_gives_a_matrix():
    a, b = f32(3, 4, seed=1), f32(3, 4, lo=0.5, hi=2.0, seed=2)
    B = Matrix.from_array(b)
    for got, want in [(a + B, a + b), (a - B, a - b), (a * B, a * b), (a / B, a / b)]:
        assert isinstance(got, Matrix)
        close(got, want)
    assert isinstance(a @ Matrix.from_array(b.T), Matrix)
    close(a @ Matrix.from_array(b.T), a @ b.T, rtol=1e-4, atol=1e-5)
    close(np.float32(2) * B, 2 * b)                                      # NumPy scalar on the left


@pytest.mark.parametrize("m,k,n", [(1, 1, 1), (1, 5, 3), (5, 3, 1), (7, 9, 4), (16, 16, 16), (33, 17, 9)])
def test_matmul_operator_matches_numpy(m, k, n):
    a, b = f32(m, k, seed=1), f32(k, n, seed=2)
    R = Matrix.from_array(a) @ Matrix.from_array(b)
    assert isinstance(R, Matrix) and R.shape == (m, n)
    close(R, a.astype(np.float64) @ b.astype(np.float64), rtol=1e-4, atol=1e-5 * (k + 4))
    close(Matrix.from_array(a) @ b, a @ b, rtol=1e-4, atol=1e-5)         # ndarray on the right


def test_gradient_style_expression_with_transpose():
    x, w = f32(8, 4, seed=1), f32(4, 3, seed=2)
    X, W = Matrix.from_array(x), Matrix.from_array(w)
    close(X.T @ (X @ W), x.T @ (x @ w), rtol=1e-4, atol=1e-4)


def test_in_place_operators_modify_the_same_object():
    a, b = f32(3, 4, seed=1), f32(3, 4, lo=0.5, hi=2.0, seed=2)
    A, B = Matrix.from_array(a), Matrix.from_array(b)
    ident = A
    A += B
    close(A, a + b)
    A -= B
    close(A, a)
    A *= B
    close(A, a * b)
    A /= B
    close(A, a, rtol=1e-4)
    A += 1.5
    A *= 2
    A -= 0.5
    A /= 4
    close(A, ((a + 1.5) * 2 - 0.5) / 4, rtol=1e-4)
    assert A is ident
    np.testing.assert_array_equal(B.numpy(), b)


def test_in_place_with_a_numpy_view_alias():
    A = Matrix.from_array(f32(2, 2, seed=1))
    v = A.numpy()
    A += 1.0
    close(v, f32(2, 2, seed=1) + 1.0)                                    # the view sees the update


def test_a_matrix_can_be_both_operands():
    a = f32(3, 3, seed=1)
    A = Matrix.from_array(a)
    close(A + A, 2 * a)
    close(A * A, a * a)
    close(A @ A, a @ a, rtol=1e-4, atol=1e-5)


def test_shape_mismatches_raise_value_error():
    A, B = Matrix(2, 3), Matrix(3, 2)
    for op in (lambda: A + B, lambda: A - B, lambda: A * B, lambda: A / B, lambda: A @ A):
        with pytest.raises(ValueError, match="shape"):
            op()
    with pytest.raises(ValueError):
        A + np.ones((1, 3))                                              # no broadcasting
    with pytest.raises(ValueError):
        A += B


def test_failed_in_place_operation_leaves_the_matrix_unchanged():
    a = f32(2, 3, seed=1)
    A = Matrix.from_array(a)
    with pytest.raises(ValueError):
        A += Matrix(3, 2)
    np.testing.assert_array_equal(A.numpy(), a)
    with pytest.raises(ValueError):
        A /= 0
    np.testing.assert_array_equal(A.numpy(), a)


def test_division_by_a_zero_scalar_raises():
    with pytest.raises(ValueError):
        Matrix.ones(2, 2) / 0
    with pytest.raises(ValueError):
        Matrix.ones(2, 2) / 0.0


def test_unsupported_operands_return_not_implemented():
    A = Matrix(2, 2)
    with pytest.raises(TypeError):
        A + "text"
    with pytest.raises(TypeError):
        A @ object()
    with pytest.raises(TypeError):
        A + None


# =============================================================== mixing with the functional API

def test_functional_api_accepts_matrices_as_inputs():
    a, b = f32(3, 4, seed=1), f32(3, 4, seed=2)
    A, B = Matrix.from_array(a), Matrix.from_array(b)
    close(matlib.add(A, B), a + b)
    close(matlib.add(A, b), a + b)
    close(matlib.sigmoid(A), 1 / (1 + np.exp(-a.astype(np.float64))))
    close(matlib.matmul(A, B, trans_b=True), a @ b.T, rtol=1e-4, atol=1e-5)
    close(matlib.softmax(A), np.exp(a) / np.exp(a).sum(1, keepdims=True), atol=1e-6)
    close(matlib.sum(A, axis=0), a.sum(0), atol=1e-5)
    assert matlib.argmax(A) == int(a.argmax())
    np.testing.assert_array_equal(A.numpy(), a)


def test_functional_api_accepts_a_matrix_as_out():
    a, b = f32(3, 4, seed=1), f32(3, 4, seed=2)
    A, B, R = Matrix.from_array(a), Matrix.from_array(b), Matrix(3, 4)
    matlib.add(A, B, out=R)
    close(R, a + b)
    matlib.sigmoid(A, out=A)                                             # in place
    close(A, 1 / (1 + np.exp(-a.astype(np.float64))))
    P = Matrix(3, 3)
    matlib.matmul(B, B, trans_b=True, out=P)
    close(P, b @ b.T, rtol=1e-4, atol=1e-5)
    with pytest.raises(ValueError):
        matlib.add(A, B, out=Matrix(4, 3))                               # wrong shape


def test_inplace_scalar_functions_accept_a_matrix():
    M = Matrix.ones(2, 3)
    assert matlib.scalar_multiply_(M, 4.0) is M
    assert (M.numpy() == 4.0).all()
    matlib.scalar_add_(M, 1.0)
    assert (M.numpy() == 5.0).all()


def test_optimizer_update_with_matrix_operators():
    """w -= lr * grad, written with operators, matches the NumPy result."""
    rng = np.random.default_rng(0)
    w = rng.standard_normal((4, 3)).astype(np.float32)
    W = Matrix.from_array(w)
    for _ in range(10):
        g = rng.standard_normal((4, 3)).astype(np.float32)
        W -= Matrix.from_array(g) * 0.1
        w -= 0.1 * g
    close(W, w, rtol=1e-4, atol=1e-5)


def test_linear_regression_trains_using_only_matrix_operators():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((64, 4)).astype(np.float32)
    y = (x @ rng.standard_normal((4, 2))).astype(np.float32)
    X, Y, W = Matrix.from_array(x), Matrix.from_array(y), Matrix(4, 2)
    first = None
    for _ in range(300):
        err = X @ W - Y
        loss = float((err.numpy().astype(np.float64) ** 2).sum() / 128)
        first = loss if first is None else first
        W -= (X.T @ err) * (0.1 / 64)
    assert loss < 0.001 * first


# =============================================================== lifetime stress

def test_creating_and_destroying_many_matrices_does_not_leak():
    resource = pytest.importorskip("resource")

    def rss():
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r if sys.platform == "darwin" else r * 1024

    for _ in range(2000):                                               # warm up
        Matrix(16, 16)
    gc.collect()
    before = rss()
    a = Matrix.ones(16, 16)
    for _ in range(50_000):
        b = a + a
        c = b @ a
        d = c.numpy()                                                   # view + keepalive per iteration
    del b, c, d
    gc.collect()
    assert rss() - before < 50 * 1024 * 1024


def test_large_matrix_round_trip():
    a = f32(1000, 1000, seed=11)
    m = Matrix.from_array(a)
    close(m * 2.0 + 1.0, a * 2.0 + 1.0)
    del m
    gc.collect()
