"""Test suite for the matlib Python package. Every result is checked against NumPy.

Run from the repo root:

    make test-py                           # or
    .venv/bin/python -m pytest -q tests

After changing the C code or src/matlib/_build.py, rebuild first:  pip install -e .
"""
import sys

import numpy as np
import pytest

import matlib

SHAPES = [(1, 1), (1, 7), (7, 1), (3, 4), (16, 16), (5, 9)]


def f32(*shape, lo=-1.0, hi=1.0, seed=0):
    """Reproducible random float32 test data."""
    return np.random.default_rng(seed).uniform(lo, hi, size=shape).astype(np.float32)


def close(actual, desired, rtol=1e-5, atol=1e-6):
    np.testing.assert_allclose(actual, desired, rtol=rtol, atol=atol)


# =============================================================== package surface

EXPECTED_API = {
    "add", "subtract", "multiply", "divide", "axpy",
    "scalar_add", "scalar_subtract", "scalar_multiply", "scalar_divide",
    "scalar_add_", "scalar_subtract_", "scalar_multiply_", "scalar_divide_",
    "sqrt", "exp", "log",
    "sigmoid", "relu", "tanh", "d_sigmoid", "d_relu", "d_tanh", "softmax",
    "matmul", "matmul_add", "transpose", "add_bias",
    "sum", "mean", "max", "argmax",
    "seed", "xavier", "he",
}


def test_public_api_is_complete():
    assert set(matlib.__all__) == EXPECTED_API | {"Matrix"}
    for name in EXPECTED_API | {"Matrix"}:
        assert callable(getattr(matlib, name)), name


# =============================================================== input handling

def _sample_results():
    """One result from (almost) every array-returning function."""
    a, b = f32(3, 4, lo=0.5, hi=2.0, seed=1), f32(3, 4, lo=0.5, hi=2.0, seed=2)
    return {
        "add": matlib.add(a, b), "subtract": matlib.subtract(a, b),
        "multiply": matlib.multiply(a, b), "divide": matlib.divide(a, b),
        "axpy": matlib.axpy(2.0, a, b),
        "scalar_add": matlib.scalar_add(a, 1), "scalar_divide": matlib.scalar_divide(a, 2),
        "sqrt": matlib.sqrt(a), "exp": matlib.exp(a), "log": matlib.log(a),
        "sigmoid": matlib.sigmoid(a), "relu": matlib.relu(a), "tanh": matlib.tanh(a),
        "d_sigmoid": matlib.d_sigmoid(a), "d_relu": matlib.d_relu(a), "d_tanh": matlib.d_tanh(a),
        "softmax": matlib.softmax(a), "matmul": matlib.matmul(a, b, trans_b=True),
        "matmul_add": matlib.matmul_add(a, b.T.copy(), np.zeros((3, 3), np.float32)),
        "transpose": matlib.transpose(a), "add_bias": matlib.add_bias(b[0], a),
        "xavier": matlib.xavier((3, 4), 3, 4), "he": matlib.he((3, 4), 3),
    }


def test_results_are_float32_2d_c_contiguous():
    for name, r in _sample_results().items():
        assert isinstance(r, np.ndarray), name
        assert r.dtype == np.float32, name
        assert r.ndim == 2, name
        assert r.flags.c_contiguous, name


def test_accepts_lists_ints_and_float64():
    expected = np.array([[2, 3], [4, 5]], dtype=np.float32)
    close(matlib.add([[1, 2], [3, 4]], [[1, 1], [1, 1]]), expected)                     # lists
    close(matlib.add(np.array([[1, 2], [3, 4]]), np.ones((2, 2), dtype=np.int64)), expected)   # ints
    close(matlib.add(np.array([[1.0, 2.0], [3.0, 4.0]]), np.ones((2, 2))), expected)    # float64
    assert matlib.add(np.ones((2, 2)), np.ones((2, 2))).dtype == np.float32


def test_one_dimensional_input_becomes_a_row_vector():
    r = matlib.add([1, 2, 3], [4, 5, 6])
    assert r.shape == (1, 3)
    close(r, [[5, 7, 9]])
    assert matlib.transpose([1, 2, 3]).shape == (3, 1)


def test_rejects_wrong_dimensions_and_empty_arrays():
    with pytest.raises(ValueError):
        matlib.add(np.ones((2, 2, 2)), np.ones((2, 2, 2)))
    for shape in [(0, 3), (3, 0)]:
        with pytest.raises(ValueError):
            matlib.add(np.empty(shape), np.empty(shape))
        with pytest.raises(ValueError):
            matlib.sigmoid(np.empty(shape))


def test_non_contiguous_inputs_are_handled():
    a = f32(6, 4, seed=3)
    close(matlib.add(a.T, a.T), a.T + a.T)                    # transposed view
    close(matlib.sigmoid(a[:, ::2]), 1 / (1 + np.exp(-a[:, ::2].astype(np.float64))))   # strided columns
    close(matlib.matmul(a.T, a), a.T @ a, rtol=1e-4, atol=1e-5)
    fortran = np.asfortranarray(a)
    close(matlib.add(fortran, fortran), a + a)


def test_inputs_are_never_modified():
    a, b = f32(4, 5, lo=0.5, hi=2.0, seed=1), f32(4, 5, lo=0.5, hi=2.0, seed=2)
    a0, b0 = a.copy(), b.copy()
    for fn in (matlib.add, matlib.subtract, matlib.multiply, matlib.divide):
        fn(a, b)
    matlib.axpy(2.0, a, b)
    matlib.scalar_add(a, 1.0); matlib.scalar_multiply(a, 3.0)
    for fn in (matlib.sqrt, matlib.exp, matlib.log, matlib.sigmoid, matlib.relu, matlib.tanh,
               matlib.d_sigmoid, matlib.d_relu, matlib.d_tanh, matlib.softmax, matlib.transpose):
        fn(a)
    matlib.matmul(a, b, trans_b=True)
    matlib.add_bias(b[0], a)
    for fn in (matlib.sum, matlib.mean, matlib.max, matlib.argmax):
        fn(a, axis=0)
    np.testing.assert_array_equal(a, a0)
    np.testing.assert_array_equal(b, b0)


def test_out_parameter_is_filled_and_returned():
    a, b = f32(2, 3, seed=1), f32(2, 3, seed=2)
    out = np.empty((2, 3), dtype=np.float32)
    assert matlib.add(a, b, out=out) is out
    close(out, a + b)
    assert matlib.sigmoid(a, out=out) is out
    close(out, 1 / (1 + np.exp(-a.astype(np.float64))))


@pytest.mark.parametrize("bad", [
    np.empty((2, 3), dtype=np.float64),            # wrong dtype
    np.empty((3, 2), dtype=np.float32),            # wrong shape
    np.empty((3, 2), dtype=np.float32).T,          # right shape, not C-contiguous
    [[0.0] * 3] * 2,                               # not an ndarray
], ids=["dtype", "shape", "non-contiguous", "list"])
def test_out_parameter_is_validated(bad):
    a = f32(2, 3)
    with pytest.raises(ValueError):
        matlib.add(a, a, out=bad)


def test_out_parameter_must_be_writable():
    a = f32(2, 3)
    out = np.empty((2, 3), dtype=np.float32)
    out.flags.writeable = False
    with pytest.raises(ValueError):
        matlib.add(a, a, out=out)


def test_out_may_alias_an_input_for_elementwise_functions():
    a, b = f32(3, 4, seed=1), f32(3, 4, lo=0.5, hi=2.0, seed=2)
    c = a.copy()
    matlib.add(c, b, out=c)
    close(c, a + b)
    c = b.copy()
    matlib.sigmoid(c, out=c)
    close(c, 1 / (1 + np.exp(-b.astype(np.float64))))
    c = a.copy()
    matlib.scalar_multiply(c, 2.0, out=c)
    close(c, a * 2)
    c = a.copy()
    matlib.axpy(-0.5, b, c, out=c)                 # c += -0.5 * b
    close(c, a - 0.5 * b)


# =============================================================== elementwise

BINARY = [("add", np.add), ("subtract", np.subtract), ("multiply", np.multiply), ("divide", np.divide)]


@pytest.mark.parametrize("name,ref", BINARY, ids=[n for n, _ in BINARY])
@pytest.mark.parametrize("shape", SHAPES)
def test_binary_ops_match_numpy(name, ref, shape):
    a, b = f32(*shape, seed=1), f32(*shape, lo=0.5, hi=2.0, seed=2)
    close(getattr(matlib, name)(a, b), ref(a, b))


@pytest.mark.parametrize("name", [n for n, _ in BINARY])
def test_binary_ops_reject_mismatched_shapes(name):
    fn = getattr(matlib, name)
    with pytest.raises(ValueError, match="shape"):
        fn(np.ones((2, 3)), np.ones((3, 2)))
    with pytest.raises(ValueError):                # no NumPy-style broadcasting
        fn(np.ones((2, 3)), np.ones((1, 3)))
    with pytest.raises(ValueError):
        fn(np.ones((2, 3)), np.ones((2, 1)))


def test_axpy_matches_numpy():
    x, y = f32(4, 6, seed=1), f32(4, 6, seed=2)
    close(matlib.axpy(2.5, x, y), 2.5 * x + y)
    close(matlib.axpy(0.0, x, y), y)
    with pytest.raises(ValueError):
        matlib.axpy(1.0, np.ones((2, 3)), np.ones((3, 2)))


SCALAR = [("scalar_add", np.add, 10.0), ("scalar_subtract", np.subtract, 3.5),
          ("scalar_multiply", np.multiply, -2.0), ("scalar_divide", np.divide, 4.0)]


@pytest.mark.parametrize("name,ref,x", SCALAR, ids=[n for n, _, _ in SCALAR])
def test_scalar_ops_match_numpy(name, ref, x):
    a = f32(5, 3, seed=4)
    close(getattr(matlib, name)(a, x), ref(a, np.float32(x)))


@pytest.mark.parametrize("name,ref,x", SCALAR, ids=[n for n, _, _ in SCALAR])
def test_inplace_scalar_ops_modify_and_return_the_array(name, ref, x):
    a = f32(5, 3, seed=4)
    expected = ref(a, np.float32(x))
    result = getattr(matlib, name + "_")(a, x)
    assert result is a
    close(a, expected)


@pytest.mark.parametrize("bad", [
    np.ones((2, 2), dtype=np.float64),             # wrong dtype: a converted copy would be modified instead
    np.ones((2, 2), dtype=np.float32).T,           # not C-contiguous
    [[1.0, 2.0], [3.0, 4.0]],                      # not an array
    np.ones(4, dtype=np.float32),                  # not 2-D
], ids=["float64", "non-contiguous", "list", "1-D"])
def test_inplace_scalar_ops_refuse_arrays_they_cannot_modify(bad):
    with pytest.raises(ValueError):
        matlib.scalar_add_(bad, 1.0)


def test_inplace_scalar_ops_refuse_read_only_arrays():
    a = np.ones((2, 2), dtype=np.float32)
    a.flags.writeable = False
    with pytest.raises(ValueError):
        matlib.scalar_multiply_(a, 2.0)


def test_dividing_by_zero_is_an_error_and_writes_nothing():
    a = f32(2, 2)
    out = np.full((2, 2), 7.0, dtype=np.float32)
    with pytest.raises(ValueError):
        matlib.scalar_divide(a, 0.0, out=out)
    assert (out == 7.0).all()
    before = a.copy()
    with pytest.raises(ValueError):
        matlib.scalar_divide_(a, 0.0)
    np.testing.assert_array_equal(a, before)


def test_sqrt_exp_log_match_numpy():
    a = f32(6, 5, lo=0.1, hi=4.0, seed=5)
    close(matlib.sqrt(a), np.sqrt(a))
    close(matlib.exp(a), np.exp(a), rtol=1e-5)
    close(matlib.log(a), np.log(a), rtol=1e-5, atol=1e-6)
    close(matlib.log(matlib.exp(f32(4, 4, lo=-5, hi=5, seed=6))), f32(4, 4, lo=-5, hi=5, seed=6), atol=1e-5)


def test_sqrt_and_log_edge_cases():
    r = matlib.sqrt(np.array([[4.0, -1.0, 0.0]]))
    assert r[0, 0] == 2.0 and np.isnan(r[0, 1]) and r[0, 2] == 0.0
    r = matlib.log(np.array([[1.0, 0.0, -1.0]]))
    assert r[0, 0] == 0.0 and np.isneginf(r[0, 1]) and np.isnan(r[0, 2])


# =============================================================== activations

def np_sigmoid(x):
    x = np.asarray(x, dtype=np.float64)
    with np.errstate(over="ignore"):
        return 1.0 / (1.0 + np.exp(-x))


def test_activations_match_numpy():
    x = f32(8, 9, lo=-6, hi=6, seed=7)
    close(matlib.sigmoid(x), np_sigmoid(x), atol=1e-6)
    close(matlib.tanh(x), np.tanh(x.astype(np.float64)), atol=1e-6)
    close(matlib.relu(x), np.maximum(x, 0))


def test_derivatives_match_the_formulas():
    x = f32(8, 9, lo=-6, hi=6, seed=8)
    s = np_sigmoid(x)
    close(matlib.d_sigmoid(x), s * (1 - s), atol=1e-6)
    close(matlib.d_tanh(x), 1 - np.tanh(x.astype(np.float64)) ** 2, atol=1e-6)
    close(matlib.d_relu(x), (x > 0).astype(np.float32))


def test_derivatives_match_finite_differences():
    x = f32(5, 5, lo=-3, hi=3, seed=9).astype(np.float64)
    h = 1e-3
    close(matlib.d_sigmoid(x), (np_sigmoid(x + h) - np_sigmoid(x - h)) / (2 * h), atol=1e-5)
    close(matlib.d_tanh(x), (np.tanh(x + h) - np.tanh(x - h)) / (2 * h), atol=1e-5)


def test_activation_known_values_and_the_relu_kink():
    x = np.array([[0.0, 2.0, -1.0]])
    close(matlib.sigmoid(x)[0, 0], 0.5)
    close(matlib.d_sigmoid(x)[0, 0], 0.25)
    close(matlib.d_tanh(x)[0, 0], 1.0)
    np.testing.assert_array_equal(matlib.relu(x), [[0.0, 2.0, 0.0]])
    np.testing.assert_array_equal(matlib.d_relu(x), [[0.0, 1.0, 0.0]])    # derivative at 0 is 0


def test_activations_saturate_without_producing_nan():
    x = np.array([[-1000.0, -100.0, -20.0, 0.0, 20.0, 100.0, 1000.0]])
    s = matlib.sigmoid(x)
    assert np.isfinite(s).all()
    assert s[0, 0] == 0.0 and s[0, -1] == 1.0
    assert (np.diff(s[0]) >= 0).all()
    t = matlib.tanh(x)
    assert t[0, 0] == -1.0 and t[0, -1] == 1.0
    assert np.isfinite(matlib.d_sigmoid(x)).all() and np.isfinite(matlib.d_tanh(x)).all()


def test_activations_reject_a_wrong_shaped_out():
    with pytest.raises(ValueError):
        matlib.relu(np.ones((2, 3)), out=np.empty((3, 2), dtype=np.float32))


def np_softmax(x, axis):
    x = np.asarray(x, dtype=np.float64)
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


@pytest.mark.parametrize("axis", [0, 1])
def test_softmax_matches_numpy(axis):
    x = f32(5, 7, lo=-5, hi=5, seed=10)
    r = matlib.softmax(x, axis=axis)
    close(r, np_softmax(x, axis), atol=1e-6)
    close(r.sum(axis=axis), np.ones(r.shape[1 - axis]), atol=1e-5)
    assert (r >= 0).all() and (r <= 1).all()


@pytest.mark.parametrize("axis", [0, 1])
def test_softmax_survives_huge_logits(axis):
    x = f32(5, 7, lo=-1000, hi=1000, seed=11)
    r = matlib.softmax(x, axis=axis)
    assert np.isfinite(r).all()
    close(r.sum(axis=axis), np.ones(r.shape[1 - axis]), atol=1e-5)
    np.testing.assert_array_equal(matlib.softmax([[1000.0, 0.0, -1000.0]]), [[1.0, 0.0, 0.0]])


def test_softmax_is_shift_invariant_and_uniform_for_equal_inputs():
    x = f32(4, 6, lo=-5, hi=5, seed=12)
    close(matlib.softmax(x + 37), matlib.softmax(x), atol=2e-5)
    close(matlib.softmax(np.full((2, 4), 3.0)), np.full((2, 4), 0.25), atol=1e-7)


def test_softmax_default_axis_is_rows_and_negative_axes_follow_numpy():
    x = f32(4, 6, seed=13)
    close(matlib.softmax(x), matlib.softmax(x, axis=1))
    close(matlib.softmax(x, axis=-1), matlib.softmax(x, axis=1))
    close(matlib.softmax(x, axis=-2), matlib.softmax(x, axis=0))


@pytest.mark.parametrize("axis", [2, -3, None, 0.5])
def test_softmax_rejects_invalid_axes(axis):
    with pytest.raises(ValueError):
        matlib.softmax(np.ones((2, 3)), axis=axis)


def test_softmax_one_dimensional_input_is_a_row():
    r = matlib.softmax([1.0, 2.0, 3.0])
    assert r.shape == (1, 3)
    close(r, np_softmax([[1.0, 2.0, 3.0]], 1))


def test_softmax_in_place():
    x = f32(4, 6, seed=14)
    expected = np_softmax(x, 1)
    matlib.softmax(x, out=x)
    close(x, expected, atol=1e-6)


# =============================================================== linear algebra

# (M, N, K): result is M x N, inner dimension K
MATMUL_SHAPES = [(1, 1, 1), (1, 5, 3), (5, 1, 3), (3, 4, 1), (3, 4, 5), (7, 9, 17),
                 (16, 16, 16), (33, 17, 9), (64, 64, 64)]


@pytest.mark.parametrize("m,n,k", MATMUL_SHAPES)
@pytest.mark.parametrize("ta", [False, True])
@pytest.mark.parametrize("tb", [False, True])
def test_matmul_matches_numpy(m, n, k, ta, tb):
    a = f32(k, m, seed=1) if ta else f32(m, k, seed=1)
    b = f32(n, k, seed=2) if tb else f32(k, n, seed=2)
    expected = (a.T if ta else a).astype(np.float64) @ (b.T if tb else b).astype(np.float64)
    close(matlib.matmul(a, b, trans_a=ta, trans_b=tb), expected, rtol=1e-4, atol=1e-5 * (k + 4))


def test_matmul_matches_numpy_basic():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((5, 7), dtype=np.float32)
    b = rng.standard_normal((7, 3), dtype=np.float32)
    np.testing.assert_allclose(matlib.matmul(a, b), a @ b, rtol=1e-5, atol=1e-5)


def test_matmul_shape_error_raises():
    with pytest.raises(ValueError):
        matlib.matmul(np.ones((2, 3)), np.ones((4, 5)))
    with pytest.raises(ValueError):
        matlib.matmul(np.ones((2, 3)), np.ones((2, 3)), trans_a=True, trans_b=True)


def test_matmul_with_identity_and_zero():
    a = f32(6, 6, seed=3)
    close(matlib.matmul(a, np.eye(6)), a, atol=1e-6)
    close(matlib.matmul(np.eye(6), a), a, atol=1e-6)
    assert (matlib.matmul(a, np.zeros((6, 6))) == 0).all()


def test_matmul_alpha_and_beta_accumulate_into_out():
    a, b = f32(4, 5, seed=1), f32(5, 3, seed=2)
    out0 = f32(4, 3, seed=3)
    out = out0.copy()
    r = matlib.matmul(a, b, alpha=0.5, beta=2.0, out=out)
    assert r is out
    close(out, 0.5 * (a @ b) + 2.0 * out0, rtol=1e-4, atol=1e-5)
    out = out0.copy()
    matlib.matmul(a, b, alpha=0.0, beta=1.0, out=out)             # leaves out alone
    np.testing.assert_array_equal(out, out0)


def test_matmul_beta_zero_ignores_garbage_in_out():
    a, b = f32(4, 5, seed=1), f32(5, 3, seed=2)
    out = np.full((4, 3), np.nan, dtype=np.float32)
    matlib.matmul(a, b, out=out)
    assert np.isfinite(out).all()
    close(out, a @ b, rtol=1e-4, atol=1e-5)


def test_matmul_nonzero_beta_needs_out():
    with pytest.raises(ValueError, match="beta"):
        matlib.matmul(np.ones((2, 2)), np.ones((2, 2)), beta=1.0)


def test_matmul_rejects_out_that_overlaps_an_input():
    a = f32(4, 4, seed=1)
    b = f32(4, 4, seed=2)
    before = a.copy()
    with pytest.raises(ValueError):
        matlib.matmul(a, b, out=a)
    with pytest.raises(ValueError):
        matlib.matmul(a, b, out=b)
    np.testing.assert_array_equal(a, before)                       # nothing was written


def test_matmul_add_matches_numpy():
    a, b, c = f32(4, 5, seed=1), f32(5, 3, seed=2), f32(4, 3, seed=3)
    close(matlib.matmul_add(a, b, c), a @ b + c, rtol=1e-4, atol=1e-5)
    c2 = c.copy()
    matlib.matmul_add(a, b, c2, out=c2)                            # accumulate into c itself
    close(c2, a @ b + c, rtol=1e-4, atol=1e-5)
    with pytest.raises(ValueError):
        matlib.matmul_add(a, b, np.ones((3, 3)))


def test_transpose_matches_numpy():
    a = f32(7, 5, seed=1)
    t = matlib.transpose(a)
    assert t.shape == (5, 7) and t.flags.c_contiguous
    np.testing.assert_array_equal(t, a.T)
    np.testing.assert_array_equal(matlib.transpose(t), a)
    out = np.empty((5, 7), dtype=np.float32)
    assert matlib.transpose(a, out=out) is out
    np.testing.assert_array_equal(out, a.T)
    with pytest.raises(ValueError):
        matlib.transpose(a, out=a)                                 # wrong shape for out
    sq = f32(4, 4, seed=2)
    with pytest.raises(ValueError):
        matlib.transpose(sq, out=sq)                               # in-place transpose would corrupt data


def test_add_bias_matches_numpy_broadcasting():
    x, bias = f32(5, 4, seed=1), f32(1, 4, seed=2)
    close(matlib.add_bias(bias, x), x + bias)
    close(matlib.add_bias(bias[0], x), x + bias)                   # 1-D bias
    c = x.copy()
    matlib.add_bias(bias, c, out=c)
    close(c, x + bias)
    with pytest.raises(ValueError):
        matlib.add_bias(f32(1, 3), x)                              # wrong length
    with pytest.raises(ValueError):
        matlib.add_bias(f32(5, 1), x)                              # column vector
    with pytest.raises(ValueError):
        matlib.add_bias(f32(2, 4), x)                              # more than one row


# =============================================================== reductions

REDUCERS = [("sum", np.sum), ("mean", np.mean), ("max", np.max), ("argmax", np.argmax)]
AXES = [None, 0, 1, -1, -2]
DATA = {
    "random": f32(6, 5, lo=-3, hi=3, seed=3),
    "negative": f32(6, 5, lo=-9, hi=-1, seed=4),
    "ties": np.array([[2, 2, 1], [2, 0, 1], [2, 2, 2]], dtype=np.float32),
    "single": np.array([[4.0]], dtype=np.float32),
}


@pytest.mark.parametrize("name,ref", REDUCERS, ids=[n for n, _ in REDUCERS])
@pytest.mark.parametrize("axis", AXES, ids=str)
@pytest.mark.parametrize("data", list(DATA))
def test_reductions_match_numpy(name, ref, axis, data):
    a = DATA[data]
    got = getattr(matlib, name)(a, axis=axis)
    want = ref(a, axis=axis)
    assert np.shape(got) == np.shape(want)
    if name == "argmax":
        np.testing.assert_array_equal(got, want)               # first occurrence wins, like NumPy
    else:
        close(got, want, rtol=1e-5, atol=1e-5)


def test_reduction_return_types():
    a = f32(3, 4)
    assert np.ndim(matlib.sum(a)) == 0
    assert matlib.sum(a, axis=0).shape == (4,)
    assert matlib.sum(a, axis=1).shape == (3,)
    assert isinstance(matlib.argmax(a), int)
    assert np.issubdtype(matlib.argmax(a, axis=0).dtype, np.integer)
    assert matlib.sum(a, axis=0).dtype == np.float32


def test_reduction_defaults_to_everything():
    a = f32(3, 4)
    close(matlib.sum(a), a.sum(), rtol=1e-5, atol=1e-5)
    close(matlib.mean(a), a.mean())
    assert matlib.max(a) == a.max()


@pytest.mark.parametrize("name", [n for n, _ in REDUCERS])
def test_reductions_reject_bad_input(name):
    fn = getattr(matlib, name)
    for axis in (2, -3, 0.5):
        with pytest.raises(ValueError):
            fn(np.ones((2, 3)), axis=axis)
    with pytest.raises(ValueError):
        fn(np.ones(5))                                          # 1-D is ambiguous, so it is rejected
    with pytest.raises(ValueError):
        fn(np.ones((2, 2, 2)))
    with pytest.raises(ValueError):
        fn(np.empty((0, 3)))


def test_bias_gradient_pattern_sum_over_the_batch():
    dz = f32(32, 5, seed=1)
    close(matlib.sum(dz, axis=0).reshape(1, -1), dz.sum(axis=0, keepdims=True), rtol=1e-5, atol=1e-5)


# =============================================================== random initialization

def test_seeding_makes_runs_reproducible():
    matlib.seed(42); a = matlib.xavier((10, 10), 10, 10)
    matlib.seed(42); b = matlib.xavier((10, 10), 10, 10)
    matlib.seed(43); c = matlib.xavier((10, 10), 10, 10)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    matlib.seed(42); h1 = matlib.he((10, 10), 10, distribution="uniform")
    matlib.seed(42); h2 = matlib.he((10, 10), 10, distribution="uniform")
    np.testing.assert_array_equal(h1, h2)


def test_consecutive_initializations_differ():
    matlib.seed(5)
    assert not np.array_equal(matlib.xavier((8, 8), 8, 8), matlib.xavier((8, 8), 8, 8))


def test_seed_accepts_zero_and_numpy_integers_but_not_nonsense():
    matlib.seed(0)                                              # 0 means "seed from the clock"
    matlib.seed(np.int64(7))
    for bad in (-1, 2 ** 32, 1.5, "7", None, True):
        with pytest.raises(ValueError):
            matlib.seed(bad)


def test_xavier_statistics():
    matlib.seed(2024)
    w = matlib.xavier((300, 300), 100, 300)                     # normal
    want = np.sqrt(2 / 400)
    assert abs(w.mean()) < 0.05 * want
    assert abs(w.std() - want) < 0.03 * want
    tails = (np.abs(w) > 3 * want).mean()                       # ~0.27% of a normal beyond 3 sigma
    assert 0.001 < tails < 0.005
    u = matlib.xavier((300, 300), 100, 300, distribution="uniform")
    lim = np.sqrt(6 / 400)
    assert np.abs(u).max() <= lim * (1 + 1e-6) and np.abs(u).max() > 0.99 * lim
    assert abs(u.std() - lim / np.sqrt(3)) < 0.03 * lim / np.sqrt(3)


def test_he_statistics():
    matlib.seed(2025)
    w = matlib.he((300, 300), 200)
    want = np.sqrt(2 / 200)
    assert abs(w.mean()) < 0.05 * want
    assert abs(w.std() - want) < 0.03 * want
    u = matlib.he((300, 300), 200, distribution="uniform")
    lim = np.sqrt(6 / 200)
    assert np.abs(u).max() <= lim * (1 + 1e-6) and np.abs(u).max() > 0.99 * lim


def test_initializers_return_float32_arrays_of_the_requested_shape():
    for w in (matlib.xavier((3, 7), 3, 7), matlib.he((7, 1), 7)):
        assert w.dtype == np.float32 and w.ndim == 2
    assert matlib.xavier((3, 7), 3, 7).shape == (3, 7)
    assert matlib.he((7, 1), 7).shape == (7, 1)
    assert np.isfinite(matlib.he((500, 500), 1)).all()


def test_initializers_reject_bad_arguments():
    with pytest.raises(ValueError, match="distribution"):
        matlib.xavier((2, 2), 2, 2, distribution="gaussian")
    with pytest.raises(ValueError, match="distribution"):
        matlib.he((2, 2), 2, distribution="triangular")
    for shape in [(0, 3), (3, -1), (3,), (2, 2, 2), "ab", None]:
        with pytest.raises(ValueError):
            matlib.xavier(shape, 2, 2)
    with pytest.raises(ValueError):
        matlib.xavier((2, 2), 0, 2)
    with pytest.raises(ValueError):
        matlib.xavier((2, 2), 2, 0)
    with pytest.raises(ValueError):
        matlib.he((2, 2), 0)


# =============================================================== robustness

def test_many_calls_do_not_leak_memory():
    resource = pytest.importorskip("resource")

    def rss_bytes():
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r if sys.platform == "darwin" else r * 1024

    a, b = f32(8, 8, seed=1), f32(8, 8, seed=2)
    for _ in range(2000):                                        # warm up
        matlib.matmul(a, b)
        matlib.add(a, b)
    before = rss_bytes()
    for _ in range(100_000):
        matlib.matmul(a, b)
        matlib.add(a, b)
    assert rss_bytes() - before < 50 * 1024 * 1024


def test_results_do_not_alias_each_other():
    a = f32(3, 3, seed=1)
    r1, r2 = matlib.add(a, a), matlib.add(a, a)
    r1[0, 0] = 999.0
    assert r2[0, 0] != 999.0


def test_errors_carry_a_useful_message():
    with pytest.raises(ValueError, match=r"matmul.*shape"):
        matlib.matmul(np.ones((2, 3)), np.ones((4, 5)))
    with pytest.raises(ValueError, match="add"):
        matlib.add(np.ones((2, 3)), np.ones((3, 2)))


# =============================================================== optimizers built from the wrappers

OPTIMIZERS = ["sgd", "momentum", "adagrad", "rmsprop", "adam"]


def new_state(shape, dtype):
    return {"m": np.zeros(shape, dtype=dtype), "s": np.zeros(shape, dtype=dtype)}


def step_matlib(kind, w, g, st, t, lr=0.05, mu=0.9, rho=0.9, b1=0.9, b2=0.999, eps=1e-8):
    """One optimizer step on float32 arrays, using only matlib operations."""
    if kind == "sgd":
        matlib.axpy(-lr, g, w, out=w)
    elif kind == "momentum":
        matlib.scalar_multiply_(st["m"], mu)
        matlib.add(st["m"], g, out=st["m"])
        matlib.axpy(-lr, st["m"], w, out=w)
    elif kind == "adagrad":
        matlib.add(st["s"], matlib.multiply(g, g), out=st["s"])
        d = matlib.sqrt(st["s"])
        matlib.scalar_add_(d, eps)
        matlib.axpy(-lr, matlib.divide(g, d), w, out=w)
    elif kind == "rmsprop":
        matlib.scalar_multiply_(st["s"], rho)
        matlib.axpy(1 - rho, matlib.multiply(g, g), st["s"], out=st["s"])
        d = matlib.sqrt(st["s"])
        matlib.scalar_add_(d, eps)
        matlib.axpy(-lr, matlib.divide(g, d), w, out=w)
    elif kind == "adam":
        matlib.scalar_multiply_(st["m"], b1)
        matlib.axpy(1 - b1, g, st["m"], out=st["m"])
        matlib.scalar_multiply_(st["s"], b2)
        matlib.axpy(1 - b2, matlib.multiply(g, g), st["s"], out=st["s"])
        m_hat = matlib.scalar_divide(st["m"], 1 - b1 ** t)
        v_hat = matlib.scalar_divide(st["s"], 1 - b2 ** t)
        matlib.sqrt(v_hat, out=v_hat)
        matlib.scalar_add_(v_hat, eps)
        matlib.axpy(-lr, matlib.divide(m_hat, v_hat), w, out=w)


def step_numpy(kind, w, g, st, t, lr=0.05, mu=0.9, rho=0.9, b1=0.9, b2=0.999, eps=1e-8):
    """The same step in float64 NumPy: the reference."""
    if kind == "sgd":
        w -= lr * g
    elif kind == "momentum":
        st["m"][:] = mu * st["m"] + g
        w -= lr * st["m"]
    elif kind == "adagrad":
        st["s"] += g * g
        w -= lr * g / (np.sqrt(st["s"]) + eps)
    elif kind == "rmsprop":
        st["s"][:] = rho * st["s"] + (1 - rho) * g * g
        w -= lr * g / (np.sqrt(st["s"]) + eps)
    elif kind == "adam":
        st["m"][:] = b1 * st["m"] + (1 - b1) * g
        st["s"][:] = b2 * st["s"] + (1 - b2) * g * g
        w -= lr * (st["m"] / (1 - b1 ** t)) / (np.sqrt(st["s"] / (1 - b2 ** t)) + eps)


@pytest.mark.parametrize("kind", OPTIMIZERS)
def test_optimizer_steps_match_a_float64_reference(kind):
    rng = np.random.default_rng(0)
    w32 = rng.standard_normal((4, 3)).astype(np.float32)
    w64 = w32.astype(np.float64)
    st32, st64 = new_state((4, 3), np.float32), new_state((4, 3), np.float64)
    for t in range(1, 41):
        g32 = rng.standard_normal((4, 3)).astype(np.float32)
        step_matlib(kind, w32, g32, st32, t)
        step_numpy(kind, w64, g32.astype(np.float64), st64, t)
        np.testing.assert_allclose(w32, w64, rtol=1e-3, atol=1e-4, err_msg=f"{kind}, step {t}")


@pytest.mark.parametrize("kind,lr,steps", [("sgd", 0.1, 300), ("momentum", 0.02, 300),
                                           ("adagrad", 0.5, 500), ("rmsprop", 0.01, 500),
                                           ("adam", 0.05, 500)])
def test_optimizers_fit_a_linear_regression(kind, lr, steps):
    rng = np.random.default_rng(11)
    n = 64
    X = rng.standard_normal((n, 4)).astype(np.float32)
    Y = (X @ rng.standard_normal((4, 2))).astype(np.float32)
    W = np.zeros((4, 2), dtype=np.float32)
    st = new_state(W.shape, np.float32)
    losses = []
    for t in range(1, steps + 2):
        err = matlib.subtract(matlib.matmul(X, W), Y)
        losses.append(float((err.astype(np.float64) ** 2).sum() / (2 * n)))
        if t == steps + 1:
            break
        grad = matlib.scalar_divide(matlib.matmul(X, err, trans_a=True), n)      # X^T (XW - Y) / n
        step_matlib(kind, W, grad, st, t, lr=lr)
    assert losses[0] > 0.5
    assert np.isfinite(W).all()
    assert losses[-1] < 0.01 * losses[0], f"{kind}: loss {losses[0]:.4f} -> {losses[-1]:.3g}"


# =============================================================== a small neural network end to end

def mlp_matlib(X, onehot, W1, b1, W2, b2):
    """Forward and backward pass of a 2-layer tanh network, using only matlib operations."""
    n = X.shape[0]
    Z1 = matlib.add_bias(b1, matlib.matmul(X, W1))
    A1 = matlib.tanh(Z1)
    Z2 = matlib.add_bias(b2, matlib.matmul(A1, W2))
    P = matlib.softmax(Z2, axis=1)
    loss = float(-np.where(onehot > 0, np.log(P.astype(np.float64)), 0.0).sum() / n)
    dZ2 = matlib.scalar_divide(matlib.subtract(P, onehot), n)
    dW2 = matlib.matmul(A1, dZ2, trans_a=True)
    db2 = matlib.sum(dZ2, axis=0).reshape(1, -1)
    dA1 = matlib.matmul(dZ2, W2, trans_b=True)
    dZ1 = matlib.multiply(dA1, matlib.d_tanh(Z1))
    dW1 = matlib.matmul(X, dZ1, trans_a=True)
    db1 = matlib.sum(dZ1, axis=0).reshape(1, -1)
    return loss, P, (dW1, db1, dW2, db2)


def mlp_numpy(X, onehot, W1, b1, W2, b2):
    """The same network in float64 NumPy: the reference."""
    X, onehot, W1, b1, W2, b2 = (np.asarray(v, dtype=np.float64) for v in (X, onehot, W1, b1, W2, b2))
    n = X.shape[0]
    Z1 = X @ W1 + b1
    A1 = np.tanh(Z1)
    P = np_softmax(A1 @ W2 + b2, 1)
    loss = -np.where(onehot > 0, np.log(P), 0.0).sum() / n
    dZ2 = (P - onehot) / n
    dA1 = dZ2 @ W2.T
    dZ1 = dA1 * (1 - np.tanh(Z1) ** 2)
    return loss, P, (X.T @ dZ1, dZ1.sum(0, keepdims=True), A1.T @ dZ2, dZ2.sum(0, keepdims=True))


def blobs(n=200, seed=0):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(-1.5, 0.7, (n // 2, 2)), rng.normal(1.5, 0.7, (n // 2, 2))]).astype(np.float32)
    labels = np.repeat([0, 1], n // 2)
    onehot = np.eye(2, dtype=np.float32)[labels]
    return X, labels, onehot


def test_mlp_gradients_match_a_numpy_reference():
    matlib.seed(7)
    X = f32(6, 4, lo=-2, hi=2, seed=1)
    onehot = np.eye(3, dtype=np.float32)[[0, 1, 2, 0, 1, 2]]
    W1, W2 = matlib.xavier((4, 5), 4, 5, "uniform"), matlib.xavier((5, 3), 5, 3, "uniform")
    b1, b2 = 0.1 * f32(1, 5, seed=2), 0.1 * f32(1, 3, seed=3)
    loss, P, grads = mlp_matlib(X, onehot, W1, b1, W2, b2)
    ref_loss, ref_P, ref_grads = mlp_numpy(X, onehot, W1, b1, W2, b2)
    assert abs(loss - ref_loss) < 1e-5
    close(P, ref_P, atol=1e-6)
    for name, got, want in zip(["dW1", "db1", "dW2", "db2"], grads, ref_grads):
        assert np.abs(want).max() > 1e-4, name                  # the comparison must not be vacuous
        np.testing.assert_allclose(got, want, rtol=1e-3, atol=1e-5, err_msg=name)


def test_mlp_gradients_match_finite_differences():
    matlib.seed(8)
    X = f32(6, 4, lo=-2, hi=2, seed=4)
    onehot = np.eye(3, dtype=np.float32)[[0, 1, 2, 0, 1, 2]]
    W1, W2 = matlib.xavier((4, 5), 4, 5, "uniform"), matlib.xavier((5, 3), 5, 3, "uniform")
    b1, b2 = 0.1 * f32(1, 5, seed=5), 0.1 * f32(1, 3, seed=6)
    params = [W1, b1, W2, b2]
    _, _, grads = mlp_matlib(X, onehot, *params)
    eps = 5e-3
    for name, p, g in zip(["W1", "b1", "W2", "b2"], params, grads):
        for idx in np.ndindex(*p.shape):
            orig = p[idx]
            p[idx] = orig + eps; lp = mlp_matlib(X, onehot, *params)[0]
            p[idx] = orig - eps; lm = mlp_matlib(X, onehot, *params)[0]
            p[idx] = orig
            numeric = (lp - lm) / (2 * eps)
            assert abs(numeric - g[idx]) <= 1e-3 + 2e-2 * max(abs(numeric), abs(g[idx])), f"{name}{idx}"


def test_mlp_learns_two_blobs_with_adam():
    matlib.seed(3)
    X, labels, onehot = blobs()
    W1, b1 = matlib.xavier((2, 8), 2, 8), np.zeros((1, 8), dtype=np.float32)
    W2, b2 = matlib.xavier((8, 2), 8, 2), np.zeros((1, 2), dtype=np.float32)
    params = [W1, b1, W2, b2]
    states = [new_state(p.shape, np.float32) for p in params]
    first = None
    for t in range(1, 301):
        loss, P, grads = mlp_matlib(X, onehot, *params)
        first = loss if first is None else first
        for p, g, st in zip(params, grads, states):
            step_matlib("adam", p, g, st, t, lr=0.05)
    loss, P, _ = mlp_matlib(X, onehot, *params)
    accuracy = (matlib.argmax(P, axis=1) == labels).mean()
    assert loss < 0.2 * first, f"loss {first:.3f} -> {loss:.3f}"
    assert accuracy >= 0.97
