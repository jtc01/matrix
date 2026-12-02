import sys
from cffi import FFI

ffibuilder = FFI()
C = "src/matlib/csrc"
files = ["mat.c", "scal_op.c", "mat_op.c", "multiplication.c",
         "activation.c", "broadcasting.c", "reduction.c", "rand_init.c"]

ffibuilder.set_source(
    "matlib._mat",
    '#include "mat.h"',
    sources=[f"{C}/{f}" for f in files],
    include_dirs=[C],
    libraries=[] if sys.platform == "win32" else ["m"],
    extra_compile_args=[] if sys.platform == "win32" else ["-O3"],
)

# Keep this in sync with mat.h. tests/test_matlib.py::test_public_api_is_complete
# fails if a wrapped function is missing here.
ffibuilder.cdef("""
typedef struct { float *data; int rows; int cols; int stride; int owns; } Mat;

/* lifecycle (used by matlib.Matrix) */
Mat *mat_new(int rows, int cols);
void mat_delete(Mat *m);
int  mat_copy(const Mat *src, Mat *dst);
void mat_fill(Mat *m, float value);

/* matrix multiplication */
int  mat_gemm(const Mat *a, int trans_a, const Mat *b, int trans_b,
              Mat *result, float alpha, float beta);
int  mat_multiply_add(const Mat *a, const Mat *b, const Mat *c, Mat *result);

/* elementwise */
int  mat_add(const Mat *a, const Mat *b, Mat *result);
int  mat_subtract(const Mat *a, const Mat *b, Mat *result);
int  mat_elementwise_multiply(const Mat *a, const Mat *b, Mat *result);
int  mat_elementwise_divide(const Mat *a, const Mat *b, Mat *result);
int  mat_add_scalar_multiple(const Mat *a, float x, const Mat *b, Mat *result);
int  mat_sqrt(const Mat *m, Mat *result);
int  mat_exp(const Mat *m, Mat *result);
int  mat_log(const Mat *m, Mat *result);

/* scalar */
int  scal_add(const Mat *a, float x, Mat *result);
int  scal_subtract(const Mat *a, float x, Mat *result);
int  scal_multiply(const Mat *a, float x, Mat *result);
int  scal_divide(const Mat *a, float x, Mat *result);
int  scal_add_(Mat *a, float x);
int  scal_subtract_(Mat *a, float x);
int  scal_multiply_(Mat *a, float x);
int  scal_divide_(Mat *a, float x);

/* transpose and broadcasting */
int  transpose(const Mat *m, Mat *result);
int  add_vector_and_matrix(const Mat *vector, const Mat *matrix, Mat *result);

/* activations and derivatives */
int  mat_sigmoid(const Mat *m, Mat *result);
int  mat_relu(const Mat *m, Mat *result);
int  mat_tanh(const Mat *m, Mat *result);
int  mat_softmax(const Mat *m, Mat *result, int axis);
int  mat_d_sigmoid(const Mat *m, Mat *result);
int  mat_d_relu(const Mat *m, Mat *result);
int  mat_d_tanh(const Mat *m, Mat *result);

/* random initialization */
void mat_seed(unsigned int seed);
int  xavier(Mat *m, int distribution, int in, int out);
int  he(Mat *m, int distribution, int in);

/* reductions */
int  sum_reduce(const Mat *m, Mat *result, int axis);
int  mean_reduce(const Mat *m, Mat *result, int axis);
int  max_reduce(const Mat *m, Mat *result, int axis);
int  argmax_reduce(const Mat *m, Mat *result, int axis);
""")
