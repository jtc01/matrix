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

ffibuilder.cdef("""
typedef struct { float *data; int rows; int cols; int stride; int owns; } Mat;

int  mat_gemm(const Mat *a, int trans_a, const Mat *b, int trans_b,
              Mat *result, float alpha, float beta);
int  mat_add(const Mat *a, const Mat *b, Mat *result);
int  mat_sigmoid(const Mat *m, Mat *result);
int  mat_softmax(const Mat *m, Mat *result, int axis);
int  sum_reduce(const Mat *m, Mat *result, int axis);
void mat_seed(unsigned int seed);
/* ...copy every other function you want from mat.h. Skip the static inline
   bodies and mat_print. */
""")