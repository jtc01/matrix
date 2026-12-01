
#ifndef MAT_H
#define MAT_H

#include <stdio.h>
#include <stddef.h>

/* Return codes: 0 on success, negative on error. */
enum {
    MAT_OK        =  0,
    MAT_ERR_ALLOC = -1,  /* allocation failed                         */
    MAT_ERR_ARG   = -2,  /* NULL/freed matrix, or a bad argument      */
    MAT_ERR_SHAPE = -3   /* shapes incompatible                       */
};

/*
 * Row-major float matrix.
 *
 * Element (i, j) lives at data[i * stride + j].
 * For a freshly created matrix, stride == cols. A view into a larger
 * matrix keeps the parent's stride, so rows are not contiguous.
 */
typedef struct {
    float *data;
    int    rows;
    int    cols;
    int    stride;  /* elements between the starts of consecutive rows */
    int    owns;    /* 1: mat_free releases data; 0: this is a view    */
} Mat;

/* ---- Lifecycle (caller owns the Mat struct itself) ------------------ */

/* Initialize *m as a zero-filled rows x cols matrix (64-byte aligned). */
int  mat_create(Mat *m, int rows, int cols);

/* Release the buffer if owned, and reset *m to an empty matrix. */
void mat_free(Mat *m);

/* ---- Heap-allocated handles (convenient for ctypes / opaque use) ---- */

Mat *mat_new(int rows, int cols);   /* returns NULL on failure */
void mat_delete(Mat *m);            /* mat_free + free the struct */

/* Copy src into dst. Shapes must match; strides may differ. */
int  mat_copy(const Mat *src, Mat *dst);

/* ---- Element access ------------------------------------------------- */

static inline float *mat_ptr(const Mat *m, int i, int j) {
    return &m->data[(size_t)i * (size_t)m->stride + (size_t)j];
}

static inline float mat_get(const Mat *m, int i, int j) {
    return *mat_ptr(m, i, j);
}

static inline void mat_set(Mat *m, int i, int j, float v) {
    *mat_ptr(m, i, j) = v;
}

/* ---- Validation helpers (used by every operation below) ------------- */

/* A usable matrix has a buffer and positive dimensions. */
static inline int mat_valid(const Mat *m) {
    return m != NULL && m->data != NULL && m->rows > 0 && m->cols > 0;
}

/* Both matrices must already satisfy mat_valid. */
static inline int mat_same_shape(const Mat *a, const Mat *b) {
    return a->rows == b->rows && a->cols == b->cols;
}

/* True if the memory spanned by x and y overlaps. Both must satisfy mat_valid. */
static inline int mat_overlaps(const Mat *x, const Mat *y) {
    const float *x0 = x->data;
    const float *x1 = x->data + (size_t)(x->rows - 1) * (size_t)x->stride + (size_t)x->cols;
    const float *y0 = y->data;
    const float *y1 = y->data + (size_t)(y->rows - 1) * (size_t)y->stride + (size_t)y->cols;
    return x0 < y1 && y0 < x1;
}

/* ---- Views and copies ----------------------------------------------- */

/* Make *out a non-owning view of a sub-block of src. No data is copied.
 * The view is only valid while src's buffer is alive. */
static inline int mat_view(const Mat *src, int row0, int col0, int rows, int cols, Mat *out) {
    if (src == NULL || out == NULL) {
        return MAT_ERR_ARG;
    }
    if (row0 < 0 || col0 < 0 || rows <= 0 || cols <= 0) {
        return MAT_ERR_ARG;
    }
    if (row0 + rows > src->rows || col0 + cols > src->cols) {
        return MAT_ERR_SHAPE;
    }
    out->data = mat_ptr(src, row0, col0);
    out->rows = rows;
    out->cols = cols;
    out->stride = src->stride;
    out->owns = 0;
    return MAT_OK;
}

/* ---- Utilities ------------------------------------------------------ */

void mat_fill(Mat *m, float value);
void mat_print(const Mat *m, FILE *out);

/*
 * Every operation below returns MAT_OK, or a negative MAT_ERR_* code:
 *   MAT_ERR_ARG   - a NULL or freed matrix, a bad axis, a zero divisor, ...
 *   MAT_ERR_SHAPE - the shapes are incompatible
 * Arguments are fully checked before anything is written, so on error the
 * result matrix is left untouched.
 *
 * Elementwise operations (mat_map, scalar ops, mat_add, activations, ...)
 * allow result to be the same matrix as an input. transpose, the gemm family
 * and the reductions reject a result that overlaps an input (MAT_ERR_ARG).
 */

//Apply f to every element: result_ij = f(m_ij)
int mat_map(const Mat *m, Mat *result, float (*f)(float));

//Scalar Operations
int scal_add(const Mat *a, float x, Mat *result);
int scal_multiply(const Mat *a, float x, Mat *result);
int scal_subtract(const Mat *a, float x, Mat *result);
int scal_divide(const Mat *a, float x, Mat *result);

//In-Place Scalar Operations
int scal_add_(Mat *a, float x);
int scal_subtract_(Mat *a, float x);
int scal_multiply_(Mat *a, float x);
int scal_divide_(Mat *a, float x);

//Matrix Multiplication
//General form: result = alpha * op(A) * op(B) + beta * result, op(X) = X or X^T.
//beta = 0 overwrites result, beta = 1 accumulates into it. result must not overlap a or b.
int mat_gemm(const Mat *a, int trans_a, const Mat *b, int trans_b, Mat *result, float alpha, float beta);
int mat_multiply(const Mat *a, const Mat *b, Mat *result);                     // result = AB
int mat_multiply_transpose(const Mat *a, const Mat *b, Mat *result);           // result = (A^T)B
int mat_multiply_by_transpose(const Mat *a, const Mat *b, Mat *result);        // result = AB^T
int mat_multiply_add(const Mat *a, const Mat *b, const Mat *c, Mat *result);   // result = AB + C

//Elementwise Operations
int mat_elementwise_multiply(const Mat *a, const Mat *b, Mat *result);
int mat_elementwise_divide(const Mat *a, const Mat *b, Mat *result);
int mat_add(const Mat *a, const Mat *b, Mat *result);
int mat_subtract(const Mat *a, const Mat *b, Mat *result);
int mat_add_scalar_multiple(const Mat *a, float x, const Mat *b, Mat *result); // result = xA + B

//Elementwise Math (result_ij = f(m_ij))
int mat_sqrt(const Mat *m, Mat *result);
int mat_exp(const Mat *m, Mat *result);
int mat_log(const Mat *m, Mat *result);

//Transposition
int transpose(const Mat *m, Mat *result);

//Broadcasting
int add_vector_and_matrix(const Mat *vector, const Mat *matrix, Mat *result);

//Activation Functions
int mat_sigmoid(const Mat *m, Mat *result);
int mat_relu(const Mat *m, Mat *result);
int mat_tanh(const Mat *m, Mat *result);
//axis 0: each column sums to 1. axis 1: each row sums to 1. Any other axis is MAT_ERR_ARG.
int mat_softmax(const Mat *m, Mat *result, int axis);

//Activation Derivatives (take the pre-activation input x)
int mat_d_sigmoid(const Mat *m, Mat *result);
int mat_d_relu(const Mat *m, Mat *result);
int mat_d_tanh(const Mat *m, Mat *result);

//Random Initialization
void mat_seed(unsigned int seed);
int xavier(Mat *m, int distribution, int in, int out);
int he(Mat *m, int distribution, int in);

//Matrix reduction
//axis 0: collapse rows (result 1 x cols). axis 1: collapse columns (result rows x 1).
//axis -1: collapse everything (result 1 x 1). Any other axis is MAT_ERR_ARG.
int sum_reduce(const Mat *m, Mat *result, int axis);
int mean_reduce(const Mat *m, Mat *result, int axis);
int max_reduce(const Mat *m, Mat *result, int axis);
int argmax_reduce(const Mat *m, Mat *result, int axis);

#endif /* MAT_H */
