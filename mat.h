#ifndef MAT_H
#define MAT_H

#include <stdio.h>

/* Return codes: 0 on success, negative on error. */
enum {
    MAT_OK        =  0,
    MAT_ERR_ALLOC = -1,  /* allocation failed            */
    MAT_ERR_ARG   = -2,  /* NULL pointer or bad argument */
    MAT_ERR_SHAPE = -3   /* shapes incompatible          */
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

//Scalar Operations
void scal_add(const Mat *a, float x, Mat *result);
void scal_multiply(const Mat *a, float x, Mat *result);
void scal_subtract(const Mat *a, float x, Mat *result);
void scal_divide(const Mat *a, float x, Mat *result);

//In-Place Scalar Operations
void scal_add_(Mat *a, float x);
void scal_subtract_(Mat *a, float x);
void scal_multiply_(Mat *a, float x);
void scal_divide_(Mat *a, float x);
void sqrt_(const Mat *m, Mat *result);
void exp_(const Mat *m, Mat *result);
void log_(const Mat *m, Mat *result);

//Matrix Multiplication (return MAT_OK, or a negative MAT_ERR_* code; result is untouched on error)
//General form: result = alpha * op(A) * op(B) + beta * result, op(X) = X or X^T.
//beta = 0 overwrites result, beta = 1 accumulates into it. result must not overlap a or b.
int mat_gemm(const Mat *a, int trans_a, const Mat *b, int trans_b, Mat *result, float alpha, float beta);
int mat_multiply(const Mat *a, const Mat *b, Mat *result);                     // result = AB
int mat_multiply_transpose(const Mat *a, const Mat *b, Mat *result);           // result = (A^T)B
int mat_multiply_by_transpose(const Mat *a, const Mat *b, Mat *result);        // result = AB^T
int mat_multiply_add(const Mat *a, const Mat *b, const Mat *c, Mat *result);   // result = AB + C

//Elementwise Operations
void mat_elementwise_multiply(const Mat *a, const Mat *b, Mat *result);
void mat_elementwise_divide(const Mat *a, const Mat *b, Mat *result);
void mat_add(const Mat *a, const Mat *b, Mat *result);
void mat_subtract(const Mat *a, const Mat *b, Mat *result);
void mat_add_scalar_multiple(const Mat *a, float x, const Mat *b, Mat *result);

//Transposition
void transpose(const Mat *m, Mat *result);

//Broadcasting
void add_vector_and_matrix(const Mat *vector, const Mat *matrix, Mat *result);
void get_row_sum(const Mat *m, Mat *result);

//Activation Functions
void mat_sigmoid(const Mat *m, Mat *result);
void mat_relu(const Mat *m, Mat *result);
void mat_tanh(const Mat *m, Mat *result);
void mat_softmax(const Mat *m, Mat *result, int axis);

//Activation Derivatives
void mat_d_sigmoid(const Mat *m, Mat *result);
void mat_d_relu(const Mat *m, Mat *result);
void mat_d_tanh(const Mat *m, Mat *result);

//Random Initialization
void mat_seed(unsigned int seed);
void xavier(Mat *m, int distribution, int in, int out);
void he(Mat *m, int distribution, int in);

//Matrix reduction
void sum_reduce(const Mat *m, Mat *result, int axis);
void mean_reduce(const Mat *m, Mat *result, int axis);
void max_reduce(const Mat *m, Mat *result, int axis);
void argmax_reduce(const Mat *m, Mat *result, int axis);

#endif /* MAT_H */