
#include <stdio.h>
#include <stdlib.h>
#include "mat.h"

//MATRIX MULTIPLICATION

/*
 * All four public multiplication functions are thin wrappers around
 * mat_gemm. Loop orders are chosen so the innermost loop always walks
 * along contiguous memory (rows of a row-major matrix), which is much
 * kinder to the cache than walking down a column, and lets the compiler
 * vectorize the inner loop.
 *
 * Every function returns MAT_OK on success, or a negative MAT_ERR_* code.
 * On error the result matrix is left unmodified.
 */

/* A usable matrix has a buffer and positive dimensions. */
static int mat_valid(const Mat *m) {
    return m != NULL && m->data != NULL && m->rows > 0 && m->cols > 0;
}

/* True if the memory spanned by x and y overlaps. */
static int mat_overlaps(const Mat *x, const Mat *y) {
    const float *x0 = x->data;
    const float *x1 = x->data + (size_t)(x->rows - 1) * (size_t)x->stride + (size_t)x->cols;
    const float *y0 = y->data;
    const float *y1 = y->data + (size_t)(y->rows - 1) * (size_t)y->stride + (size_t)y->cols;
    return x0 < y1 && y0 < x1;
}

//RESULT = alpha * op(A) * op(B) + beta * RESULT, where op(X) is X or X^T
//trans_a / trans_b: nonzero means use the transpose of that operand
//beta = 0 overwrites result (existing contents, even NaN, are ignored)
//beta = 1 accumulates into result (useful for summing gradients)
//result must not share memory with a or b
int mat_gemm(const Mat *a, int trans_a,
             const Mat *b, int trans_b,
             Mat *result, float alpha, float beta) {
    if (!mat_valid(a) || !mat_valid(b) || !mat_valid(result)) {
        return MAT_ERR_ARG;
    }

    int m  = trans_a ? a->cols : a->rows;   // rows of op(A)
    int ka = trans_a ? a->rows : a->cols;   // cols of op(A)
    int kb = trans_b ? b->cols : b->rows;   // rows of op(B)
    int n  = trans_b ? b->rows : b->cols;   // cols of op(B)
    if (ka != kb || result->rows != m || result->cols != n) {
        return MAT_ERR_SHAPE;
    }
    int k = ka;

    if (mat_overlaps(result, a) || mat_overlaps(result, b)) {
        return MAT_ERR_ARG;
    }

    // Apply beta first, then accumulate the product on top.
    if (beta != 1.0f) {
        for (int i = 0; i < m; i++) {
            float *ri = mat_ptr(result, i, 0);
            if (beta == 0.0f) {
                for (int j = 0; j < n; j++) {
                    ri[j] = 0.0f;
                }
            } else {
                for (int j = 0; j < n; j++) {
                    ri[j] *= beta;
                }
            }
        }
    }

    if (!trans_a && !trans_b) {
        // R += A * B: i-k-j. Inner loop is contiguous in B and R.
        for (int i = 0; i < m; i++) {
            float *ri = mat_ptr(result, i, 0);
            for (int p = 0; p < k; p++) {
                float aip = alpha * mat_get(a, i, p);
                const float *bp = mat_ptr(b, p, 0);
                for (int j = 0; j < n; j++) {
                    ri[j] += aip * bp[j];
                }
            }
        }
    } else if (!trans_a && trans_b) {
        // R += A * B^T: dot product of a row of A with a row of B.
        // Both rows are contiguous, but a single running sum is a serial
        // dependency chain the compiler may not reorder (float addition is
        // not associative). Eight independent partial sums break the chain
        // so the loop can use SIMD. Rounding differs from a strict
        // left-to-right sum only in the last bits.
        for (int i = 0; i < m; i++) {
            const float *ai = mat_ptr(a, i, 0);
            float *ri = mat_ptr(result, i, 0);
            for (int j = 0; j < n; j++) {
                const float *bj = mat_ptr(b, j, 0);
                float s[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                int p = 0;
                for (; p + 8 <= k; p += 8) {
                    for (int l = 0; l < 8; l++) {
                        s[l] += ai[p + l] * bj[p + l];
                    }
                }
                float sum = ((s[0] + s[4]) + (s[1] + s[5])) + ((s[2] + s[6]) + (s[3] + s[7]));
                for (; p < k; p++) {   // leftover elements when k is not a multiple of 8
                    sum += ai[p] * bj[p];
                }
                ri[j] += alpha * sum;
            }
        }
    } else if (trans_a && !trans_b) {
        // R += A^T * B: p-i-j. Rows of A, B and R are all contiguous.
        for (int p = 0; p < k; p++) {
            const float *ap = mat_ptr(a, p, 0);
            const float *bp = mat_ptr(b, p, 0);
            for (int i = 0; i < m; i++) {
                float api = alpha * ap[i];
                float *ri = mat_ptr(result, i, 0);
                for (int j = 0; j < n; j++) {
                    ri[j] += api * bp[j];
                }
            }
        }
    } else {
        // R += A^T * B^T: rare, simple strided fallback.
        for (int i = 0; i < m; i++) {
            for (int j = 0; j < n; j++) {
                float sum = 0.0f;
                for (int p = 0; p < k; p++) {
                    sum += mat_get(a, p, i) * mat_get(b, j, p);
                }
                *mat_ptr(result, i, j) += alpha * sum;
            }
        }
    }
    return MAT_OK;
}

//RESULT = AB
int mat_multiply(const Mat *a, const Mat *b, Mat *result) {
    return mat_gemm(a, 0, b, 0, result, 1.0f, 0.0f);
}

//RESULT = (A^T)B
int mat_multiply_transpose(const Mat *a, const Mat *b, Mat *result) {
    return mat_gemm(a, 1, b, 0, result, 1.0f, 0.0f);
}

//RESULT = AB^T
int mat_multiply_by_transpose(const Mat *a, const Mat *b, Mat *result) {
    return mat_gemm(a, 0, b, 1, result, 1.0f, 0.0f);
}

//RESULT = AB + C
//result may be the same matrix as c (RESULT = AB + RESULT), but must not
//partially overlap it, and must not share memory with a or b
int mat_multiply_add(const Mat *a, const Mat *b, const Mat *c, Mat *result) {
    if (!mat_valid(a) || !mat_valid(b) || !mat_valid(c) || !mat_valid(result)) {
        return MAT_ERR_ARG;
    }
    if (a->cols != b->rows || a->rows != result->rows || b->cols != result->cols ||
        c->rows != result->rows || c->cols != result->cols) {
        return MAT_ERR_SHAPE;
    }

    int c_is_result = (c->data == result->data && c->stride == result->stride);
    if (!c_is_result) {
        // Check everything before copying, so a failure leaves result untouched.
        if (mat_overlaps(c, result) || mat_overlaps(result, a) || mat_overlaps(result, b)) {
            return MAT_ERR_ARG;
        }
        int rc = mat_copy(c, result);
        if (rc != MAT_OK) {
            return rc;
        }
    }

    // result already holds C, so accumulate AB on top of it.
    return mat_gemm(a, 0, b, 0, result, 1.0f, 1.0f);
}
