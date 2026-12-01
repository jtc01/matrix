
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "mat.h"

/* Shared checks for result = f(a, b): all three the same shape. */
static int check_binary(const Mat *a, const Mat *b, const Mat *result) {
    if (!mat_valid(a) || !mat_valid(b) || !mat_valid(result)) {
        return MAT_ERR_ARG;
    }
    if (!mat_same_shape(a, b) || !mat_same_shape(a, result)) {
        return MAT_ERR_SHAPE;
    }
    return MAT_OK;
}

//RESULT = A + B
int mat_add(const Mat *a, const Mat *b, Mat *result) {
    int rc = check_binary(a, b, result);
    if (rc != MAT_OK) {
        return rc;
    }

    for (int i = 0; i < a->rows; i++) {
        for (int j = 0; j < a->cols; j++) {
            float sum = mat_get(a, i, j) + mat_get(b, i, j);
            mat_set(result, i, j, sum);
        }
    }
    return MAT_OK;
}

// RESULT = Ax + B
int mat_add_scalar_multiple(const Mat *a, float x, const Mat *b, Mat *result) {
    int rc = check_binary(a, b, result);
    if (rc != MAT_OK) {
        return rc;
    }

    for (int i = 0; i < a->rows; i++) {
        for (int j = 0; j < a->cols; j++) {
            float sum = mat_get(a, i, j) * x + mat_get(b, i, j);
            mat_set(result, i, j, sum);
        }
    }
    return MAT_OK;
}

//result_ij = a_ij * b_ij for all i,j in range
int mat_elementwise_multiply(const Mat *a, const Mat *b, Mat *result) {
    int rc = check_binary(a, b, result);
    if (rc != MAT_OK) {
        return rc;
    }

    for (int i = 0; i < a->rows; i++) {
        for (int j = 0; j < a->cols; j++) {
            float product = mat_get(a, i, j) * mat_get(b, i, j);
            mat_set(result, i, j, product);
        }
    }
    return MAT_OK;
}

//RESULT = A - B
int mat_subtract(const Mat *a, const Mat *b, Mat *result) {
    int rc = check_binary(a, b, result);
    if (rc != MAT_OK) {
        return rc;
    }

    for (int i = 0; i < a->rows; i++) {
        for (int j = 0; j < a->cols; j++) {
            float difference = mat_get(a, i, j) - mat_get(b, i, j);
            mat_set(result, i, j, difference);
        }
    }
    return MAT_OK;
}

//result_ij = a_ij / b_ij for all i,j in range
int mat_elementwise_divide(const Mat *a, const Mat *b, Mat *result) {
    int rc = check_binary(a, b, result);
    if (rc != MAT_OK) {
        return rc;
    }

    for (int i = 0; i < a->rows; i++) {
        for (int j = 0; j < a->cols; j++) {
            float quotient = mat_get(a, i, j) / mat_get(b, i, j);
            mat_set(result, i, j, quotient);
        }
    }
    return MAT_OK;
}

//ELEMENTWISE MATH
//result_ij = sqrt(m_ij). result may be the same matrix as m.
int mat_sqrt(const Mat *m, Mat *result) {
    return mat_map(m, result, sqrtf);
}

//result_ij = e^(m_ij)
int mat_exp(const Mat *m, Mat *result) {
    return mat_map(m, result, expf);
}

//result_ij = ln(m_ij)
int mat_log(const Mat *m, Mat *result) {
    return mat_map(m, result, logf);
}
