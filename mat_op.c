#include <stdio.h>
#include <stdlib.h>
#include "mat.h"
#include <time.h>

//RESULT = A + B
void mat_add(const Mat *a, const Mat *b, Mat *result) {
    if (a == NULL || b == NULL || result == NULL) {
        return;
    }
    if (a->rows != b->rows || a->cols != b->cols ||
        a->rows != result->rows || a->cols != result->cols) {
        return;
    }

    for (int i = 0; i < a->rows; i++) {
        for (int j = 0; j < a->cols; j++) {
            float sum = mat_get(a, i, j) + mat_get(b, i, j);
            mat_set(result, i, j, sum);
        }
    }
}

// RESULT = Ax + B
void mat_add_scalar_multiple(const Mat *a, float x, const Mat *b, Mat *result) {
    if (a == NULL || b == NULL || result == NULL) {
        return;
    }
    if (a->rows != b->rows || a->cols != b->cols || a->rows != result->rows || a->cols != result->cols) {
        return;
    }

    for (int i = 0; i < a->rows; i++) {
        for (int j = 0; j < a->cols; j++) {
            float sum = mat_get(a, i, j) * x + mat_get(b, i, j);
            mat_set(result, i, j, sum);
        }
    }
}

//result_ij = a_ij * b_ij for all i,j in range
void mat_elementwise_multiply(const Mat *a, const Mat *b, Mat *result) {
    if (a == NULL || b == NULL || result == NULL) {
        return;
    }
    if (a->rows != b->rows || a->cols != b->cols || a->rows != result->rows || a->cols != result->cols) {
        return;
    }

    for (int i = 0; i < a->rows; i++) {
        for (int j = 0; j < a->cols; j++) {
            float product = mat_get(a, i, j) * mat_get(b, i, j);
            mat_set(result, i, j, product);
        }
    }
}

//RESULT = A - B
void mat_subtract(const Mat *a, const Mat *b, Mat *result) {
    if (a == NULL || b == NULL || result == NULL) {
        return;
    }
    if (a->rows != b->rows || a->cols != b->cols || a->rows != result->rows || a->cols != result->cols) {
        return;
    }

    for (int i = 0; i < a->rows; i++) {
        for (int j = 0; j < a->cols; j++) {
            float difference = mat_get(a, i, j) - mat_get(b, i, j);
            mat_set(result, i, j, difference);
        }
    }
}

//result_ij = a_ij / b_ij for all i,j in range
void mat_elementwise_divide(const Mat *a, const Mat *b, Mat *result) {
    if (a == NULL || b == NULL || result == NULL) {
        return;
    }
    if (a->rows != b->rows || a->cols != b->cols || a->rows != result->rows || a->cols != result->cols) {
        return;
    }

    for (int i = 0; i < a->rows; i++) {
        for (int j = 0; j < a->cols; j++) {
            float quotient = mat_get(a, i, j) / mat_get(b, i, j);
            mat_set(result, i, j, quotient);
        }
    }
}