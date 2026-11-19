#include <stdio.h>
#include <stdlib.h>
#include "mat.h"
#include <time.h>

void add_matrices(const Mat *a, const Mat *b, Mat *result) {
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

void add_scalar_multiplied_matrix(const Mat *m, float scalar, const Mat *c, Mat *result) {
    if (m == NULL || c == NULL || result == NULL) {
        return;
    }
    if (m->rows != c->rows || m->cols != c->cols || m->rows != result->rows || m->cols != result->cols) {
        return;
    }

    for (int i = 0; i < m->rows; i++) {
        for (int j = 0; j < m->cols; j++) {
            float sum = mat_get(m, i, j) * scalar + mat_get(c, i, j);
            mat_set(result, i, j, sum);
        }
    }
}

void elementwise_multiply_matrices(const Mat *a, const Mat *b, Mat *result) {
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

void subtract_matrices(const Mat *a, const Mat *b, Mat *result) {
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

void divide_matrices(const Mat *a, const Mat *b, Mat *result) {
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