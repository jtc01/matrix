#include <stdio.h>
#include <stdlib.h>
#include "mat.h"
#include <time.h>

void add_vector_and_matrix(const Mat *vector, const Mat *matrix, Mat *result) {
    if (vector == NULL || matrix == NULL || result == NULL) {
        return;
    }
    if (vector->rows != 1 || vector->cols != matrix->cols ||
        matrix->rows != result->rows || vector->cols != result->cols) {
        return;
    }

    for (int i = 0; i < matrix->rows; i++) {
        for (int j = 0; j < matrix->cols; j++) {
            float sum = mat_get(vector, 0, j) + mat_get(matrix, i, j);
            mat_set(result, i, j, sum);
        }
    }
}

void get_row_sum(const Mat *m, Mat *result) {
    if (m == NULL || result == NULL) {
        return;
    }
    if (result->rows != 1 || m->cols != result->cols) {
        return;
    }

    for (int j = 0; j < m->cols; j++) {
        float sum = 0.0f;
        for (int i = 0; i < m->rows; i++) {
            sum += mat_get(m, i, j);
        }
        mat_set(result, 0, j, sum);
    }
}