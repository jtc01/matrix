#include <stdio.h>
#include "mat.h"

/* Initialize *m as a zero-filled rows x cols matrix (64-byte aligned). */
int  mat_create(Mat *m, int rows, int cols) {
    if (m == NULL || rows <= 0 || cols <= 0) {
        return MAT_ERR_ARG;
    }
    m->rows = rows;
    m->cols = cols;
    m->stride = cols;
    m->owns = 1;
    size_t size = (size_t)rows * (size_t)cols * sizeof(float);
    m->data = (float *)aligned_alloc(64, size);
    if (m->data == NULL) {
        return MAT_ERR_ALLOC;
    }
    for (int i = 0; i < rows * cols; i++) {
        m->data[i] = 0.0f;
    }
    return MAT_OK;
}

/* Release the buffer if owned, and reset *m to an empty matrix. */
void mat_free(Mat *m) {
    if (m && m->owns) {
        aligned_free(m->data);
    }
    m->data = NULL;
    m->rows = 0;
    m->cols = 0;
    m->stride = 0;
    m->owns = 0;
}

Mat *mat_new(int rows, int cols) {
    Mat *m = (Mat *)malloc(sizeof(Mat));
    if (m == NULL) {
        return NULL;
    }
    int rc = mat_create(m, rows, cols);
    if (rc != MAT_OK) {
        free(m);
        return NULL;
    }
    return m;
}

void mat_delete(Mat *m) {
    if (m) {
        mat_free(m);
        free(m);
    }
}

int  mat_copy(const Mat *src, Mat *dst) {
    if (src == NULL || dst == NULL) {
        return MAT_ERR_ARG;
    }
    if (src->rows != dst->rows || src->cols != dst->cols) {
        return MAT_ERR_SHAPE;
    }
    for (int i = 0; i < src->rows; i++) {
        for (int j = 0; j < src->cols; j++) {
            mat_set(dst, i, j, mat_get(src, i, j));
        }
    }
    return MAT_OK;
}

void mat_fill(Mat *m, float value){
    if (m == NULL || m->data == NULL) {
        return;
    }
    for (int i = 0; i < m->rows; i++) {
        for (int j = 0; j < m->cols; j++) {
            mat_set(m, i, j, value);
        }
    }
}

void mat_print(const Mat *m, FILE *out){
    if (m == NULL || m->data == NULL || out == NULL) {
        return;
    }

    for (int i = 0; i < m->rows; i++) {
        for (int j = 0; j < m->cols; j++) {
            fprintf(out, "%f ", mat_get(m, i, j));
        }
        fprintf(out, "\n");
    }
}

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

void multiply_matrices(const Mat *a, const Mat *b, Mat *result) {
    if (a == NULL || b == NULL || result == NULL) {
        return;
    }
    if (a->cols != b->rows || a->rows != result->rows || b->cols != result->cols) {
        return;
    }

    for (int i = 0; i < a->rows; i++) {
        for (int j = 0; j < b->cols; j++) {
            float sum = 0.0f;
            for (int k = 0; k < a->cols; k++) {
                sum += mat_get(a, i, k) * mat_get(b, k, j);
            }
            mat_set(result, i, j, sum);
        }
    }
}