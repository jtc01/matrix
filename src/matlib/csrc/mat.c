
#include <stdio.h>
#include <stdlib.h>
#include "mat.h"
#include <string.h>
#include <stdint.h>

//MATRIX CREATION/DELETION FUNCTIONS
int mat_create(Mat *m, int rows, int cols) {
    if (m == NULL || rows <= 0 || cols <= 0) {
        return MAT_ERR_ARG;
    }

    /* Compute the size in size_t, and reject anything that would overflow. */
    size_t r = (size_t)rows;
    size_t c = (size_t)cols;
    if (r > SIZE_MAX / c / sizeof(float)) {
        return MAT_ERR_ALLOC;
    }

    /* aligned_alloc requires the size to be a multiple of the alignment. */
    size_t bytes  = r * c * sizeof(float);
    size_t padded = (bytes + 63u) & ~(size_t)63u;
    if (padded < bytes) {
        return MAT_ERR_ALLOC;
    }

    float *buf = (float *)aligned_alloc(64, padded);
    if (buf == NULL) {
        return MAT_ERR_ALLOC;
    }
    memset(buf, 0, bytes);

    /* Only touch *m once everything has succeeded. */
    m->data   = buf;
    m->rows   = rows;
    m->cols   = cols;
    m->stride = cols;
    m->owns   = 1;
    return MAT_OK;
}

void mat_free(Mat *m) {
    if (m == NULL) {
        return;
    }
    if (m->owns) {
        free(m->data);   /* aligned_alloc memory is released with free() */
    }
    m->data   = NULL;
    m->rows   = 0;
    m->cols   = 0;
    m->stride = 0;
    m->owns   = 0;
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

//APPLY A FUNCTION TO EVERY ELEMENT
//result_ij = f(m_ij). result may be the same matrix as m.
int mat_map(const Mat *m, Mat *result, float (*f)(float)) {
    if (f == NULL || !mat_valid(m) || !mat_valid(result)) {
        return MAT_ERR_ARG;
    }
    if (!mat_same_shape(m, result)) {
        return MAT_ERR_SHAPE;
    }

    for (int i = 0; i < m->rows; i++) {
        for (int j = 0; j < m->cols; j++) {
            mat_set(result, i, j, f(mat_get(m, i, j)));
        }
    }
    return MAT_OK;
}

//TRANSPOSITION
//result must not overlap m: transposing in place would read cells it has already overwritten.
int transpose(const Mat *m, Mat *result) {
    if (!mat_valid(m) || !mat_valid(result)) {
        return MAT_ERR_ARG;
    }
    if (m->cols != result->rows || m->rows != result->cols) {
        return MAT_ERR_SHAPE;
    }
    if (mat_overlaps(m, result)) {
        return MAT_ERR_ARG;
    }

    for (int i = 0; i < m->rows; i++) {
        for (int j = 0; j < m->cols; j++) {
            mat_set(result, j, i, mat_get(m, i, j));
        }
    }
    return MAT_OK;
}
