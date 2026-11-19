#include <stdio.h>
#include <stdlib.h>
#include "mat.h"
#include <time.h>
#include <math.h>

void add_scalar(const Mat *m, float scalar, Mat *result) {
    if (m == NULL || result == NULL) {
        return;
    }
    if (m->rows != result->rows || m->cols != result->cols) {
        return;
    }

    for (int i = 0; i < m->rows; i++) {
        for (int j = 0; j < m->cols; j++) {
            float sum = mat_get(m, i, j) + scalar;
            mat_set(result, i, j, sum);
        }
    }
}

void multiply_scalar(const Mat *m, float scalar, Mat *result) {
    if (m == NULL || result==NULL) {
        return;
    }
    if (m->rows != result->rows || m->cols != result->cols) {
        return;
    }

    for (int i = 0; i < m->rows; i++) {
        for (int j = 0; j < m->cols; j++) {
            float product = mat_get(m, i, j) * scalar;
            mat_set(result, i, j, product);
        }
    }
}

void subtract_scalar(const Mat *m, float scalar, Mat *result) {
    if (m == NULL || result == NULL){
        return;
    }
    if (m->rows != result->rows || m->cols != result->cols) {
        return;
    }

    for (int i = 0; i < m->rows; i++) {
        for (int j = 0; j < m->cols; j++) {
            float difference = mat_get(m, i, j) - scalar;
            mat_set(result, i, j, difference);
        }
    }
}

void divide_scalar(const Mat *m, float scalar, Mat *result) {
    if (m == NULL || result == NULL || scalar == 0) {
        return;
    }
    if (m->rows != result->rows || m->cols != result->cols) {
        return;
    }

    for (int i = 0; i < m->rows; i++) {
        for (int j = 0; j < m->cols; j++) {
            float quotient = mat_get(m, i, j) / scalar;
            mat_set(result, i, j, quotient);
        }
    }
}

//IN-PLACE OPERATIONS
void add_scalar_(Mat *m, float scalar) {
    if (m == NULL) {
        return;
    }

    for (int i = 0; i < m->rows; i++) {
        for (int j = 0; j < m->cols; j++) {
            float sum = mat_get(m, i, j) + scalar;
            mat_set(m, i, j, sum);
        }
    }
}

void subtract_scalar_(Mat *m, float scalar) {
    if (m == NULL) {
        return;
    }

    for (int i = 0; i < m->rows; i++) {
        for (int j = 0; j < m->cols; j++) {
            float difference = mat_get(m, i, j) - scalar;
            mat_set(m, i, j, difference);
        }
    }
}

void multiply_scalar_(Mat *m, float scalar) {
    if (m == NULL) {
        return;
    }

    for (int i = 0; i < m->rows; i++) {
        for (int j = 0; j < m->cols; j++) {
            float product = mat_get(m, i, j) * scalar;
            mat_set(m, i, j, product);
        }
    }
}

void divide_scalar_(Mat *m, float scalar) {
    if (m == NULL || scalar == 0) {
        return;
    }

    for (int i = 0; i < m->rows; i++) {
        for (int j = 0; j < m->cols; j++) {
            float quotient = mat_get(m, i, j) / scalar;
            mat_set(m, i, j, quotient);
        }
    }
}

void sqrt(const Mat *m, Mat *result) {
    if (m == NULL || result == NULL) {
        return;
    }
    if (m->rows != result->rows || m->cols != result->cols) {
        return;
    }

    for (int i = 0; i < m->rows; i++) {
        for (int j = 0; j < m->cols; j++) {
            float value = mat_get(m, i, j);
            mat_set(result, i, j, sqrtf(value));
        }
    }
}

void exp(const Mat *m, Mat *result) {
    if (m == NULL || result == NULL) {
        return;
    }
    if (m->rows != result->rows || m->cols != result->cols) {
        return;
    }

    for (int i = 0; i < m->rows; i++) {
        for (int j = 0; j < m->cols; j++) {
            float value = mat_get(m, i, j);
            mat_set(result, i, j, expf(value));
        }
    }
}

void log(const Mat *m, Mat *result) {
    if (m == NULL || result == NULL) {
        return;
    }
    if (m->rows != result->rows || m->cols != result->cols) {
        return;
    }

    for (int i = 0; i < m->rows; i++) {
        for (int j = 0; j < m->cols; j++) {
            float value = mat_get(m, i, j);
            mat_set(result, i, j, logf(value));
        }
    }
}