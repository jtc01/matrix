#include <stdio.h>
#include <stdlib.h>
#include "mat.h"
#include <time.h>
#include <math.h>

//RESULT = A+xJ
void scal_add(const Mat *a, float x, Mat *result) {
    if (a == NULL || result == NULL) {
        return;
    }
    if (a->rows != result->rows || a->cols != result->cols) {
        return;
    }

    for (int i = 0; i < a->rows; i++) {
        for (int j = 0; j < a->cols; j++) {
            float sum = mat_get(a, i, j) + x;
            mat_set(result, i, j, sum);
        }
    }
}

//RESULT = xA
void scal_multiply(const Mat *a, float x, Mat *result) {
    if (a == NULL || result==NULL) {
        return;
    }
    if (a->rows != result->rows || a->cols != result->cols) {
        return;
    }

    for (int i = 0; i < a->rows; i++) {
        for (int j = 0; j < a->cols; j++) {
            float product = mat_get(a, i, j) * x;
            mat_set(result, i, j, product);
        }
    }
}

//RESULT = A - xJ
void scal_subtract(const Mat *a, float x, Mat *result) {
    if (a == NULL || result == NULL){
        return;
    }
    if (a->rows != result->rows || a->cols != result->cols) {
        return;
    }

    for (int i = 0; i < a->rows; i++) {
        for (int j = 0; j < a->cols; j++) {
            float difference = mat_get(a, i, j) - x;
            mat_set(result, i, j, difference);
        }
    }
}

//RESULT = (1/x)A
void scal_divide(const Mat *a, float x, Mat *result) {
    if (a == NULL || result == NULL || x == 0) {
        return;
    }
    if (a->rows != result->rows || a->cols != result->cols) {
        return;
    }

    for (int i = 0; i < a->rows; i++) {
        for (int j = 0; j < a->cols; j++) {
            float quotient = mat_get(a, i, j) / x;
            mat_set(result, i, j, quotient);
        }
    }
}

//IN-PLACE OPERATIONS

//A = A+xJ
void scal_add_(Mat *a, float x) {
    if (a == NULL) {
        return;
    }

    for (int i = 0; i < a->rows; i++) {
        for (int j = 0; j < a->cols; j++) {
            float sum = mat_get(a, i, j) + x;
            mat_set(a, i, j, sum);
        }
    }
}

//A = A-xJ
void scal_subtract_(Mat *a, float x) {
    if (a == NULL) {
        return;
    }

    for (int i = 0; i < a->rows; i++) {
        for (int j = 0; j < a->cols; j++) {
            float difference = mat_get(a, i, j) - x;
            mat_set(a, i, j, difference);
        }
    }
}

//A = xA
void scal_multiply_(Mat *a, float x) {
    if (a == NULL) {
        return;
    }

    for (int i = 0; i < a->rows; i++) {
        for (int j = 0; j < a->cols; j++) {
            float product = mat_get(a, i, j) * x;
            mat_set(a, i, j, product);
        }
    }
}

//A = (1/x)A
void scal_divide_(Mat *a, float x) {
    if (a == NULL || x == 0) {
        return;
    }

    for (int i = 0; i < a->rows; i++) {
        for (int j = 0; j < a->cols; j++) {
            float quotient = mat_get(a, i, j) / x;
            mat_set(a, i, j, quotient);
        }
    }
}

//a_ij = sqrt(a_ij) for all i,j
void sqrt_(const Mat *m, Mat *result) {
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

//a_ij = e^a_ij for all i,j
void exp_(const Mat *m, Mat *result) {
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

//a_ij = ln(a_ij) for all i,j
void log_(const Mat *m, Mat *result) {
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