
#include <stdio.h>
#include <stdlib.h>
#include "mat.h"

/* Shared checks for result = f(a, scalar). */
static int check_scal(const Mat *a, const Mat *result) {
    if (!mat_valid(a) || !mat_valid(result)) {
        return MAT_ERR_ARG;
    }
    if (!mat_same_shape(a, result)) {
        return MAT_ERR_SHAPE;
    }
    return MAT_OK;
}

//RESULT = A+xJ
int scal_add(const Mat *a, float x, Mat *result) {
    int rc = check_scal(a, result);
    if (rc != MAT_OK) {
        return rc;
    }

    for (int i = 0; i < a->rows; i++) {
        for (int j = 0; j < a->cols; j++) {
            float sum = mat_get(a, i, j) + x;
            mat_set(result, i, j, sum);
        }
    }
    return MAT_OK;
}

//RESULT = xA
int scal_multiply(const Mat *a, float x, Mat *result) {
    int rc = check_scal(a, result);
    if (rc != MAT_OK) {
        return rc;
    }

    for (int i = 0; i < a->rows; i++) {
        for (int j = 0; j < a->cols; j++) {
            float product = mat_get(a, i, j) * x;
            mat_set(result, i, j, product);
        }
    }
    return MAT_OK;
}

//RESULT = A - xJ
int scal_subtract(const Mat *a, float x, Mat *result) {
    int rc = check_scal(a, result);
    if (rc != MAT_OK) {
        return rc;
    }

    for (int i = 0; i < a->rows; i++) {
        for (int j = 0; j < a->cols; j++) {
            float difference = mat_get(a, i, j) - x;
            mat_set(result, i, j, difference);
        }
    }
    return MAT_OK;
}

//RESULT = (1/x)A. x == 0 is MAT_ERR_ARG.
int scal_divide(const Mat *a, float x, Mat *result) {
    int rc = check_scal(a, result);
    if (rc != MAT_OK) {
        return rc;
    }
    if (x == 0.0f) {
        return MAT_ERR_ARG;
    }

    for (int i = 0; i < a->rows; i++) {
        for (int j = 0; j < a->cols; j++) {
            float quotient = mat_get(a, i, j) / x;
            mat_set(result, i, j, quotient);
        }
    }
    return MAT_OK;
}

//IN-PLACE OPERATIONS

//A = A+xJ
int scal_add_(Mat *a, float x) {
    if (!mat_valid(a)) {
        return MAT_ERR_ARG;
    }

    for (int i = 0; i < a->rows; i++) {
        for (int j = 0; j < a->cols; j++) {
            float sum = mat_get(a, i, j) + x;
            mat_set(a, i, j, sum);
        }
    }
    return MAT_OK;
}

//A = A-xJ
int scal_subtract_(Mat *a, float x) {
    if (!mat_valid(a)) {
        return MAT_ERR_ARG;
    }

    for (int i = 0; i < a->rows; i++) {
        for (int j = 0; j < a->cols; j++) {
            float difference = mat_get(a, i, j) - x;
            mat_set(a, i, j, difference);
        }
    }
    return MAT_OK;
}

//A = xA
int scal_multiply_(Mat *a, float x) {
    if (!mat_valid(a)) {
        return MAT_ERR_ARG;
    }

    for (int i = 0; i < a->rows; i++) {
        for (int j = 0; j < a->cols; j++) {
            float product = mat_get(a, i, j) * x;
            mat_set(a, i, j, product);
        }
    }
    return MAT_OK;
}

//A = (1/x)A. x == 0 is MAT_ERR_ARG.
int scal_divide_(Mat *a, float x) {
    if (!mat_valid(a) || x == 0.0f) {
        return MAT_ERR_ARG;
    }

    for (int i = 0; i < a->rows; i++) {
        for (int j = 0; j < a->cols; j++) {
            float quotient = mat_get(a, i, j) / x;
            mat_set(a, i, j, quotient);
        }
    }
    return MAT_OK;
}
