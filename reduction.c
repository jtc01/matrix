#include <stdio.h>
#include <stdlib.h>
#include "mat.h"
#include <time.h>
#include <math.h>

//REDUCTION FUNCTIONS

/*
AXIS:
0: Reduce over entire matrix to one cell
1: Reduce along rows
2: Reduce along columns
*/

//Reduce by sum
void sum_reduce(const Mat *m, Mat *result, int axis) {
    if (m == NULL || result == NULL) {
        return;
    }
    if (axis == 0) {
        // Sum along rows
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
    } else if (axis == 1) {
        // Sum along columns
        if (result->cols != 1 || m->rows != result->rows) {
            return;
        }
        for (int i = 0; i < m->rows; i++) {
            float sum = 0.0f;
            for (int j = 0; j < m->cols; j++) {
                sum += mat_get(m, i, j);
            }
            mat_set(result, i, 0, sum);
        }
    } else if (axis == -1) {
        //Sum entire matrix
        float sum = 0.0f;
        for (int i = 0; i < m->rows; i++) {
            for (int j = 0; j < m->cols; j++) {
                sum += mat_get(m, i, j);
            }
        }
        mat_set(result, 0, 0, sum);
    }
}

//Reduce by mean
void mean_reduce(const Mat *m, Mat *result, int axis) {
    if (m == NULL || result == NULL) {
        return;
    }
    if (axis == 0) {
        // Mean along rows
        if (result->rows != 1 || m->cols != result->cols) {
            return;
        }
        for (int j = 0; j < m->cols; j++) {
            float sum = 0.0f;
            for (int i = 0; i < m->rows; i++) {
                sum += mat_get(m, i, j);
            }
            mat_set(result, 0, j, sum / m->rows);
        }
    } else if (axis == 1) {
        // Mean along columns
        if (result->cols != 1 || m->rows != result->rows) {
            return;
        }
        for (int i = 0; i < m->rows; i++) {
            float sum = 0.0f;
            for (int j = 0; j < m->cols; j++) {
                sum += mat_get(m, i, j);
            }
            mat_set(result, i, 0, sum / m->cols);
        }
    } else if (axis == -1) {
        // Mean of entire matrix
        float sum = 0.0f;
        for (int i = 0; i < m->rows; i++) {
            for (int j = 0; j < m->cols; j++) {
                sum += mat_get(m, i, j);
            }
        }
        mat_set(result, 0, 0, sum / (m->rows * m->cols));
    }
}

//Reduce by max value
void max_reduce(const Mat *m, Mat *result, int axis) {
    if (m == NULL || result == NULL) {
        return;
    }
    if (axis == 0) {
        // Max along rows
        if (result->rows != 1 || m->cols != result->cols) {
            return;
        }
        for (int j = 0; j < m->cols; j++) {
            float max_val = mat_get(m, 0, j);
            for (int i = 1; i < m->rows; i++) {
                float val = mat_get(m, i, j);
                if (val > max_val) {
                    max_val = val;
                }
            }
            mat_set(result, 0, j, max_val);
        }
    } else if (axis == 1) {
        // Max along columns
        if (result->cols != 1 || m->rows != result->rows) {
            return;
        }
        for (int i = 0; i < m->rows; i++) {
            float max_val = mat_get(m, i, 0);
            for (int j = 1; j < m->cols; j++) {
                float val = mat_get(m, i, j);
                if (val > max_val) {
                    max_val = val;
                }
            }
            mat_set(result, i, 0, max_val);
        }
    } else if (axis == -1) {
        // Max of entire matrix
        float max_val = mat_get(m, 0, 0);
        for (int i = 0; i < m->rows; i++) {
            for (int j = 0; j < m->cols; j++) {
                float val = mat_get(m, i, j);
                if (val > max_val) {
                    max_val = val;
                }
            }
        }
        mat_set(result, 0, 0, max_val);
    }
}

//Reduce by max index
void argmax_reduce(const Mat *m, Mat *result, int axis) {
    if (m == NULL || result == NULL) {
        return;
    }
    if (axis == 0) {
        // Argmax along rows
        if (result->rows != 1 || m->cols != result->cols) {
            return;
        }
        for (int j = 0; j < m->cols; j++) {
            float max_val = mat_get(m, 0, j);
            int argmax_val = 0;
            for (int i = 1; i < m->rows; i++) {
                float val = mat_get(m, i, j);
                if (val > max_val) {
                    max_val = val;
                    argmax_val = i;
                }
            }
            mat_set(result, 0, j, argmax_val);
        }
    } else if (axis == 1) {
        // Argmax along columns
        if (result->cols != 1 || m->rows != result->rows) {
            return;
        }
        for (int i = 0; i < m->rows; i++) {
            float max_val = mat_get(m, i, 0);
            int argmax_val = 0;
            for (int j = 1; j < m->cols; j++) {
                float val = mat_get(m, i, j);
                if (val > max_val) {
                    max_val = val;
                    argmax_val = j;
                }
            }
            mat_set(result, i, 0, argmax_val);
        }
    } else if (axis == -1) {
        // Argmax of entire matrix
        float max_val = mat_get(m, 0, 0);
        int argmax_val = 0;
        for (int i = 0; i < m->rows; i++) {
            for (int j = 0; j < m->cols; j++) {
                float val = mat_get(m, i, j);
                if (val > max_val) {
                    max_val = val;
                    argmax_val = i * m->cols + j;
                }
            }
        }
        mat_set(result, 0, 0, argmax_val);
    }
}
