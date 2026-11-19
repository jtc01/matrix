#include <stdio.h>
#include <stdlib.h>
#include "mat.h"
#include <time.h>
#include <math.h>

void mat_sigmoid(const Mat *m, Mat *result) {
    if (m == NULL || result == NULL) {
        return;
    }
    if (m->rows != result->rows || m->cols != result->cols) {
        return;
    }

    for (int i = 0; i < m->rows; i++) {
        for (int j = 0; j < m->cols; j++) {
            float value = mat_get(m, i, j);
            mat_set(result, i, j, 1.0f / (1.0f + expf(-value)));
        }
    }
}

void mat_relu(const Mat *m, Mat *result) {
    if (m == NULL || result == NULL) {
        return;
    }
    if (m->rows != result->rows || m->cols != result->cols) {
        return;
    }

    for (int i = 0; i < m->rows; i++) {
        for (int j = 0; j < m->cols; j++) {
            float value = mat_get(m, i, j);
            mat_set(result, i, j, fmaxf(0.0f, value));
        }
    }
}

void mat_tanh(const Mat *m, Mat *result) {
    if (m == NULL || result == NULL) {
        return;
    }
    if (m->rows != result->rows || m->cols != result->cols) {
        return;
    }

    for (int i = 0; i < m->rows; i++) {
        for (int j = 0; j < m->cols; j++) {
            float value = mat_get(m, i, j);
            mat_set(result, i, j, tanhf(value));
        }
    }
}

void mat_softmax(const Mat *m, Mat *result, int axis) {
    if (m == NULL || result == NULL) {
        return;
    }
    if (m->rows != result->rows || m->cols != result->cols) {
        return;
    }

    if (axis == 0) {
        // Softmax along rows (each column adds to 1)
        for (int j = 0; j < m->cols; j++) {
            float sum = 0.0f;
            for (int i = 0; i < m->rows; i++) {
                float value = mat_get(m, i, j);
                sum += expf(value);
            }
            for (int i = 0; i < m->rows; i++) {
                float value = mat_get(m, i, j);
                mat_set(result, i, j, expf(value) / sum);
            }
        }
    } else {
        // Softmax along columns (each row adds to 1)
        for (int i = 0; i < m->rows; i++) {
            float sum = 0.0f;
            for (int j = 0; j < m->cols; j++) {
                float value = mat_get(m, i, j);
                sum += expf(value);
            }
            for (int j = 0; j < m->cols; j++) {
                float value = mat_get(m, i, j);
                mat_set(result, i, j, expf(value) / sum);
            }
        }
    }
}

void mat_stable_softmax(const Mat *m, Mat *result, int axis) {
    if (m == NULL || result == NULL) {
        return;
    }
    if (m->rows != result->rows || m->cols != result->cols) {
        return;
    }

    if (axis == 0) {
        // Stable softmax along rows (columns add to 1)
        for (int j = 0; j < m->cols; j++) {
            float max_value = mat_get(m, 0, j);
            for (int i = 1; i < m->rows; i++) {
                float value = mat_get(m, i, j);
                if (value > max_value) {
                    max_value = value;
                }
            }
            float sum = 0.0f;
            for (int i = 0; i < m->rows; i++) {
                float value = mat_get(m, i, j);
                sum += expf(value - max_value);
            }
            for (int i = 0; i < m->rows; i++) {
                float value = mat_get(m, i, j);
                mat_set(result, i, j, expf(value - max_value) / sum);
            }
        }
    } else {
        // Stable softmax along columns (rows add to 1)
        for (int i = 0; i < m->rows; i++) {
            float max_value = mat_get(m, i, 0);
            for (int j = 1; j < m->cols; j++) {
                float value = mat_get(m, i, j);
                if (value > max_value) {
                    max_value = value;
                }
            }
            float sum = 0.0f;
            for (int j = 0; j < m->cols; j++) {
                float value = mat_get(m, i, j);
                sum += expf(value - max_value);
            }
            for (int j = 0; j < m->cols; j++) {
                float value = mat_get(m, i, j);
                mat_set(result, i, j, expf(value - max_value) / sum);
            }
        }
    }
}

//ACTIVATION DERIVATIVES
void mat_d_sigmoid(const Mat *m, Mat *result) {
    if (m == NULL || result == NULL) {
        return;
    }
    if (m->rows != result->rows || m->cols != result->cols) {
        return;
    }

    for (int i = 0; i < m->rows; i++) {
        for (int j = 0; j < m->cols; j++) {
            float value = mat_get(m, i, j);
            float sig = 1.0f / (1.0f + expf(-value));
            mat_set(result, i, j, sig * (1.0f - sig));
        }
    }
}

void mat_d_relu(const Mat *m, Mat *result) {
    if (m == NULL || result == NULL) {
        return;
    }
    if (m->rows != result->rows || m->cols != result->cols) {
        return;
    }

    for (int i = 0; i < m->rows; i++) {
        for (int j = 0; j < m->cols; j++) {
            float value = mat_get(m, i, j);
            mat_set(result, i, j, value > 0.0f ? 1.0f : 0.0f);
        }
    }
}

void mat_d_tanh(const Mat *m, Mat *result) {
    if (m == NULL || result == NULL) {
        return;
    }
    if (m->rows != result->rows || m->cols != result->cols) {
        return;
    }

    for (int i = 0; i < m->rows; i++) {
        for (int j = 0; j < m->cols; j++) {
            float value = mat_get(m, i, j);
            float tanh_value = tanhf(value);
            mat_set(result, i, j, 1.0f - tanh_value * tanh_value);
        }
    }
}