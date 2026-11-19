#include <stdio.h>
#include <stdlib.h>
#include "mat.h"
#include <time.h>
#include <math.h>

/*Neural Network Activation Functions*/

//f(x) = 1 / (1 + e^(-x))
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

//f(x) = max(0, x)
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

//f(x) = tanh(x) = (e^x - e^(-x)) / (e^x + e^(-x)) = (e^(2x) - 1) / (e^(2x) + 1)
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

// f(x_i) = e^(x_i) / sum(e^(x_j))
void mat_softmax(const Mat *m, Mat *result, int axis) {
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

//f'(x) = f(x)(1 - f(x)) = (1 / (1 + e^(-x))) * (1 - 1 / (1 + e^(-x)))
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

//f'(x) = 1 if x > 0, 0 otherwise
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

//f'(x) = 1 - f(x)^2 = 1-tanh(x)^2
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

//No simple universal derivative function exists for softmax, developer can use arithmatic functions situationally