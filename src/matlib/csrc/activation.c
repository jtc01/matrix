
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "mat.h"

/*Neural Network Activation Functions*/

//f(x) = 1 / (1 + e^(-x))
static float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

//f(x) = max(0, x)
static float relu_f(float x) {
    return fmaxf(0.0f, x);
}

//f'(x) = f(x)(1 - f(x)) where f is the sigmoid
static float d_sigmoid_f(float x) {
    float s = sigmoid_f(x);
    return s * (1.0f - s);
}

//f'(x) = 1 if x > 0, 0 otherwise
static float d_relu_f(float x) {
    return x > 0.0f ? 1.0f : 0.0f;
}

//f'(x) = 1 - tanh(x)^2
static float d_tanh_f(float x) {
    float t = tanhf(x);
    return 1.0f - t * t;
}

int mat_sigmoid(const Mat *m, Mat *result) {
    return mat_map(m, result, sigmoid_f);
}

int mat_relu(const Mat *m, Mat *result) {
    return mat_map(m, result, relu_f);
}

//f(x) = tanh(x) = (e^x - e^(-x)) / (e^x + e^(-x)) = (e^(2x) - 1) / (e^(2x) + 1)
int mat_tanh(const Mat *m, Mat *result) {
    return mat_map(m, result, tanhf);
}

// f(x_i) = e^(x_i) / sum(e^(x_j)), computed stably by subtracting the max first.
// axis 0: each column sums to 1. axis 1: each row sums to 1.
// result may be the same matrix as m.
int mat_softmax(const Mat *m, Mat *result, int axis) {
    if (!mat_valid(m) || !mat_valid(result)) {
        return MAT_ERR_ARG;
    }
    if (axis != 0 && axis != 1) {
        return MAT_ERR_ARG;
    }
    if (!mat_same_shape(m, result)) {
        return MAT_ERR_SHAPE;
    }

    if (axis == 0) {
        // Normalize down each column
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
                sum += expf(mat_get(m, i, j) - max_value);
            }
            for (int i = 0; i < m->rows; i++) {
                mat_set(result, i, j, expf(mat_get(m, i, j) - max_value) / sum);
            }
        }
    } else {
        // Normalize across each row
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
                sum += expf(mat_get(m, i, j) - max_value);
            }
            for (int j = 0; j < m->cols; j++) {
                mat_set(result, i, j, expf(mat_get(m, i, j) - max_value) / sum);
            }
        }
    }
    return MAT_OK;
}

//ACTIVATION DERIVATIVES
//Each takes the pre-activation input x and writes f'(x).

int mat_d_sigmoid(const Mat *m, Mat *result) {
    return mat_map(m, result, d_sigmoid_f);
}

int mat_d_relu(const Mat *m, Mat *result) {
    return mat_map(m, result, d_relu_f);
}

int mat_d_tanh(const Mat *m, Mat *result) {
    return mat_map(m, result, d_tanh_f);
}

//No simple universal derivative function exists for softmax, developer can use arithmetic functions situationally
