#include <stdio.h>
#include <stdlib.h>
#include "mat.h"
#include <time.h>
#include <math.h>

#define PI 3.14159265358979323846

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

//MATRIX MULTIPLICATION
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

void multiply_transpose(const Mat *a, const Mat *b, Mat *result) {
    if (a == NULL || b == NULL || result == NULL){
        return;
    }

    if (a->rows != b->rows || a->cols != result->rows || b->cols != result->cols) {
        return;
    }

    for (int i = 0; i < a->cols; i++) {          // Changed from a->rows
        for (int j = 0; j < b->cols; j++) {
            float sum = 0.0f;
            for (int k = 0; k < a->rows; k++) {  // Changed from a->cols
                sum += mat_get(a, k, i) * mat_get(b, k, j);
            }
            mat_set(result, i, j, sum);
        }
    }
}

void multiply_by_transpose(const Mat *a, const Mat *b, Mat *result) {
    if (a == NULL || b == NULL || result == NULL) {
        return;
    }
    if (a->cols != b->cols || a->rows != result->rows || b->rows != result->cols) {
        return;
    }

    for (int i = 0; i < a->rows; i++) {
        for (int j = 0; j < b->rows; j++) {
            float sum = 0.0f;
            for (int k = 0; k < a->cols; k++) {
                sum += mat_get(a, i, k) * mat_get(b, j, k);
            }
            mat_set(result, i, j, sum);
        }
    }
}

void multiply_add(const Mat *a, const Mat *b, const Mat *c, Mat *result) {
    if (a == NULL || b == NULL || c == NULL || result == NULL) {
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
            mat_set(result, i, j, sum + mat_get(c, i, j));
        }
    }
}

//ELEMENTWISE OPERATIONS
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

void add_scalar_multiplied_matrix(const Mat *m, float scalar, const Mat *c, Mat *result) {
    if (m == NULL || c == NULL || result == NULL) {
        return;
    }
    if (m->rows != c->rows || m->cols != c->cols || m->rows != result->rows || m->cols != result->cols) {
        return;
    }

    for (int i = 0; i < m->rows; i++) {
        for (int j = 0; j < m->cols; j++) {
            float sum = mat_get(m, i, j) * scalar + mat_get(c, i, j);
            mat_set(result, i, j, sum);
        }
    }
}

void elementwise_multiply_matrices(const Mat *a, const Mat *b, Mat *result) {
    if (a == NULL || b == NULL || result == NULL) {
        return;
    }
    if (a->rows != b->rows || a->cols != b->cols || a->rows != result->rows || a->cols != result->cols) {
        return;
    }

    for (int i = 0; i < a->rows; i++) {
        for (int j = 0; j < a->cols; j++) {
            float product = mat_get(a, i, j) * mat_get(b, i, j);
            mat_set(result, i, j, product);
        }
    }
}

void subtract_matrices(const Mat *a, const Mat *b, Mat *result) {
    if (a == NULL || b == NULL || result == NULL) {
        return;
    }
    if (a->rows != b->rows || a->cols != b->cols || a->rows != result->rows || a->cols != result->cols) {
        return;
    }

    for (int i = 0; i < a->rows; i++) {
        for (int j = 0; j < a->cols; j++) {
            float difference = mat_get(a, i, j) - mat_get(b, i, j);
            mat_set(result, i, j, difference);
        }
    }
}

void divide_matrices(const Mat *a, const Mat *b, Mat *result) {
    if (a == NULL || b == NULL || result == NULL) {
        return;
    }
    if (a->rows != b->rows || a->cols != b->cols || a->rows != result->rows || a->cols != result->cols) {
        return;
    }

    for (int i = 0; i < a->rows; i++) {
        for (int j = 0; j < a->cols; j++) {
            float quotient = mat_get(a, i, j) / mat_get(b, i, j);
            mat_set(result, i, j, quotient);
        }
    }
}

//SCALAR OPERATIONS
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

//TRANSPOSITION
void transpose(const Mat *m, Mat *result) {
    if (m == NULL || result == NULL) {
        return;
    }
    if (m->cols != result->rows || m->rows != result->cols) {
        return;
    }

    for (int i = 0; i < m->rows; i++) {
        for (int j = 0; j < m->cols; j++) {
            mat_set(result, j, i, mat_get(m, i, j));
        }
    }
}


// ACTIVATION FUNCTIONS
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


//BROADCASTING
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

//REDUCTION FUNCTIONS
void sum_reduction(const Mat *m, Mat *result, int axis) {
    if (m == NULL || result == NULL) {
        return;
    }
    if (axis == 1) {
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
    } else if (axis == 2) {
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
    } else if (axis == 0) {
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

void mean_reduction(const Mat *m, Mat *result, int axis) {
    if (m == NULL || result == NULL) {
        return;
    }
    if (axis == 1) {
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
    } else if (axis == 2) {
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
    } else if (axis == 0) {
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

void max_reduction(const Mat *m, Mat *result, int axis) {
    if (m == NULL || result == NULL) {
        return;
    }
    if (axis == 1) {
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
    } else if (axis == 2) {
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
    } else if (axis == 0) {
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

void argmax_reduction(const Mat *m, Mat *result, int axis) {
    if (m == NULL || result == NULL) {
        return;
    }
    if (axis == 1) {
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
    } else if (axis == 2) {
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
    } else if (axis == 0) {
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

//RANDOM INITIALIZATION
/* Call once at program start. seed == 0 means "seed from the clock".
 * Pass a fixed nonzero seed for reproducible runs. */
void mat_seed(unsigned int seed) {
    if (seed == 0) {
        seed = (unsigned int)time(NULL);
    }
    srand(seed);
}

/* Uniform in the open interval (0, 1): never exactly 0 or 1. */
static float rand_uniform01(void) {
    return (float)(((double)rand() + 1.0) / ((double)RAND_MAX + 2.0));
}

/* Standard normal sample via Box-Muller. u1 > 0, so log(u1) is finite. */
static float rand_normal(void) {
    double u1 = (double)rand_uniform01();
    double u2 = (double)rand_uniform01();
    return (float)(sqrtf(-2.0 * logf(u1)) * cosf(2.0 * PI * u2));
}

/* distribution 0: normal with std = scale
 * distribution 1: uniform on [-scale, +scale] */
static void fill_random(Mat *m, int distribution, float scale) {
    for (int i = 0; i < m->rows; i++) {
        for (int j = 0; j < m->cols; j++) {
            float val;
            if (distribution == 0) {
                val = rand_normal() * scale;
            } else {
                val = (rand_uniform01() * 2.0f - 1.0f) * scale;
            }
            mat_set(m, i, j, val);
        }
    }
}

void xavier_initialization(Mat *m, int distribution, int in, int out) {
    if (m == NULL || m->data == NULL || in + out <= 0) {
        return;
    }
    if (distribution == 0) {
        fill_random(m, 0, sqrtf(2.0f / (float)(in + out)));
    } else if (distribution == 1) {
        fill_random(m, 1, sqrtf(6.0f / (float)(in + out)));
    }
}

void he_initialization(Mat *m, int distribution, int in) {
    if (m == NULL || m->data == NULL || in <= 0) {
        return;
    }
    if (distribution == 0) {
        fill_random(m, 0, sqrtf(2.0f / (float)in));
    } else if (distribution == 1) {
        fill_random(m, 1, sqrtf(6.0f / (float)in));
    }
}
