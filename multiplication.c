#include <stdio.h>
#include <stdlib.h>
#include "mat.h"
#include <time.h>

//MATRIX MULTIPLICATION

//RESULT = AB
void mat_multiply(const Mat *a, const Mat *b, Mat *result) {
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

//RESULT = (A^T)B
void mat_multiply_transpose(const Mat *a, const Mat *b, Mat *result) {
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

//RESULT = AB^T
void mat_multiply_by_transpose(const Mat *a, const Mat *b, Mat *result) {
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
    
//RESULT = AB + C
void mat_multiply_add(const Mat *a, const Mat *b, const Mat *c, Mat *result) {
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