
#include <stdio.h>
#include <stdlib.h>
#include "mat.h"

//RESULT = MATRIX with the 1 x cols VECTOR added to every row
int add_vector_and_matrix(const Mat *vector, const Mat *matrix, Mat *result) {
    if (!mat_valid(vector) || !mat_valid(matrix) || !mat_valid(result)) {
        return MAT_ERR_ARG;
    }
    if (vector->rows != 1 || vector->cols != matrix->cols || !mat_same_shape(matrix, result)) {
        return MAT_ERR_SHAPE;
    }

    for (int i = 0; i < matrix->rows; i++) {
        for (int j = 0; j < matrix->cols; j++) {
            float sum = mat_get(vector, 0, j) + mat_get(matrix, i, j);
            mat_set(result, i, j, sum);
        }
    }
    return MAT_OK;
}
