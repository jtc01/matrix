
#include <stdio.h>
#include <stdlib.h>
#include "mat.h"

//REDUCTION FUNCTIONS

/*
AXIS (same convention as NumPy):
 0: collapse the rows    -> one value per column, result is 1 x cols
 1: collapse the columns -> one value per row,    result is rows x 1
-1: collapse everything  -> a single value,       result is 1 x 1

argmax stores the index along the collapsed dimension, as a float:
a row index for axis 0, a column index for axis 1, i * cols + j for axis -1.
Ties go to the first occurrence.

Any other axis returns MAT_ERR_ARG, and a result of the wrong shape returns
MAT_ERR_SHAPE. result must not overlap m. On error result is left untouched.
*/

enum { RED_SUM, RED_MEAN, RED_MAX, RED_ARGMAX };

static int reduce(const Mat *m, Mat *result, int axis, int op) {
    if (!mat_valid(m) || !mat_valid(result)) {
        return MAT_ERR_ARG;
    }
    if (axis != 0 && axis != 1 && axis != -1) {
        return MAT_ERR_ARG;
    }
    int want_rows = (axis == 1) ? m->rows : 1;
    int want_cols = (axis == 0) ? m->cols : 1;
    if (result->rows != want_rows || result->cols != want_cols) {
        return MAT_ERR_SHAPE;
    }
    if (mat_overlaps(m, result)) {
        return MAT_ERR_ARG;
    }

    int outputs = (axis == 0) ? m->cols : (axis == 1) ? m->rows : 1;
    int sums = (op == RED_SUM || op == RED_MEAN);

    for (int o = 0; o < outputs; o++) {
        // The block of m that collapses into output cell o.
        int r0 = 0, r1 = m->rows, c0 = 0, c1 = m->cols;
        if (axis == 0) {
            c0 = o;
            c1 = o + 1;
        } else if (axis == 1) {
            r0 = o;
            r1 = o + 1;
        }

        float acc = sums ? 0.0f : mat_get(m, r0, c0);
        int best = (axis == 0) ? r0 : (axis == 1) ? c0 : r0 * m->cols + c0;
        for (int i = r0; i < r1; i++) {
            for (int j = c0; j < c1; j++) {
                float v = mat_get(m, i, j);
                if (sums) {
                    acc += v;
                } else if (v > acc) {
                    acc = v;
                    best = (axis == 0) ? i : (axis == 1) ? j : i * m->cols + j;
                }
            }
        }

        float out = acc;
        if (op == RED_MEAN) {
            out = acc / (float)((r1 - r0) * (c1 - c0));
        } else if (op == RED_ARGMAX) {
            out = (float)best;
        }
        mat_set(result, (axis == 1) ? o : 0, (axis == 0) ? o : 0, out);
    }
    return MAT_OK;
}

//Reduce by sum
int sum_reduce(const Mat *m, Mat *result, int axis) {
    return reduce(m, result, axis, RED_SUM);
}

//Reduce by mean
int mean_reduce(const Mat *m, Mat *result, int axis) {
    return reduce(m, result, axis, RED_MEAN);
}

//Reduce by max value
int max_reduce(const Mat *m, Mat *result, int axis) {
    return reduce(m, result, axis, RED_MAX);
}

//Reduce by max index
int argmax_reduce(const Mat *m, Mat *result, int axis) {
    return reduce(m, result, axis, RED_ARGMAX);
}
