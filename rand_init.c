#include <stdio.h>
#include <stdlib.h>
#include "mat.h"
#include <time.h>
#include <math.h>

#define PI 3.14159265358979323846

//Define random seed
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

//0: Normal: Mean = 0, Standard Deviation = sqrt(2/(in + out))
//1: Uniform: (-sqrt(6/(in + out)), sqrt(6/(in + out)))
void xavier(Mat *m, int distribution, int in, int out) {
    if (m == NULL || m->data == NULL || in + out <= 0) {
        return;
    }
    if (distribution == 0) {
        fill_random(m, 0, sqrtf(2.0f / (float)(in + out)));
    } else if (distribution == 1) {
        fill_random(m, 1, sqrtf(6.0f / (float)(in + out)));
    }
}

//0: Normal: Mean = 0, Standard Deviation = sqrt(2/in)
//1: Uniform: (-sqrt(6/in), sqrt(6/in))
void he(Mat *m, int distribution, int in) {
    if (m == NULL || m->data == NULL || in <= 0) {
        return;
    }
    if (distribution == 0) {
        fill_random(m, 0, sqrtf(2.0f / (float)in));
    } else if (distribution == 1) {
        fill_random(m, 1, sqrtf(6.0f / (float)in));
    }
}
