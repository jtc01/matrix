/*
 * tests/test_mat.c - unit and integration tests for the matrix library.
 *
 *   make test         build with warnings on, and run
 *   make test-asan    same, under AddressSanitizer + UndefinedBehaviorSanitizer
 *
 * Exit status is 0 only if every check passes.
 *
 * What is covered:
 *   - lifecycle, views, copy, fill/print
 *   - every scalar / elementwise / math / activation / derivative op
 *   - gemm against a double-precision reference (all transpose combos,
 *     alpha/beta, strided views, remainder sizes for the unrolled loop)
 *   - stable softmax on both axes, reductions on both axes, init statistics
 *   - error codes for NULL / freed / mis-shaped / aliased arguments, and the
 *     promise that a failed call leaves the result untouched
 *   - a finite-difference gradient check of a small MLP built only from the
 *     library's operations (tanh and sigmoid variants)
 *   - SGD, SGD+momentum, Adagrad, RMSprop and Adam built only from the
 *     library's operations, each trained on a small regression problem
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <limits.h>
#include <stdint.h>
#include "mat.h"

#if defined(__SANITIZE_ADDRESS__)
#define UNDER_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define UNDER_ASAN 1
#endif
#endif

/* ======================================================================
 * Tiny test framework
 * ====================================================================== */

static int g_checks = 0;
static int g_failed = 0;
static const char *g_test = "";
static char g_ctx[200] = "";   /* extra context for loops, shown on failure */

#define REPORT() printf("  FAIL %s:%d [%s%s%s] ", __FILE__, __LINE__, \
                        g_test, g_ctx[0] ? " / " : "", g_ctx)

#define CHECK(cond) do { \
    g_checks++; \
    if (!(cond)) { g_failed++; REPORT(); printf("%s\n", #cond); } \
} while (0)

#define CHECK_RC(call, expected) do { \
    int rc_ = (call); int ex_ = (expected); \
    g_checks++; \
    if (rc_ != ex_) { g_failed++; REPORT(); \
        printf("%s returned %d, expected %d\n", #call, rc_, ex_); } \
} while (0)

#define CHECK_NEAR(a, b, tol) do { \
    double a_ = (a), b_ = (b), t_ = (tol); \
    g_checks++; \
    if (!(fabs(a_ - b_) <= t_)) { g_failed++; REPORT(); \
        printf("%s = %.9g, expected %.9g (tol %g)\n", #a, a_, b_, t_); } \
} while (0)

/* Deterministic test data, independent of the library's own RNG. */
static uint32_t g_state = 2463534242u;
static uint32_t xorshift(void) {
    g_state ^= g_state << 13;
    g_state ^= g_state >> 17;
    g_state ^= g_state << 5;
    return g_state;
}
static float urand(float lo, float hi) {
    return lo + (hi - lo) * ((float)(xorshift() >> 8) / 16777216.0f);
}

/* ======================================================================
 * Helpers
 * ====================================================================== */

static Mat *new_mat(int r, int c) {
    Mat *m = mat_new(r, c);
    if (m == NULL) {
        fprintf(stderr, "out of memory in test setup\n");
        exit(2);
    }
    return m;
}

static void mk(Mat *m, int r, int c) { CHECK_RC(mat_create(m, r, c), MAT_OK); }

static void fill_urand(Mat *m, float lo, float hi) {
    for (int i = 0; i < m->rows; i++)
        for (int j = 0; j < m->cols; j++)
            mat_set(m, i, j, urand(lo, hi));
}

static void fill_seq(Mat *m, float start) {
    float v = start;
    for (int i = 0; i < m->rows; i++)
        for (int j = 0; j < m->cols; j++)
            mat_set(m, i, j, v++);
}

/* Load row-major values into a matrix (works for views too). */
static void load(Mat *m, const float *vals) {
    for (int i = 0; i < m->rows; i++)
        for (int j = 0; j < m->cols; j++)
            mat_set(m, i, j, vals[i * m->cols + j]);
}

static int all_equal(const Mat *m, float v) {
    for (int i = 0; i < m->rows; i++)
        for (int j = 0; j < m->cols; j++)
            if (mat_get(m, i, j) != v) return 0;
    return 1;
}

static int equal_values(const Mat *a, const Mat *b) {
    if (a->rows != b->rows || a->cols != b->cols) return 0;
    for (int i = 0; i < a->rows; i++)
        for (int j = 0; j < a->cols; j++)
            if (mat_get(a, i, j) != mat_get(b, i, j)) return 0;
    return 1;
}

static int all_finite(const Mat *m) {
    for (int i = 0; i < m->rows; i++)
        for (int j = 0; j < m->cols; j++)
            if (!isfinite(mat_get(m, i, j))) return 0;
    return 1;
}

/* A matrix embedded in a larger one, so strided access is exercised and
 * writes outside the view can be detected. */
#define PAD_SENTINEL (-777.0f)
typedef struct { Mat parent; Mat view; int r0, c0; } Padded;

static void padded_init(Padded *p, int rows, int cols) {
    p->r0 = 1;
    p->c0 = 2;
    CHECK_RC(mat_create(&p->parent, rows + 2, cols + 3), MAT_OK);
    mat_fill(&p->parent, PAD_SENTINEL);
    CHECK_RC(mat_view(&p->parent, p->r0, p->c0, rows, cols, &p->view), MAT_OK);
}

/* True if every cell outside the view still holds the sentinel. */
static int padded_intact(const Padded *p) {
    for (int i = 0; i < p->parent.rows; i++) {
        for (int j = 0; j < p->parent.cols; j++) {
            int inside = i >= p->r0 && i < p->r0 + p->view.rows &&
                         j >= p->c0 && j < p->c0 + p->view.cols;
            if (!inside && mat_get(&p->parent, i, j) != PAD_SENTINEL) return 0;
        }
    }
    return 1;
}

static void padded_free(Padded *p) {
    mat_free(&p->view);
    mat_free(&p->parent);
}

/* Reference scalar functions used by table-driven tests. */
static float ref_add(float a, float b) { return a + b; }
static float ref_sub(float a, float b) { return a - b; }
static float ref_mul(float a, float b) { return a * b; }
static float ref_div(float a, float b) { return a / b; }

static int near_rel(float got, float want) {
    return fabsf(got - want) <= 1e-5f * (1.0f + fabsf(want));
}

/* r_ij == ref(a_ij, x) for all i,j */
static int cells_match(const Mat *r, const Mat *a, float x, float (*ref)(float, float)) {
    for (int i = 0; i < r->rows; i++)
        for (int j = 0; j < r->cols; j++)
            if (!near_rel(mat_get(r, i, j), ref(mat_get(a, i, j), x))) return 0;
    return 1;
}

/* r_ij == ref(a_ij, b_ij) for all i,j */
static int cells_match2(const Mat *r, const Mat *a, const Mat *b, float (*ref)(float, float)) {
    for (int i = 0; i < r->rows; i++)
        for (int j = 0; j < r->cols; j++)
            if (!near_rel(mat_get(r, i, j), ref(mat_get(a, i, j), mat_get(b, i, j)))) return 0;
    return 1;
}

/* ======================================================================
 * Lifecycle, views, copy, fill, print
 * ====================================================================== */

static void test_lifecycle(void) {
    Mat m;
    CHECK_RC(mat_create(&m, 3, 5), MAT_OK);
    CHECK(m.rows == 3 && m.cols == 5 && m.stride == 5 && m.owns == 1 && m.data != NULL);
    CHECK(((uintptr_t)m.data % 64) == 0);
    CHECK(all_equal(&m, 0.0f));
    mat_free(&m);
    CHECK(m.data == NULL && m.rows == 0 && m.cols == 0 && m.stride == 0 && m.owns == 0);
    mat_free(&m);       /* freeing twice is harmless */
    mat_free(NULL);

    /* Failed creates must leave *m alone. */
    Mat untouched;
    memset(&untouched, 0, sizeof untouched);
    untouched.rows = 123;
    CHECK_RC(mat_create(&untouched, 0, 5), MAT_ERR_ARG);
    CHECK_RC(mat_create(&untouched, 5, 0), MAT_ERR_ARG);
    CHECK_RC(mat_create(&untouched, -1, 5), MAT_ERR_ARG);
    CHECK_RC(mat_create(&untouched, 5, -1), MAT_ERR_ARG);
    CHECK_RC(mat_create(NULL, 5, 5), MAT_ERR_ARG);
    CHECK(untouched.rows == 123 && untouched.data == NULL);
#ifndef UNDER_ASAN   /* ASan aborts on absurd allocation sizes instead of returning NULL */
    CHECK_RC(mat_create(&untouched, INT_MAX, INT_MAX), MAT_ERR_ALLOC);
    CHECK(untouched.rows == 123 && untouched.data == NULL);
#endif

    Mat *h = mat_new(4, 4);
    CHECK(h != NULL && h->owns == 1 && all_equal(h, 0.0f));
    mat_delete(h);
    CHECK(mat_new(0, 3) == NULL);
    mat_delete(NULL);

    /* Sizes that are not a multiple of the 64-byte alignment. */
    int dims[][2] = {{1, 1}, {3, 7}, {5, 13}, {17, 1}};
    for (int k = 0; k < 4; k++) {
        Mat odd;
        CHECK_RC(mat_create(&odd, dims[k][0], dims[k][1]), MAT_OK);
        mat_fill(&odd, 1.5f);
        CHECK(all_equal(&odd, 1.5f));
        mat_free(&odd);
    }
}

static void test_views(void) {
    Mat p, v, vv;
    CHECK_RC(mat_create(&p, 5, 6), MAT_OK);
    fill_seq(&p, 1.0f);

    CHECK_RC(mat_view(&p, 1, 2, 3, 3, &v), MAT_OK);
    CHECK(v.rows == 3 && v.cols == 3 && v.stride == 6 && v.owns == 0);
    CHECK(v.data == &p.data[1 * 6 + 2]);
    CHECK(mat_get(&v, 0, 0) == mat_get(&p, 1, 2));
    CHECK(mat_get(&v, 2, 2) == mat_get(&p, 3, 4));

    mat_set(&v, 2, 2, 99.0f);                       /* writes go through to the parent */
    CHECK(mat_get(&p, 3, 4) == 99.0f);

    CHECK_RC(mat_view(&v, 1, 1, 2, 2, &vv), MAT_OK); /* a view of a view */
    CHECK(vv.stride == 6 && mat_get(&vv, 1, 1) == 99.0f);
    mat_free(&vv);
    mat_free(&v);
    CHECK(p.data != NULL && p.rows == 5);            /* freeing a view must not free the parent */
    CHECK(mat_get(&p, 3, 4) == 99.0f);

    CHECK_RC(mat_view(&p, 0, 0, 5, 6, &v), MAT_OK);  /* the whole matrix */
    CHECK(equal_values(&v, &p));
    mat_free(&v);
    CHECK_RC(mat_view(&p, 4, 5, 1, 1, &v), MAT_OK);  /* the last cell */
    CHECK(mat_get(&v, 0, 0) == mat_get(&p, 4, 5));
    mat_free(&v);

    CHECK_RC(mat_view(&p, 3, 0, 3, 1, &v), MAT_ERR_SHAPE);   /* runs off the bottom */
    CHECK_RC(mat_view(&p, 0, 4, 1, 3, &v), MAT_ERR_SHAPE);   /* runs off the right */
    CHECK_RC(mat_view(&p, -1, 0, 1, 1, &v), MAT_ERR_ARG);
    CHECK_RC(mat_view(&p, 0, -1, 1, 1, &v), MAT_ERR_ARG);
    CHECK_RC(mat_view(&p, 0, 0, 0, 1, &v), MAT_ERR_ARG);
    CHECK_RC(mat_view(&p, 0, 0, 1, 0, &v), MAT_ERR_ARG);
    CHECK_RC(mat_view(NULL, 0, 0, 1, 1, &v), MAT_ERR_ARG);
    CHECK_RC(mat_view(&p, 0, 0, 1, 1, NULL), MAT_ERR_ARG);
    mat_free(&p);
}

static void test_copy(void) {
    Mat *a = new_mat(3, 4), *b = new_mat(3, 4), *c = new_mat(3, 4);
    fill_urand(a, -1.0f, 1.0f);
    CHECK_RC(mat_copy(a, b), MAT_OK);
    CHECK(equal_values(a, b));

    Padded pd;
    padded_init(&pd, 3, 4);
    CHECK_RC(mat_copy(a, &pd.view), MAT_OK);         /* contiguous -> strided */
    CHECK(equal_values(a, &pd.view));
    CHECK(padded_intact(&pd));
    CHECK_RC(mat_copy(&pd.view, c), MAT_OK);         /* strided -> contiguous */
    CHECK(equal_values(a, c));
    padded_free(&pd);

    Mat *wrong = new_mat(4, 3);
    mat_fill(wrong, 7.0f);
    CHECK_RC(mat_copy(a, wrong), MAT_ERR_SHAPE);
    CHECK(all_equal(wrong, 7.0f));
    CHECK_RC(mat_copy(NULL, b), MAT_ERR_ARG);
    CHECK_RC(mat_copy(a, NULL), MAT_ERR_ARG);
    mat_delete(a); mat_delete(b); mat_delete(c); mat_delete(wrong);
}

static void test_fill_print(void) {
    Padded pd;
    padded_init(&pd, 2, 3);
    mat_fill(&pd.view, 2.5f);
    CHECK(all_equal(&pd.view, 2.5f));
    CHECK(padded_intact(&pd));
    padded_free(&pd);
    mat_fill(NULL, 1.0f);                            /* must not crash */

    Mat *m = new_mat(2, 2);
    const float vals[4] = {1, 2, 3, 4};
    load(m, vals);
    FILE *f = tmpfile();
    CHECK(f != NULL);
    if (f != NULL) {
        mat_print(m, f);
        rewind(f);
        char buf[128];
        memset(buf, 0, sizeof buf);
        size_t n = fread(buf, 1, sizeof buf - 1, f);
        CHECK(n > 0);
        CHECK(strcmp(buf, "1.000000 2.000000 \n3.000000 4.000000 \n") == 0);
        fclose(f);
    }
    mat_print(NULL, stdout);                         /* must not crash */
    mat_print(m, NULL);
    mat_delete(m);
}

/* ======================================================================
 * Scalar and elementwise operations
 * ====================================================================== */

typedef struct {
    const char *name;
    int (*fn)(const Mat *, float, Mat *);
    int (*fn_inplace)(Mat *, float);
    float (*ref)(float, float);
    float x;
} ScalarOp;

static void test_scalar_ops(void) {
    ScalarOp ops[] = {
        {"scal_add",      scal_add,      scal_add_,      ref_add,  10.0f},
        {"scal_subtract", scal_subtract, scal_subtract_, ref_sub,   3.5f},
        {"scal_multiply", scal_multiply, scal_multiply_, ref_mul,  -2.0f},
        {"scal_divide",   scal_divide,   scal_divide_,   ref_div,   4.0f},
    };
    for (int k = 0; k < 4; k++) {
        ScalarOp *op = &ops[k];
        snprintf(g_ctx, sizeof g_ctx, "%s", op->name);
        Mat *a = new_mat(2, 3), *r = new_mat(2, 3), *keep = new_mat(2, 3), *c = new_mat(2, 3);
        fill_urand(a, -3.0f, 3.0f);
        mat_copy(a, keep);

        CHECK_RC(op->fn(a, op->x, r), MAT_OK);
        CHECK(cells_match(r, a, op->x, op->ref));
        CHECK(equal_values(a, keep));                         /* input untouched */

        mat_copy(a, c);                                       /* result aliases input */
        CHECK_RC(op->fn(c, op->x, c), MAT_OK);
        CHECK(cells_match(c, keep, op->x, op->ref));

        mat_copy(a, c);                                       /* in-place variant */
        CHECK_RC(op->fn_inplace(c, op->x), MAT_OK);
        CHECK(cells_match(c, keep, op->x, op->ref));

        Padded pi, po;                                        /* strided in and out */
        padded_init(&pi, 2, 3);
        padded_init(&po, 2, 3);
        mat_copy(a, &pi.view);
        CHECK_RC(op->fn(&pi.view, op->x, &po.view), MAT_OK);
        CHECK(cells_match(&po.view, &pi.view, op->x, op->ref));
        CHECK(padded_intact(&po) && padded_intact(&pi));
        CHECK_RC(op->fn_inplace(&pi.view, op->x), MAT_OK);
        CHECK(cells_match(&pi.view, keep, op->x, op->ref));
        CHECK(padded_intact(&pi));
        padded_free(&pi); padded_free(&po);

        Mat *wrong = new_mat(3, 2);
        mat_fill(wrong, 7.0f);
        CHECK_RC(op->fn(a, op->x, wrong), MAT_ERR_SHAPE);
        CHECK(all_equal(wrong, 7.0f));
        CHECK_RC(op->fn(NULL, op->x, r), MAT_ERR_ARG);
        CHECK_RC(op->fn(a, op->x, NULL), MAT_ERR_ARG);
        CHECK_RC(op->fn_inplace(NULL, op->x), MAT_ERR_ARG);
        mat_delete(a); mat_delete(r); mat_delete(keep); mat_delete(c); mat_delete(wrong);
    }
    g_ctx[0] = '\0';

    /* Division by zero is rejected, and nothing is written. */
    Mat *a = new_mat(2, 2), *r = new_mat(2, 2);
    mat_fill(a, 1.0f);
    mat_fill(r, 7.0f);
    CHECK_RC(scal_divide(a, 0.0f, r), MAT_ERR_ARG);
    CHECK(all_equal(r, 7.0f));
    CHECK_RC(scal_divide_(a, 0.0f), MAT_ERR_ARG);
    CHECK(all_equal(a, 1.0f));
    mat_delete(a); mat_delete(r);
}

typedef struct {
    const char *name;
    int (*fn)(const Mat *, const Mat *, Mat *);
    float (*ref)(float, float);
} BinOp;

static void test_elementwise_ops(void) {
    BinOp ops[] = {
        {"mat_add",                  mat_add,                  ref_add},
        {"mat_subtract",             mat_subtract,             ref_sub},
        {"mat_elementwise_multiply", mat_elementwise_multiply, ref_mul},
        {"mat_elementwise_divide",   mat_elementwise_divide,   ref_div},
    };
    for (int k = 0; k < 4; k++) {
        BinOp *op = &ops[k];
        snprintf(g_ctx, sizeof g_ctx, "%s", op->name);
        Mat *a = new_mat(3, 4), *b = new_mat(3, 4), *r = new_mat(3, 4);
        Mat *a0 = new_mat(3, 4), *b0 = new_mat(3, 4), *c = new_mat(3, 4);
        fill_urand(a, -2.0f, 2.0f);
        fill_urand(b, 0.5f, 2.0f);               /* away from zero, so division is safe */
        mat_copy(a, a0); mat_copy(b, b0);

        CHECK_RC(op->fn(a, b, r), MAT_OK);
        CHECK(cells_match2(r, a0, b0, op->ref));
        CHECK(equal_values(a, a0) && equal_values(b, b0));

        mat_copy(a, c);                          /* result is the first input */
        CHECK_RC(op->fn(c, b, c), MAT_OK);
        CHECK(cells_match2(c, a0, b0, op->ref));

        mat_copy(b, c);                          /* result is the second input */
        CHECK_RC(op->fn(a, c, c), MAT_OK);
        CHECK(cells_match2(c, a0, b0, op->ref));

        Padded pa, pb, pr;                       /* everything strided */
        padded_init(&pa, 3, 4); padded_init(&pb, 3, 4); padded_init(&pr, 3, 4);
        mat_copy(a, &pa.view); mat_copy(b, &pb.view);
        CHECK_RC(op->fn(&pa.view, &pb.view, &pr.view), MAT_OK);
        CHECK(cells_match2(&pr.view, a0, b0, op->ref));
        CHECK(padded_intact(&pr) && padded_intact(&pa) && padded_intact(&pb));
        padded_free(&pa); padded_free(&pb); padded_free(&pr);

        Mat *wrong = new_mat(4, 3);
        mat_fill(r, 7.0f);
        CHECK_RC(op->fn(a, wrong, r), MAT_ERR_SHAPE);
        CHECK_RC(op->fn(wrong, b, r), MAT_ERR_SHAPE);
        CHECK_RC(op->fn(a, b, wrong), MAT_ERR_SHAPE);
        CHECK(all_equal(r, 7.0f));
        CHECK_RC(op->fn(NULL, b, r), MAT_ERR_ARG);
        CHECK_RC(op->fn(a, NULL, r), MAT_ERR_ARG);
        CHECK_RC(op->fn(a, b, NULL), MAT_ERR_ARG);
        mat_delete(a); mat_delete(b); mat_delete(r);
        mat_delete(a0); mat_delete(b0); mat_delete(c); mat_delete(wrong);
    }
    g_ctx[0] = '\0';
}

static void test_axpy(void) {
    /* mat_add_scalar_multiple(a, x, b, r)  ->  r = x*a + b */
    Mat *a = new_mat(3, 3), *b = new_mat(3, 3), *r = new_mat(3, 3), *a0 = new_mat(3, 3), *b0 = new_mat(3, 3);
    fill_urand(a, -2.0f, 2.0f);
    fill_urand(b, -2.0f, 2.0f);
    mat_copy(a, a0); mat_copy(b, b0);
    CHECK_RC(mat_add_scalar_multiple(a, 2.5f, b, r), MAT_OK);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            CHECK(near_rel(mat_get(r, i, j), 2.5f * mat_get(a0, i, j) + mat_get(b0, i, j)));

    /* The gradient-descent update  w = g * (-lr) + w,  in place. */
    CHECK_RC(mat_add_scalar_multiple(a, -0.1f, b, b), MAT_OK);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            CHECK(near_rel(mat_get(b, i, j), -0.1f * mat_get(a0, i, j) + mat_get(b0, i, j)));

    Mat *wrong = new_mat(2, 3);
    mat_fill(wrong, 7.0f);
    CHECK_RC(mat_add_scalar_multiple(a, 1.0f, wrong, r), MAT_ERR_SHAPE);
    CHECK_RC(mat_add_scalar_multiple(NULL, 1.0f, b, r), MAT_ERR_ARG);
    CHECK_RC(mat_add_scalar_multiple(a, 1.0f, b, NULL), MAT_ERR_ARG);
    mat_delete(a); mat_delete(b); mat_delete(r); mat_delete(a0); mat_delete(b0); mat_delete(wrong);
}

static float square_f(float x) { return x * x; }

static void test_map_and_math(void) {
    Mat *a = new_mat(2, 3), *r = new_mat(2, 3);
    const float vals[6] = {-2.0f, -0.5f, 0.0f, 1.0f, 3.0f, 4.0f};
    load(a, vals);

    CHECK_RC(mat_map(a, r, square_f), MAT_OK);
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 3; j++)
            CHECK(mat_get(r, i, j) == vals[i * 3 + j] * vals[i * 3 + j]);
    CHECK_RC(mat_map(r, r, square_f), MAT_OK);       /* in place */
    CHECK(mat_get(r, 0, 0) == 16.0f);
    CHECK_RC(mat_map(a, r, NULL), MAT_ERR_ARG);
    Mat *wrong = new_mat(3, 2);
    CHECK_RC(mat_map(a, wrong, square_f), MAT_ERR_SHAPE);
    mat_delete(wrong);

    /* sqrt: exact on perfect squares, in place, NaN for negatives */
    const float sq[6] = {0.0f, 1.0f, 4.0f, 9.0f, 16.0f, 2.25f};
    load(a, sq);
    CHECK_RC(mat_sqrt(a, r), MAT_OK);
    CHECK(mat_get(r, 0, 0) == 0.0f && mat_get(r, 0, 2) == 2.0f && mat_get(r, 1, 1) == 4.0f && mat_get(r, 1, 2) == 1.5f);
    CHECK_RC(mat_sqrt(a, a), MAT_OK);
    CHECK(equal_values(a, r));
    mat_set(a, 0, 0, -1.0f);
    CHECK_RC(mat_sqrt(a, r), MAT_OK);
    CHECK(isnan(mat_get(r, 0, 0)));

    /* exp / log */
    const float ev[6] = {0.0f, 1.0f, -1.0f, 5.0f, -5.0f, 0.5f};
    load(a, ev);
    CHECK_RC(mat_exp(a, r), MAT_OK);
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 3; j++)
            CHECK_NEAR(mat_get(r, i, j), exp((double)ev[i * 3 + j]), 1e-5 * exp((double)ev[i * 3 + j]) + 1e-7);
    Mat *back = new_mat(2, 3);
    CHECK_RC(mat_log(r, back), MAT_OK);              /* log(exp(x)) == x */
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 3; j++)
            CHECK_NEAR(mat_get(back, i, j), ev[i * 3 + j], 1e-5);
    mat_fill(a, 0.0f);
    CHECK_RC(mat_log(a, r), MAT_OK);
    CHECK(isinf(mat_get(r, 0, 0)) && mat_get(r, 0, 0) < 0.0f);

    Mat *w2 = new_mat(1, 1);
    CHECK_RC(mat_sqrt(a, w2), MAT_ERR_SHAPE);
    CHECK_RC(mat_exp(NULL, r), MAT_ERR_ARG);
    CHECK_RC(mat_log(a, NULL), MAT_ERR_ARG);
    mat_delete(a); mat_delete(r); mat_delete(back); mat_delete(w2);
}

/* ======================================================================
 * Matrix multiplication
 * ====================================================================== */

static void gemm_case(int ta, int tb, int M, int N, int K, float alpha, float beta) {
    int ar = ta ? K : M, ac = ta ? M : K;
    int br = tb ? N : K, bc = tb ? K : N;
    snprintf(g_ctx, sizeof g_ctx, "gemm ta=%d tb=%d M=%d N=%d K=%d alpha=%g beta=%g",
             ta, tb, M, N, K, (double)alpha, (double)beta);

    Padded pa, pb, pr;
    padded_init(&pa, ar, ac);
    padded_init(&pb, br, bc);
    padded_init(&pr, M, N);
    fill_urand(&pa.view, -1.0f, 1.0f);
    fill_urand(&pb.view, -1.0f, 1.0f);
    fill_urand(&pr.view, -1.0f, 1.0f);

    Mat a0, b0;
    mk(&a0, ar, ac);
    mk(&b0, br, bc);
    mat_copy(&pa.view, &a0);
    mat_copy(&pb.view, &b0);

    double *ref = (double *)malloc((size_t)M * (size_t)N * sizeof(double));
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            double s = 0.0;
            for (int p = 0; p < K; p++) {
                double av = ta ? mat_get(&a0, p, i) : mat_get(&a0, i, p);
                double bv = tb ? mat_get(&b0, j, p) : mat_get(&b0, p, j);
                s += av * bv;
            }
            ref[i * N + j] = (double)alpha * s + (beta == 0.0f ? 0.0 : (double)beta * mat_get(&pr.view, i, j));
        }
    }

    CHECK_RC(mat_gemm(&pa.view, ta, &pb.view, tb, &pr.view, alpha, beta), MAT_OK);

    double worst = 0.0;
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            double d = fabs(ref[i * N + j] - (double)mat_get(&pr.view, i, j));
            if (isnan(d)) worst = INFINITY;
            else if (d > worst) worst = d;
        }
    }
    CHECK(worst <= 1e-5 * (K + 4));
    CHECK(padded_intact(&pr) && padded_intact(&pa) && padded_intact(&pb));
    CHECK(equal_values(&pa.view, &a0) && equal_values(&pb.view, &b0));   /* inputs untouched */

    free(ref);
    mat_free(&a0); mat_free(&b0);
    padded_free(&pa); padded_free(&pb); padded_free(&pr);
}

static void test_gemm_random(void) {
    static const int sizes[][3] = {
        {1, 1, 1}, {1, 5, 3}, {5, 1, 3}, {3, 4, 1}, {3, 4, 5}, {7, 9, 17}, {16, 16, 16},
        {5, 3, 8}, {2, 11, 3}, {33, 17, 9}, {4, 4, 7}, {4, 4, 9}, {64, 64, 64}
    };
    static const float ab[][2] = {{1.0f, 0.0f}, {0.5f, 1.0f}, {2.0f, 0.25f}, {-1.0f, 0.0f}, {0.0f, 1.0f}};
    for (size_t s = 0; s < sizeof sizes / sizeof sizes[0]; s++)
        for (int ta = 0; ta < 2; ta++)
            for (int tb = 0; tb < 2; tb++)
                for (size_t c = 0; c < sizeof ab / sizeof ab[0]; c++)
                    gemm_case(ta, tb, sizes[s][0], sizes[s][1], sizes[s][2], ab[c][0], ab[c][1]);

    /* K = 1..20 walks through the 8-wide unrolled dot-product loop and its remainder. */
    for (int K = 1; K <= 20; K++)
        for (int ta = 0; ta < 2; ta++)
            for (int tb = 0; tb < 2; tb++)
                gemm_case(ta, tb, 3, 4, K, 1.0f, 0.0f);
    g_ctx[0] = '\0';
}

static void test_gemm_special(void) {
    const float av[4] = {1, 2, 3, 4}, bv[4] = {5, 6, 7, 8};
    Mat *A = new_mat(2, 2), *B = new_mat(2, 2), *R = new_mat(2, 2), *want = new_mat(2, 2);
    load(A, av);
    load(B, bv);

    const float ab[4] = {19, 22, 43, 50};
    load(want, ab);
    CHECK_RC(mat_multiply(A, B, R), MAT_OK);
    CHECK(equal_values(R, want));

    const float atb[4] = {26, 30, 38, 44};                    /* A^T B */
    load(want, atb);
    CHECK_RC(mat_multiply_transpose(A, B, R), MAT_OK);
    CHECK(equal_values(R, want));

    const float abt[4] = {17, 23, 39, 53};                    /* A B^T */
    load(want, abt);
    CHECK_RC(mat_multiply_by_transpose(A, B, R), MAT_OK);
    CHECK(equal_values(R, want));

    /* beta = 0 must ignore whatever is in result, even NaN. */
    mat_fill(R, NAN);
    CHECK_RC(mat_gemm(A, 0, B, 0, R, 1.0f, 0.0f), MAT_OK);
    load(want, ab);
    CHECK(equal_values(R, want));

    /* beta = 1 accumulates. */
    CHECK_RC(mat_gemm(A, 0, B, 0, R, 1.0f, 1.0f), MAT_OK);
    CHECK(R->data[0] == 38 && R->data[3] == 100);
    /* alpha = 0, beta = 1 leaves result alone. */
    CHECK_RC(mat_gemm(A, 0, B, 0, R, 0.0f, 1.0f), MAT_OK);
    CHECK(R->data[0] == 38 && R->data[3] == 100);

    /* mat_multiply_add: AB + C, with C separate and with C aliasing result. */
    Mat *C = new_mat(2, 2);
    mat_fill(C, 1.0f);
    const float abc[4] = {20, 23, 44, 51};
    load(want, abc);
    CHECK_RC(mat_multiply_add(A, B, C, R), MAT_OK);
    CHECK(equal_values(R, want));
    mat_fill(R, 1.0f);
    CHECK_RC(mat_multiply_add(A, B, R, R), MAT_OK);
    CHECK(equal_values(R, want));

    /* Aliasing result with an input is rejected and nothing is written. */
    CHECK_RC(mat_multiply(A, B, A), MAT_ERR_ARG);
    CHECK_RC(mat_multiply(A, B, B), MAT_ERR_ARG);
    CHECK_RC(mat_multiply(A, A, A), MAT_ERR_ARG);
    load(want, av);
    CHECK(equal_values(A, want));

    /* Overlapping views of one parent are caught too. */
    Mat P, a, r;
    mk(&P, 4, 4);
    fill_urand(&P, -1.0f, 1.0f);
    CHECK_RC(mat_view(&P, 0, 0, 2, 2, &a), MAT_OK);
    CHECK_RC(mat_view(&P, 1, 1, 2, 2, &r), MAT_OK);
    CHECK_RC(mat_multiply(&a, B, &r), MAT_ERR_ARG);
    CHECK_RC(mat_multiply_add(B, B, &a, &r), MAT_ERR_ARG);    /* c partially overlaps result */
    mat_free(&a); mat_free(&r); mat_free(&P);

    /* Shape errors: every transpose combination, result untouched. */
    Mat *x = new_mat(2, 3), *y = new_mat(4, 5), *out = new_mat(2, 5);
    mat_fill(out, 7.0f);
    for (int ta = 0; ta < 2; ta++)
        for (int tb = 0; tb < 2; tb++)
            CHECK_RC(mat_gemm(x, ta, y, tb, out, 1.0f, 0.0f), MAT_ERR_SHAPE);
    CHECK_RC(mat_multiply(x, y, out), MAT_ERR_SHAPE);
    CHECK_RC(mat_multiply_transpose(x, y, out), MAT_ERR_SHAPE);
    CHECK_RC(mat_multiply_by_transpose(x, y, out), MAT_ERR_SHAPE);
    CHECK_RC(mat_multiply_add(x, y, out, out), MAT_ERR_SHAPE);
    Mat *z = new_mat(3, 5), *badres = new_mat(2, 4);       /* inner dims fine, result wrong */
    CHECK_RC(mat_multiply(x, z, badres), MAT_ERR_SHAPE);
    CHECK(all_equal(out, 7.0f));

    Mat *freed = new_mat(2, 2);
    mat_free(freed);
    CHECK_RC(mat_multiply(NULL, B, R), MAT_ERR_ARG);
    CHECK_RC(mat_multiply(A, NULL, R), MAT_ERR_ARG);
    CHECK_RC(mat_multiply(A, B, NULL), MAT_ERR_ARG);
    CHECK_RC(mat_multiply(freed, B, R), MAT_ERR_ARG);
    CHECK_RC(mat_multiply_add(A, B, NULL, R), MAT_ERR_ARG);

    mat_delete(A); mat_delete(B); mat_delete(R); mat_delete(want); mat_delete(C);
    mat_delete(x); mat_delete(y); mat_delete(out); mat_delete(z); mat_delete(badres); mat_delete(freed);
}

/* ======================================================================
 * Transpose and broadcasting
 * ====================================================================== */

static void test_transpose(void) {
    Mat *m = new_mat(2, 3), *t = new_mat(3, 2);
    const float v[6] = {1, 2, 3, 4, 5, 6};
    load(m, v);
    CHECK_RC(transpose(m, t), MAT_OK);
    CHECK(mat_get(t, 0, 0) == 1 && mat_get(t, 1, 0) == 2 && mat_get(t, 2, 0) == 3);
    CHECK(mat_get(t, 0, 1) == 4 && mat_get(t, 1, 1) == 5 && mat_get(t, 2, 1) == 6);

    Mat *r = new_mat(7, 5), *rt = new_mat(5, 7), *rtt = new_mat(7, 5);   /* transposing twice is the identity */
    fill_urand(r, -1.0f, 1.0f);
    CHECK_RC(transpose(r, rt), MAT_OK);
    CHECK_RC(transpose(rt, rtt), MAT_OK);
    CHECK(equal_values(r, rtt));

    Padded pi, po;                                    /* strided in and out */
    padded_init(&pi, 7, 5);
    padded_init(&po, 5, 7);
    mat_copy(r, &pi.view);
    CHECK_RC(transpose(&pi.view, &po.view), MAT_OK);
    CHECK(equal_values(&po.view, rt));
    CHECK(padded_intact(&po) && padded_intact(&pi));
    padded_free(&pi); padded_free(&po);

    Mat *sq = new_mat(3, 3);                          /* in-place transpose would corrupt data */
    fill_seq(sq, 1.0f);
    CHECK_RC(transpose(sq, sq), MAT_ERR_ARG);
    CHECK(mat_get(sq, 0, 1) == 2.0f && mat_get(sq, 1, 0) == 4.0f);
    Mat P, a, b;
    mk(&P, 4, 4);
    CHECK_RC(mat_view(&P, 0, 0, 2, 3, &a), MAT_OK);
    CHECK_RC(mat_view(&P, 1, 1, 3, 2, &b), MAT_OK);
    CHECK_RC(transpose(&a, &b), MAT_ERR_ARG);         /* overlapping views */
    mat_free(&a); mat_free(&b); mat_free(&P);

    Mat *same = new_mat(2, 3);                        /* result needs the swapped shape */
    mat_fill(same, 7.0f);
    CHECK_RC(transpose(m, same), MAT_ERR_SHAPE);
    CHECK(all_equal(same, 7.0f));
    CHECK_RC(transpose(NULL, t), MAT_ERR_ARG);
    CHECK_RC(transpose(m, NULL), MAT_ERR_ARG);
    mat_delete(m); mat_delete(t); mat_delete(r); mat_delete(rt); mat_delete(rtt); mat_delete(sq); mat_delete(same);
}

static void test_broadcast(void) {
    Mat *m = new_mat(3, 4), *bias = new_mat(1, 4), *r = new_mat(3, 4);
    fill_seq(m, 1.0f);
    const float bv[4] = {10, 20, 30, 40};
    load(bias, bv);
    CHECK_RC(add_vector_and_matrix(bias, m, r), MAT_OK);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 4; j++)
            CHECK(mat_get(r, i, j) == mat_get(m, i, j) + bv[j]);

    CHECK_RC(add_vector_and_matrix(bias, m, m), MAT_OK);      /* in place */
    CHECK(equal_values(m, r));

    Padded pb, pm, pr;                                        /* strided vector, matrix and result */
    padded_init(&pb, 1, 4); padded_init(&pm, 3, 4); padded_init(&pr, 3, 4);
    mat_copy(bias, &pb.view);
    fill_seq(&pm.view, 1.0f);
    CHECK_RC(add_vector_and_matrix(&pb.view, &pm.view, &pr.view), MAT_OK);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 4; j++)
            CHECK(mat_get(&pr.view, i, j) == mat_get(&pm.view, i, j) + bv[j]);
    CHECK(padded_intact(&pr) && padded_intact(&pm) && padded_intact(&pb));
    padded_free(&pb); padded_free(&pm); padded_free(&pr);

    Mat *col = new_mat(3, 1), *two = new_mat(2, 4), *short_v = new_mat(1, 3), *badres = new_mat(3, 5);
    mat_fill(r, 7.0f);
    CHECK_RC(add_vector_and_matrix(col, m, r), MAT_ERR_SHAPE);      /* column vector is not supported */
    CHECK_RC(add_vector_and_matrix(two, m, r), MAT_ERR_SHAPE);      /* must be exactly one row */
    CHECK_RC(add_vector_and_matrix(short_v, m, r), MAT_ERR_SHAPE);  /* wrong length */
    CHECK_RC(add_vector_and_matrix(bias, m, badres), MAT_ERR_SHAPE);
    CHECK(all_equal(r, 7.0f));
    CHECK_RC(add_vector_and_matrix(NULL, m, r), MAT_ERR_ARG);
    CHECK_RC(add_vector_and_matrix(bias, NULL, r), MAT_ERR_ARG);
    CHECK_RC(add_vector_and_matrix(bias, m, NULL), MAT_ERR_ARG);
    mat_delete(m); mat_delete(bias); mat_delete(r);
    mat_delete(col); mat_delete(two); mat_delete(short_v); mat_delete(badres);
}

/* ======================================================================
 * Activations, derivatives, softmax
 * ====================================================================== */

static double ref_sigmoid(double x) { return 1.0 / (1.0 + exp(-x)); }

static void test_activations(void) {
    Mat *x = new_mat(8, 9), *r = new_mat(8, 9);
    fill_urand(x, -6.0f, 6.0f);

    CHECK_RC(mat_sigmoid(x, r), MAT_OK);
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 9; j++)
            CHECK_NEAR(mat_get(r, i, j), ref_sigmoid(mat_get(x, i, j)), 1e-6);
    CHECK_RC(mat_tanh(x, r), MAT_OK);
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 9; j++)
            CHECK_NEAR(mat_get(r, i, j), tanh((double)mat_get(x, i, j)), 1e-6);
    CHECK_RC(mat_relu(x, r), MAT_OK);
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 9; j++)
            CHECK(mat_get(r, i, j) == (mat_get(x, i, j) > 0.0f ? mat_get(x, i, j) : 0.0f));

    /* Derivatives against central finite differences of the true functions. */
    const double h = 1e-3;
    CHECK_RC(mat_d_sigmoid(x, r), MAT_OK);
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 9; j++) {
            double xv = mat_get(x, i, j);
            CHECK_NEAR(mat_get(r, i, j), (ref_sigmoid(xv + h) - ref_sigmoid(xv - h)) / (2 * h), 1e-5);
        }
    CHECK_RC(mat_d_tanh(x, r), MAT_OK);
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 9; j++) {
            double xv = mat_get(x, i, j);
            CHECK_NEAR(mat_get(r, i, j), (tanh(xv + h) - tanh(xv - h)) / (2 * h), 1e-5);
        }
    CHECK_RC(mat_d_relu(x, r), MAT_OK);
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 9; j++)
            CHECK(mat_get(r, i, j) == (mat_get(x, i, j) > 0.0f ? 1.0f : 0.0f));

    /* Known values and the kink of ReLU. */
    Mat *k = new_mat(1, 3), *kr = new_mat(1, 3);
    const float kv[3] = {0.0f, 2.0f, -1.0f};
    load(k, kv);
    mat_d_sigmoid(k, kr); CHECK_NEAR(mat_get(kr, 0, 0), 0.25, 1e-7);
    mat_d_tanh(k, kr);    CHECK_NEAR(mat_get(kr, 0, 0), 1.0, 1e-7);
    mat_d_relu(k, kr);    CHECK(mat_get(kr, 0, 0) == 0.0f && mat_get(kr, 0, 1) == 1.0f && mat_get(kr, 0, 2) == 0.0f);
    mat_sigmoid(k, kr);   CHECK_NEAR(mat_get(kr, 0, 0), 0.5, 1e-7);
    mat_relu(k, kr);      CHECK(mat_get(kr, 0, 0) == 0.0f && mat_get(kr, 0, 1) == 2.0f && mat_get(kr, 0, 2) == 0.0f);

    /* Extremes stay finite and saturate cleanly. */
    Mat *e = new_mat(1, 7), *er = new_mat(1, 7);
    const float ev[7] = {-1000.0f, -100.0f, -20.0f, 0.0f, 20.0f, 100.0f, 1000.0f};
    load(e, ev);
    CHECK_RC(mat_sigmoid(e, er), MAT_OK);
    CHECK(all_finite(er));
    for (int j = 0; j < 6; j++) CHECK(mat_get(er, 0, j) <= mat_get(er, 0, j + 1));   /* monotone */
    CHECK(mat_get(er, 0, 0) == 0.0f && mat_get(er, 0, 6) == 1.0f);
    CHECK_RC(mat_tanh(e, er), MAT_OK);
    CHECK(mat_get(er, 0, 0) == -1.0f && mat_get(er, 0, 6) == 1.0f);
    CHECK_RC(mat_d_sigmoid(e, er), MAT_OK);
    CHECK(all_finite(er) && mat_get(er, 0, 0) == 0.0f && mat_get(er, 0, 6) == 0.0f);
    CHECK_RC(mat_d_tanh(e, er), MAT_OK);
    CHECK(all_finite(er) && mat_get(er, 0, 6) == 0.0f);

    /* In place, strided, and error handling. */
    Mat *c = new_mat(8, 9);
    mat_copy(x, c);
    CHECK_RC(mat_sigmoid(c, c), MAT_OK);
    mat_sigmoid(x, r);
    CHECK(equal_values(c, r));
    Padded pi, po;
    padded_init(&pi, 8, 9); padded_init(&po, 8, 9);
    mat_copy(x, &pi.view);
    CHECK_RC(mat_tanh(&pi.view, &po.view), MAT_OK);
    mat_tanh(x, r);
    CHECK(equal_values(&po.view, r));
    CHECK(padded_intact(&po) && padded_intact(&pi));
    padded_free(&pi); padded_free(&po);

    mat_delete(x); mat_delete(r); mat_delete(k); mat_delete(kr); mat_delete(e); mat_delete(er); mat_delete(c);
}

typedef int (*UnaryFn)(const Mat *, Mat *);

static void ref_softmax(const Mat *m, int axis, double *out) {
    int R = m->rows, C = m->cols;
    if (axis == 1) {
        for (int i = 0; i < R; i++) {
            double mx = -INFINITY, s = 0.0;
            for (int j = 0; j < C; j++) if (mat_get(m, i, j) > mx) mx = mat_get(m, i, j);
            for (int j = 0; j < C; j++) { out[i * C + j] = exp((double)mat_get(m, i, j) - mx); s += out[i * C + j]; }
            for (int j = 0; j < C; j++) out[i * C + j] /= s;
        }
    } else {
        for (int j = 0; j < C; j++) {
            double mx = -INFINITY, s = 0.0;
            for (int i = 0; i < R; i++) if (mat_get(m, i, j) > mx) mx = mat_get(m, i, j);
            for (int i = 0; i < R; i++) { out[i * C + j] = exp((double)mat_get(m, i, j) - mx); s += out[i * C + j]; }
            for (int i = 0; i < R; i++) out[i * C + j] /= s;
        }
    }
}

static void test_softmax(void) {
    Mat *m = new_mat(5, 7), *r = new_mat(5, 7);
    double *ref = (double *)malloc(5 * 7 * sizeof(double));
    fill_urand(m, -5.0f, 5.0f);

    for (int axis = 0; axis < 2; axis++) {
        snprintf(g_ctx, sizeof g_ctx, "axis %d", axis);
        CHECK_RC(mat_softmax(m, r, axis), MAT_OK);
        ref_softmax(m, axis, ref);
        for (int i = 0; i < 5; i++)
            for (int j = 0; j < 7; j++)
                CHECK_NEAR(mat_get(r, i, j), ref[i * 7 + j], 1e-6);
        if (axis == 1) {
            for (int i = 0; i < 5; i++) {
                double s = 0; for (int j = 0; j < 7; j++) s += mat_get(r, i, j);
                CHECK_NEAR(s, 1.0, 1e-5);
            }
        } else {
            for (int j = 0; j < 7; j++) {
                double s = 0; for (int i = 0; i < 5; i++) s += mat_get(r, i, j);
                CHECK_NEAR(s, 1.0, 1e-5);
            }
        }
        CHECK(all_finite(r));

        /* Huge logits must not overflow. */
        Mat *big = new_mat(5, 7), *bigr = new_mat(5, 7);
        fill_urand(big, -1000.0f, 1000.0f);
        CHECK_RC(mat_softmax(big, bigr, axis), MAT_OK);
        CHECK(all_finite(bigr));
        double s = 0;
        if (axis == 1) for (int j = 0; j < 7; j++) s += mat_get(bigr, 2, j);
        else           for (int i = 0; i < 5; i++) s += mat_get(bigr, i, 3);
        CHECK_NEAR(s, 1.0, 1e-5);

        /* Adding a constant changes nothing. */
        Mat *shifted = new_mat(5, 7), *shr = new_mat(5, 7);
        scal_add(m, 37.0f, shifted);
        mat_softmax(shifted, shr, axis);
        for (int i = 0; i < 5; i++)
            for (int j = 0; j < 7; j++)
                CHECK_NEAR(mat_get(shr, i, j), mat_get(r, i, j), 2e-5);
        mat_delete(big); mat_delete(bigr); mat_delete(shifted); mat_delete(shr);
    }
    g_ctx[0] = '\0';

    /* The extreme row from the textbook: exactly one-hot. */
    Mat *e = new_mat(1, 3), *er = new_mat(1, 3);
    const float ev[3] = {1000.0f, 0.0f, -1000.0f};
    load(e, ev);
    CHECK_RC(mat_softmax(e, er, 1), MAT_OK);
    CHECK(mat_get(er, 0, 0) == 1.0f && mat_get(er, 0, 1) == 0.0f && mat_get(er, 0, 2) == 0.0f);

    /* Equal inputs give a uniform distribution. */
    Mat *u = new_mat(2, 4), *ur = new_mat(2, 4);
    mat_fill(u, 3.0f);
    CHECK_RC(mat_softmax(u, ur, 1), MAT_OK);
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 4; j++)
            CHECK_NEAR(mat_get(ur, i, j), 0.25, 1e-7);

    /* axis 0 on M equals axis 1 on M^T, transposed back. */
    Mat *t = new_mat(7, 5), *tr = new_mat(7, 5), *trt = new_mat(5, 7);
    transpose(m, t);
    mat_softmax(t, tr, 1);
    transpose(tr, trt);
    mat_softmax(m, r, 0);
    CHECK(equal_values(trt, r));

    /* A single row / column. */
    Mat *one = new_mat(1, 1), *oner = new_mat(1, 1);
    one->data[0] = 5.0f;
    CHECK_RC(mat_softmax(one, oner, 0), MAT_OK); CHECK(oner->data[0] == 1.0f);
    CHECK_RC(mat_softmax(one, oner, 1), MAT_OK); CHECK(oner->data[0] == 1.0f);
    Mat *row = new_mat(1, 5), *rowr = new_mat(1, 5);
    fill_urand(row, -2.0f, 2.0f);
    CHECK_RC(mat_softmax(row, rowr, 0), MAT_OK);              /* every column has one entry */
    CHECK(all_equal(rowr, 1.0f));

    /* In place, and strided. */
    Mat *c = new_mat(5, 7);
    mat_copy(m, c);
    CHECK_RC(mat_softmax(c, c, 1), MAT_OK);
    mat_softmax(m, r, 1);
    CHECK(equal_values(c, r));
    Padded pi, po;
    padded_init(&pi, 5, 7); padded_init(&po, 5, 7);
    mat_copy(m, &pi.view);
    CHECK_RC(mat_softmax(&pi.view, &po.view, 1), MAT_OK);
    CHECK(equal_values(&po.view, r));
    CHECK(padded_intact(&po) && padded_intact(&pi));
    padded_free(&pi); padded_free(&po);

    /* Errors. */
    mat_fill(r, 7.0f);
    CHECK_RC(mat_softmax(m, r, 2), MAT_ERR_ARG);
    CHECK_RC(mat_softmax(m, r, -1), MAT_ERR_ARG);
    Mat *wrong = new_mat(7, 5);
    CHECK_RC(mat_softmax(m, wrong, 1), MAT_ERR_SHAPE);
    CHECK_RC(mat_softmax(NULL, r, 1), MAT_ERR_ARG);
    CHECK_RC(mat_softmax(m, NULL, 1), MAT_ERR_ARG);
    CHECK(all_equal(r, 7.0f));

    free(ref);
    mat_delete(m); mat_delete(r); mat_delete(e); mat_delete(er); mat_delete(u); mat_delete(ur);
    mat_delete(t); mat_delete(tr); mat_delete(trt); mat_delete(one); mat_delete(oner);
    mat_delete(row); mat_delete(rowr); mat_delete(c); mat_delete(wrong);
}

/* ======================================================================
 * Reductions
 * ====================================================================== */

typedef int (*ReduceFn)(const Mat *, Mat *, int);

static void test_reductions_known(void) {
    Mat *m = new_mat(2, 3);
    const float v[6] = {1, 2, 3, 4, 5, 6};
    load(m, v);
    Mat *c = new_mat(1, 3), *rw = new_mat(2, 1), *one = new_mat(1, 1);

    CHECK_RC(sum_reduce(m, c, 0), MAT_OK);
    CHECK(mat_get(c, 0, 0) == 5 && mat_get(c, 0, 1) == 7 && mat_get(c, 0, 2) == 9);
    CHECK_RC(sum_reduce(m, rw, 1), MAT_OK);
    CHECK(mat_get(rw, 0, 0) == 6 && mat_get(rw, 1, 0) == 15);
    CHECK_RC(sum_reduce(m, one, -1), MAT_OK);
    CHECK(mat_get(one, 0, 0) == 21);

    CHECK_RC(mean_reduce(m, c, 0), MAT_OK);
    CHECK(mat_get(c, 0, 0) == 2.5f && mat_get(c, 0, 1) == 3.5f && mat_get(c, 0, 2) == 4.5f);
    CHECK_RC(mean_reduce(m, rw, 1), MAT_OK);
    CHECK(mat_get(rw, 0, 0) == 2.0f && mat_get(rw, 1, 0) == 5.0f);
    CHECK_RC(mean_reduce(m, one, -1), MAT_OK);
    CHECK_NEAR(mat_get(one, 0, 0), 3.5, 1e-6);

    CHECK_RC(max_reduce(m, c, 0), MAT_OK);
    CHECK(mat_get(c, 0, 0) == 4 && mat_get(c, 0, 1) == 5 && mat_get(c, 0, 2) == 6);
    CHECK_RC(max_reduce(m, rw, 1), MAT_OK);
    CHECK(mat_get(rw, 0, 0) == 3 && mat_get(rw, 1, 0) == 6);
    CHECK_RC(max_reduce(m, one, -1), MAT_OK);
    CHECK(mat_get(one, 0, 0) == 6);

    CHECK_RC(argmax_reduce(m, c, 0), MAT_OK);
    CHECK(mat_get(c, 0, 0) == 1 && mat_get(c, 0, 1) == 1 && mat_get(c, 0, 2) == 1);
    CHECK_RC(argmax_reduce(m, rw, 1), MAT_OK);
    CHECK(mat_get(rw, 0, 0) == 2 && mat_get(rw, 1, 0) == 2);
    CHECK_RC(argmax_reduce(m, one, -1), MAT_OK);
    CHECK(mat_get(one, 0, 0) == 5);                           /* flat index i * cols + j */

    /* All-negative input: max must not start from an implicit zero. */
    const float neg[6] = {-5, -2, -9, -1, -8, -3};
    load(m, neg);
    max_reduce(m, c, 0);   CHECK(mat_get(c, 0, 0) == -1 && mat_get(c, 0, 1) == -2 && mat_get(c, 0, 2) == -3);
    max_reduce(m, rw, 1);  CHECK(mat_get(rw, 0, 0) == -2 && mat_get(rw, 1, 0) == -1);
    max_reduce(m, one, -1); CHECK(mat_get(one, 0, 0) == -1);
    argmax_reduce(m, c, 0);   CHECK(mat_get(c, 0, 0) == 1 && mat_get(c, 0, 1) == 0 && mat_get(c, 0, 2) == 1);
    argmax_reduce(m, rw, 1);  CHECK(mat_get(rw, 0, 0) == 1 && mat_get(rw, 1, 0) == 0);
    argmax_reduce(m, one, -1); CHECK(mat_get(one, 0, 0) == 3);

    /* Ties go to the first occurrence. */
    const float ties[6] = {2, 2, 1, 2, 0, 1};
    load(m, ties);
    argmax_reduce(m, rw, 1);  CHECK(mat_get(rw, 0, 0) == 0 && mat_get(rw, 1, 0) == 0);
    argmax_reduce(m, c, 0);   CHECK(mat_get(c, 0, 0) == 0 && mat_get(c, 0, 1) == 0 && mat_get(c, 0, 2) == 0);
    argmax_reduce(m, one, -1); CHECK(mat_get(one, 0, 0) == 0);

    /* A 1x1 matrix. */
    Mat *s = new_mat(1, 1), *sr = new_mat(1, 1);
    s->data[0] = 4.0f;
    CHECK_RC(sum_reduce(s, sr, 0), MAT_OK);  CHECK(sr->data[0] == 4.0f);
    CHECK_RC(mean_reduce(s, sr, 1), MAT_OK); CHECK(sr->data[0] == 4.0f);
    CHECK_RC(argmax_reduce(s, sr, -1), MAT_OK); CHECK(sr->data[0] == 0.0f);

    mat_delete(m); mat_delete(c); mat_delete(rw); mat_delete(one); mat_delete(s); mat_delete(sr);
}

static void test_reductions_random(void) {
    const int R = 6, C = 5;
    Padded pm;
    padded_init(&pm, R, C);
    fill_urand(&pm.view, -3.0f, 3.0f);
    Mat *m = &pm.view;

    Mat *c = new_mat(1, C), *rw = new_mat(R, 1), *one = new_mat(1, 1);
    CHECK_RC(sum_reduce(m, c, 0), MAT_OK);
    CHECK_RC(mean_reduce(m, rw, 1), MAT_OK);
    for (int j = 0; j < C; j++) {
        double s = 0; for (int i = 0; i < R; i++) s += mat_get(m, i, j);
        CHECK_NEAR(mat_get(c, 0, j), s, 1e-5);
    }
    for (int i = 0; i < R; i++) {
        double s = 0; for (int j = 0; j < C; j++) s += mat_get(m, i, j);
        CHECK_NEAR(mat_get(rw, i, 0), s / C, 1e-6);
    }
    CHECK_RC(max_reduce(m, c, 0), MAT_OK);
    for (int j = 0; j < C; j++) {
        float best = mat_get(m, 0, j);
        for (int i = 1; i < R; i++) if (mat_get(m, i, j) > best) best = mat_get(m, i, j);
        CHECK(mat_get(c, 0, j) == best);
    }
    CHECK_RC(argmax_reduce(m, rw, 1), MAT_OK);
    for (int i = 0; i < R; i++) {
        int best = 0;
        for (int j = 1; j < C; j++) if (mat_get(m, i, j) > mat_get(m, i, best)) best = j;
        CHECK(mat_get(rw, i, 0) == (float)best);
    }
    CHECK_RC(sum_reduce(m, one, -1), MAT_OK);
    double total = 0;
    for (int i = 0; i < R; i++) for (int j = 0; j < C; j++) total += mat_get(m, i, j);
    CHECK_NEAR(mat_get(one, 0, 0), total, 1e-4);
    CHECK(padded_intact(&pm));
    padded_free(&pm);
    mat_delete(c); mat_delete(rw); mat_delete(one);
}

static void test_reductions_errors(void) {
    ReduceFn fns[] = {sum_reduce, mean_reduce, max_reduce, argmax_reduce};
    const char *names[] = {"sum_reduce", "mean_reduce", "max_reduce", "argmax_reduce"};
    Mat *m = new_mat(2, 3);
    fill_seq(m, 1.0f);
    Mat *c = new_mat(1, 3), *rw = new_mat(2, 1), *one = new_mat(1, 1), *big = new_mat(2, 2);
    Mat *freed = new_mat(1, 3);
    mat_free(freed);
    for (int k = 0; k < 4; k++) {
        ReduceFn f = fns[k];
        snprintf(g_ctx, sizeof g_ctx, "%s", names[k]);
        mat_fill(c, 9.0f);
        CHECK_RC(f(m, c, 2), MAT_ERR_ARG);                    /* only 0, 1 and -1 exist */
        CHECK_RC(f(m, c, -2), MAT_ERR_ARG);
        CHECK_RC(f(m, rw, 0), MAT_ERR_SHAPE);                 /* axis 0 wants 1 x cols */
        CHECK_RC(f(m, c, 1), MAT_ERR_SHAPE);                  /* axis 1 wants rows x 1 */
        CHECK_RC(f(m, c, -1), MAT_ERR_SHAPE);                 /* axis -1 wants 1 x 1 */
        CHECK_RC(f(m, big, -1), MAT_ERR_SHAPE);
        CHECK_RC(f(NULL, c, 0), MAT_ERR_ARG);
        CHECK_RC(f(m, NULL, 0), MAT_ERR_ARG);
        CHECK_RC(f(freed, c, 0), MAT_ERR_ARG);
        CHECK_RC(f(m, freed, 0), MAT_ERR_ARG);
        CHECK(all_equal(c, 9.0f));                            /* failed calls wrote nothing */

        Mat row0;                                             /* result overlapping the input */
        CHECK_RC(mat_view(m, 0, 0, 1, 3, &row0), MAT_OK);
        CHECK_RC(f(m, &row0, 0), MAT_ERR_ARG);
        mat_free(&row0);
        CHECK_RC(f(m, one, -1), MAT_OK);                      /* and the good case still works */
    }
    g_ctx[0] = '\0';
    mat_delete(m); mat_delete(c); mat_delete(rw); mat_delete(one); mat_delete(big); mat_delete(freed);
}

/* ======================================================================
 * Random initialization
 * ====================================================================== */

static void stats(const Mat *m, double *mean, double *sd, double *maxabs) {
    double s = 0, s2 = 0, mx = 0;
    double n = (double)m->rows * (double)m->cols;
    for (int i = 0; i < m->rows; i++)
        for (int j = 0; j < m->cols; j++) {
            double v = mat_get(m, i, j);
            s += v; s2 += v * v;
            if (fabs(v) > mx) mx = fabs(v);
        }
    *mean = s / n;
    *sd = sqrt(s2 / n - (s / n) * (s / n));
    *maxabs = mx;
}

static void test_rng(void) {
    /* Seeding makes runs reproducible. */
    Mat *a = new_mat(10, 10), *b = new_mat(10, 10), *c = new_mat(10, 10);
    mat_seed(42); CHECK_RC(xavier(a, 0, 10, 10), MAT_OK);
    mat_seed(42); CHECK_RC(xavier(b, 0, 10, 10), MAT_OK);
    mat_seed(43); CHECK_RC(xavier(c, 0, 10, 10), MAT_OK);
    CHECK(equal_values(a, b));
    CHECK(!equal_values(a, c));
    mat_seed(42); CHECK_RC(he(a, 1, 10), MAT_OK);
    mat_seed(42); CHECK_RC(he(b, 1, 10), MAT_OK);
    CHECK(equal_values(a, b));

    /* Two initializations in a row (no reseed) must differ. */
    mat_seed(5);
    xavier(a, 0, 10, 10);
    xavier(b, 0, 10, 10);
    CHECK(!equal_values(a, b));
    mat_seed(0);                                              /* 0 means "seed from the clock" */
    CHECK_RC(xavier(a, 1, 10, 10), MAT_OK);

    /* Statistics of the four initializers. */
    const int N = 300;
    Mat *big = new_mat(N, N);
    double mean, sd, mx;
    mat_seed(2024);

    CHECK_RC(xavier(big, 0, 100, 300), MAT_OK);               /* normal, std = sqrt(2 / (in + out)) */
    stats(big, &mean, &sd, &mx);
    double want_sd = sqrt(2.0 / 400.0);
    CHECK_NEAR(mean, 0.0, 0.05 * want_sd);
    CHECK_NEAR(sd, want_sd, 0.03 * want_sd);
    int tails = 0;                                            /* about 0.27% of a normal lies beyond 3 sigma */
    for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) if (fabs(mat_get(big, i, j)) > 3.0 * want_sd) tails++;
    CHECK(tails > 0.001 * N * N && tails < 0.005 * N * N);

    CHECK_RC(xavier(big, 1, 100, 300), MAT_OK);               /* uniform on +-sqrt(6 / (in + out)) */
    stats(big, &mean, &sd, &mx);
    double lim = sqrt(6.0 / 400.0);
    CHECK(mx <= lim * (1.0 + 1e-6) && mx > 0.99 * lim);
    CHECK_NEAR(mean, 0.0, 0.02 * lim);
    CHECK_NEAR(sd, lim / sqrt(3.0), 0.03 * lim / sqrt(3.0));

    CHECK_RC(he(big, 0, 200), MAT_OK);                        /* normal, std = sqrt(2 / in) */
    stats(big, &mean, &sd, &mx);
    want_sd = sqrt(2.0 / 200.0);
    CHECK_NEAR(mean, 0.0, 0.05 * want_sd);
    CHECK_NEAR(sd, want_sd, 0.03 * want_sd);

    CHECK_RC(he(big, 1, 200), MAT_OK);                        /* uniform on +-sqrt(6 / in) */
    stats(big, &mean, &sd, &mx);
    lim = sqrt(6.0 / 200.0);
    CHECK(mx <= lim * (1.0 + 1e-6) && mx > 0.99 * lim);
    CHECK_NEAR(sd, lim / sqrt(3.0), 0.03 * lim / sqrt(3.0));

    /* A million normal samples: all finite, none absurdly far out (Box-Muller never sees log(0)). */
    Mat *huge = new_mat(1000, 1000);
    CHECK_RC(he(huge, 0, 1), MAT_OK);                         /* std = sqrt(2) */
    stats(huge, &mean, &sd, &mx);
    CHECK(all_finite(huge));
    CHECK(mx < 7.0 * sqrt(2.0));

    /* Only the view is filled. */
    Padded pd;
    padded_init(&pd, 4, 6);
    CHECK_RC(xavier(&pd.view, 0, 4, 6), MAT_OK);
    CHECK(padded_intact(&pd));
    int nonzero = 0;
    for (int i = 0; i < 4; i++) for (int j = 0; j < 6; j++) if (mat_get(&pd.view, i, j) != 0.0f) nonzero++;
    CHECK(nonzero == 24);
    padded_free(&pd);

    /* Bad arguments are rejected and the matrix is left alone. */
    mat_fill(a, 7.0f);
    CHECK_RC(xavier(a, 2, 4, 4), MAT_ERR_ARG);
    CHECK_RC(xavier(a, -1, 4, 4), MAT_ERR_ARG);
    CHECK_RC(xavier(a, 0, 0, 4), MAT_ERR_ARG);
    CHECK_RC(xavier(a, 0, 4, 0), MAT_ERR_ARG);
    CHECK_RC(xavier(NULL, 0, 4, 4), MAT_ERR_ARG);
    CHECK_RC(he(a, 2, 4), MAT_ERR_ARG);
    CHECK_RC(he(a, 0, 0), MAT_ERR_ARG);
    CHECK_RC(he(a, 0, -3), MAT_ERR_ARG);
    CHECK_RC(he(NULL, 0, 4), MAT_ERR_ARG);
    CHECK(all_equal(a, 7.0f));
    Mat *freed = new_mat(2, 2);
    mat_free(freed);
    CHECK_RC(xavier(freed, 0, 2, 2), MAT_ERR_ARG);
    CHECK_RC(he(freed, 0, 2), MAT_ERR_ARG);
    mat_delete(freed);

    mat_delete(a); mat_delete(b); mat_delete(c); mat_delete(big); mat_delete(huge);
}

/* ======================================================================
 * Error handling, table-driven across the whole API
 * ====================================================================== */

typedef struct { const char *name; UnaryFn fn; } UnaryOp;

static void test_error_handling(void) {
    UnaryOp unary[] = {
        {"mat_sigmoid", mat_sigmoid}, {"mat_relu", mat_relu}, {"mat_tanh", mat_tanh},
        {"mat_d_sigmoid", mat_d_sigmoid}, {"mat_d_relu", mat_d_relu}, {"mat_d_tanh", mat_d_tanh},
        {"mat_sqrt", mat_sqrt}, {"mat_exp", mat_exp}, {"mat_log", mat_log},
    };
    Mat *a = new_mat(2, 3), *wrong = new_mat(3, 2), *r = new_mat(2, 3), *freed = new_mat(2, 3);
    mat_free(freed);
    mat_fill(a, 1.5f);
    for (size_t k = 0; k < sizeof unary / sizeof unary[0]; k++) {
        snprintf(g_ctx, sizeof g_ctx, "%s", unary[k].name);
        UnaryFn f = unary[k].fn;
        mat_fill(r, 7.0f);
        CHECK_RC(f(NULL, r), MAT_ERR_ARG);
        CHECK_RC(f(a, NULL), MAT_ERR_ARG);
        CHECK_RC(f(freed, r), MAT_ERR_ARG);
        CHECK_RC(f(a, freed), MAT_ERR_ARG);
        CHECK_RC(f(wrong, r), MAT_ERR_SHAPE);
        CHECK_RC(f(a, wrong), MAT_ERR_SHAPE);
        CHECK(all_equal(r, 7.0f));
        CHECK_RC(f(a, r), MAT_OK);
    }
    g_ctx[0] = '\0';

    /* Scalar and elementwise ops reject freed matrices too. */
    CHECK_RC(scal_add(freed, 1.0f, r), MAT_ERR_ARG);
    CHECK_RC(scal_add(a, 1.0f, freed), MAT_ERR_ARG);
    CHECK_RC(scal_add_(freed, 1.0f), MAT_ERR_ARG);
    CHECK_RC(mat_add(freed, a, r), MAT_ERR_ARG);
    CHECK_RC(mat_add(a, freed, r), MAT_ERR_ARG);
    CHECK_RC(mat_add(a, a, freed), MAT_ERR_ARG);
    CHECK_RC(mat_copy(freed, r), MAT_ERR_SHAPE);               /* mat_copy only checks NULL and shape */
    mat_delete(a); mat_delete(wrong); mat_delete(r); mat_delete(freed);
}

/* ======================================================================
 * Integration: a small MLP, trained-from-scratch building blocks only
 * ====================================================================== */

#define BATCH 6
#define NIN   4
#define NHID  5
#define NOUT  3

typedef struct {
    UnaryFn act, dact;
    Mat X, Y, W1, b1, W2, b2;
    Mat Z1, A1, Z2, P, logP;
    Mat dZ2, dW2, db2, dA1, dAct, dZ1, dW1, db1;
} Net;

static void net_alloc(Net *n, UnaryFn act, UnaryFn dact) {
    n->act = act;
    n->dact = dact;
    mk(&n->X, BATCH, NIN);   mk(&n->Y, BATCH, NOUT);
    mk(&n->W1, NIN, NHID);   mk(&n->b1, 1, NHID);
    mk(&n->W2, NHID, NOUT);  mk(&n->b2, 1, NOUT);
    mk(&n->Z1, BATCH, NHID); mk(&n->A1, BATCH, NHID);
    mk(&n->Z2, BATCH, NOUT); mk(&n->P, BATCH, NOUT); mk(&n->logP, BATCH, NOUT);
    mk(&n->dZ2, BATCH, NOUT); mk(&n->dW2, NHID, NOUT); mk(&n->db2, 1, NOUT);
    mk(&n->dA1, BATCH, NHID); mk(&n->dAct, BATCH, NHID); mk(&n->dZ1, BATCH, NHID);
    mk(&n->dW1, NIN, NHID);   mk(&n->db1, 1, NHID);
}

static void net_release(Net *n) {
    Mat *all[] = {&n->X, &n->Y, &n->W1, &n->b1, &n->W2, &n->b2, &n->Z1, &n->A1, &n->Z2, &n->P, &n->logP,
                  &n->dZ2, &n->dW2, &n->db2, &n->dA1, &n->dAct, &n->dZ1, &n->dW1, &n->db1};
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) mat_free(all[i]);
}

/* Forward pass; returns the mean cross-entropy loss. */
static double net_forward(Net *n) {
    CHECK_RC(mat_multiply(&n->X, &n->W1, &n->Z1), MAT_OK);
    CHECK_RC(add_vector_and_matrix(&n->b1, &n->Z1, &n->Z1), MAT_OK);
    CHECK_RC(n->act(&n->Z1, &n->A1), MAT_OK);
    CHECK_RC(mat_multiply(&n->A1, &n->W2, &n->Z2), MAT_OK);
    CHECK_RC(add_vector_and_matrix(&n->b2, &n->Z2, &n->Z2), MAT_OK);
    CHECK_RC(mat_softmax(&n->Z2, &n->P, 1), MAT_OK);
    CHECK_RC(mat_log(&n->P, &n->logP), MAT_OK);
    double loss = 0.0;
    for (int i = 0; i < BATCH; i++)
        for (int j = 0; j < NOUT; j++)
            if (mat_get(&n->Y, i, j) != 0.0f) loss -= (double)mat_get(&n->logP, i, j);
    return loss / BATCH;
}

/* Backward pass, using only library operations. */
static void net_backward(Net *n) {
    CHECK_RC(mat_subtract(&n->P, &n->Y, &n->dZ2), MAT_OK);             /* softmax + cross-entropy */
    CHECK_RC(scal_divide_(&n->dZ2, (float)BATCH), MAT_OK);
    CHECK_RC(mat_multiply_transpose(&n->A1, &n->dZ2, &n->dW2), MAT_OK);       /* A1^T dZ2 */
    CHECK_RC(sum_reduce(&n->dZ2, &n->db2, 0), MAT_OK);
    CHECK_RC(mat_multiply_by_transpose(&n->dZ2, &n->W2, &n->dA1), MAT_OK);    /* dZ2 W2^T */
    CHECK_RC(n->dact(&n->Z1, &n->dAct), MAT_OK);
    CHECK_RC(mat_elementwise_multiply(&n->dA1, &n->dAct, &n->dZ1), MAT_OK);
    CHECK_RC(mat_multiply_transpose(&n->X, &n->dZ1, &n->dW1), MAT_OK);        /* X^T dZ1 */
    CHECK_RC(sum_reduce(&n->dZ1, &n->db1, 0), MAT_OK);
}

static void check_grad(Net *n, Mat *param, const Mat *grad, const char *name) {
    const float eps = 5e-3f;
    double biggest = 0.0;
    for (int i = 0; i < param->rows; i++) {
        for (int j = 0; j < param->cols; j++) {
            float orig = mat_get(param, i, j);
            mat_set(param, i, j, orig + eps);
            double lp = net_forward(n);
            mat_set(param, i, j, orig - eps);
            double lm = net_forward(n);
            mat_set(param, i, j, orig);
            double numeric = (lp - lm) / (2.0 * (double)eps);
            double analytic = (double)mat_get(grad, i, j);
            double tol = 1e-3 + 2e-2 * fmax(fabs(numeric), fabs(analytic));
            if (fabs(numeric) > biggest) biggest = fabs(numeric);
            snprintf(g_ctx, sizeof g_ctx, "%s[%d][%d] analytic %.6f numeric %.6f", name, i, j, analytic, numeric);
            CHECK(fabs(numeric - analytic) <= tol);
        }
    }
    snprintf(g_ctx, sizeof g_ctx, "%s", name);
    CHECK(biggest > 1e-3);                                    /* the check must not pass on all-zero gradients */
}

static void mlp_case(const char *name, UnaryFn act, UnaryFn dact) {
    snprintf(g_ctx, sizeof g_ctx, "%s", name);
    Net n;
    net_alloc(&n, act, dact);
    mat_seed(7);
    xavier(&n.X, 0, 1, 1);                                    /* std 1 */
    xavier(&n.W1, 1, NIN, NHID);
    xavier(&n.W2, 1, NHID, NOUT);
    xavier(&n.b1, 1, 1, 1); scal_multiply_(&n.b1, 0.1f);
    xavier(&n.b2, 1, 1, 1); scal_multiply_(&n.b2, 0.1f);
    for (int i = 0; i < BATCH; i++) mat_set(&n.Y, i, i % NOUT, 1.0f);

    double loss = net_forward(&n);
    CHECK(isfinite(loss) && loss > 0.0 && loss < 10.0);
    net_backward(&n);
    check_grad(&n, &n.W1, &n.dW1, "W1");
    check_grad(&n, &n.b1, &n.db1, "b1");
    check_grad(&n, &n.W2, &n.dW2, "W2");
    check_grad(&n, &n.b2, &n.db2, "b2");
    net_release(&n);
    g_ctx[0] = '\0';
}

static void test_mlp_gradients(void) {
    mlp_case("tanh network", mat_tanh, mat_d_tanh);
    mlp_case("sigmoid network", mat_sigmoid, mat_d_sigmoid);
}

/* ======================================================================
 * Integration: the optimizers, built only from library operations
 * ====================================================================== */

typedef enum { OPT_SGD, OPT_MOMENTUM, OPT_ADAGRAD, OPT_RMSPROP, OPT_ADAM } Opt;

/* Fit W so that X W = Y for a random X and W_true; return the loss before and after. */
static void run_optimizer(Opt kind, float lr, int steps, double *first, double *last) {
    const int n = 64, din = 4, dout = 2;
    const float beta1 = 0.9f, beta2 = 0.999f, rho = 0.9f, mu = 0.9f, eps = 1e-8f;
    Mat X, Wtrue, Y, W, pred, err, G, s, m, tmp, tmp2;
    mk(&X, n, din); mk(&Wtrue, din, dout); mk(&Y, n, dout);
    mk(&W, din, dout); mk(&pred, n, dout); mk(&err, n, dout);
    mk(&G, din, dout); mk(&s, din, dout); mk(&m, din, dout); mk(&tmp, din, dout); mk(&tmp2, din, dout);
    mat_seed(11);
    xavier(&X, 0, 1, 1);
    xavier(&Wtrue, 0, 1, 1);
    CHECK_RC(mat_multiply(&X, &Wtrue, &Y), MAT_OK);          /* W starts at zero */

    for (int t = 1; t <= steps + 1; t++) {
        CHECK_RC(mat_multiply(&X, &W, &pred), MAT_OK);
        CHECK_RC(mat_subtract(&pred, &Y, &err), MAT_OK);
        double loss = 0.0;
        for (int i = 0; i < n; i++)
            for (int j = 0; j < dout; j++)
                loss += (double)mat_get(&err, i, j) * (double)mat_get(&err, i, j);
        loss /= (2.0 * n);
        if (t == 1) *first = loss;
        *last = loss;
        if (t == steps + 1) break;                           /* final measurement only */

        CHECK_RC(mat_multiply_transpose(&X, &err, &G), MAT_OK);      /* X^T (XW - Y) / n */
        CHECK_RC(scal_divide_(&G, (float)n), MAT_OK);

        switch (kind) {
        case OPT_SGD:                                         /* W -= lr g */
            mat_add_scalar_multiple(&G, -lr, &W, &W);
            break;
        case OPT_MOMENTUM:                                    /* m = mu m + g ; W -= lr m */
            scal_multiply_(&m, mu);
            mat_add(&m, &G, &m);
            mat_add_scalar_multiple(&m, -lr, &W, &W);
            break;
        case OPT_ADAGRAD:                                     /* s += g^2 ; W -= lr g / (sqrt(s) + eps) */
            mat_elementwise_multiply(&G, &G, &tmp);
            mat_add(&s, &tmp, &s);
            mat_sqrt(&s, &tmp);
            scal_add_(&tmp, eps);
            mat_elementwise_divide(&G, &tmp, &tmp);
            mat_add_scalar_multiple(&tmp, -lr, &W, &W);
            break;
        case OPT_RMSPROP:                                     /* s = rho s + (1 - rho) g^2 */
            scal_multiply_(&s, rho);
            mat_elementwise_multiply(&G, &G, &tmp);
            mat_add_scalar_multiple(&tmp, 1.0f - rho, &s, &s);
            mat_sqrt(&s, &tmp);
            scal_add_(&tmp, eps);
            mat_elementwise_divide(&G, &tmp, &tmp);
            mat_add_scalar_multiple(&tmp, -lr, &W, &W);
            break;
        case OPT_ADAM:                                        /* bias-corrected first and second moments */
            scal_multiply_(&m, beta1);
            mat_add_scalar_multiple(&G, 1.0f - beta1, &m, &m);
            scal_multiply_(&s, beta2);
            mat_elementwise_multiply(&G, &G, &tmp);
            mat_add_scalar_multiple(&tmp, 1.0f - beta2, &s, &s);
            scal_divide(&m, 1.0f - powf(beta1, (float)t), &tmp);       /* m_hat */
            scal_divide(&s, 1.0f - powf(beta2, (float)t), &tmp2);      /* v_hat */
            mat_sqrt(&tmp2, &tmp2);
            scal_add_(&tmp2, eps);
            mat_elementwise_divide(&tmp, &tmp2, &tmp);
            mat_add_scalar_multiple(&tmp, -lr, &W, &W);
            break;
        }
    }
    CHECK(all_finite(&W));
    Mat *all[] = {&X, &Wtrue, &Y, &W, &pred, &err, &G, &s, &m, &tmp, &tmp2};
    for (size_t i = 0; i < sizeof all / sizeof all[0]; i++) mat_free(all[i]);
}

static void test_optimizers(void) {
    struct { const char *name; Opt kind; float lr; int steps; } cases[] = {
        {"SGD",          OPT_SGD,      0.1f,  300},
        {"SGD+momentum", OPT_MOMENTUM, 0.02f, 300},
        {"Adagrad",      OPT_ADAGRAD,  0.5f,  500},
        {"RMSprop",      OPT_RMSPROP,  0.01f, 500},
        {"Adam",         OPT_ADAM,     0.05f, 500},
    };
    for (size_t k = 0; k < sizeof cases / sizeof cases[0]; k++) {
        double first = 0, last = 0;
        run_optimizer(cases[k].kind, cases[k].lr, cases[k].steps, &first, &last);
        snprintf(g_ctx, sizeof g_ctx, "%s: loss %.6f -> %.6g", cases[k].name, first, last);
        CHECK(first > 0.5);                                   /* the problem is not trivially solved */
        CHECK(isfinite(last) && last < 0.01 * first);
    }
    g_ctx[0] = '\0';
}

/* ======================================================================
 * Runner
 * ====================================================================== */

static void run(const char *name, void (*fn)(void)) {
    int before = g_failed;
    g_test = name;
    g_ctx[0] = '\0';
    fn();
    printf("%s %s\n", g_failed == before ? "[ ok ]" : "[FAIL]", name);
}

int main(void) {
    run("lifecycle",               test_lifecycle);
    run("views",                   test_views);
    run("copy",                    test_copy);
    run("fill and print",          test_fill_print);
    run("scalar ops",              test_scalar_ops);
    run("elementwise ops",         test_elementwise_ops);
    run("axpy",                    test_axpy);
    run("map, sqrt, exp, log",     test_map_and_math);
    run("gemm vs reference",       test_gemm_random);
    run("gemm special cases",      test_gemm_special);
    run("transpose",               test_transpose);
    run("broadcast",               test_broadcast);
    run("activations",             test_activations);
    run("softmax",                 test_softmax);
    run("reductions (known)",      test_reductions_known);
    run("reductions (random)",     test_reductions_random);
    run("reductions (errors)",     test_reductions_errors);
    run("random init",             test_rng);
    run("error handling",          test_error_handling);
    run("MLP gradient check",      test_mlp_gradients);
    run("optimizers converge",     test_optimizers);

    printf("\n%d checks, %d failed\n", g_checks, g_failed);
    printf(g_failed ? "SOME TESTS FAILED\n" : "ALL TESTS PASSED\n");
    return g_failed ? 1 : 0;
}
