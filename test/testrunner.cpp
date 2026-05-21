#include <iostream>
#include <cstring>
#include <linalg.h>
#include <mempool.h>
#include <test_utils.hpp>

using namespace std;

static int tests_run = 0;
static int tests_passed = 0;

static void report(const char* name, bool pass) {
    tests_run++;
    if (pass) tests_passed++;
    cout << "  " << name << ": " << (pass ? "PASS" : "FAIL") << "\n";
}

static void build_reference_identity(f32* dst, u64 n, u64 th) {
    memset(dst, 0, n * n * sizeof(f32));
    for (u64 i = 0; i < n; i++) dst[to_tiled_idx(th, n, i, i)] = 1.0f;
}

static void build_reference_identity_d(f64* dst, u64 n, u64 th) {
    memset(dst, 0, n * n * sizeof(f64));
    for (u64 i = 0; i < n; i++) dst[to_tiled_idx(th, n, i, i)] = 1.0;
}

static void test_identity_th8() {
    cout << "=== s_materialize_identity_th8 ===\n";
    u64 sizes[] = {8, 16, 32, 64};

    for (u64 si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
        u64 n = sizes[si];
        u64 nbytes = n * n * sizeof(f32);

        mempool pool;
        mempool_init(&pool, 2 * nbytes + 8 * 64, 1);

        f32* got = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);
        f32* ref = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);

        memset(got, 0xCC, nbytes);
        s_materialize_identity_th8(got, n);
        build_reference_identity(ref, n, 8);

        char label[64];
        snprintf(label, sizeof(label), "n=%3lu", (unsigned long) n);
        report(label, equal_within_tol(got, ref, n * n) == -1);

        mempool_free(&pool);
    }
}

static void test_identity_th16() {
    cout << "=== s_materialize_identity_th16 ===\n";
    u64 sizes[] = {16, 32, 64, 128};

    for (u64 si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
        u64 n = sizes[si];
        u64 nbytes = n * n * sizeof(f32);

        mempool pool;
        mempool_init(&pool, 2 * nbytes + 8 * 64, 1);

        f32* got = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);
        f32* ref = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);

        memset(got, 0xCC, nbytes);
        s_materialize_identity_th16(got, n);
        build_reference_identity(ref, n, 16);

        char label[64];
        snprintf(label, sizeof(label), "n=%3lu", (unsigned long) n);
        report(label, equal_within_tol(got, ref, n * n) == -1);

        mempool_free(&pool);
    }
}

static void test_add() {
    cout << "=== s_add ===\n";
    u64 sizes[] = {1, 7, 16, 64, 128, 256};

    for (u64 si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
        u64 n = sizes[si];
        u64 nbytes = n * sizeof(f32);

        mempool pool;
        mempool_init(&pool, 4 * nbytes + 8 * 64, 1);

        f32* x = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);
        f32* y = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);
        f32* x_ref = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);
        f32* y_ref = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);

        for (u64 i = 0; i < n; i++) {
            x[i] = (f32) rand() / RAND_MAX;
            y[i] = (f32) rand() / RAND_MAX;
        }

        memcpy(x_ref, x, nbytes);
        memcpy(y_ref, y, nbytes);
        for (u64 i = 0; i < n; i++) x_ref[i] += y_ref[i];

        s_add(x, y, n);

        char label[64];
        snprintf(label, sizeof(label), "n=%3lu", (unsigned long) n);
        report(label, equal_within_tol(x, x_ref, n) == -1);

        mempool_free(&pool);
    }
}

static void test_axpy() {
    cout << "=== s_axpy ===\n";
    u64 sizes[] = {1, 7, 16, 64, 128, 256};
    const f32 a = 1.75f;
    const f32 b = -0.5f;

    for (u64 si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
        u64 n = sizes[si];
        u64 nbytes = n * sizeof(f32);

        mempool pool;
        mempool_init(&pool, 4 * nbytes + 8 * 64, 1);

        f32* x = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);
        f32* y = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);
        f32* x_ref = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);
        f32* y_ref = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);

        for (u64 i = 0; i < n; i++) {
            x[i] = (f32) rand() / RAND_MAX;
            y[i] = (f32) rand() / RAND_MAX;
        }

        memcpy(x_ref, x, nbytes);
        memcpy(y_ref, y, nbytes);
        for (u64 i = 0; i < n; i++) y_ref[i] = a * x_ref[i] + b * y_ref[i];

        s_axpy(x, y, a, b, n);

        char label[64];
        snprintf(label, sizeof(label), "n=%3lu", (unsigned long) n);
        report(label, equal_within_tol(y, y_ref, n) == -1);

        mempool_free(&pool);
    }
}

static void test_fp32memcpy() {
    cout << "=== s_memcpy ===\n";
    u64 sizes[] = {1, 7, 16, 31, 64, 128, 1024};

    for (u64 si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
        u64 n = sizes[si];
        u64 nbytes = n * sizeof(f32);

        mempool pool;
        mempool_init(&pool, 4 * nbytes + 8 * 64, 1);

        f32* src = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);
        f32* dst = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);
        f32* src_copy = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);
        f32* ref = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);

        for (u64 i = 0; i < n; i++) src[i] = (f32) rand() / RAND_MAX;

        memcpy(src_copy, src, nbytes);
        memcpy(ref, src, nbytes);
        memset(dst, 0xCC, nbytes);

        s_memcpy(dst, src, n);

        char label_dst[64];
        snprintf(label_dst, sizeof(label_dst), "dst n=%4lu", (unsigned long) n);
        report(label_dst, equal_within_tol(dst, ref, n) == -1);

        char label_src[64];
        snprintf(label_src, sizeof(label_src), "src n=%4lu", (unsigned long) n);
        report(label_src, equal_within_tol(src, src_copy, n) == -1);

        mempool_free(&pool);
    }
}

static void test_zero() {
    cout << "=== s_zero ===\n";
    u64 sizes[] = {1, 7, 16, 31, 64, 128, 1024};

    for (u64 si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
        u64 n = sizes[si];
        u64 nbytes = n * sizeof(f32);

        mempool pool;
        mempool_init(&pool, nbytes + 8 * 64, 1);

        f32* dst = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);
        for (u64 i = 0; i < n; i++) dst[i] = (f32) rand() / RAND_MAX;

        s_zero(dst, n);

        bool ok = true;
        for (u64 i = 0; i < n; ++i) {
            if (dst[i] != 0.0f) {
                ok = false;
                break;
            }
        }

        char label[64];
        snprintf(label, sizeof(label), "n=%4lu", (unsigned long) n);
        report(label, ok);

        mempool_free(&pool);
    }
}

static void test_scalar_multiply() {
    cout << "=== s_scalar_multiply ===\n";
    u64 sizes[] = {1, 7, 16, 31, 64, 128, 256, 1024};
    f32 scalars[] = {0.0f, 1.0f, -1.5f, 2.25f};

    for (u64 si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
        for (u64 ai = 0; ai < sizeof(scalars) / sizeof(scalars[0]); ai++) {
            u64 n = sizes[si];
            f32 a = scalars[ai];
            u64 nbytes = n * sizeof(f32);

            mempool pool;
            mempool_init(&pool, 3 * nbytes + 8 * 64, 1);

            f32* dst = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);
            f32* in = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);
            f32* ref = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);

            for (u64 i = 0; i < n; i++) dst[i] = (f32) rand() / RAND_MAX;

            memcpy(in, dst, nbytes);
            for (u64 i = 0; i < n; i++) ref[i] = in[i] * a;

            s_scalar_multiply(dst, a, n);

            char label[96];
            snprintf(label, sizeof(label), "n=%4lu a=% .2f", (unsigned long) n, a);
            report(label, equal_within_tol(dst, ref, n) == -1);

            mempool_free(&pool);
        }
    }
}

static void test_patch_chol_diag_th16() {
    cout << "=== s_patch_chol_diag_th16 ===\n";
    const u64 th = 16;
    u64 sizes[] = {1, 7, 15, 16, 17, 31, 32, 33, 64, 127, 128};

    for (u64 si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
        u64 n = sizes[si];
        u64 nelems = get_mat_numel(n, n, th);
        u64 nbytes = nelems * sizeof(f32);

        mempool pool;
        mempool_init(&pool, 3 * nbytes + 8 * 64, 1);

        f32* L = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);
        f32* ref = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);

        for (u64 i = 0; i < nelems; i++) {
            f32 v = ((f32) rand() / RAND_MAX) - 0.5f;
            L[i] = v;
            ref[i] = v;
        }

        for (u64 i = 0; i < n; i++) {
            u64 idx = to_tiled_idx(th, n, i, i);
            f32 diag = 0.5f + (f32) rand() / RAND_MAX;
            L[idx] = 1.0f / diag;
            ref[idx] = diag;
        }

        s_patch_chol_diag_th16(L, n);

        char label[64];
        snprintf(label, sizeof(label), "n=%3lu", (unsigned long) n);
        report(label, equal_within_tol(L, ref, nelems) == -1);

        mempool_free(&pool);
    }
}

static void test_patch_chol_diag_th8() {
    cout << "=== s_patch_chol_diag_th8 ===\n";
    const u64 th = 8;
    u64 sizes[] = {1, 3, 7, 8, 9, 15, 16, 17, 32, 63, 64};

    for (u64 si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
        u64 n = sizes[si];
        u64 nelems = get_mat_numel(n, n, th);
        u64 nbytes = nelems * sizeof(f32);

        mempool pool;
        mempool_init(&pool, 3 * nbytes + 8 * 64, 1);

        f32* L = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);
        f32* ref = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);

        for (u64 i = 0; i < nelems; i++) {
            f32 v = ((f32) rand() / RAND_MAX) - 0.5f;
            L[i] = v;
            ref[i] = v;
        }

        for (u64 i = 0; i < n; i++) {
            u64 idx = to_tiled_idx(th, n, i, i);
            f32 diag = 0.5f + (f32) rand() / RAND_MAX;
            L[idx] = 1.0f / diag;
            ref[idx] = diag;
        }

        s_patch_chol_diag_th8(L, n);

        char label[64];
        snprintf(label, sizeof(label), "n=%3lu", (unsigned long) n);
        report(label, equal_within_tol(L, ref, nelems) == -1);

        mempool_free(&pool);
    }
}

#if defined(__aarch64__) || defined(__arm64__) || defined(__AVX2__)
static void test_d_identity_th8() {
    cout << "=== d_materialize_identity_th8 ===\n";
    u64 sizes[] = {8, 16, 32, 64};

    for (u64 si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
        u64 n = sizes[si];
        u64 nbytes = n * n * sizeof(f64);

        mempool pool;
        mempool_init(&pool, 2 * nbytes + 8 * 64, 1);

        f64* got = (f64*) mempool_alloc_64B_aligned(&pool, nbytes);
        f64* ref = (f64*) mempool_alloc_64B_aligned(&pool, nbytes);

        memset(got, 0xCC, nbytes);
        d_materialize_identity_th8(got, n);
        build_reference_identity_d(ref, n, 8);

        char label[64];
        snprintf(label, sizeof(label), "n=%3lu", (unsigned long) n);
        report(label, equal_within_tol_d(got, ref, n * n) == -1);

        mempool_free(&pool);
    }
}

static void test_d_add() {
    cout << "=== d_add ===\n";
    u64 sizes[] = {1, 7, 16, 64, 128, 256};

    for (u64 si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
        u64 n = sizes[si];
        u64 nbytes = n * sizeof(f64);

        mempool pool;
        mempool_init(&pool, 4 * nbytes + 8 * 64, 1);

        f64* x = (f64*) mempool_alloc_64B_aligned(&pool, nbytes);
        f64* y = (f64*) mempool_alloc_64B_aligned(&pool, nbytes);
        f64* x_ref = (f64*) mempool_alloc_64B_aligned(&pool, nbytes);

        for (u64 i = 0; i < n; i++) {
            x[i] = (f64) rand() / RAND_MAX;
            y[i] = (f64) rand() / RAND_MAX;
            x_ref[i] = x[i] + y[i];
        }

        d_add(x, y, n);

        char label[64];
        snprintf(label, sizeof(label), "n=%3lu", (unsigned long) n);
        report(label, equal_within_tol_d(x, x_ref, n) == -1);

        mempool_free(&pool);
    }
}

static void test_d_axpy() {
    cout << "=== d_axpy ===\n";
    u64 sizes[] = {1, 7, 16, 64, 128, 256};
    const f64 a = 1.75;
    const f64 b = -0.5;

    for (u64 si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
        u64 n = sizes[si];
        u64 nbytes = n * sizeof(f64);

        mempool pool;
        mempool_init(&pool, 4 * nbytes + 8 * 64, 1);

        f64* x = (f64*) mempool_alloc_64B_aligned(&pool, nbytes);
        f64* y = (f64*) mempool_alloc_64B_aligned(&pool, nbytes);
        f64* y_ref = (f64*) mempool_alloc_64B_aligned(&pool, nbytes);

        for (u64 i = 0; i < n; i++) {
            x[i] = (f64) rand() / RAND_MAX;
            y[i] = (f64) rand() / RAND_MAX;
            y_ref[i] = a * x[i] + b * y[i];
        }

        d_axpy(x, y, a, b, n);

        char label[64];
        snprintf(label, sizeof(label), "n=%3lu", (unsigned long) n);
        report(label, equal_within_tol_d(y, y_ref, n) == -1);

        mempool_free(&pool);
    }
}

static void test_d_memcpy() {
    cout << "=== d_memcpy ===\n";
    u64 sizes[] = {1, 7, 16, 31, 64, 128, 1024};

    for (u64 si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
        u64 n = sizes[si];
        u64 nbytes = n * sizeof(f64);

        mempool pool;
        mempool_init(&pool, 4 * nbytes + 8 * 64, 1);

        f64* src = (f64*) mempool_alloc_64B_aligned(&pool, nbytes);
        f64* dst = (f64*) mempool_alloc_64B_aligned(&pool, nbytes);
        f64* src_copy = (f64*) mempool_alloc_64B_aligned(&pool, nbytes);
        f64* ref = (f64*) mempool_alloc_64B_aligned(&pool, nbytes);

        for (u64 i = 0; i < n; i++) src[i] = (f64) rand() / RAND_MAX;

        memcpy(src_copy, src, nbytes);
        memcpy(ref, src, nbytes);
        memset(dst, 0xCC, nbytes);

        d_memcpy(dst, src, n);

        char label_dst[64];
        snprintf(label_dst, sizeof(label_dst), "dst n=%4lu", (unsigned long) n);
        report(label_dst, equal_within_tol_d(dst, ref, n) == -1);

        char label_src[64];
        snprintf(label_src, sizeof(label_src), "src n=%4lu", (unsigned long) n);
        report(label_src, equal_within_tol_d(src, src_copy, n) == -1);

        mempool_free(&pool);
    }
}

static void test_d_zero() {
    cout << "=== d_zero ===\n";
    u64 sizes[] = {1, 7, 16, 31, 64, 128, 1024};

    for (u64 si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
        u64 n = sizes[si];
        u64 nbytes = n * sizeof(f64);

        mempool pool;
        mempool_init(&pool, nbytes + 8 * 64, 1);

        f64* dst = (f64*) mempool_alloc_64B_aligned(&pool, nbytes);
        for (u64 i = 0; i < n; i++) dst[i] = (f64) rand() / RAND_MAX;

        d_zero(dst, n);

        bool ok = true;
        for (u64 i = 0; i < n; ++i) {
            if (dst[i] != 0.0) {
                ok = false;
                break;
            }
        }

        char label[64];
        snprintf(label, sizeof(label), "n=%4lu", (unsigned long) n);
        report(label, ok);

        mempool_free(&pool);
    }
}

static void test_d_scalar_multiply() {
    cout << "=== d_scalar_multiply ===\n";
    u64 sizes[] = {1, 7, 16, 31, 64, 128, 256, 1024};
    f64 scalars[] = {0.0, 1.0, -1.5, 2.25};

    for (u64 si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
        for (u64 ai = 0; ai < sizeof(scalars) / sizeof(scalars[0]); ai++) {
            u64 n = sizes[si];
            f64 a = scalars[ai];
            u64 nbytes = n * sizeof(f64);

            mempool pool;
            mempool_init(&pool, 3 * nbytes + 8 * 64, 1);

            f64* dst = (f64*) mempool_alloc_64B_aligned(&pool, nbytes);
            f64* ref = (f64*) mempool_alloc_64B_aligned(&pool, nbytes);

            for (u64 i = 0; i < n; i++) {
                dst[i] = (f64) rand() / RAND_MAX;
                ref[i] = dst[i] * a;
            }

            d_scalar_multiply(dst, a, n);

            char label[96];
            snprintf(label, sizeof(label), "n=%4lu a=% .2f", (unsigned long) n, a);
            report(label, equal_within_tol_d(dst, ref, n) == -1);

            mempool_free(&pool);
        }
    }
}

static void test_d_patch_chol_diag_th8() {
    cout << "=== d_patch_chol_diag_th8 ===\n";
    const u64 th = 8;
    u64 sizes[] = {1, 3, 7, 8, 9, 15, 16, 17, 32, 63, 64};

    for (u64 si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
        u64 n = sizes[si];
        u64 nelems = get_mat_numel(n, n, th);
        u64 nbytes = nelems * sizeof(f64);

        mempool pool;
        mempool_init(&pool, 3 * nbytes + 8 * 64, 1);

        f64* L = (f64*) mempool_alloc_64B_aligned(&pool, nbytes);
        f64* ref = (f64*) mempool_alloc_64B_aligned(&pool, nbytes);

        for (u64 i = 0; i < nelems; i++) {
            f64 v = ((f64) rand() / RAND_MAX) - 0.5;
            L[i] = v;
            ref[i] = v;
        }

        for (u64 i = 0; i < n; i++) {
            u64 idx = to_tiled_idx(th, n, i, i);
            f64 diag = 0.5 + (f64) rand() / RAND_MAX;
            L[idx] = 1.0 / diag;
            ref[idx] = diag;
        }

        d_patch_chol_diag_th8(L, n);

        char label[64];
        snprintf(label, sizeof(label), "n=%3lu", (unsigned long) n);
        report(label, equal_within_tol_d(L, ref, nelems) == -1);

        mempool_free(&pool);
    }
}

static void test_d_transpose_th8() {
    cout << "=== d_transpose_th8 ===\n";
    const u64 th = 8;

    struct case_t {
        u64 n;
        u64 m;
    };
    case_t cases[] = {{64, 64}, {64, 96}, {96, 64}};

    for (u64 ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        u64 n = cases[ci].n;
        u64 m = cases[ci].m;
        u64 src_elems = n * m;
        u64 dst_elems = m * n;

        mempool pool;
        mempool_init(&pool, (src_elems + 2 * dst_elems) * sizeof(f64) + 8 * 64, 1);

        f64* src = (f64*) mempool_alloc_64B_aligned(&pool, src_elems * sizeof(f64));
        f64* dst = (f64*) mempool_alloc_64B_aligned(&pool, dst_elems * sizeof(f64));
        f64* ref = (f64*) mempool_alloc_64B_aligned(&pool, dst_elems * sizeof(f64));

        for (u64 i = 0; i < src_elems; i++) src[i] = (f64) rand() / RAND_MAX - 0.5;

        memset(ref, 0, dst_elems * sizeof(f64));
        memset(dst, 0, dst_elems * sizeof(f64));
        for (u64 i = 0; i < n; i++)
            for (u64 j = 0; j < m; j++)
                ref[to_tiled_idx(th, n, j, i)] = src[to_tiled_idx(th, m, i, j)];

        d_transpose_th8(dst, src, n, m);

        char label[64];
        snprintf(label, sizeof(label), "n=%3lu m=%3lu", (unsigned long) n, (unsigned long) m);
        report(label, equal_within_tol_d(ref, dst, dst_elems) == -1);

        mempool_free(&pool);
    }
}
#endif

struct fma_mv_case {
    const char* name;
    void (*kernel)(f32*, f32*, f32*, f32*, u64, u64);
    bool transpose;
    u64 th;
    u64 rows;
    u64 cols;
};

static void test_fma_mv() {
    cout << "=== s_fma_mv correctness ===\n";

    fma_mv_case cases[] = {
        {"t_th16", s_fma_mv_t_th16, true, 16, 64, 64},
        {"n_th16_c4", s_fma_mv_n_th16_c4, false, 16, 64, 64},
    };

    for (u64 ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        const fma_mv_case& tc = cases[ci];

        u64 max_dim = (tc.rows > tc.cols) ? tc.rows : tc.cols;
        u64 pool_floats = tc.rows * tc.cols + 6 * max_dim;
        u64 pool_bytes = pool_floats * sizeof(f32) + 8 * 64;

        mempool pool;
        mempool_init(&pool, pool_bytes, 1);

        f32* dst = (f32*) mempool_alloc_64B_aligned(&pool, max_dim * sizeof(f32));
        f32* y = (f32*) mempool_alloc_64B_aligned(&pool, max_dim * sizeof(f32));
        f32* A = (f32*) mempool_alloc_64B_aligned(&pool, tc.rows * tc.cols * sizeof(f32));
        f32* x = (f32*) mempool_alloc_64B_aligned(&pool, max_dim * sizeof(f32));
        f32* ref = (f32*) mempool_alloc_64B_aligned(&pool, max_dim * sizeof(f32));

        for (u64 i = 0; i < tc.rows * tc.cols; i++) A[i] = (f32) rand() / RAND_MAX - 0.5f;
        for (u64 i = 0; i < max_dim; i++) {
            y[i] = (f32) rand() / RAND_MAX - 0.5f;
            x[i] = (f32) rand() / RAND_MAX - 0.5f;
            dst[i] = 0.0f;
            ref[i] = 0.0f;
        }

        tc.kernel(dst, y, A, x, tc.rows, tc.cols);
        if (tc.transpose) s_fma_mv_t_baseline(ref, y, A, x, tc.rows, tc.cols, tc.th);
        else s_fma_mv_n_baseline(ref, y, A, x, tc.rows, tc.cols, tc.th);

        u64 res_dim = tc.transpose ? tc.cols : tc.rows;
        report(tc.name, equal_within_tol(dst, ref, res_dim) == -1);

        mempool_free(&pool);
    }
}

#if defined(__aarch64__) || defined(__arm64__) || defined(__AVX2__)
struct d_fma_mv_case {
    const char* name;
    void (*kernel)(f64*, f64*, f64*, f64*, u64, u64);
    bool transpose;
    u64 th;
    u64 rows;
    u64 cols;
};

static void test_d_fma_mv() {
    cout << "=== d_fma_mv correctness ===\n";

    d_fma_mv_case cases[] = {
        {"d_t_th8", d_fma_mv_t_th8, true, 8, 64, 64},
        {"d_n_th8_c4", d_fma_mv_n_th8_c4, false, 8, 64, 64},
    };

    for (u64 ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        const d_fma_mv_case& tc = cases[ci];

        u64 max_dim = (tc.rows > tc.cols) ? tc.rows : tc.cols;
        u64 pool_elems = tc.rows * tc.cols + 6 * max_dim;
        u64 pool_bytes = pool_elems * sizeof(f64) + 8 * 64;

        mempool pool;
        mempool_init(&pool, pool_bytes, 1);

        f64* dst = (f64*) mempool_alloc_64B_aligned(&pool, max_dim * sizeof(f64));
        f64* y = (f64*) mempool_alloc_64B_aligned(&pool, max_dim * sizeof(f64));
        f64* A = (f64*) mempool_alloc_64B_aligned(&pool, tc.rows * tc.cols * sizeof(f64));
        f64* x = (f64*) mempool_alloc_64B_aligned(&pool, max_dim * sizeof(f64));
        f64* ref = (f64*) mempool_alloc_64B_aligned(&pool, max_dim * sizeof(f64));

        for (u64 i = 0; i < tc.rows * tc.cols; i++) A[i] = (f64) rand() / RAND_MAX - 0.5;
        for (u64 i = 0; i < max_dim; i++) {
            y[i] = (f64) rand() / RAND_MAX - 0.5;
            x[i] = (f64) rand() / RAND_MAX - 0.5;
            dst[i] = 0.0;
            ref[i] = 0.0;
        }

        tc.kernel(dst, y, A, x, tc.rows, tc.cols);
        if (tc.transpose) d_fma_mv_t_baseline(ref, y, A, x, tc.rows, tc.cols, tc.th);
        else d_fma_mv_n_baseline(ref, y, A, x, tc.rows, tc.cols, tc.th);

        u64 res_dim = tc.transpose ? tc.cols : tc.rows;
        report(tc.name, equal_within_tol_d(dst, ref, res_dim) == -1);

        mempool_free(&pool);
    }
}
#endif

static void test_fma_mm() {
    cout << "=== s_fma_mm correctness ===\n";

    struct mm_case {
        const char* name;
        void (*kernel)(f32*, f32*, f32*, f32*, u64, u64, u64);
        u64 th;
        u64 n;
        u64 m;
        u64 k;
    };

    mm_case cases[] = {
        {"nt_8x8_th8", s_fma_mm_nt_8x8_th8, 8, 64, 64, 64},
        {"nt_16x4_th16", s_fma_mm_nt_16x4_th16, 16, 64, 64, 64},
    };

    for (u64 ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        const mm_case& tc = cases[ci];

        u64 nm = tc.n * tc.m;
        u64 nk = tc.n * tc.k;
        u64 mk = tc.m * tc.k;

        mempool pool;
        mempool_init(&pool, (nm * 3 + nk + mk) * sizeof(f32) + 8 * 64, 1);

        f32* dst = (f32*) mempool_alloc_64B_aligned(&pool, nm * sizeof(f32));
        f32* C = (f32*) mempool_alloc_64B_aligned(&pool, nm * sizeof(f32));
        f32* A = (f32*) mempool_alloc_64B_aligned(&pool, nk * sizeof(f32));
        f32* B = (f32*) mempool_alloc_64B_aligned(&pool, mk * sizeof(f32));
        f32* ref = (f32*) mempool_alloc_64B_aligned(&pool, nm * sizeof(f32));

        for (u64 i = 0; i < nm; i++) {
            C[i] = (f32) rand() / RAND_MAX - 0.5f;
            dst[i] = 0.0f;
            ref[i] = 0.0f;
        }
        for (u64 i = 0; i < nk; i++) A[i] = (f32) rand() / RAND_MAX - 0.5f;
        for (u64 i = 0; i < mk; i++) B[i] = (f32) rand() / RAND_MAX - 0.5f;

        tc.kernel(dst, C, A, B, tc.n, tc.m, tc.k);
        s_fma_mm_nt_baseline(ref, C, A, B, tc.n, tc.m, tc.k, tc.th);

        report(tc.name, equal_within_tol(dst, ref, nm) == -1);

        mempool_free(&pool);
    }
}

#if defined(__aarch64__) || defined(__arm64__) || defined(__AVX2__)
static void test_d_fma_mm() {
    cout << "=== d_fma_mm correctness ===\n";

    const u64 th = 8;
    const u64 n = 64;
    const u64 m = 64;
    const u64 k = 64;
    const u64 nm = n * m;
    const u64 nk = n * k;
    const u64 mk = m * k;

    mempool pool;
    mempool_init(&pool, (nm * 3 + nk + mk) * sizeof(f64) + 8 * 64, 1);

    f64* dst = (f64*) mempool_alloc_64B_aligned(&pool, nm * sizeof(f64));
    f64* C = (f64*) mempool_alloc_64B_aligned(&pool, nm * sizeof(f64));
    f64* A = (f64*) mempool_alloc_64B_aligned(&pool, nk * sizeof(f64));
    f64* B = (f64*) mempool_alloc_64B_aligned(&pool, mk * sizeof(f64));
    f64* ref = (f64*) mempool_alloc_64B_aligned(&pool, nm * sizeof(f64));

    for (u64 i = 0; i < nm; i++) {
        C[i] = (f64) rand() / RAND_MAX - 0.5;
        dst[i] = 0.0;
        ref[i] = 0.0;
    }
    for (u64 i = 0; i < nk; i++) A[i] = (f64) rand() / RAND_MAX - 0.5;
    for (u64 i = 0; i < mk; i++) B[i] = (f64) rand() / RAND_MAX - 0.5;

    d_fma_mm_nt_8x4_th8(dst, C, A, B, n, m, k);
    d_fma_mm_nt_baseline(ref, C, A, B, n, m, k, th);

    report("d_nt_8x4_th8", equal_within_tol_d(dst, ref, nm) == -1);
    mempool_free(&pool);
}
#endif

static void test_cholesky() {
    cout << "=== s_cholesky correctness ===\n";

    struct chol_case {
        const char* name;
        void (*kernel)(f32*, f32*, u64);
        void (*identity)(f32*, u64);
        u64 th;
        u64 n;
    };

    chol_case cases[] = {
        {"th8_n32", s_cholesky_th8, s_materialize_identity_th8, 8, 32},
        {"th16_n64", s_cholesky_th16, s_materialize_identity_th16, 16, 64},
    };

    for (u64 ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        const chol_case& tc = cases[ci];
        u64 nn = tc.n * tc.n;

        mempool pool;
        mempool_init(&pool, nn * 5 * sizeof(f32) + 8 * 64, 1);

        f32* H = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));
        f32* P = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));
        f32* P_copy = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));
        f32* L = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));
        f32* L_ref = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));

        for (u64 i = 0; i < nn; i++) H[i] = (f32) rand() / RAND_MAX - 0.5f;

        tc.identity(P, tc.n);
        s_fma_mm_nt_baseline(P, P, H, H, tc.n, tc.n, tc.n, tc.th);
        memcpy(P_copy, P, nn * sizeof(f32));

        memset(L, 0, nn * sizeof(f32));
        tc.kernel(L, P, tc.n);

        memset(L_ref, 0, nn * sizeof(f32));
        s_cholesky_reference(L_ref, P_copy, tc.n, tc.th);

        mask_out_upper_triangular_part(L, tc.n, tc.th);
        mask_out_upper_triangular_part(L_ref, tc.n, tc.th);

        report(tc.name, equal_within_tol(L, L_ref, nn) == -1);

        mempool_free(&pool);
    }
}

#if defined(__aarch64__) || defined(__arm64__)
static void test_d_cholesky() {
    cout << "=== d_cholesky correctness ===\n";
    const u64 th = 8;
    u64 sizes[] = {32, 64};

    for (u64 si = 0; si < sizeof(sizes) / sizeof(sizes[0]); ++si) {
        u64 n = sizes[si];
        u64 nn = n * n;

        mempool pool;
        mempool_init(&pool, nn * 5 * sizeof(f64) + 8 * 64, 1);

        f64* H = (f64*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f64));
        f64* P = (f64*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f64));
        f64* P_copy = (f64*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f64));
        f64* L = (f64*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f64));
        f64* L_ref = (f64*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f64));

        for (u64 i = 0; i < nn; i++) H[i] = (f64) rand() / RAND_MAX - 0.5;

        memset(P, 0, nn * sizeof(f64));
        for (u64 i = 0; i < n; ++i) P[to_tiled_idx(th, n, i, i)] = 1.0;
        d_fma_mm_nt_baseline(P, P, H, H, n, n, n, th);
        memcpy(P_copy, P, nn * sizeof(f64));

        memset(L, 0, nn * sizeof(f64));
        d_cholesky_th8(L, P, n);

        memset(L_ref, 0, nn * sizeof(f64));
        d_cholesky_reference(L_ref, P_copy, n, th);

        for (u64 i = 0; i < n; ++i)
            for (u64 j = i + 1; j < n; ++j)
                L[to_tiled_idx(th, n, i, j)] = 0.0;

        char label[64];
        snprintf(label, sizeof(label), "th8_n%lu", (unsigned long) n);
        report(label, equal_within_tol_d(L, L_ref, nn) == -1);

        mempool_free(&pool);
    }
}
#endif

static void test_trsm_right_th16() {
    cout << "=== s_trsm_right_lower_t_th16 ===\n";
    const u64 th = 16;

    struct case_t {
        u64 n;
        u64 m;
    };
    case_t cases[] = {{64, 64}, {64, 96}};

    for (u64 ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        u64 n = cases[ci].n;
        u64 m = cases[ci].m;

        u64 L_elems = m * m;
        u64 BX_elems = n * m;
        u64 pool_sz = (L_elems * 3 + BX_elems * 4) * sizeof(f32) + 8 * 64;

        mempool pool;
        mempool_init(&pool, pool_sz, 1);

        f32* H = (f32*) mempool_alloc_64B_aligned(&pool, L_elems * sizeof(f32));
        f32* P = (f32*) mempool_alloc_64B_aligned(&pool, L_elems * sizeof(f32));
        f32* L = (f32*) mempool_alloc_64B_aligned(&pool, L_elems * sizeof(f32));
        f32* B = (f32*) mempool_alloc_64B_aligned(&pool, BX_elems * sizeof(f32));
        f32* B_copy = (f32*) mempool_alloc_64B_aligned(&pool, BX_elems * sizeof(f32));
        f32* X = (f32*) mempool_alloc_64B_aligned(&pool, BX_elems * sizeof(f32));
        f32* X_ref = (f32*) mempool_alloc_64B_aligned(&pool, BX_elems * sizeof(f32));

        for (u64 i = 0; i < L_elems; i++) H[i] = (f32) rand() / RAND_MAX;
        s_materialize_identity_th16(P, m);
        s_fma_mm_nt_baseline(P, P, H, H, m, m, m, th);

        memset(L, 0, L_elems * sizeof(f32));
        s_cholesky_reference(L, P, m, th);

        for (u64 i = 0; i < BX_elems; i++) B[i] = (f32) rand() / RAND_MAX - 0.5f;
        memcpy(B_copy, B, BX_elems * sizeof(f32));

        memset(X_ref, 0, BX_elems * sizeof(f32));
        s_trsm_right_lower_t_reference(B, X_ref, L, n, m, th);

        memset(X, 0, BX_elems * sizeof(f32));
        s_trsm_right_lower_t_th16(B_copy, X, L, n, m);

        char label[64];
        snprintf(label, sizeof(label), "n=%3lu m=%3lu", (unsigned long) n, (unsigned long) m);
        report(label, equal_within_tol(X_ref, X, BX_elems) == -1);

        mempool_free(&pool);
    }
}

#if defined(__aarch64__) || defined(__arm64__)
static void test_d_trsm_right_th8() {
    cout << "=== d_trsm_right_lower_t_th8 ===\n";
    const u64 th = 8;

    struct case_t {
        u64 n;
        u64 m;
    };
    case_t cases[] = {{64, 64}, {64, 96}};

    for (u64 ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        u64 n = cases[ci].n;
        u64 m = cases[ci].m;

        u64 L_elems = m * m;
        u64 BX_elems = n * m;
        u64 pool_sz = (L_elems * 3 + BX_elems * 4) * sizeof(f64) + 8 * 64;

        mempool pool;
        mempool_init(&pool, pool_sz, 1);

        f64* H = (f64*) mempool_alloc_64B_aligned(&pool, L_elems * sizeof(f64));
        f64* P = (f64*) mempool_alloc_64B_aligned(&pool, L_elems * sizeof(f64));
        f64* L = (f64*) mempool_alloc_64B_aligned(&pool, L_elems * sizeof(f64));
        f64* B = (f64*) mempool_alloc_64B_aligned(&pool, BX_elems * sizeof(f64));
        f64* B_copy = (f64*) mempool_alloc_64B_aligned(&pool, BX_elems * sizeof(f64));
        f64* X = (f64*) mempool_alloc_64B_aligned(&pool, BX_elems * sizeof(f64));
        f64* X_ref = (f64*) mempool_alloc_64B_aligned(&pool, BX_elems * sizeof(f64));

        for (u64 i = 0; i < L_elems; i++) H[i] = (f64) rand() / RAND_MAX - 0.5;
        memset(P, 0, L_elems * sizeof(f64));
        for (u64 i = 0; i < m; i++) P[to_tiled_idx(th, m, i, i)] = 1.0;
        d_fma_mm_nt_baseline(P, P, H, H, m, m, m, th);

        memset(L, 0, L_elems * sizeof(f64));
        d_cholesky_reference(L, P, m, th);

        for (u64 i = 0; i < BX_elems; i++) B[i] = (f64) rand() / RAND_MAX - 0.5;
        memcpy(B_copy, B, BX_elems * sizeof(f64));

        memset(X_ref, 0, BX_elems * sizeof(f64));
        d_trsm_right_lower_t_reference(B, X_ref, L, n, m, th);

        memset(X, 0, BX_elems * sizeof(f64));
        d_trsm_right_lower_t_th8(B_copy, X, L, n, m);

        char label[64];
        snprintf(label, sizeof(label), "n=%3lu m=%3lu", (unsigned long) n, (unsigned long) m);
        report(label, equal_within_tol_d(X_ref, X, BX_elems) == -1);

        mempool_free(&pool);
    }
}
#endif

static void trsv_lower_n_reference(f32* y, f32* x, f32* L, u64 n, u64 th) {
    for (u64 i = 0; i < n; ++i) {
        f32 acc = y[i];
        for (u64 j = 0; j < i; ++j) acc -= L[to_tiled_idx(th, n, i, j)] * x[j];
        x[i] = acc * L[to_tiled_idx(th, n, i, i)];
    }
}

#if defined(__aarch64__) || defined(__arm64__) || defined(__AVX2__)
static void trsv_lower_n_reference_d(f64* y, f64* x, f64* L, u64 n, u64 th) {
    for (u64 i = 0; i < n; ++i) {
        f64 acc = y[i];
        for (u64 j = 0; j < i; ++j) acc -= L[to_tiled_idx(th, n, i, j)] * x[j];
        x[i] = acc * L[to_tiled_idx(th, n, i, i)];
    }
}

static void trsv_lower_t_reference_d(f64* y, f64* x, f64* L, u64 n, u64 th) {
    for (u64 ii = n; ii > 0; --ii) {
        u64 i = ii - 1;
        f64 acc = y[i];
        for (u64 j = i + 1; j < n; ++j) acc -= L[to_tiled_idx(th, n, j, i)] * x[j];
        x[i] = acc * L[to_tiled_idx(th, n, i, i)];
    }
}
#endif

static void test_trsv() {
    cout << "=== s_trsv correctness ===\n";

    struct trsv_case {
        const char* name;
        void (*kernel)(f32*, f32*, f32*, u64);
        bool transpose;
        u64 th;
        u64 n;
    };

    trsv_case cases[] = {
        {"th16_t", s_trsv_lower_t_th16, true, 16, 64},
        {"th16_n", s_trsv_lower_n_th16, false, 16, 64},
        {"th8_t", s_trsv_lower_t_th8, true, 8, 64},
        {"th8_n", s_trsv_lower_n_th8, false, 8, 64},
    };

    for (u64 ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        const trsv_case& tc = cases[ci];
        u64 nn = tc.n * tc.n;

        mempool pool;
        mempool_init(&pool, (nn + 6 * tc.n) * sizeof(f32) + 8 * 64, 1);

        f32* L = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));
        f32* y0 = (f32*) mempool_alloc_64B_aligned(&pool, tc.n * sizeof(f32));
        f32* y_work = (f32*) mempool_alloc_64B_aligned(&pool, tc.n * sizeof(f32));
        f32* y_ref = (f32*) mempool_alloc_64B_aligned(&pool, tc.n * sizeof(f32));
        f32* x = (f32*) mempool_alloc_64B_aligned(&pool, tc.n * sizeof(f32));
        f32* x_ref = (f32*) mempool_alloc_64B_aligned(&pool, tc.n * sizeof(f32));

        for (u64 i = 0; i < tc.n; ++i) {
            for (u64 j = 0; j < tc.n; ++j) {
                u64 idx = to_tiled_idx(tc.th, tc.n, i, j);
                if (i < j) L[idx] = 0.0f;
                else if (i == j) {
                    f32 diag = 0.75f + (f32) rand() / RAND_MAX;
                    L[idx] = 1.0f / diag;
                } else {
                    L[idx] = 0.1f * ((f32) rand() / RAND_MAX - 0.5f);
                }
            }
            y0[i] = (f32) rand() / RAND_MAX - 0.5f;
        }

        memcpy(y_ref, y0, tc.n * sizeof(f32));
        memset(x_ref, 0, tc.n * sizeof(f32));
        if (tc.transpose) s_trsv_lower_t_baseline(y_ref, x_ref, L, tc.n, tc.th);
        else trsv_lower_n_reference(y_ref, x_ref, L, tc.n, tc.th);

        memcpy(y_work, y0, tc.n * sizeof(f32));
        memset(x, 0, tc.n * sizeof(f32));
        tc.kernel(y_work, x, L, tc.n);

        report(tc.name, equal_within_tol(x_ref, x, tc.n) == -1);

        mempool_free(&pool);
    }

#if defined(__aarch64__) || defined(__arm64__) || defined(__AVX2__)
    cout << "=== d_trsv correctness ===\n";

    struct d_trsv_case {
        const char* name;
        void (*kernel)(f64*, f64*, f64*, u64);
        bool transpose;
        u64 th;
        u64 n;
    };

    d_trsv_case d_cases[] = {
        {"d_th8_t", d_trsv_lower_t_th8, true, 8, 64},
        {"d_th8_n", d_trsv_lower_n_th8, false, 8, 64},
    };

    for (u64 ci = 0; ci < sizeof(d_cases) / sizeof(d_cases[0]); ci++) {
        const d_trsv_case& tc = d_cases[ci];
        u64 nn = tc.n * tc.n;

        mempool pool;
        mempool_init(&pool, (nn + 6 * tc.n) * sizeof(f64) + 8 * 64, 1);

        f64* L = (f64*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f64));
        f64* y0 = (f64*) mempool_alloc_64B_aligned(&pool, tc.n * sizeof(f64));
        f64* y_work = (f64*) mempool_alloc_64B_aligned(&pool, tc.n * sizeof(f64));
        f64* y_ref = (f64*) mempool_alloc_64B_aligned(&pool, tc.n * sizeof(f64));
        f64* x = (f64*) mempool_alloc_64B_aligned(&pool, tc.n * sizeof(f64));
        f64* x_ref = (f64*) mempool_alloc_64B_aligned(&pool, tc.n * sizeof(f64));

        for (u64 i = 0; i < tc.n; ++i) {
            for (u64 j = 0; j < tc.n; ++j) {
                u64 idx = to_tiled_idx(tc.th, tc.n, i, j);
                if (i < j) L[idx] = 0.0;
                else if (i == j) {
                    f64 diag = 0.75 + (f64) rand() / RAND_MAX;
                    L[idx] = 1.0 / diag;
                } else {
                    L[idx] = 0.1 * ((f64) rand() / RAND_MAX - 0.5);
                }
            }
            y0[i] = (f64) rand() / RAND_MAX - 0.5;
        }

        memcpy(y_ref, y0, tc.n * sizeof(f64));
        memset(x_ref, 0, tc.n * sizeof(f64));
        if (tc.transpose) trsv_lower_t_reference_d(y_ref, x_ref, L, tc.n, tc.th);
        else trsv_lower_n_reference_d(y_ref, x_ref, L, tc.n, tc.th);

        memcpy(y_work, y0, tc.n * sizeof(f64));
        memset(x, 0, tc.n * sizeof(f64));
        tc.kernel(y_work, x, L, tc.n);

        report(tc.name, equal_within_tol_d(x_ref, x, tc.n) == -1);

        mempool_free(&pool);
    }
#endif
}

static void test_spdinv_UUt() {
    cout << "=== s_spdinv_UUt correctness ===\n";
    const u64 n = 32;
    const u64 th = 16;
    const u64 nn = n * n;

    mempool pool;
    mempool_init(&pool, nn * 4 * sizeof(f32) + 8 * 64, 1);

    f32* U = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));
    f32* dst = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));
    f32* ref = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));

    s_zero(U, nn);
    for (u64 i = 0; i < n; i++) {
        for (u64 j = i; j < n; j++) {
            U[to_tiled_idx(th, n, i, j)] = (f32) rand() / RAND_MAX - 0.5f;
        }
    }

    s_spdinv_UUt_reference(ref, U, n, th);

    s_zero(dst, nn);
    s_spdinv_UUt_kernel_th16(dst, U, n);
    report("kernel_sym", equal_within_tol(ref, dst, nn) == -1);

    s_zero(dst, nn);
    s_fma_mm_nt_16x4_th16(dst, dst, U, U, n, n, n);
    report("kernel_mm", equal_within_tol(ref, dst, nn) == -1);

    mempool_free(&pool);
}

static void test_spdinv() {
    cout << "=== s_spdinv_th16 ===\n";
    const u64 n = 32;
    const u64 th = 16;
    const u64 nn = n * n;

    mempool pool;
    mempool_init(&pool, nn * 7 * sizeof(f32) + 8 * 64, 1);

    f32* H = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));
    f32* P = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));
    f32* P_ref = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));
    f32* dst = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));
    f32* ref = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));
    f32* tmp = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));

    for (u64 i = 0; i < nn; i++) H[i] = (f32) rand() / RAND_MAX - 0.5f;

    s_materialize_identity_th16(P, n);
    s_fma_mm_nt_baseline(P, P, H, H, n, n, n, th);
    memcpy(P_ref, P, nn * sizeof(f32));

    s_spdinv_reference(ref, P_ref, tmp, n, th);
    s_spdinv_th16(dst, P, n);

    report("n=32", equal_within_tol(ref, dst, nn) == -1);

    mempool_free(&pool);
}

#if defined(__aarch64__) || defined(__arm64__)
static void test_d_spdinv_UUt() {
    cout << "=== d_spdinv_UUt correctness ===\n";
    const u64 n = 32;
    const u64 th = 8;
    const u64 nn = n * n;

    mempool pool;
    mempool_init(&pool, nn * 4 * sizeof(f64) + 8 * 64, 1);

    f64* U = (f64*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f64));
    f64* dst = (f64*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f64));
    f64* ref = (f64*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f64));

    d_zero(U, nn);
    for (u64 i = 0; i < n; i++) {
        for (u64 j = i; j < n; j++) {
            U[to_tiled_idx(th, n, i, j)] = (f64) rand() / RAND_MAX - 0.5;
        }
    }

    d_spdinv_UUt_reference(ref, U, n, th);

    d_zero(dst, nn);
    d_spdinv_UUt_kernel_th8(dst, U, n);
    report("kernel_sym", equal_within_tol_d(ref, dst, nn) == -1);

    d_zero(dst, nn);
    d_fma_mm_nt_8x4_th8(dst, dst, U, U, n, n, n);
    report("kernel_mm", equal_within_tol_d(ref, dst, nn) == -1);

    mempool_free(&pool);
}

static void test_d_spdinv() {
    cout << "=== d_spdinv_th8 ===\n";
    const u64 n = 32;
    const u64 th = 8;
    const u64 nn = n * n;

    mempool pool;
    mempool_init(&pool, nn * 7 * sizeof(f64) + 8 * 64, 1);

    f64* H = (f64*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f64));
    f64* P = (f64*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f64));
    f64* P_ref = (f64*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f64));
    f64* dst = (f64*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f64));
    f64* ref = (f64*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f64));
    f64* tmp = (f64*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f64));

    for (u64 i = 0; i < nn; i++) H[i] = (f64) rand() / RAND_MAX - 0.5;

    d_materialize_identity_th8(P, n);
    d_fma_mm_nt_baseline(P, P, H, H, n, n, n, th);
    memcpy(P_ref, P, nn * sizeof(f64));

    d_spdinv_reference(ref, P_ref, tmp, n, th);
    d_spdinv_th8(dst, P, n);

    report("n=32", equal_within_tol_d(ref, dst, nn) == -1);

    mempool_free(&pool);
}
#endif

static void test_syrk() {
    cout << "=== s_syrk/s_synrk correctness ===\n";
    const u64 n = 64;
    const u64 k = 64;
    const u64 nn = n * n;
    const u64 nk = n * k;

    mempool pool;
    mempool_init(&pool, (nn * 4 + nk * 2) * sizeof(f32) + 8 * 64, 1);

    f32* A = (f32*) mempool_alloc_64B_aligned(&pool, nk * sizeof(f32));
    f32* B = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));
    f32* dst_neg = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));
    f32* dst_pos = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));
    f32* ref_neg = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));
    f32* ref_pos = (f32*) mempool_alloc_64B_aligned(&pool, nn * sizeof(f32));

    for (u64 i = 0; i < n; ++i) {
        for (u64 j = 0; j < k; ++j) {
            A[to_tiled_idx(16, k, i, j)] = ((f32) ((i * 131 + j * 17) & 255) / 255.0f) - 0.5f;
        }
    }

    for (u64 i = 0; i < n; ++i) {
        for (u64 j = i; j < n; ++j) {
            f32 v = ((f32) (((i + 3) * 97 + (j + 5) * 57) & 255) / 255.0f) - 0.5f;
            B[to_tiled_idx(16, n, i, j)] = v;
            B[to_tiled_idx(16, n, j, i)] = v;
        }
    }

    s_syrk_nt_baseline(ref_neg, B, A, n, k, 16);
    s_synrk_nt_16x4_th16(dst_neg, B, A, n, k);
    report("synrk_nt_16x4_th16", equal_within_tol(ref_neg, dst_neg, nn) == -1);

    s_fma_mm_nt_baseline(ref_pos, B, A, A, n, n, k, 16);
    s_syrk_nt_16x4_th16(dst_pos, B, A, n, k);
    report("syrk_nt_16x4_th16", equal_within_tol(ref_pos, dst_pos, nn) == -1);

    mempool_free(&pool);

#if defined(__aarch64__) || defined(__arm64__) || defined(__x86_64__)
    cout << "=== d_syrk/d_synrk correctness ===\n";
    const u64 nd = 64;
    const u64 kd = 64;
    const u64 nnd = nd * nd;
    const u64 nkd = nd * kd;

    mempool pool_d;
    mempool_init(&pool_d, (nnd * 5 + nkd * 2) * sizeof(f64) + 8 * 64, 1);

    f64* Ad = (f64*) mempool_alloc_64B_aligned(&pool_d, nkd * sizeof(f64));
    f64* Bd = (f64*) mempool_alloc_64B_aligned(&pool_d, nnd * sizeof(f64));
    f64* Ad_neg = (f64*) mempool_alloc_64B_aligned(&pool_d, nkd * sizeof(f64));
    f64* dstd_neg = (f64*) mempool_alloc_64B_aligned(&pool_d, nnd * sizeof(f64));
    f64* dstd_pos = (f64*) mempool_alloc_64B_aligned(&pool_d, nnd * sizeof(f64));
    f64* refd_neg = (f64*) mempool_alloc_64B_aligned(&pool_d, nnd * sizeof(f64));
    f64* refd_pos = (f64*) mempool_alloc_64B_aligned(&pool_d, nnd * sizeof(f64));

    for (u64 i = 0; i < nd; ++i) {
        for (u64 j = 0; j < kd; ++j) {
            Ad[to_tiled_idx(8, kd, i, j)] = ((f64) ((i * 131 + j * 17) & 255) / 255.0) - 0.5;
        }
    }

    for (u64 i = 0; i < nd; ++i) {
        for (u64 j = i; j < nd; ++j) {
            f64 v = ((f64) (((i + 3) * 97 + (j + 5) * 57) & 255) / 255.0) - 0.5;
            Bd[to_tiled_idx(8, nd, i, j)] = v;
            Bd[to_tiled_idx(8, nd, j, i)] = v;
        }
    }

    for (u64 i = 0; i < nkd; ++i) Ad_neg[i] = -Ad[i];

    d_fma_mm_nt_baseline(refd_neg, Bd, Ad, Ad_neg, nd, nd, kd, 8);
    d_synrk_nt_8x4_th8(dstd_neg, Bd, Ad, nd, kd);
    report("d_synrk_nt_8x4_th8", equal_within_tol_d(refd_neg, dstd_neg, nnd) == -1);

    d_fma_mm_nt_baseline(refd_pos, Bd, Ad, Ad, nd, nd, kd, 8);
    d_syrk_nt_8x4_th8(dstd_pos, Bd, Ad, nd, kd);
    report("d_syrk_nt_8x4_th8", equal_within_tol_d(refd_pos, dstd_pos, nnd) == -1);

    mempool_free(&pool_d);
#endif
}

static void trmm_right_lower_baseline_th16(f32* dst, f32* A, f32* L, u64 n, u64 k) {
    const u64 th = 16;
    for (u64 i = 0; i < n; ++i) {
        for (u64 j = 0; j < k; ++j) {
            f32 acc = 0.0f;
            for (u64 l = j; l < k; ++l) {
                acc += A[to_tiled_idx(th, k, i, l)] * L[to_tiled_idx(th, k, l, j)];
            }
            dst[to_tiled_idx(th, k, i, j)] = acc;
        }
    }
}

#if defined(__aarch64__) || defined(__arm64__) || defined(__AVX2__)
static void trmm_right_lower_baseline_th8(f64* dst, f64* A, f64* L, u64 n, u64 k) {
    const u64 th = 8;
    for (u64 i = 0; i < n; ++i) {
        for (u64 j = 0; j < k; ++j) {
            f64 acc = 0.0;
            for (u64 l = j; l < k; ++l) {
                acc += A[to_tiled_idx(th, k, i, l)] * L[to_tiled_idx(th, k, l, j)];
            }
            dst[to_tiled_idx(th, k, i, j)] = acc;
        }
    }
}
#endif

static void test_trmm() {
    cout << "=== s_trmm correctness ===\n";
    const u64 n = 64;
    const u64 k = 64;
    const u64 nk = n * k;
    const u64 kk = k * k;

    mempool pool;
    mempool_init(&pool, (nk * 3 + kk) * sizeof(f32) + 8 * 64, 1);

    f32* A = (f32*) mempool_alloc_64B_aligned(&pool, nk * sizeof(f32));
    f32* L = (f32*) mempool_alloc_64B_aligned(&pool, kk * sizeof(f32));
    f32* dst = (f32*) mempool_alloc_64B_aligned(&pool, nk * sizeof(f32));
    f32* ref = (f32*) mempool_alloc_64B_aligned(&pool, nk * sizeof(f32));

    s_zero(A, nk);
    s_zero(L, kk);

    for (u64 i = 0; i < n; ++i) {
        for (u64 j = 0; j < k; ++j) {
            A[to_tiled_idx(16, k, i, j)] = ((f32) ((i * 97 + j * 29) & 255) / 255.0f) - 0.5f;
        }
    }

    for (u64 i = 0; i < k; ++i) {
        for (u64 j = 0; j <= i; ++j) {
            L[to_tiled_idx(16, k, i, j)] = ((f32) (((i + 5) * 131 + (j + 7) * 43) & 255) / 255.0f) - 0.5f;
        }
    }

    trmm_right_lower_baseline_th16(ref, A, L, n, k);
    s_trmm_right_lower_16x4_th16(dst, A, L, n, k);

    report("right_lower_16x4_th16", equal_within_tol(ref, dst, nk) == -1);

    mempool_free(&pool);

#if defined(__aarch64__) || defined(__arm64__) || defined(__AVX2__)
    cout << "=== d_trmm correctness ===\n";
    const u64 nd = 64;
    const u64 kd = 64;
    const u64 nkd = nd * kd;
    const u64 kkd = kd * kd;

    mempool pool_d;
    mempool_init(&pool_d, (nkd * 3 + kkd) * sizeof(f64) + 8 * 64, 1);

    f64* Ad = (f64*) mempool_alloc_64B_aligned(&pool_d, nkd * sizeof(f64));
    f64* Ld = (f64*) mempool_alloc_64B_aligned(&pool_d, kkd * sizeof(f64));
    f64* dstd = (f64*) mempool_alloc_64B_aligned(&pool_d, nkd * sizeof(f64));
    f64* refd = (f64*) mempool_alloc_64B_aligned(&pool_d, nkd * sizeof(f64));

    memset(Ad, 0, nkd * sizeof(f64));
    memset(Ld, 0, kkd * sizeof(f64));

    for (u64 i = 0; i < nd; ++i) {
        for (u64 j = 0; j < kd; ++j) {
            Ad[to_tiled_idx(8, kd, i, j)] = ((f64) ((i * 97 + j * 29) & 255) / 255.0) - 0.5;
        }
    }

    for (u64 i = 0; i < kd; ++i) {
        for (u64 j = 0; j <= i; ++j) {
            Ld[to_tiled_idx(8, kd, i, j)] = ((f64) (((i + 5) * 131 + (j + 7) * 43) & 255) / 255.0) - 0.5;
        }
    }

    trmm_right_lower_baseline_th8(refd, Ad, Ld, nd, kd);
    d_trmm_right_lower_8x4_th8(dstd, Ad, Ld, nd, kd);

    report("right_lower_8x4_th8", equal_within_tol_d(refd, dstd, nkd) == -1);

    mempool_free(&pool_d);
#endif
}

static void test_transpose_th16() {
    cout << "=== s_transpose_th16 ===\n";
    const u64 th = 16;

    struct tr_case {
        u64 n;
        u64 m;
    };
    tr_case cases[] = {{64, 64}, {64, 96}, {96, 64}};

    for (u64 ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        u64 n = cases[ci].n;
        u64 m = cases[ci].m;
        u64 src_elems = n * m;
        u64 dst_elems = m * n;

        mempool pool;
        mempool_init(&pool, (src_elems + 2 * dst_elems) * sizeof(f32) + 8 * 64, 1);

        f32* src = (f32*) mempool_alloc_64B_aligned(&pool, src_elems * sizeof(f32));
        f32* dst = (f32*) mempool_alloc_64B_aligned(&pool, dst_elems * sizeof(f32));
        f32* ref = (f32*) mempool_alloc_64B_aligned(&pool, dst_elems * sizeof(f32));

        for (u64 i = 0; i < src_elems; i++) src[i] = (f32) rand() / RAND_MAX - 0.5f;

        memset(ref, 0, dst_elems * sizeof(f32));
        memset(dst, 0, dst_elems * sizeof(f32));
        s_transpose_reference(ref, src, n, m, th);
        s_transpose_th16(dst, src, n, m);

        char label[64];
        snprintf(label, sizeof(label), "n=%3lu m=%3lu", (unsigned long) n, (unsigned long) m);
        report(label, equal_within_tol(ref, dst, dst_elems) == -1);

        mempool_free(&pool);
    }
}

int main() {
    srand(0);

    cout << "============================\n"
         << "  Test Runner\n"
         << "============================\n\n";

    test_identity_th8();
    cout << "\n";
    test_identity_th16();
    cout << "\n";

    test_add();
    cout << "\n";
    test_axpy();
    cout << "\n";
    test_fp32memcpy();
    cout << "\n";
    test_zero();
    cout << "\n";
    test_scalar_multiply();
    cout << "\n";
    test_patch_chol_diag_th8();
    cout << "\n";
    test_patch_chol_diag_th16();
    cout << "\n";
#if defined(__aarch64__) || defined(__arm64__) || defined(__AVX2__)
    test_d_identity_th8();
    cout << "\n";
    test_d_add();
    cout << "\n";
    test_d_axpy();
    cout << "\n";
    test_d_memcpy();
    cout << "\n";
    test_d_zero();
    cout << "\n";
    test_d_scalar_multiply();
    cout << "\n";
    test_d_patch_chol_diag_th8();
    cout << "\n";
    test_d_transpose_th8();
    cout << "\n";
#endif

    test_fma_mv();
    cout << "\n";
#if defined(__aarch64__) || defined(__arm64__) || defined(__AVX2__)
    test_d_fma_mv();
    cout << "\n";
#endif
    test_fma_mm();
    cout << "\n";
#if defined(__aarch64__) || defined(__arm64__) || defined(__AVX2__)
    test_d_fma_mm();
    cout << "\n";
#endif
    test_cholesky();
    cout << "\n";
#if defined(__aarch64__) || defined(__arm64__)
    test_d_cholesky();
    cout << "\n";
#endif
    test_trsm_right_th16();
    cout << "\n";
#if defined(__aarch64__) || defined(__arm64__)
    test_d_trsm_right_th8();
    cout << "\n";
#endif
    test_trsv();
    cout << "\n";
    test_spdinv_UUt();
    cout << "\n";
#if defined(__aarch64__) || defined(__arm64__)
    test_d_spdinv_UUt();
    cout << "\n";
#endif
    test_spdinv();
    cout << "\n";
#if defined(__aarch64__) || defined(__arm64__)
    test_d_spdinv();
    cout << "\n";
#endif
    test_syrk();
    cout << "\n";
    test_trmm();
    cout << "\n";
    test_transpose_th16();

    cout << "\n============================\n"
         << "  " << tests_passed << "/" << tests_run << " tests passed\n"
         << "============================\n";

    return (tests_passed == tests_run) ? 0 : 1;
}
