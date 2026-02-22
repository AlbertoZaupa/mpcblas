#include <iostream>
#include <cstring>
#include <linalg.h>
#include <utils.h>

using namespace std;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

static int tests_run    = 0;
static int tests_passed = 0;

static void report(const char* name, bool pass) {
    tests_run++;
    if (pass) tests_passed++;
    cout << "  " << name << ": " << (pass ? "PASS" : "FAIL") << "\n";
}

// Build a reference identity matrix in tiled format using the scalar
// helper already present in the codebase (to_tiled_idx from utils.c).
static void build_reference_identity(f32* dst, u64 n, u64 th) {
    memset(dst, 0, n * n * sizeof(f32));
    for (u64 i = 0; i < n; i++)
        dst[to_tiled_idx(th, n, i, i)] = 1.0f;
}

// ---------------------------------------------------------------------------
// Identity-materialisation tests
// ---------------------------------------------------------------------------

static void test_identity_th8() {
    cout << "=== materialize_identity_th8 ===\n";
    u64 sizes[] = {8, 16, 24, 32, 64, 128};

    for (u64 s = 0; s < sizeof(sizes)/sizeof(sizes[0]); s++) {
        u64 n = sizes[s];
        u64 nbytes = n * n * sizeof(f32);

        mempool pool;
        mempool_init(&pool, 2 * nbytes + 8 * 64, 1);

        f32* buf = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);
        f32* ref = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);

        // Poison destination so we can detect missed writes
        memset(buf, 0xCC, nbytes);

        materialize_identity_th8(buf, n);
        build_reference_identity(ref, n, 8);

        char label[64];
        snprintf(label, sizeof(label), "th8  n=%3lu", (unsigned long)n);
        i32 cmp = equal_within_tol(buf, ref, n * n);
        if (cmp != -1) {
            u64 row, col;
            linear_tiled_idx_to_row_major(8, n, (u64)cmp, &row, &col);
            cout << "    first mismatch at linear idx " << cmp
                 << " (row=" << row << ", col=" << col
                 << "): got " << buf[cmp]
                 << ", expected " << ref[cmp] << "\n";
        }
        report(label, cmp == -1);

        mempool_free(&pool);
    }
}

static void test_identity_th16() {
    cout << "=== materialize_identity_th16 ===\n";
    u64 sizes[] = {16, 32, 48, 64, 128};

    for (u64 s = 0; s < sizeof(sizes)/sizeof(sizes[0]); s++) {
        u64 n = sizes[s];
        u64 nbytes = n * n * sizeof(f32);

        mempool pool;
        mempool_init(&pool, 2 * nbytes + 8 * 64, 1);

        f32* buf = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);
        f32* ref = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);

        memset(buf, 0xCC, nbytes);

        materialize_identity_th16(buf, n);
        build_reference_identity(ref, n, 16);

        char label[64];
        snprintf(label, sizeof(label), "th16 n=%3lu", (unsigned long)n);
        i32 cmp = equal_within_tol(buf, ref, n * n);
        if (cmp != -1) {
            u64 row, col;
            linear_tiled_idx_to_row_major(16, n, (u64)cmp, &row, &col);
            cout << "    first mismatch at linear idx " << cmp
                 << " (row=" << row << ", col=" << col
                 << "): got " << buf[cmp]
                 << ", expected " << ref[cmp] << "\n";
        }
        report(label, cmp == -1);

        mempool_free(&pool);
    }
}

// ---------------------------------------------------------------------------
// Vector utility tests
// ---------------------------------------------------------------------------

static void test_add() {
    cout << "=== add ===\n";
    u64 sizes[] = {1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 96, 127, 128, 256, 512};

    for (u64 si = 0; si < sizeof(sizes)/sizeof(sizes[0]); si++) {
        u64 n = sizes[si];
        u64 nbytes = n * sizeof(f32);

        mempool pool;
        mempool_init(&pool, 4 * nbytes + 8 * 64, 1);

        f32* x     = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);
        f32* y     = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);
        f32* x_ref = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);
        f32* y_ref = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);

        for (u64 i = 0; i < n; i++) {
            x[i] = (f32) rand() / RAND_MAX;
            y[i] = (f32) rand() / RAND_MAX;
        }
        memcpy(x_ref, x, nbytes);
        memcpy(y_ref, y, nbytes);

        for (u64 i = 0; i < n; i++) x_ref[i] = x_ref[i] + y_ref[i];

        add(x, y, n);

        char label[64];
        snprintf(label, sizeof(label), "n=%3lu", (unsigned long)n);
        i32 cmp = equal_within_tol(x, x_ref, n);
        if (cmp != -1) {
            cout << "    first mismatch at idx " << cmp
                 << ": got " << x[cmp]
                 << ", expected " << x_ref[cmp] << "\n";
        }
        report(label, cmp == -1);

        mempool_free(&pool);
    }
}

static void test_axpy() {
    cout << "=== axpy ===\n";
    u64 sizes[] = {1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 96, 127, 128, 256, 512};

    for (u64 si = 0; si < sizeof(sizes)/sizeof(sizes[0]); si++) {
        u64 n = sizes[si];
        u64 nbytes = n * sizeof(f32);
        f32 a = 1.75f;
        f32 b = -0.5f;

        mempool pool;
        mempool_init(&pool, 4 * nbytes + 8 * 64, 1);

        f32* x     = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);
        f32* y     = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);
        f32* x_ref = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);
        f32* y_ref = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);

        for (u64 i = 0; i < n; i++) {
            x[i] = (f32) rand() / RAND_MAX;
            y[i] = (f32) rand() / RAND_MAX;
        }
        memcpy(x_ref, x, nbytes);
        memcpy(y_ref, y, nbytes);

        for (u64 i = 0; i < n; i++) y_ref[i] = a * x_ref[i] + b * y_ref[i];

        axpy(x, y, a, b, n);

        char label[64];
        snprintf(label, sizeof(label), "n=%3lu", (unsigned long)n);
        i32 cmp = equal_within_tol(y, y_ref, n);
        if (cmp != -1) {
            cout << "    first mismatch at idx " << cmp
                 << ": got " << y[cmp]
                 << ", expected " << y_ref[cmp] << "\n";
        }
        report(label, cmp == -1);

        mempool_free(&pool);
    }
}

static void test_fp32memcpy() {
    cout << "=== fp32memcpy ===\n";
    u64 sizes[] = {1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 96, 127, 128, 1024};

    for (u64 si = 0; si < sizeof(sizes)/sizeof(sizes[0]); si++) {
        u64 n = sizes[si];
        u64 nbytes = n * sizeof(f32);

        mempool pool;
        mempool_init(&pool, 4 * nbytes + 8 * 64, 1);

        f32* src      = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);
        f32* dst      = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);
        f32* src_copy = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);
        f32* ref      = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);

        for (u64 i = 0; i < n; i++) src[i] = (f32) rand() / RAND_MAX;

        memcpy(src_copy, src, nbytes);
        memcpy(ref, src, nbytes);
        memset(dst, 0xCC, nbytes);

        fp32memcpy(dst, src, n);

        char label_dst[64];
        snprintf(label_dst, sizeof(label_dst), "dst n=%4lu", (unsigned long)n);
        i32 cmp_dst = equal_within_tol(dst, ref, n);
        if (cmp_dst != -1) {
            cout << "    dst mismatch at idx " << cmp_dst
                 << ": got " << dst[cmp_dst]
                 << ", expected " << ref[cmp_dst] << "\n";
        }
        report(label_dst, cmp_dst == -1);

        char label_src[64];
        snprintf(label_src, sizeof(label_src), "src n=%4lu", (unsigned long)n);
        i32 cmp_src = equal_within_tol(src, src_copy, n);
        if (cmp_src != -1) {
            cout << "    src mismatch at idx " << cmp_src
                 << ": got " << src[cmp_src]
                 << ", expected " << src_copy[cmp_src] << "\n";
        }
        report(label_src, cmp_src == -1);

        mempool_free(&pool);
    }
}

static void test_zero() {
    cout << "=== zero ===\n";
    u64 sizes[] = {1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 1024};

    for (u64 si = 0; si < sizeof(sizes)/sizeof(sizes[0]); si++) {
        u64 n = sizes[si];
        u64 nbytes = n * sizeof(f32);

        mempool pool;
        mempool_init(&pool, nbytes + 8 * 64, 1);

        f32* dst = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);
        for (u64 i = 0; i < n; i++) dst[i] = (f32) rand() / RAND_MAX;

        zero(dst, n);

        bool ok = true;
        i32 mismatch = -1;
        for (u64 i = 0; i < n; ++i) {
            if (dst[i] != 0.0f) {
                ok = false;
                mismatch = (i32) i;
                break;
            }
        }

        char label[64];
        snprintf(label, sizeof(label), "n=%4lu", (unsigned long)n);
        if (!ok) {
            cout << "    mismatch at idx " << mismatch
                 << ": got " << dst[mismatch]
                 << ", expected 0\n";
        }
        report(label, ok);

        mempool_free(&pool);
    }
}

static void test_scalar_multiply() {
    cout << "=== scalar_multiply ===\n";
    u64 sizes[] = {1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 96, 127, 128, 192, 256, 512, 1024};
    f32 scalars[] = {0.0f, 1.0f, -1.5f, 2.25f};

    for (u64 si = 0; si < sizeof(sizes)/sizeof(sizes[0]); si++) {
        for (u64 ai = 0; ai < sizeof(scalars)/sizeof(scalars[0]); ai++) {
            u64 n = sizes[si];
            f32 a = scalars[ai];
            u64 nbytes = n * sizeof(f32);

            mempool pool;
            mempool_init(&pool, 3 * nbytes + 8 * 64, 1);

            f32* dst = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);
            f32* in  = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);
            f32* ref = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);

            for (u64 i = 0; i < n; i++) dst[i] = (f32) rand() / RAND_MAX;

            memcpy(in, dst, nbytes);
            for (u64 i = 0; i < n; i++) ref[i] = in[i] * a;

            scalar_multiply(dst, a, n);

            char label[96];
            snprintf(label, sizeof(label), "n=%4lu a=% .2f", (unsigned long)n, a);
            i32 cmp = equal_within_tol(dst, ref, n);
            if (cmp != -1) {
                cout << "    mismatch at idx " << cmp
                     << ": got " << dst[cmp]
                     << ", expected " << ref[cmp] << "\n";
            }
            report(label, cmp == -1);

            mempool_free(&pool);
        }
    }
}

static void test_patch_chol_diag_th16() {
    cout << "=== patch_chol_diag_th16 ===\n";
    const u64 th = 16;
    u64 sizes[] = {16, 32, 64, 128};

    for (u64 si = 0; si < sizeof(sizes)/sizeof(sizes[0]); si++) {
        u64 n = sizes[si];
        u64 nn = n * n;
        u64 nbytes = nn * sizeof(f32);

        mempool pool;
        mempool_init(&pool, 3 * nbytes + 8 * 64, 1);

        f32* L   = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);
        f32* ref = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);
        f32* in  = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);

        for (u64 i = 0; i < nn; i++) {
            f32 v = ((f32) rand() / RAND_MAX) - 0.5f;
            L[i] = v;
            ref[i] = v;
        }

        // Populate diagonal entries as inverse diagonals.
        for (u64 i = 0; i < n; i++) {
            u64 idx = to_tiled_idx(th, n, i, i);
            f32 diag = 0.5f + (f32) rand() / RAND_MAX;
            L[idx] = 1.0f / diag;
            ref[idx] = diag;
        }
        fp32memcpy(in, L, nn);

        patch_chol_diag_th16(L, n);

        char label[64];
        snprintf(label, sizeof(label), "n=%3lu", (unsigned long)n);
        i32 cmp = equal_within_tol(L, ref, nn);
        if (cmp != -1) {
            u64 row, col;
            linear_tiled_idx_to_row_major(th, n, (u64)cmp, &row, &col);
            cout << "    first mismatch at linear idx " << cmp
                 << " (row=" << row << ", col=" << col
                 << "): got " << L[cmp]
                 << ", expected " << ref[cmp]
                 << " (in was " << in[cmp] << ")\n";
        }
        report(label, cmp == -1);

        mempool_free(&pool);
    }
}

// ---------------------------------------------------------------------------
// TRSM right tests  (X L' = B)
// ---------------------------------------------------------------------------

static void test_trsm_right_th16() {
    cout << "=== trsm_right_th16 ===\n";
    const u64 th = 16;

    for (u64 n = 32; n <= 256; n += 32) {
        for (u64 m = n; m <= 256; m += 32) {
            u64 L_elems  = m * m;
            u64 BX_elems = n * m;
            u64 pool_sz  = (L_elems * 3 + BX_elems * 4) * sizeof(f32);

            mempool pool;
            mempool_init(&pool, pool_sz + 8 * 64, 1);

            f32* H      = (f32*) mempool_alloc_64B_aligned(&pool, L_elems  * sizeof(f32));
            f32* P      = (f32*) mempool_alloc_64B_aligned(&pool, L_elems  * sizeof(f32));
            f32* L      = (f32*) mempool_alloc_64B_aligned(&pool, L_elems  * sizeof(f32));
            f32* B      = (f32*) mempool_alloc_64B_aligned(&pool, BX_elems * sizeof(f32));
            f32* B_copy = (f32*) mempool_alloc_64B_aligned(&pool, BX_elems * sizeof(f32));
            f32* X      = (f32*) mempool_alloc_64B_aligned(&pool, BX_elems * sizeof(f32));
            f32* X_ref  = (f32*) mempool_alloc_64B_aligned(&pool, BX_elems * sizeof(f32));

            // Build random PD matrix P = H H^T + I
            for (u64 i = 0; i < L_elems; i++) H[i] = (f32) rand() / RAND_MAX;
            materialize_identity_th16(P, n);
            fma_mm_nt_baseline(P, P, H, H, m, m, m, th);

            // Cholesky factor
            memset(L, 0, L_elems * sizeof(f32));
            cholesky_reference(L, P, m, th);

            // Random right-hand side
            for (u64 i = 0; i < BX_elems; i++) B[i] = (f32) rand() / RAND_MAX;
            memcpy(B_copy, B, BX_elems * sizeof(f32));

            // Reference solve
            memset(X_ref, 0, BX_elems * sizeof(f32));
            trsm_right_lower_t_reference(B, X_ref, L, n, m, th);

            // Optimised solve
            memset(X, 0, BX_elems * sizeof(f32));
            trsm_right_lower_t_th16(B_copy, X, L, n, m);

            char label[64];
            snprintf(label, sizeof(label), "n=%3lu m=%3lu", (unsigned long) n, (unsigned long) m);
            i32 cmp = equal_within_tol(X_ref, X, BX_elems);
            if (cmp != -1) {
                u64 row, col;
                linear_tiled_idx_to_row_major(th, m, (u64)cmp, &row, &col);
                cout << "    first mismatch at linear idx " << cmp
                     << " (row=" << row << ", col=" << col
                     << "): got " << X[cmp]
                     << ", expected " << X_ref[cmp] << "\n";
            }
            report(label, cmp == -1);

            mempool_free(&pool);
        }
    }
}

// ---------------------------------------------------------------------------
// Transpose tests  (TH=16)
// ---------------------------------------------------------------------------

static void test_transpose_th16() {
    cout << "=== transpose_th16 ===\n";
    const u64 th = 16;

    // Test square and rectangular sizes
    u64 row_sizes[] = {16, 32, 48, 64, 128};
    u64 col_sizes[] = {16, 32, 48, 64, 128};

    for (u64 ri = 0; ri < sizeof(row_sizes)/sizeof(row_sizes[0]); ri++) {
        for (u64 ci = 0; ci < sizeof(col_sizes)/sizeof(col_sizes[0]); ci++) {
            u64 n = row_sizes[ri];
            u64 m = col_sizes[ci];
            u64 src_elems = n * m;
            u64 dst_elems = m * n;  // same count

            u64 pool_sz = (src_elems + dst_elems * 2) * sizeof(f32);

            mempool pool;
            mempool_init(&pool, pool_sz, 1);

            f32* src = (f32*) mempool_alloc_64B_aligned(&pool, src_elems * sizeof(f32));
            f32* dst = (f32*) mempool_alloc_64B_aligned(&pool, dst_elems * sizeof(f32));
            f32* ref = (f32*) mempool_alloc_64B_aligned(&pool, dst_elems * sizeof(f32));

            // Fill src with random data
            for (u64 i = 0; i < src_elems; i++)
                src[i] = (f32) rand() / RAND_MAX;

            // Reference transpose
            memset(ref, 0, dst_elems * sizeof(f32));
            transpose_reference(ref, src, n, m, th);

            // Optimised transpose
            memset(dst, 0xCC, dst_elems * sizeof(f32));
            transpose_th16(dst, src, n, m);

            char label[64];
            snprintf(label, sizeof(label), "n=%3lu m=%3lu", (unsigned long)n, (unsigned long)m);
            i32 cmp = equal_within_tol(ref, dst, dst_elems);
            if (cmp != -1) {
                u64 row, col;
                linear_tiled_idx_to_row_major(th, n, (u64)cmp, &row, &col);
                cout << "    first mismatch at linear idx " << cmp
                     << " (row=" << row << ", col=" << col
                     << "): got " << dst[cmp]
                     << ", expected " << ref[cmp] << "\n";
            }
            report(label, cmp == -1);

            mempool_free(&pool);
        }
    }
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

int main() {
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
    test_patch_chol_diag_th16();
    cout << "\n";
    test_trsm_right_th16();
    cout << "\n";
    test_transpose_th16();

    cout << "\n============================\n"
         << "  " << tests_passed << "/" << tests_run << " tests passed\n"
         << "============================\n";

    return (tests_passed == tests_run) ? 0 : 1;
}
