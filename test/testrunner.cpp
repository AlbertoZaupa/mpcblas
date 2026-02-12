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
        mempool_init(&pool, 2 * nbytes + 64);

        f32* buf = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);
        f32* ref = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);

        // Poison destination so we can detect missed writes
        memset(buf, 0xCC, nbytes);

        materialize_identity_th8(buf, n);
        build_reference_identity(ref, n, 8);

        char label[64];
        snprintf(label, sizeof(label), "th8  n=%3lu", n);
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
        mempool_init(&pool, 2 * nbytes + 128);

        f32* buf = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);
        f32* ref = (f32*) mempool_alloc_64B_aligned(&pool, nbytes);

        memset(buf, 0xCC, nbytes);

        materialize_identity_th16(buf, n);
        build_reference_identity(ref, n, 16);

        char label[64];
        snprintf(label, sizeof(label), "th16 n=%3lu", n);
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
// TRSM right tests  (X L' = B)
// ---------------------------------------------------------------------------

static void test_trsm_right_th16() {
    cout << "=== trsm_right_th16 ===\n";
    const u64 th = 16;

    for (u64 n = 32; n <= 256; n += 32) {
        for (u64 m = n; m <= 256; m += 32) {
            u64 L_elems  = m * m;
            u64 BX_elems = n * m;
            u64 pool_sz  = (L_elems * 3 + BX_elems * 4) * sizeof(f32) + 7 * 64;

            mempool pool;
            mempool_init(&pool, pool_sz);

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
            fma_mm_nt_baseline(P, H, H, m, m, m, th);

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
            snprintf(label, sizeof(label), "n=%3lu m=%3lu", n, m);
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

            u64 pool_sz = (src_elems + dst_elems * 2) * sizeof(f32) + 3 * 64;

            mempool pool;
            mempool_init(&pool, pool_sz);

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
            snprintf(label, sizeof(label), "n=%3lu m=%3lu", n, m);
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
    test_trsm_right_th16();
    cout << "\n";
    test_transpose_th16();

    cout << "\n============================\n"
         << "  " << tests_passed << "/" << tests_run << " tests passed\n"
         << "============================\n";

    return (tests_passed == tests_run) ? 0 : 1;
}
