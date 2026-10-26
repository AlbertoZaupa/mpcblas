#include <linalg.h>
#include <math.h>
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif
#ifdef __AVX2__
#include <immintrin.h>
#endif

extern void d_transpose_dst_strided_th8(f64*, f64*, u64, u64, u64);
extern void d_trsm_rlt_8x8_th8(f64*, f64*, f64*, u64, u64);
extern void d_lu_rank8_update(f64*, f64*, f64*, u64, u64);
extern void d_lu_spd_kernel_8x8(f64*, f64*, f64*);

static inline u64 d_lu_idx_th8(u64 ncols, u64 row, u64 col) {
	u64 tile_idx = row >> 3;
	u64 row_rem = row & 7;
	return (tile_idx * 8 * ncols) + (col * 8) + row_rem;
}

#ifdef __AVX2__
/* Tile row padding is allocated even for an edge. Solving all eight lanes
 * keeps the existing panel kernel on the fast path; padding lanes never
 * participate in a pivot or in a valid trailing element. */
static void d_lu_solve_edge_panel_th8(f64* L, f64* U, f64* H, u64 n,
                                      u64 panel0, u64 edge0, u64 edge_rows) {
    u64 TS = n * 8;
    u64 diag = (panel0 >> 3) * TS + panel0 * 8;
    u64 edge = (edge0 >> 3) * TS + panel0 * 8;
    (void)edge_rows;
    d_trsm_rlt_8x8_th8(L + diag, U + edge, U + edge, 1, TS);
    d_trsm_rlt_8x8_th8(U + diag, H + edge, L + edge, 1, TS);
}

/* Constant column counts let GCC keep up to eight accumulators in registers.
 * Only actual columns are accessed; the final tile's row padding is allowed.
 * U points at consecutive rows of the transposed upper panel. */
static inline __attribute__((always_inline))
void d_lu_update_edge_block_avx2(f64* H, const f64* L, const f64* U, u64 cols) {
    __m256d lo[4], hi[4];
    for (u64 c = 0; c < cols; ++c) {
        lo[c] = _mm256_loadu_pd(H + c * 8);
        hi[c] = _mm256_loadu_pd(H + c * 8 + 4);
    }
    for (u64 k = 0; k < 8; ++k) {
        __m256d l0 = _mm256_loadu_pd(L + k * 8);
        __m256d l1 = _mm256_loadu_pd(L + k * 8 + 4);
        for (u64 c = 0; c < cols; ++c) {
            __m256d u = _mm256_set1_pd(U[k * 8 + c]);
            lo[c] = _mm256_fnmadd_pd(l0, u, lo[c]);
            hi[c] = _mm256_fnmadd_pd(l1, u, hi[c]);
        }
    }
    for (u64 c = 0; c < cols; ++c) {
        _mm256_storeu_pd(H + c * 8, lo[c]);
        _mm256_storeu_pd(H + c * 8 + 4, hi[c]);
    }
}

static void d_lu_update_edge_trailing_th8(f64* L, f64* U, f64* H, u64 n,
                                          u64 panel0, u64 trailing0, u64 edge0) {
    u64 TS = n * 8;
    u64 edge_base = (edge0 >> 3) * TS;
    /* Right strip, including the bottom-right corner. */
    for (u64 t = trailing0 >> 3; t <= edge0 >> 3; ++t) {
        f64* h = H + t * TS + edge0 * 8;
        const f64* l = L + t * TS + panel0 * 8;
        const f64* u = U + edge_base + panel0 * 8;
        u64 cols = n - edge0;
        if (cols >= 4) {
            d_lu_update_edge_block_avx2(h, l, u, 4);
            h += 32;
            u += 4;
            cols -= 4;
        }
        switch (cols) {
        case 3: d_lu_update_edge_block_avx2(h, l, u, 3); break;
        case 2: d_lu_update_edge_block_avx2(h, l, u, 2); break;
        case 1: d_lu_update_edge_block_avx2(h, l, u, 1); break;
        }
    }
    /* Bottom strip, excluding the corner already updated above. */
    const f64* l = L + edge_base + panel0 * 8;
    for (u64 c = trailing0; c < edge0; c += 4) {
        const f64* u = U + (c >> 3) * TS + panel0 * 8 + (c & 7);
        d_lu_update_edge_block_avx2(H + edge_base + c * 8, l, u, 4);
    }
}
#else
static void d_lu_solve_edge_panel_th8(f64* L, f64* U, f64* H, u64 n,
                                      u64 panel0, u64 edge0, u64 edge_rows) {
#ifdef __ARM_NEON
	u64 TS = n << 3;
	u64 panel_base = (panel0 >> 3) * TS + panel0 * 8;
	u64 edge_base = (edge0 >> 3) * TS;
	f64* L_diag = L + panel_base;
	f64* U_diag = U + panel_base;

	for (u64 c = 0; c < 8; ++c) {
		f64* l_col = L + edge_base + (panel0 + c) * 8;
		f64* u_col = U + edge_base + (panel0 + c) * 8;
		u64 rr = 0;

		for (; rr + 1 < edge_rows; rr += 2) {
			float64x2_t sum_l = vld1q_f64(H + edge_base + (panel0 + c) * 8 + rr);
			float64x2_t sum_u = vld1q_f64(u_col + rr);

			for (u64 p = 0; p < c; ++p) {
				sum_l = vfmsq_n_f64(sum_l,
				                    vld1q_f64(L + edge_base + (panel0 + p) * 8 + rr),
				                    U_diag[p * 8 + c]);
				sum_u = vfmsq_n_f64(sum_u,
				                    vld1q_f64(U + edge_base + (panel0 + p) * 8 + rr),
				                    L_diag[p * 8 + c]);
			}

			sum_l = vmulq_n_f64(sum_l, U_diag[c * 8 + c]);
			sum_u = vmulq_n_f64(sum_u, L_diag[c * 8 + c]);
			vst1q_f64(l_col + rr, sum_l);
			vst1q_f64(u_col + rr, sum_u);
		}

		for (; rr < edge_rows; ++rr) {
			f64 sum_l = H[edge_base + (panel0 + c) * 8 + rr];
			f64 sum_u = u_col[rr];

			for (u64 p = 0; p < c; ++p) {
				sum_l -= L[edge_base + (panel0 + p) * 8 + rr] * U_diag[p * 8 + c];
				sum_u -= U[edge_base + (panel0 + p) * 8 + rr] * L_diag[p * 8 + c];
			}

			l_col[rr] = sum_l * U_diag[c * 8 + c];
			u_col[rr] = sum_u * L_diag[c * 8 + c];
		}
	}
#else
	for (u64 r = edge0; r < edge0 + edge_rows; ++r) {
		for (u64 c = 0; c < 8; ++c) {
			u64 col = panel0 + c;
			f64 sum_l = H[d_lu_idx_th8(n, r, col)];
			f64 sum_u = U[d_lu_idx_th8(n, r, col)];

			for (u64 p = 0; p < c; ++p) {
				u64 pcol = panel0 + p;
				sum_l -= L[d_lu_idx_th8(n, r, pcol)] * U[d_lu_idx_th8(n, col, pcol)];
				sum_u -= U[d_lu_idx_th8(n, r, pcol)] * L[d_lu_idx_th8(n, col, pcol)];
			}

			L[d_lu_idx_th8(n, r, col)] = sum_l * U[d_lu_idx_th8(n, col, col)];
			U[d_lu_idx_th8(n, r, col)] = sum_u * L[d_lu_idx_th8(n, col, col)];
		}
	}
#endif
}

static inline void d_lu_update_col_rows_th8(f64* h, f64* l, u64 rows,
                                            f64 u0, f64 u1, f64 u2, f64 u3,
                                            f64 u4, f64 u5, f64 u6, f64 u7) {
#ifdef __ARM_NEON
	u64 rr = 0;

	for (; rr + 1 < rows; rr += 2) {
		float64x2_t acc = vld1q_f64(h + rr);
		acc = vfmsq_n_f64(acc, vld1q_f64(l + 0 * 8 + rr), u0);
		acc = vfmsq_n_f64(acc, vld1q_f64(l + 1 * 8 + rr), u1);
		acc = vfmsq_n_f64(acc, vld1q_f64(l + 2 * 8 + rr), u2);
		acc = vfmsq_n_f64(acc, vld1q_f64(l + 3 * 8 + rr), u3);
		acc = vfmsq_n_f64(acc, vld1q_f64(l + 4 * 8 + rr), u4);
		acc = vfmsq_n_f64(acc, vld1q_f64(l + 5 * 8 + rr), u5);
		acc = vfmsq_n_f64(acc, vld1q_f64(l + 6 * 8 + rr), u6);
		acc = vfmsq_n_f64(acc, vld1q_f64(l + 7 * 8 + rr), u7);
		vst1q_f64(h + rr, acc);
	}

	if (rr == rows) return;
	f64* h_tail = h + rr;
	f64* l_tail = l + rr;
	f64 acc = h_tail[0];
	acc -= l_tail[0 * 8] * u0;
	acc -= l_tail[1 * 8] * u1;
	acc -= l_tail[2 * 8] * u2;
	acc -= l_tail[3 * 8] * u3;
	acc -= l_tail[4 * 8] * u4;
	acc -= l_tail[5 * 8] * u5;
	acc -= l_tail[6 * 8] * u6;
	acc -= l_tail[7 * 8] * u7;
	h_tail[0] = acc;
#else
	for (u64 rr = 0; rr < rows; ++rr) {
		f64 acc = h[rr];
		acc -= l[0 * 8 + rr] * u0;
		acc -= l[1 * 8 + rr] * u1;
		acc -= l[2 * 8 + rr] * u2;
		acc -= l[3 * 8 + rr] * u3;
		acc -= l[4 * 8 + rr] * u4;
		acc -= l[5 * 8 + rr] * u5;
		acc -= l[6 * 8 + rr] * u6;
		acc -= l[7 * 8 + rr] * u7;
		h[rr] = acc;
	}
#endif
}

static inline void d_lu_update_2cols_rows_th8(f64* h0, f64* h1, f64* l, u64 rows,
                                              f64 u00, f64 u01, f64 u02, f64 u03,
                                              f64 u04, f64 u05, f64 u06, f64 u07,
                                              f64 u10, f64 u11, f64 u12, f64 u13,
                                              f64 u14, f64 u15, f64 u16, f64 u17) {
#ifdef __ARM_NEON
	u64 rr = 0;

	for (; rr + 1 < rows; rr += 2) {
		float64x2_t acc0 = vld1q_f64(h0 + rr);
		float64x2_t acc1 = vld1q_f64(h1 + rr);
		float64x2_t lv = vld1q_f64(l + 0 * 8 + rr);
		acc0 = vfmsq_n_f64(acc0, lv, u00);
		acc1 = vfmsq_n_f64(acc1, lv, u10);
		lv = vld1q_f64(l + 1 * 8 + rr);
		acc0 = vfmsq_n_f64(acc0, lv, u01);
		acc1 = vfmsq_n_f64(acc1, lv, u11);
		lv = vld1q_f64(l + 2 * 8 + rr);
		acc0 = vfmsq_n_f64(acc0, lv, u02);
		acc1 = vfmsq_n_f64(acc1, lv, u12);
		lv = vld1q_f64(l + 3 * 8 + rr);
		acc0 = vfmsq_n_f64(acc0, lv, u03);
		acc1 = vfmsq_n_f64(acc1, lv, u13);
		lv = vld1q_f64(l + 4 * 8 + rr);
		acc0 = vfmsq_n_f64(acc0, lv, u04);
		acc1 = vfmsq_n_f64(acc1, lv, u14);
		lv = vld1q_f64(l + 5 * 8 + rr);
		acc0 = vfmsq_n_f64(acc0, lv, u05);
		acc1 = vfmsq_n_f64(acc1, lv, u15);
		lv = vld1q_f64(l + 6 * 8 + rr);
		acc0 = vfmsq_n_f64(acc0, lv, u06);
		acc1 = vfmsq_n_f64(acc1, lv, u16);
		lv = vld1q_f64(l + 7 * 8 + rr);
		acc0 = vfmsq_n_f64(acc0, lv, u07);
		acc1 = vfmsq_n_f64(acc1, lv, u17);
		vst1q_f64(h0 + rr, acc0);
		vst1q_f64(h1 + rr, acc1);
	}

	if (rr == rows) return;
	f64* l_tail = l + rr;
	f64 acc0 = h0[rr];
	f64 acc1 = h1[rr];
	acc0 -= l_tail[0 * 8] * u00;
	acc1 -= l_tail[0 * 8] * u10;
	acc0 -= l_tail[1 * 8] * u01;
	acc1 -= l_tail[1 * 8] * u11;
	acc0 -= l_tail[2 * 8] * u02;
	acc1 -= l_tail[2 * 8] * u12;
	acc0 -= l_tail[3 * 8] * u03;
	acc1 -= l_tail[3 * 8] * u13;
	acc0 -= l_tail[4 * 8] * u04;
	acc1 -= l_tail[4 * 8] * u14;
	acc0 -= l_tail[5 * 8] * u05;
	acc1 -= l_tail[5 * 8] * u15;
	acc0 -= l_tail[6 * 8] * u06;
	acc1 -= l_tail[6 * 8] * u16;
	acc0 -= l_tail[7 * 8] * u07;
	acc1 -= l_tail[7 * 8] * u17;
	h0[rr] = acc0;
	h1[rr] = acc1;
#else
	d_lu_update_col_rows_th8(h0, l, rows, u00, u01, u02, u03, u04, u05, u06, u07);
	d_lu_update_col_rows_th8(h1, l, rows, u10, u11, u12, u13, u14, u15, u16, u17);
#endif
}

static inline void d_lu_update_4cols_rows_th8(f64* h0, f64* h1, f64* h2, f64* h3,
                                              f64* l, u64 rows,
                                              f64 u00, f64 u01, f64 u02, f64 u03,
                                              f64 u04, f64 u05, f64 u06, f64 u07,
                                              f64 u10, f64 u11, f64 u12, f64 u13,
                                              f64 u14, f64 u15, f64 u16, f64 u17,
                                              f64 u20, f64 u21, f64 u22, f64 u23,
                                              f64 u24, f64 u25, f64 u26, f64 u27,
                                              f64 u30, f64 u31, f64 u32, f64 u33,
                                              f64 u34, f64 u35, f64 u36, f64 u37) {
#ifdef __ARM_NEON
	u64 rr = 0;
	for (; rr + 1 < rows; rr += 2) {
		float64x2_t acc0 = vld1q_f64(h0 + rr);
		float64x2_t acc1 = vld1q_f64(h1 + rr);
		float64x2_t acc2 = vld1q_f64(h2 + rr);
		float64x2_t acc3 = vld1q_f64(h3 + rr);
		float64x2_t lv = vld1q_f64(l + 0 * 8 + rr);
		acc0 = vfmsq_n_f64(acc0, lv, u00);
		acc1 = vfmsq_n_f64(acc1, lv, u10);
		acc2 = vfmsq_n_f64(acc2, lv, u20);
		acc3 = vfmsq_n_f64(acc3, lv, u30);
		lv = vld1q_f64(l + 1 * 8 + rr);
		acc0 = vfmsq_n_f64(acc0, lv, u01);
		acc1 = vfmsq_n_f64(acc1, lv, u11);
		acc2 = vfmsq_n_f64(acc2, lv, u21);
		acc3 = vfmsq_n_f64(acc3, lv, u31);
		lv = vld1q_f64(l + 2 * 8 + rr);
		acc0 = vfmsq_n_f64(acc0, lv, u02);
		acc1 = vfmsq_n_f64(acc1, lv, u12);
		acc2 = vfmsq_n_f64(acc2, lv, u22);
		acc3 = vfmsq_n_f64(acc3, lv, u32);
		lv = vld1q_f64(l + 3 * 8 + rr);
		acc0 = vfmsq_n_f64(acc0, lv, u03);
		acc1 = vfmsq_n_f64(acc1, lv, u13);
		acc2 = vfmsq_n_f64(acc2, lv, u23);
		acc3 = vfmsq_n_f64(acc3, lv, u33);
		lv = vld1q_f64(l + 4 * 8 + rr);
		acc0 = vfmsq_n_f64(acc0, lv, u04);
		acc1 = vfmsq_n_f64(acc1, lv, u14);
		acc2 = vfmsq_n_f64(acc2, lv, u24);
		acc3 = vfmsq_n_f64(acc3, lv, u34);
		lv = vld1q_f64(l + 5 * 8 + rr);
		acc0 = vfmsq_n_f64(acc0, lv, u05);
		acc1 = vfmsq_n_f64(acc1, lv, u15);
		acc2 = vfmsq_n_f64(acc2, lv, u25);
		acc3 = vfmsq_n_f64(acc3, lv, u35);
		lv = vld1q_f64(l + 6 * 8 + rr);
		acc0 = vfmsq_n_f64(acc0, lv, u06);
		acc1 = vfmsq_n_f64(acc1, lv, u16);
		acc2 = vfmsq_n_f64(acc2, lv, u26);
		acc3 = vfmsq_n_f64(acc3, lv, u36);
		lv = vld1q_f64(l + 7 * 8 + rr);
		acc0 = vfmsq_n_f64(acc0, lv, u07);
		acc1 = vfmsq_n_f64(acc1, lv, u17);
		acc2 = vfmsq_n_f64(acc2, lv, u27);
		acc3 = vfmsq_n_f64(acc3, lv, u37);
		vst1q_f64(h0 + rr, acc0);
		vst1q_f64(h1 + rr, acc1);
		vst1q_f64(h2 + rr, acc2);
		vst1q_f64(h3 + rr, acc3);
	}

	if (rr == rows) return;
	f64* l_tail = l + rr;
	f64 acc0 = h0[rr];
	f64 acc1 = h1[rr];
	f64 acc2 = h2[rr];
	f64 acc3 = h3[rr];
	acc0 -= l_tail[0 * 8] * u00; acc1 -= l_tail[0 * 8] * u10; acc2 -= l_tail[0 * 8] * u20; acc3 -= l_tail[0 * 8] * u30;
	acc0 -= l_tail[1 * 8] * u01; acc1 -= l_tail[1 * 8] * u11; acc2 -= l_tail[1 * 8] * u21; acc3 -= l_tail[1 * 8] * u31;
	acc0 -= l_tail[2 * 8] * u02; acc1 -= l_tail[2 * 8] * u12; acc2 -= l_tail[2 * 8] * u22; acc3 -= l_tail[2 * 8] * u32;
	acc0 -= l_tail[3 * 8] * u03; acc1 -= l_tail[3 * 8] * u13; acc2 -= l_tail[3 * 8] * u23; acc3 -= l_tail[3 * 8] * u33;
	acc0 -= l_tail[4 * 8] * u04; acc1 -= l_tail[4 * 8] * u14; acc2 -= l_tail[4 * 8] * u24; acc3 -= l_tail[4 * 8] * u34;
	acc0 -= l_tail[5 * 8] * u05; acc1 -= l_tail[5 * 8] * u15; acc2 -= l_tail[5 * 8] * u25; acc3 -= l_tail[5 * 8] * u35;
	acc0 -= l_tail[6 * 8] * u06; acc1 -= l_tail[6 * 8] * u16; acc2 -= l_tail[6 * 8] * u26; acc3 -= l_tail[6 * 8] * u36;
	acc0 -= l_tail[7 * 8] * u07; acc1 -= l_tail[7 * 8] * u17; acc2 -= l_tail[7 * 8] * u27; acc3 -= l_tail[7 * 8] * u37;
	h0[rr] = acc0;
	h1[rr] = acc1;
	h2[rr] = acc2;
	h3[rr] = acc3;
#else
	d_lu_update_col_rows_th8(h0, l, rows, u00, u01, u02, u03, u04, u05, u06, u07);
	d_lu_update_col_rows_th8(h1, l, rows, u10, u11, u12, u13, u14, u15, u16, u17);
	d_lu_update_col_rows_th8(h2, l, rows, u20, u21, u22, u23, u24, u25, u26, u27);
	d_lu_update_col_rows_th8(h3, l, rows, u30, u31, u32, u33, u34, u35, u36, u37);
#endif
}

static void d_lu_update_edge_trailing_th8(f64* L, f64* U, f64* H, u64 n,
                                          u64 panel0, u64 trailing0, u64 edge0) {
	u64 TS = n << 3;
	u64 trailing_tile = trailing0 >> 3;
	u64 edge_tile = edge0 >> 3;
	u64 edge_rows = n - edge0;

	u64 c = edge0;
	for (; c + 3 < n; c += 4) {
		f64 u00 = U[d_lu_idx_th8(n, c, panel0 + 0)];
		f64 u01 = U[d_lu_idx_th8(n, c, panel0 + 1)];
		f64 u02 = U[d_lu_idx_th8(n, c, panel0 + 2)];
		f64 u03 = U[d_lu_idx_th8(n, c, panel0 + 3)];
		f64 u04 = U[d_lu_idx_th8(n, c, panel0 + 4)];
		f64 u05 = U[d_lu_idx_th8(n, c, panel0 + 5)];
		f64 u06 = U[d_lu_idx_th8(n, c, panel0 + 6)];
		f64 u07 = U[d_lu_idx_th8(n, c, panel0 + 7)];
		f64 u10 = U[d_lu_idx_th8(n, c + 1, panel0 + 0)];
		f64 u11 = U[d_lu_idx_th8(n, c + 1, panel0 + 1)];
		f64 u12 = U[d_lu_idx_th8(n, c + 1, panel0 + 2)];
		f64 u13 = U[d_lu_idx_th8(n, c + 1, panel0 + 3)];
		f64 u14 = U[d_lu_idx_th8(n, c + 1, panel0 + 4)];
		f64 u15 = U[d_lu_idx_th8(n, c + 1, panel0 + 5)];
		f64 u16 = U[d_lu_idx_th8(n, c + 1, panel0 + 6)];
		f64 u17 = U[d_lu_idx_th8(n, c + 1, panel0 + 7)];
		f64 u20 = U[d_lu_idx_th8(n, c + 2, panel0 + 0)];
		f64 u21 = U[d_lu_idx_th8(n, c + 2, panel0 + 1)];
		f64 u22 = U[d_lu_idx_th8(n, c + 2, panel0 + 2)];
		f64 u23 = U[d_lu_idx_th8(n, c + 2, panel0 + 3)];
		f64 u24 = U[d_lu_idx_th8(n, c + 2, panel0 + 4)];
		f64 u25 = U[d_lu_idx_th8(n, c + 2, panel0 + 5)];
		f64 u26 = U[d_lu_idx_th8(n, c + 2, panel0 + 6)];
		f64 u27 = U[d_lu_idx_th8(n, c + 2, panel0 + 7)];
		f64 u30 = U[d_lu_idx_th8(n, c + 3, panel0 + 0)];
		f64 u31 = U[d_lu_idx_th8(n, c + 3, panel0 + 1)];
		f64 u32 = U[d_lu_idx_th8(n, c + 3, panel0 + 2)];
		f64 u33 = U[d_lu_idx_th8(n, c + 3, panel0 + 3)];
		f64 u34 = U[d_lu_idx_th8(n, c + 3, panel0 + 4)];
		f64 u35 = U[d_lu_idx_th8(n, c + 3, panel0 + 5)];
		f64 u36 = U[d_lu_idx_th8(n, c + 3, panel0 + 6)];
		f64 u37 = U[d_lu_idx_th8(n, c + 3, panel0 + 7)];

		for (u64 t = trailing_tile; t <= edge_tile; ++t) {
			u64 rows = (t == edge_tile) ? edge_rows : 8;
			f64* h0 = H + t * TS + c * 8;
			f64* l = L + t * TS + panel0 * 8;
			d_lu_update_4cols_rows_th8(h0, h0 + 8, h0 + 16, h0 + 24, l, rows,
			                            u00, u01, u02, u03, u04, u05, u06, u07,
			                            u10, u11, u12, u13, u14, u15, u16, u17,
			                            u20, u21, u22, u23, u24, u25, u26, u27,
			                            u30, u31, u32, u33, u34, u35, u36, u37);
		}
	}

	for (; c + 1 < n; c += 2) {
		f64 u00 = U[d_lu_idx_th8(n, c, panel0 + 0)];
		f64 u01 = U[d_lu_idx_th8(n, c, panel0 + 1)];
		f64 u02 = U[d_lu_idx_th8(n, c, panel0 + 2)];
		f64 u03 = U[d_lu_idx_th8(n, c, panel0 + 3)];
		f64 u04 = U[d_lu_idx_th8(n, c, panel0 + 4)];
		f64 u05 = U[d_lu_idx_th8(n, c, panel0 + 5)];
		f64 u06 = U[d_lu_idx_th8(n, c, panel0 + 6)];
		f64 u07 = U[d_lu_idx_th8(n, c, panel0 + 7)];
		f64 u10 = U[d_lu_idx_th8(n, c + 1, panel0 + 0)];
		f64 u11 = U[d_lu_idx_th8(n, c + 1, panel0 + 1)];
		f64 u12 = U[d_lu_idx_th8(n, c + 1, panel0 + 2)];
		f64 u13 = U[d_lu_idx_th8(n, c + 1, panel0 + 3)];
		f64 u14 = U[d_lu_idx_th8(n, c + 1, panel0 + 4)];
		f64 u15 = U[d_lu_idx_th8(n, c + 1, panel0 + 5)];
		f64 u16 = U[d_lu_idx_th8(n, c + 1, panel0 + 6)];
		f64 u17 = U[d_lu_idx_th8(n, c + 1, panel0 + 7)];

		for (u64 t = trailing_tile; t <= edge_tile; ++t) {
			u64 rows = (t == edge_tile) ? edge_rows : 8;
			f64* h0 = H + t * TS + c * 8;
			f64* h1 = h0 + 8;
			f64* l = L + t * TS + panel0 * 8;
			d_lu_update_2cols_rows_th8(h0, h1, l, rows,
			                            u00, u01, u02, u03, u04, u05, u06, u07,
			                            u10, u11, u12, u13, u14, u15, u16, u17);
		}
	}

	for (; c < n; ++c) {
		f64 u0 = U[d_lu_idx_th8(n, c, panel0 + 0)];
		f64 u1 = U[d_lu_idx_th8(n, c, panel0 + 1)];
		f64 u2 = U[d_lu_idx_th8(n, c, panel0 + 2)];
		f64 u3 = U[d_lu_idx_th8(n, c, panel0 + 3)];
		f64 u4 = U[d_lu_idx_th8(n, c, panel0 + 4)];
		f64 u5 = U[d_lu_idx_th8(n, c, panel0 + 5)];
		f64 u6 = U[d_lu_idx_th8(n, c, panel0 + 6)];
		f64 u7 = U[d_lu_idx_th8(n, c, panel0 + 7)];

		for (u64 t = trailing_tile; t <= edge_tile; ++t) {
			u64 rows = (t == edge_tile) ? edge_rows : 8;
			f64* h = H + t * TS + c * 8;
			f64* l = L + t * TS + panel0 * 8;
			d_lu_update_col_rows_th8(h, l, rows, u0, u1, u2, u3, u4, u5, u6, u7);
		}
	}

	if (edge_rows & 1) {
		for (c = trailing0; c < edge0; ++c) {
			f64 u0 = U[d_lu_idx_th8(n, c, panel0 + 0)];
			f64 u1 = U[d_lu_idx_th8(n, c, panel0 + 1)];
			f64 u2 = U[d_lu_idx_th8(n, c, panel0 + 2)];
			f64 u3 = U[d_lu_idx_th8(n, c, panel0 + 3)];
			f64 u4 = U[d_lu_idx_th8(n, c, panel0 + 4)];
			f64 u5 = U[d_lu_idx_th8(n, c, panel0 + 5)];
			f64 u6 = U[d_lu_idx_th8(n, c, panel0 + 6)];
			f64 u7 = U[d_lu_idx_th8(n, c, panel0 + 7)];
			f64* h = H + edge_tile * TS + c * 8;
			f64* l = L + edge_tile * TS + panel0 * 8;
			d_lu_update_col_rows_th8(h, l, edge_rows, u0, u1, u2, u3, u4, u5, u6, u7);
		}
	} else {
		for (c = trailing0; c < edge0; c += 2) {
			f64 u00 = U[d_lu_idx_th8(n, c, panel0 + 0)];
			f64 u01 = U[d_lu_idx_th8(n, c, panel0 + 1)];
			f64 u02 = U[d_lu_idx_th8(n, c, panel0 + 2)];
			f64 u03 = U[d_lu_idx_th8(n, c, panel0 + 3)];
			f64 u04 = U[d_lu_idx_th8(n, c, panel0 + 4)];
			f64 u05 = U[d_lu_idx_th8(n, c, panel0 + 5)];
			f64 u06 = U[d_lu_idx_th8(n, c, panel0 + 6)];
			f64 u07 = U[d_lu_idx_th8(n, c, panel0 + 7)];
			f64 u10 = U[d_lu_idx_th8(n, c + 1, panel0 + 0)];
			f64 u11 = U[d_lu_idx_th8(n, c + 1, panel0 + 1)];
			f64 u12 = U[d_lu_idx_th8(n, c + 1, panel0 + 2)];
			f64 u13 = U[d_lu_idx_th8(n, c + 1, panel0 + 3)];
			f64 u14 = U[d_lu_idx_th8(n, c + 1, panel0 + 4)];
			f64 u15 = U[d_lu_idx_th8(n, c + 1, panel0 + 5)];
			f64 u16 = U[d_lu_idx_th8(n, c + 1, panel0 + 6)];
			f64 u17 = U[d_lu_idx_th8(n, c + 1, panel0 + 7)];
			f64* h0 = H + edge_tile * TS + c * 8;
			f64* h1 = h0 + 8;
			f64* l = L + edge_tile * TS + panel0 * 8;
			d_lu_update_2cols_rows_th8(h0, h1, l, edge_rows,
			                            u00, u01, u02, u03, u04, u05, u06, u07,
			                            u10, u11, u12, u13, u14, u15, u16, u17);
		}
	}
}

#endif

static void d_lu_edge_diag_th8(f64* L, f64* U, f64* H, u64 n, u64 edge0, u64 edge_rows) {
	for (u64 k = 0; k < edge_rows; ++k) {
		u64 row_col = edge0 + k;
		f64 pivot = H[d_lu_idx_th8(n, row_col, row_col)];

		for (u64 p = 0; p < k; ++p) {
			u64 pcol = edge0 + p;
			pivot -= L[d_lu_idx_th8(n, row_col, pcol)] *
			         U[d_lu_idx_th8(n, row_col, pcol)];
		}

		f64 inv_diag = 1.0 / sqrt(pivot);
		L[d_lu_idx_th8(n, row_col, row_col)] = inv_diag;
		U[d_lu_idx_th8(n, row_col, row_col)] = inv_diag;

		for (u64 r = row_col + 1; r < edge0 + edge_rows; ++r) {
			f64 val = H[d_lu_idx_th8(n, r, row_col)];
			for (u64 p = 0; p < k; ++p) {
				u64 pcol = edge0 + p;
				val -= L[d_lu_idx_th8(n, r, pcol)] *
				       U[d_lu_idx_th8(n, row_col, pcol)];
			}
			L[d_lu_idx_th8(n, r, row_col)] = val * inv_diag;
		}

		for (u64 c = row_col + 1; c < edge0 + edge_rows; ++c) {
			f64 val = H[d_lu_idx_th8(n, row_col, c)];
			for (u64 p = 0; p < k; ++p) {
				u64 pcol = edge0 + p;
				val -= L[d_lu_idx_th8(n, row_col, pcol)] *
				       U[d_lu_idx_th8(n, c, pcol)];
			}
			U[d_lu_idx_th8(n, c, row_col)] = val * inv_diag;
		}
	}
}

static void d_lu_edge_compact_th8(f64* L, f64* U, f64* H, u64 n, u64 edge0, u64 edge_rows) {
	f64 Hc[8 * 8] __attribute__((aligned(64)));
	f64 Lc[8 * 8] __attribute__((aligned(64)));
	f64 Uc[8 * 8] __attribute__((aligned(64)));

	for (u64 c = 0; c < 8; ++c) {
		for (u64 r = 0; r < 8; ++r) {
			f64 val = (r == c) ? 1.0 : 0.0;
			Hc[c * 8 + r] = val;
			Uc[c * 8 + r] = val;
			Lc[c * 8 + r] = 0.0;
		}
	}

	for (u64 c = 0; c < edge_rows; ++c) {
		for (u64 r = 0; r < edge_rows; ++r) {
			f64 val = H[d_lu_idx_th8(n, edge0 + r, edge0 + c)];
			Hc[c * 8 + r] = val;
			Uc[r * 8 + c] = val;
		}
	}

	d_lu_spd_kernel_8x8(Lc, Uc, Hc);
	for (u64 c = 0; c < edge_rows; ++c) {
		for (u64 r = c; r < edge_rows; ++r) {
			L[d_lu_idx_th8(n, edge0 + r, edge0 + c)] = Lc[c * 8 + r];
			U[d_lu_idx_th8(n, edge0 + r, edge0 + c)] = Uc[c * 8 + r];
		}
	}
}

void d_lu_spd_th8(f64* L, f64* U, f64* H, u64 n) {
	if (n == 0) return;

	if (n & 7) {
		u64 TS = n << 3;
		u64 n_full = n >> 3;
		u64 edge_rows = n & 7;
		u64 edge0 = n_full << 3;

		for (u64 i = 0; i < n_full; ++i) {
			u64 panel0 = i << 3;
			u64 n_rem = n - panel0;
			u64 diag_offset = i * TS + i * 64;
			f64* L_diag = L + diag_offset;
			f64* U_diag = U + diag_offset;
			f64* H_diag = H + diag_offset;

			d_transpose_dst_strided_th8(U_diag, H_diag, 8, n_rem, TS);
			d_lu_spd_kernel_8x8(L_diag, U_diag, H_diag);

			u64 nb = n_full - i - 1;
			if (nb) {
				d_trsm_rlt_8x8_th8(L_diag, U_diag + TS, U_diag + TS, nb, TS);
				d_trsm_rlt_8x8_th8(U_diag, H_diag + TS, L_diag + TS, nb, TS);
			}

			d_lu_solve_edge_panel_th8(L, U, H, n, panel0, edge0, edge_rows);

			if (nb) {
				d_lu_rank8_update(H_diag + TS + 64, L_diag + TS, U_diag + TS, nb, TS);
			}
			d_lu_update_edge_trailing_th8(L, U, H, n, panel0, panel0 + 8, edge0);
		}

		if (edge_rows < 5) {
			d_lu_edge_diag_th8(L, U, H, n, edge0, edge_rows);
		} else {
			d_lu_edge_compact_th8(L, U, H, n, edge0, edge_rows);
		}
		return;
	}

	u64 n_bar = n >> 3;
	u64 n_rem = n;
	for (u64 i=0; i<n_bar-1; ++i) {
		// Copy+transpose block row of H into U.
		d_transpose_dst_strided_th8(U, H, 8, n_rem, n<<3);
		
		// Compute LU of diagonal block.
		d_lu_spd_kernel_8x8(L, U, H);
		
		// Triangular solve to compute block-column of U'
		d_trsm_rlt_8x8_th8(L, U + n*8, U + n*8, (n_rem>>3) - 1, n<<3);
		
		// Triangular solve to compute block-column of L
		d_trsm_rlt_8x8_th8(U, H + n*8, L + n*8, (n_rem>>3) - 1, n<<3);
		
		L += n*8;
		U += n*8;
		H += n*8 + 64;
		n_rem -= 8;
		// Schur complement calculation / trailing update
		d_lu_rank8_update(H, L, U, n_rem>>3, n<<3);
		L += 64;
		U += 64;
	}
	
	// Compute LU of last block
	d_transpose_dst_strided_th8(U, H, 8, 8, 0);
	d_lu_spd_kernel_8x8(L, U, H);	
}
