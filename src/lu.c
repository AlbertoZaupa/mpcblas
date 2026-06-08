#include <linalg.h>
#include <math.h>
#ifdef __ARM_NEON
#include <arm_neon.h>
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

static void d_lu_solve_edge_panel_th8(f64* L, f64* U, f64* H, u64 n,
                                      u64 panel0, u64 edge0, u64 edge_rows) {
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
}

static inline void d_lu_update_col_rows_th8(f64* h, f64* l, u64 rows,
                                            f64 u0, f64 u1, f64 u2, f64 u3,
                                            f64 u4, f64 u5, f64 u6, f64 u7) {
#ifdef __ARM_NEON
	u64 rr = 0;
	float64x2_t vu0 = vdupq_n_f64(u0);
	float64x2_t vu1 = vdupq_n_f64(u1);
	float64x2_t vu2 = vdupq_n_f64(u2);
	float64x2_t vu3 = vdupq_n_f64(u3);
	float64x2_t vu4 = vdupq_n_f64(u4);
	float64x2_t vu5 = vdupq_n_f64(u5);
	float64x2_t vu6 = vdupq_n_f64(u6);
	float64x2_t vu7 = vdupq_n_f64(u7);

	for (; rr + 1 < rows; rr += 2) {
		float64x2_t acc = vld1q_f64(h + rr);
		acc = vfmsq_f64(acc, vld1q_f64(l + 0 * 8 + rr), vu0);
		acc = vfmsq_f64(acc, vld1q_f64(l + 1 * 8 + rr), vu1);
		acc = vfmsq_f64(acc, vld1q_f64(l + 2 * 8 + rr), vu2);
		acc = vfmsq_f64(acc, vld1q_f64(l + 3 * 8 + rr), vu3);
		acc = vfmsq_f64(acc, vld1q_f64(l + 4 * 8 + rr), vu4);
		acc = vfmsq_f64(acc, vld1q_f64(l + 5 * 8 + rr), vu5);
		acc = vfmsq_f64(acc, vld1q_f64(l + 6 * 8 + rr), vu6);
		acc = vfmsq_f64(acc, vld1q_f64(l + 7 * 8 + rr), vu7);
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

static void d_lu_update_edge_trailing_th8(f64* L, f64* U, f64* H, u64 n,
                                          u64 panel0, u64 trailing0, u64 edge0) {
	u64 TS = n << 3;
	u64 trailing_tile = trailing0 >> 3;
	u64 edge_tile = edge0 >> 3;
	u64 edge_rows = n - edge0;

	for (u64 c = edge0; c < n; ++c) {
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

	for (u64 c = trailing0; c < edge0; ++c) {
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
}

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
