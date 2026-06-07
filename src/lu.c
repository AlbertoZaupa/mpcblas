#include <linalg.h>

extern void d_transpose_dst_strided_th8(f64*, f64*, u64, u64, u64);
extern void d_trsm_rlt_8x8_th8(f64*, f64*, f64*, u64, u64);
extern void d_lu_rank8_update(f64*, f64*, f64*, u64, u64);
extern void d_lu_spd_kernel_8x8(f64*, f64*, f64*);

void d_lu_spd_th8(f64* L, f64* U, f64* H, u64 n) {
 	u32 n_bar = n >> 3;
	u32 n_rem = n;
	for (u32 i=0; i<n_bar-1; ++i) {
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