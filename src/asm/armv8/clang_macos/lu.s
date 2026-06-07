.section __TEXT,__text,regular,pure_instructions
.build_version macos, 15, 0    sdk_version 15, 2
.globl _d_lu_spd_kernel_8x8
.globl _d_lu_rank8_update
.p2align 2

.macro rsqrt_nr_f64 x:req, y:req, tmp:req
    frsqrte \y, \x          // y = approx 1/sqrt(x)
	// First refinement
    fmul    \tmp, \x, \y    // tmp = x*y
    frsqrts \tmp, \tmp, \y  // tmp = (3 - x*y*y)/2
    fmul    \y, \y, \tmp    // y *= tmp
	// Second refinement
    fmul    \tmp, \x, \y    // tmp = x*y
    frsqrts \tmp, \tmp, \y  // tmp = (3 - x*y*y)/2
    fmul    \y, \y, \tmp    // y *= tmp
.endm

_d_lu_spd_kernel_8x8:
    .cfi_startproc
	// x0: L pointer
	// x1: U pointer
	// x2: H pointer
	
	// 1) First compute LU of top 4x4 block.
	// Load top-left 4x4 block of H
	ldp q0, q1, [x2]				// double L0[4] = load(H);
	ldp q2, q3, [x2, #64] 			// double L1[4] = load(H + 8);
	ldr q4, [x2, #144]	   	 		// double L2[2] = load(H + 18);
	ldr q5, [x2, #208]	   			// double L3[2] = load(H + 26); 
	ldp q6, q7, [x1] 				// double U0[4] = load(U);
	ldp q16, q17, [x1, #64]			// double U1[4] = load(U + 8);
	ldr q18, [x1, #144]  			// double U2[2] = load(U + 18);

	// 0th diagonal + solve
	rsqrt_nr_f64 d0, d19, d20		// d19 = 1 / sqrt(d0), tmp = 1 / sqrt(L0[0]);
	fmul v0.2d, v0.2d, v19.d[0] 	// L0[:] *= d19
	fmul v1.2d, v1.2d, v19.d[0]		// L0[:] *= d19
	fmul v6.2d, v6.2d, v19.d[0]		// U0[:] *= d19
	fmul v7.2d, v7.2d, v19.d[0]		// U0[:] *= d19
	mov v0.d[0], v19.d[0]						// L0[0] = d19
	mov v6.d[0], v19.d[0]						// U0[0] = d19
	
	// update trailing 3x3 block
	fmls v2.2d, v0.2d, v6.d[1]		// L1[1:] -= L0[1:] * U0[1]
	fmls v3.2d, v1.2d, v6.d[1]		// L1[1:] -= L0[1:] * U0[1]
	fmls v4.2d, v1.2d, v7.d[0]		// L2[2:] -= L0[2:] * U0[2]
	fmls v5.2d, v1.2d, v7.d[1]		// L3[3] -= L0[3] * U0[3]
	fmls v16.2d, v6.2d, v0.d[1]		// U1[1:] -= U0[1:] * L0[1]
	fmls v17.2d, v7.2d, v0.d[1]		// U1[1:] -= U0[1:] * L0[1]
	fmls v18.2d, v7.2d, v1.d[0]		// U2[2:] -= U0[2:] * L0[2]

	// 1st diagonal + solve
	mov v31.d[0], v2.d[1]
	rsqrt_nr_f64 d31, d19, d20  // d19 = 1 / sqrt(L1[1]);
	fmul v2.2d, v2.2d, v19.d[0]		// L1[1:] *= d19
	fmul v3.2d, v3.2d, v19.d[0]		// L1[1:] *= d19
	fmul v16.2d, v16.2d, v19.d[0]	// U1[1:] *= d19
	fmul v17.2d, v17.2d, v19.d[0]	// U1[1:] *= d19
	mov v2.d[1], v19.d[0]				// L1[1] = d19
	mov v16.d[1], v19.d[0]				// U1[1] = d19
	
	// update trailing 2x2 block
	fmls v4.2d, v3.2d, v17.d[0] 	// L2[2:] -= L1[2:] * U1[2]
	fmls v5.2d, v3.2d, v17.d[1]		// L3[3] -= L1[3] * U1[3]
	fmls v18.2d, v17.2d, v3.d[0]	// U2[2:] -= U1[2:] * L1[2]
	
	// 2nd diagonal + solve
	rsqrt_nr_f64 d4, d19, d20		// d19 = 1 / sqrt(L2[2])
	fmul v4.2d, v4.2d, v19.d[0]     // L2[2:] *= d19
	fmul v18.2d, v18.2d, v19.d[0]	// U2[2:] *= d19
	mov v4.d[0], v19.d[0]						// L2[2] = d19
	mov v18.d[0], v19.d[0]					// U2[2] = d19
	
	// update trailing 1x1 block;	
	fmls v5.2d, v4.2d, v18.d[1] 	// L3[3] -= L2[3] * U2[3];
	
	// 3rd diagonal + solve
	mov v31.d[0], v5.d[1]
	rsqrt_nr_f64 d31, d19, d20			// d19 = 1 / sqrt(L3[3])
	mov v5.d[1], v19.d[0]				// L3[3] = d19

	// 2) Compute bottom-left 4x4 block of L, as L21 = H21 U11^-1.
	// We perform the operation in place => we need an additional
	// 8 reg for L21 and H21.
	// Since we have enough registers available, we do not store L11.
	// We have U11' in registers.
	ldp q19, q20, [x2, #32] 		// double L210[:4] = load(H + 4);
	ldp q21, q22, [x2, #96]			// double L211[:4] = load(H + 12);
	ldp q23, q24, [x2, #160]		// double L212[:4] = load(H + 20);
	ldp q25, q26, [x2, #224]		// double L213[:4] = load(H + 28);
	
	// 0th solve + update right-hand side
	fmul v19.2d, v19.2d, v6.d[0]	// L210[:] *= U0[0]	
	fmul v20.2d, v20.2d, v6.d[0]	// L210[:] *= U0[0]
	fmls v21.2d, v19.2d, v6.d[1]	// L211[:] -= L210[:] * U0[1]
	fmls v22.2d, v20.2d, v6.d[1]	// L211[:] -= L210[:] * U0[1]
	fmls v23.2d, v19.2d, v7.d[0]	// L212[:] -= L210[:] * U0[2]
	fmls v24.2d, v20.2d, v7.d[0]	// L212[:] -= L210[:] * U0[2]
	fmls v25.2d, v19.2d, v7.d[1]	// L213[:] -= L210[:] * U0[3]
	fmls v26.2d, v20.2d, v7.d[1]	// L213[:] -= L210[:] * U0[3]
	
	// 1st solve + update right-hand side
	fmul v21.2d, v21.2d, v16.d[1]	// L211[:] *= U1[1]
	fmul v22.2d, v22.2d, v16.d[1]	// L211[:] *= U1[1]
	fmls v23.2d, v21.2d, v17.d[0]	// L212[:] -= L211[:] * U1[2]
	fmls v24.2d, v22.2d, v17.d[0]	// L212[:] -= L211[:] * U1[2]
	fmls v25.2d, v21.2d, v17.d[1]	// L213[:] -= L211[:] * U1[3]
	fmls v26.2d, v22.2d, v17.d[1]	// L213[:] -= L211[:] * U1[3]
	
	// 2nd solve + update right-hand side
	fmul v23.2d, v23.2d, v18.d[0]	// L212[:] *= U2[2]
	fmul v24.2d, v24.2d, v18.d[0]	// L212[:] *= U2[2]
	fmls v25.2d, v23.2d, v18.d[1]	// L213[:] *= U2[3]
	fmls v26.2d, v24.2d, v18.d[1]	// L213[:] *= U2[3]
	
	// 3rd solve
	fmul v25.2d, v25.2d, v5.d[1]	// L213[:] *= L3[3]
	fmul v26.2d, v26.2d, v5.d[1]
	
	// At this point we won't need U11 anymore, we can store => 5 regs are freed.
	stp q6, q7, [x1] 				// store(U, U0);
	stp q16, q17, [x1, #64]			// store(U + 8, U1);
	str q18, [x1, #144]  			// store(U + 18, U2);
	str q5, [x1, #208]				// store(U + 26, U3)	

	// 3) Compute U12 as U12 = L11^{-1} H12. We actually transpose: U12' = H12' L11^{-T}
	ldp q6, q7, [x1, #32]			// double U120[4] = load(U + 4);
	ldp q16, q17, [x1, #96]			// double U121[4] = load(U + 12);
	ldp q27, q28, [x1, #160]			// double U122[4] = load(U + 20);
	ldp q29, q30, [x1, #224]		// double U123[4] = load(U + 28);

	// 0th solve + update right-hand side
	fmul v6.2d, v6.2d, v0.d[0]		// U120[:] *= L0[0]	
	fmul v7.2d, v7.2d, v0.d[0]		// U120[:] *= L0[0]
	fmls v16.2d, v6.2d, v0.d[1]		// U121[:] -= U120[:] * L0[1]
	fmls v17.2d, v7.2d, v0.d[1]		// U121[:] -= U120[:] * L0[1]	
	fmls v27.2d, v6.2d, v1.d[0]		// U122[:] -= U120[:] * L0[2]
	fmls v28.2d, v7.2d, v1.d[0]		// U122[:] -= U120[:] * L0[2]
	fmls v29.2d, v6.2d, v1.d[1]		// U123[:] -= U120[:] * L0[3]
	fmls v30.2d, v7.2d, v1.d[1]		// U123[:] -= U120[:] * L0[3]
	
	// 1st solve + update right-hand side
	fmul v16.2d, v16.2d, v2.d[1]	// U121[:] *= L1[1]
	fmul v17.2d, v17.2d, v2.d[1]	// U121[:] *= L1[1]
	fmls v27.2d, v16.2d, v3.d[0]	// U122[:] -= U121[:] * L1[2]
	fmls v28.2d, v17.2d, v3.d[0]	// U122[:] -= U121[:] * L1[2]
	fmls v29.2d, v16.2d, v3.d[1]	// U123[:] -= U121[:] * L1[3]
	fmls v30.2d, v17.2d, v3.d[1]	// U123[:] -= U121[:] * L1[3]
	
	// 2nd solve + update right-hand side
	fmul v27.2d, v27.2d, v4.d[0]	// U122[:] *= L2[2]
	fmul v28.2d, v28.2d, v4.d[0]	// U122[:] *= L2[2]
	fmls v29.2d, v27.2d, v4.d[1]	// U123[:] *= L2[3]
	fmls v30.2d, v28.2d, v4.d[1]	// U123[:] *= L2[3]
	
	// 3rd solve
	fmul v29.2d, v29.2d, v5.d[1]	// U123[:] *= L3[3]
	fmul v30.2d, v30.2d, v5.d[1]

	
	// Now we don't need L11 anymore so we store. 6 reg free up.
	stp q0, q1, [x0] 				// store(L, L0);
	stp q2, q3, [x0, #64]			// store(L + 8, L1);
	str q4, [x0, #144]  			// store(L + 18, L2);
	str q5, [x0, #208]				// store(L + 26, L3)	


	// 4) Update bottom-right block through a gemm-like operation. H22 -= L21 (U12')'.
	ldp q0, q1, [x2, #288]			// L0 = load(H + 36)
	ldp q2, q3, [x2, #352]			// L1 = load(H + 44)
	ldp q4, q5, [x2, #416]			// L2 = load(H + 52)
	ldp q18, q31, [x2, #480]		// L3 = load(H + 60)

	fmls v0.2d, v19.2d, v6.d[0]		// L0 -= L210[:] * U120[0]
	fmls v1.2d, v20.2d, v6.d[0]		// L0 -= L210[:] * U120[0]	
	fmls v2.2d, v19.2d, v6.d[1]		// L1 -= L210[:] * U120[1]
	fmls v3.2d, v20.2d, v6.d[1]		// L1 -= L210[:] * U120[1]
	fmls v4.2d, v19.2d, v7.d[0]		// L2 -= L210[:] * U120[2]
	fmls v5.2d, v20.2d, v7.d[0]		// L2 -= L210[:] * U120[2]
	fmls v18.2d, v19.2d, v7.d[1]	// L3 -= L210[:] * U120[3]
	fmls v31.2d, v20.2d, v7.d[1]	// L3 -= L210[:] * U120[3]

	fmls v0.2d, v21.2d, v16.d[0]		// L0 -= L211[:] * U121[0]
	fmls v1.2d, v22.2d, v16.d[0]		// L0 -= L211[:] * U121[0]	
	fmls v2.2d, v21.2d, v16.d[1]		// L1 -= L211[:] * U121[1]
	fmls v3.2d, v22.2d, v16.d[1]		// L1 -= L211[:] * U121[1]
	fmls v4.2d, v21.2d, v17.d[0]		// L2 -= L211[:] * U121[2]
	fmls v5.2d, v22.2d, v17.d[0]		// L2 -= L211[:] * U121[2]
	fmls v18.2d, v21.2d, v17.d[1]		// L3 -= L211[:] * U121[3]
	fmls v31.2d, v22.2d, v17.d[1]		// L3 -= L211[:] * U121[3]	

	fmls v0.2d, v23.2d, v27.d[0]		// L0 -= L212[:] * U122[0]
	fmls v1.2d, v24.2d, v27.d[0]		// L0 -= L212[:] * U122[0]	
	fmls v2.2d, v23.2d, v27.d[1]		// L1 -= L212[:] * U122[1]
	fmls v3.2d, v24.2d, v27.d[1]		// L1 -= L212[:] * U122[1]
	fmls v4.2d, v23.2d, v28.d[0]		// L2 -= L212[:] * U122[2]
	fmls v5.2d, v24.2d, v28.d[0]		// L2 -= L212[:] * U122[2]
	fmls v18.2d, v23.2d, v28.d[1]		// L3 -= L212[:] * U122[3]
	fmls v31.2d, v24.2d, v28.d[1]		// L3 -= L212[:] * U122[3]

	fmls v0.2d, v25.2d, v29.d[0]		// L0 -= L213[:] * U123[0]
	fmls v1.2d, v26.2d, v29.d[0]		// L0 -= L213[:] * U123[0]	
	fmls v2.2d, v25.2d, v29.d[1]		// L1 -= L213[:] * U123[1]
	fmls v3.2d, v26.2d, v29.d[1]		// L1 -= L213[:] * U123[1]
	fmls v4.2d, v25.2d, v30.d[0]		// L2 -= L213[:] * U123[2]
	fmls v5.2d, v26.2d, v30.d[0]		// L2 -= L213[:] * U123[2]
	fmls v18.2d, v25.2d, v30.d[1]		// L3 -= L213[:] * U123[3]
	fmls v31.2d, v26.2d, v30.d[1]		// L3 -= L213[:] * U123[3]
	
	// We won't need L21 and U21 anymore. We can store.
	stp q19, q20, [x0, #32] 			// store(L + 4, L210);
	stp q21, q22, [x0, #96]				// store(L + 12, L211);
	stp q23, q24, [x0, #160]				// store(L + 20, L212);
	stp q25, q26, [x0, #224]			// store(L + 28, L213);
	stp q6, q7, [x1, #32]				// store(U + 4, U120);
	stp q16, q17, [x1, #96]				// store(U + 12, U121);
	stp q27, q28, [x1, #160]				// store(U + 20, U122);
	stp q29, q30, [x1, #224]			// store(U + 28, U123);

	// 5) Compute the LU of H22 - L21 U21.
	// We have to first do a in-register transpose of the current H22 - L21 U21
	// to obtain U0, U1, U2, U3 from L0, L1, L2, L3.

	// First row of the transposed upper-triangular part:
    zip1    v19.2d, v0.2d,  v2.2d
    zip1    v20.2d, v4.2d,  v18.2d
    // Second row:
    zip2    v21.2d, v0.2d,  v2.2d
    zip2    v22.2d, v4.2d,  v18.2d
    // Third row:
    zip1    v23.2d, v5.2d,  v31.2d

	// Quick reminder:
	// v0, v1 contain L0
	// v2[1], v3 contain L1
	// v5 contains L2
	// v31[1] contains L3
	// v19, v20 contain U0
	// v21[1], v22 contain U1
	// v23 contains U2

	// 0th diagonal + solve
	rsqrt_nr_f64 d0, d24, d25		// d24 = 1 / sqrt(L0[0]);
	fmul v0.2d, v0.2d, v24.d[0] 	// L0[:] *= d24
	fmul v1.2d, v1.2d, v24.d[0]		// L0[:] *= d24
	fmul v19.2d, v19.2d, v24.d[0]		// U0[:] *= d24
	fmul v20.2d, v20.2d, v24.d[0]		// U0[:] *= d24
	mov v0.d[0], v24.d[0]						// L0[0] = d24
	mov v19.d[0], v24.d[0]					// U0[0] = d24
	
	// update trailing 3x3 block
	fmls v2.2d, v0.2d, v19.d[1]		// L1[1:] -= L0[1:] * U0[1]
	fmls v3.2d, v1.2d, v19.d[1]		// L1[1:] -= L0[1:] * U0[1]
	fmls v5.2d, v1.2d, v20.d[0]		// L2[2:] -= L0[2:] * U0[2]
	fmls v31.2d, v1.2d, v20.d[1]	// L3[3] -= L0[3] * U0[3]
	fmls v21.2d, v19.2d, v0.d[1]	// U1[1:] -= U0[1:] * L0[1]
	fmls v22.2d, v20.2d, v0.d[1]	// U1[1:] -= U0[1:] * L0[1]
	fmls v23.2d, v20.2d, v1.d[0]	// U2[2:] -= U0[2:] * L0[2]

	// 1st diagonal + solve
	mov v18.d[0], v2.d[1]
	rsqrt_nr_f64 d18, d24, d25  // d24 = 1 / sqrt(L1[1]);
	fmul v2.2d, v2.2d, v24.d[0]		// L1[1:] *= d24
	fmul v3.2d, v3.2d, v24.d[0]		// L1[1:] *= d24
	fmul v21.2d, v21.2d, v24.d[0]	// U1[1:] *= d24
	fmul v22.2d, v22.2d, v24.d[0]	// U1[1:] *= d24
	mov v2.d[1], v24.d[0]				// L1[1] = d24
	mov v21.d[1], v24.d[0]				// U1[1] = d24
	
	// update trailing 2x2 block
	fmls v5.2d, v3.2d, v22.d[0] 	// L2[2:] -= L1[2:] * U1[2]
	fmls v31.2d, v3.2d, v22.d[1]	// L3[3] -= L1[3] * U1[3]
	fmls v23.2d, v22.2d, v3.d[0]	// U2[2:] -= U1[2:] * L1[2]
	
	// 2nd diagonal + solve
	rsqrt_nr_f64 d5, d24, d25		// d24 = 1 / sqrt(L2[2])
	fmul v5.2d, v5.2d, v24.d[0]     // L2[2:] *= d24
	fmul v23.2d, v23.2d, v24.d[0]	// U2[2:] *= d24
	mov v5.d[0], v24.d[0]						// L2[2] = d24
	mov v23.d[0], v24.d[0]					// U2[2] = d24
	
	// update trailing 1x1 block;	
	fmls v31.2d, v5.2d, v23.d[1] 	// L3[3] -= L2[3] * U2[3];
	
	// 3rd diagonal + solve
	mov v18.d[0], v31.d[1]
	rsqrt_nr_f64 d18, d24, d25		// d24 = 1 / sqrt(L3[3])
	mov v31.d[1], v24.d[0]				// L3[3] = d24
	
	// Store L22 and U22'
	stp q0, q1, [x0, #288] 		// store(L + 36, L0);
	stp q2, q3, [x0, #352]			// store(L + 44, L1);
	str q5, [x0, #432]				// store(L + 52, L2);
	str q31, [x0, #496]				// store(L + 60, L3);
	stp q19, q20, [x1, #288] 		// store(U + 36, U0);
	stp q21, q22, [x1, #352]		// store(U + 44, U1);
	str q23, [x1, #432]				// store(U + 52, U2);
	str q31, [x1, #496]				// store(U + 60, U3);

	ret
    .cfi_endproc

.p2align 2
_d_lu_rank8_update:
    .cfi_startproc
	// x0 = H base
	// x1 = L base
	// x2 = U base
	// x3 = nb
	// x4 = stride in f64 elements
	lsl x4, x4, #3               // stride in bytes
	mov x5, x1                   // L_j
	mov x6, x0                   // H_j
	mov x7, xzr                  // j = 0

L_dlu8_j:
	cmp x7, x3
	b.ge L_dlu8_end

	mov x8, x2                   // U_k
	mov x9, x6                   // H_jk
	mov x10, xzr                 // k = 0

L_dlu8_k:
	cmp x10, x3
	b.ge L_dlu8_end_k

	mov x11, xzr                 // c in {0,2,4,6}
L_dlu8_c:
	cmp x11, #8
	b.ge L_dlu8_next_k

	lsl x12, x11, #6
	add x13, x9, x12             // H_jk(:, c:c+1)

	lsl x14, x11, #3
	add x15, x8, x14             // U_k(c:c+1, :)

	// Load 2 columns of H_jk (each 8 doubles = 4 q-regs)
	ldp q0, q1, [x13]
	ldp q2, q3, [x13, #32]
	ldp q4, q5, [x13, #64]
	ldp q6, q7, [x13, #96]

	// z = 0
	ldp q24, q25, [x5]
	ldp q26, q27, [x5, #32]
	ldr q28, [x15]
	fmls v0.2d, v24.2d, v28.d[0]
	fmls v1.2d, v25.2d, v28.d[0]
	fmls v2.2d, v26.2d, v28.d[0]
	fmls v3.2d, v27.2d, v28.d[0]
	fmls v4.2d, v24.2d, v28.d[1]
	fmls v5.2d, v25.2d, v28.d[1]
	fmls v6.2d, v26.2d, v28.d[1]
	fmls v7.2d, v27.2d, v28.d[1]

	// z = 1
	ldp q24, q25, [x5, #64]
	ldp q26, q27, [x5, #96]
	ldr q28, [x15, #64]
	fmls v0.2d, v24.2d, v28.d[0]
	fmls v1.2d, v25.2d, v28.d[0]
	fmls v2.2d, v26.2d, v28.d[0]
	fmls v3.2d, v27.2d, v28.d[0]
	fmls v4.2d, v24.2d, v28.d[1]
	fmls v5.2d, v25.2d, v28.d[1]
	fmls v6.2d, v26.2d, v28.d[1]
	fmls v7.2d, v27.2d, v28.d[1]

	// z = 2
	ldp q24, q25, [x5, #128]
	ldp q26, q27, [x5, #160]
	ldr q28, [x15, #128]
	fmls v0.2d, v24.2d, v28.d[0]
	fmls v1.2d, v25.2d, v28.d[0]
	fmls v2.2d, v26.2d, v28.d[0]
	fmls v3.2d, v27.2d, v28.d[0]
	fmls v4.2d, v24.2d, v28.d[1]
	fmls v5.2d, v25.2d, v28.d[1]
	fmls v6.2d, v26.2d, v28.d[1]
	fmls v7.2d, v27.2d, v28.d[1]

	// z = 3
	ldp q24, q25, [x5, #192]
	ldp q26, q27, [x5, #224]
	ldr q28, [x15, #192]
	fmls v0.2d, v24.2d, v28.d[0]
	fmls v1.2d, v25.2d, v28.d[0]
	fmls v2.2d, v26.2d, v28.d[0]
	fmls v3.2d, v27.2d, v28.d[0]
	fmls v4.2d, v24.2d, v28.d[1]
	fmls v5.2d, v25.2d, v28.d[1]
	fmls v6.2d, v26.2d, v28.d[1]
	fmls v7.2d, v27.2d, v28.d[1]

	// z = 4
	ldp q24, q25, [x5, #256]
	ldp q26, q27, [x5, #288]
	ldr q28, [x15, #256]
	fmls v0.2d, v24.2d, v28.d[0]
	fmls v1.2d, v25.2d, v28.d[0]
	fmls v2.2d, v26.2d, v28.d[0]
	fmls v3.2d, v27.2d, v28.d[0]
	fmls v4.2d, v24.2d, v28.d[1]
	fmls v5.2d, v25.2d, v28.d[1]
	fmls v6.2d, v26.2d, v28.d[1]
	fmls v7.2d, v27.2d, v28.d[1]

	// z = 5
	ldp q24, q25, [x5, #320]
	ldp q26, q27, [x5, #352]
	ldr q28, [x15, #320]
	fmls v0.2d, v24.2d, v28.d[0]
	fmls v1.2d, v25.2d, v28.d[0]
	fmls v2.2d, v26.2d, v28.d[0]
	fmls v3.2d, v27.2d, v28.d[0]
	fmls v4.2d, v24.2d, v28.d[1]
	fmls v5.2d, v25.2d, v28.d[1]
	fmls v6.2d, v26.2d, v28.d[1]
	fmls v7.2d, v27.2d, v28.d[1]

	// z = 6
	ldp q24, q25, [x5, #384]
	ldp q26, q27, [x5, #416]
	ldr q28, [x15, #384]
	fmls v0.2d, v24.2d, v28.d[0]
	fmls v1.2d, v25.2d, v28.d[0]
	fmls v2.2d, v26.2d, v28.d[0]
	fmls v3.2d, v27.2d, v28.d[0]
	fmls v4.2d, v24.2d, v28.d[1]
	fmls v5.2d, v25.2d, v28.d[1]
	fmls v6.2d, v26.2d, v28.d[1]
	fmls v7.2d, v27.2d, v28.d[1]

	// z = 7
	ldp q24, q25, [x5, #448]
	ldp q26, q27, [x5, #480]
	ldr q28, [x15, #448]
	fmls v0.2d, v24.2d, v28.d[0]
	fmls v1.2d, v25.2d, v28.d[0]
	fmls v2.2d, v26.2d, v28.d[0]
	fmls v3.2d, v27.2d, v28.d[0]
	fmls v4.2d, v24.2d, v28.d[1]
	fmls v5.2d, v25.2d, v28.d[1]
	fmls v6.2d, v26.2d, v28.d[1]
	fmls v7.2d, v27.2d, v28.d[1]

	stp q0, q1, [x13]
	stp q2, q3, [x13, #32]
	stp q4, q5, [x13, #64]
	stp q6, q7, [x13, #96]

	add x11, x11, #2
	b L_dlu8_c

L_dlu8_next_k:
	add x8, x8, x4
	add x9, x9, #512
	add x10, x10, #1
	b L_dlu8_k

L_dlu8_end_k:
	add x5, x5, x4
	add x6, x6, x4
	add x7, x7, #1
	b L_dlu8_j

L_dlu8_end:
    ret
    .cfi_endproc
