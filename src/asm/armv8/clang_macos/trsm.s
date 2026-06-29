.section __TEXT,__text,regular,pure_instructions
    .build_version macos, 15, 0    sdk_version 15, 2
    .globl _s_trsm_cholesky_th8
    .globl _s_trsm_cholesky_32x8_reuse_Lii
    .p2align 2

_s_trsm_cholesky_32x8_reuse_Lii:
    .cfi_startproc
    // Arguments:
    // x0 = Li (pointer to diagonal block)
    // x1 = Pi (pointer to P underneath diagonal)
    // x2 = K (number of blocks, assumed 3, 2, or 1)
    // x3 = TS (stride)

    // Convert float stride to byte stride (TS * 4)
    lsl x3, x3, #2

    // Outer loop counter over columns i = 0 to 7
    mov x8, #0
    
    // x9 = Pointer to P_out (starting one block below Pi)
    add x9, x1, x3 

    // Branch based on K (x2)
    cmp x2, #3
    b.eq L_Cloopm3
    cmp x2, #2
    b.eq L_Cloopm2
    b L_Cloopm1

// ===================================================================
// K = 3 LOOP
// ===================================================================
L_Cloopm3:
    // Load scalar from Lii at [x0 + x8 * 4]
    add x12, x0, x8, lsl #2
    ldr s0, [x12]              // s0 holds the scalar Lii(i,i)

    // Load 8 floats from P (x1) into v16, v17 and multiply by s0
    mov x10, x1
    ld1 {v16.4s, v17.4s}, [x10]
    fmul v16.4s, v16.4s, v0.s[0]
    fmul v17.4s, v17.4s, v0.s[0]
    add x10, x10, x3

    // Next block down P
    ld1 {v18.4s, v19.4s}, [x10]
    fmul v18.4s, v18.4s, v0.s[0]
    fmul v19.4s, v19.4s, v0.s[0]
    add x10, x10, x3

    // Third block down P
    ld1 {v20.4s, v21.4s}, [x10]
    fmul v20.4s, v20.4s, v0.s[0]
    fmul v21.4s, v21.4s, v0.s[0]

    // Store results
    mov x10, x9
    st1 {v16.4s, v17.4s}, [x10]
    add x10, x10, x3
    st1 {v18.4s, v19.4s}, [x10]
    add x10, x10, x3
    st1 {v20.4s, v21.4s}, [x10]

    // Advance P and P_out pointers by 32 bytes (next row in tile)
    add x1, x1, #32
    add x9, x9, #32

    // Inner loop setup: k = i + 1
    add x10, x8, #1
    cmp x10, #8
    b.ge L_Cloop_end3
    
    mov x11, x1                // Temp pointer to P for inner loop
    add x12, x12, #4           // Move to next element in Lii row

L_Cloop_innerm3:
    // Load Lii(i, k)
    ldr s0, [x12]
    mov x4, x11

    // Update 1st block row: P -= L_ik * P_solved
    ld1 {v1.4s, v2.4s}, [x4]
    fmls v1.4s, v16.4s, v0.s[0]
    fmls v2.4s, v17.4s, v0.s[0]
    st1 {v1.4s, v2.4s}, [x4]
    add x4, x4, x3

    // Update 2nd block row
    ld1 {v3.4s, v4.4s}, [x4]
    fmls v3.4s, v18.4s, v0.s[0]
    fmls v4.4s, v19.4s, v0.s[0]
    st1 {v3.4s, v4.4s}, [x4]
    add x4, x4, x3

    // Update 3rd block row
    ld1 {v5.4s, v6.4s}, [x4]
    fmls v5.4s, v20.4s, v0.s[0]
    fmls v6.4s, v21.4s, v0.s[0]
    st1 {v5.4s, v6.4s}, [x4]

    add x11, x11, #32          // Next row in P
    add x10, x10, #1           // k++
    add x12, x12, #4           // Next col in Lii
    cmp x10, #8
    b.lt L_Cloop_innerm3

L_Cloop_end3:
    add x8, x8, #1
    cmp x8, #8
    b.lt L_Cloopm3
    ret

// ===================================================================
// K = 2 LOOP
// ===================================================================
L_Cloopm2:
    add x12, x0, x8, lsl #2
    ldr s0, [x12]

    mov x10, x1
    ld1 {v16.4s, v17.4s}, [x10]
    fmul v16.4s, v16.4s, v0.s[0]
    fmul v17.4s, v17.4s, v0.s[0]
    add x10, x10, x3

    ld1 {v18.4s, v19.4s}, [x10]
    fmul v18.4s, v18.4s, v0.s[0]
    fmul v19.4s, v19.4s, v0.s[0]

    mov x10, x9
    st1 {v16.4s, v17.4s}, [x10]
    add x10, x10, x3
    st1 {v18.4s, v19.4s}, [x10]

    add x1, x1, #32
    add x9, x9, #32

    add x10, x8, #1
    cmp x10, #8
    b.ge L_Cloop_end2
    
    mov x11, x1
    add x12, x12, #4

L_Cloop_innerm2:
    ldr s0, [x12]
    mov x4, x11

    ld1 {v1.4s, v2.4s}, [x4]
    fmls v1.4s, v16.4s, v0.s[0]
    fmls v2.4s, v17.4s, v0.s[0]
    st1 {v1.4s, v2.4s}, [x4]
    add x4, x4, x3

    ld1 {v3.4s, v4.4s}, [x4]
    fmls v3.4s, v18.4s, v0.s[0]
    fmls v4.4s, v19.4s, v0.s[0]
    st1 {v3.4s, v4.4s}, [x4]

    add x11, x11, #32
    add x10, x10, #1
    add x12, x12, #4
    cmp x10, #8
    b.lt L_Cloop_innerm2

L_Cloop_end2:
    add x8, x8, #1
    cmp x8, #8
    b.lt L_Cloopm2
    ret

// ===================================================================
// K = 1 LOOP
// ===================================================================
L_Cloopm1:
    add x12, x0, x8, lsl #2
    ldr s0, [x12]

    mov x10, x1
    ld1 {v16.4s, v17.4s}, [x10]
    fmul v16.4s, v16.4s, v0.s[0]
    fmul v17.4s, v17.4s, v0.s[0]

    mov x10, x9
    st1 {v16.4s, v17.4s}, [x10]

    add x1, x1, #32
    add x9, x9, #32

    add x10, x8, #1
    cmp x10, #8
    b.ge L_Cloop_end1
    
    mov x11, x1
    add x12, x12, #4

L_Cloop_innerm1:
    ldr s0, [x12]
    
    ld1 {v1.4s, v2.4s}, [x11]
    fmls v1.4s, v16.4s, v0.s[0]
    fmls v2.4s, v17.4s, v0.s[0]
    st1 {v1.4s, v2.4s}, [x11]

    add x11, x11, #32
    add x10, x10, #1
    add x12, x12, #4
    cmp x10, #8
    b.lt L_Cloop_innerm1

L_Cloop_end1:
    add x8, x8, #1
    cmp x8, #8
    b.lt L_Cloopm1
    ret
    .cfi_endproc
    .p2align 2
    
_s_trsm_cholesky_th8:
    .cfi_startproc
    // Arguments:
    // x0 = Li (pointer to i-th diagonal block of L)
    // x1 = Pi (pointer to first block beneath i-th diagonal of P)
    // x2 = m (number of blocks beneath the diagonal)
    // x3 = TS (tile size stride)

    // Convert float stride to byte stride
    lsl x3, x3, #2

    // x8 = Start of first block beneath i-th diagonal of Li
    add x8, x0, x3

    // x4 = outer loop counter (walks down the column)
    mov x4, #0

L_Walk_down_cols:
    // Load the entire 8x8 block of P into registers v16 - v31
    // (Each row of 8 floats takes two 4s registers)
    mov x10, x1
    ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x10], #64
    ld1 {v20.4s, v21.4s, v22.4s, v23.4s}, [x10], #64
    ld1 {v24.4s, v25.4s, v26.4s, v27.4s}, [x10], #64
    ld1 {v28.4s, v29.4s, v30.4s, v31.4s}, [x10]

    // x9 = Pointer to Lii
    mov x9, x0
    mov x10, x8   // Temp pointer for stores

// ===================================================================
// ITERATION 0
// ===================================================================
    ld1 {v0.4s, v1.4s}, [x9] // Load first row of Lii

    // Solve row 0: P0 *= Lii(0,0)
    fmul v16.4s, v16.4s, v0.s[0]
    fmul v17.4s, v17.4s, v0.s[0]
    st1 {v16.4s, v17.4s}, [x10], #32

    // Update rhs: P[1:7] -= P0 * Lii(0, j)
    fmls v18.4s, v16.4s, v0.s[1]
    fmls v19.4s, v17.4s, v0.s[1]
    fmls v20.4s, v16.4s, v0.s[2]
    fmls v21.4s, v17.4s, v0.s[2]
    fmls v22.4s, v16.4s, v0.s[3]
    fmls v23.4s, v17.4s, v0.s[3]
    fmls v24.4s, v16.4s, v1.s[0]
    fmls v25.4s, v17.4s, v1.s[0]
    fmls v26.4s, v16.4s, v1.s[1]
    fmls v27.4s, v17.4s, v1.s[1]
    fmls v28.4s, v16.4s, v1.s[2]
    fmls v29.4s, v17.4s, v1.s[2]
    fmls v30.4s, v16.4s, v1.s[3]
    fmls v31.4s, v17.4s, v1.s[3]

    // Advance Lii pointer by 36 bytes (next row + skip 0)
    add x9, x9, #36

// ===================================================================
// ITERATION 1
// ===================================================================
    ld1 {v0.4s, v1.4s}, [x9]

    // Solve row 1
    fmul v18.4s, v18.4s, v0.s[0]
    fmul v19.4s, v19.4s, v0.s[0]
    st1 {v18.4s, v19.4s}, [x10], #32

    // Update rhs
    fmls v20.4s, v18.4s, v0.s[1]
    fmls v21.4s, v19.4s, v0.s[1]
    fmls v22.4s, v18.4s, v0.s[2]
    fmls v23.4s, v19.4s, v0.s[2]
    fmls v24.4s, v18.4s, v0.s[3]
    fmls v25.4s, v19.4s, v0.s[3]
    fmls v26.4s, v18.4s, v1.s[0]
    fmls v27.4s, v19.4s, v1.s[0]
    fmls v28.4s, v18.4s, v1.s[1]
    fmls v29.4s, v19.4s, v1.s[1]
    fmls v30.4s, v18.4s, v1.s[2]
    fmls v31.4s, v19.4s, v1.s[2]

    add x9, x9, #36

// ===================================================================
// ITERATION 2
// ===================================================================
    ld1 {v0.4s, v1.4s}, [x9]

    fmul v20.4s, v20.4s, v0.s[0]
    fmul v21.4s, v21.4s, v0.s[0]
    st1 {v20.4s, v21.4s}, [x10], #32

    fmls v22.4s, v20.4s, v0.s[1]
    fmls v23.4s, v21.4s, v0.s[1]
    fmls v24.4s, v20.4s, v0.s[2]
    fmls v25.4s, v21.4s, v0.s[2]
    fmls v26.4s, v20.4s, v0.s[3]
    fmls v27.4s, v21.4s, v0.s[3]
    fmls v28.4s, v20.4s, v1.s[0]
    fmls v29.4s, v21.4s, v1.s[0]
    fmls v30.4s, v20.4s, v1.s[1]
    fmls v31.4s, v21.4s, v1.s[1]

    add x9, x9, #36

// ===================================================================
// ITERATION 3
// ===================================================================
    ld1 {v0.4s, v1.4s}, [x9]

    fmul v22.4s, v22.4s, v0.s[0]
    fmul v23.4s, v23.4s, v0.s[0]
    st1 {v22.4s, v23.4s}, [x10], #32

    fmls v24.4s, v22.4s, v0.s[1]
    fmls v25.4s, v23.4s, v0.s[1]
    fmls v26.4s, v22.4s, v0.s[2]
    fmls v27.4s, v23.4s, v0.s[2]
    fmls v28.4s, v22.4s, v0.s[3]
    fmls v29.4s, v23.4s, v0.s[3]
    fmls v30.4s, v22.4s, v1.s[0]
    fmls v31.4s, v23.4s, v1.s[0]

    add x9, x9, #36

// ===================================================================
// ITERATION 4
// ===================================================================
    ld1 {v0.4s, v1.4s}, [x9]

    fmul v24.4s, v24.4s, v0.s[0]
    fmul v25.4s, v25.4s, v0.s[0]
    st1 {v24.4s, v25.4s}, [x10], #32

    fmls v26.4s, v24.4s, v0.s[1]
    fmls v27.4s, v25.4s, v0.s[1]
    fmls v28.4s, v24.4s, v0.s[2]
    fmls v29.4s, v25.4s, v0.s[2]
    fmls v30.4s, v24.4s, v0.s[3]
    fmls v31.4s, v25.4s, v0.s[3]

    add x9, x9, #36

// ===================================================================
// ITERATION 5
// ===================================================================
    ld1 {v0.4s, v1.4s}, [x9]

    fmul v26.4s, v26.4s, v0.s[0]
    fmul v27.4s, v27.4s, v0.s[0]
    st1 {v26.4s, v27.4s}, [x10], #32

    fmls v28.4s, v26.4s, v0.s[1]
    fmls v29.4s, v27.4s, v0.s[1]
    fmls v30.4s, v26.4s, v0.s[2]
    fmls v31.4s, v27.4s, v0.s[2]

    add x9, x9, #36

// ===================================================================
// ITERATION 6
// ===================================================================
    ld1 {v0.4s, v1.4s}, [x9]

    fmul v28.4s, v28.4s, v0.s[0]
    fmul v29.4s, v29.4s, v0.s[0]
    st1 {v28.4s, v29.4s}, [x10], #32

    fmls v30.4s, v28.4s, v0.s[1]
    fmls v31.4s, v29.4s, v0.s[1]

    add x9, x9, #36

// ===================================================================
// ITERATION 7
// ===================================================================
    ld1 {v0.4s, v1.4s}, [x9]

    fmul v30.4s, v30.4s, v0.s[0]
    fmul v31.4s, v31.4s, v0.s[0]
    st1 {v30.4s, v31.4s}, [x10]

    // Advance block pointers
    add x8, x8, x3
    add x1, x1, x3
    add x4, x4, #1
    cmp x4, x2
    b.lt L_Walk_down_cols

    ret
    .cfi_endproc

// ============================================================================
// s_trsm_rlt_16x16_th16(L_diag, P_panel, L_panel, nb, TS)
// TRSM for TH=16 blocks 
// x0 = L_diag (diagonal block with inverse diagonals)
// x1 = P_panel (input panel)
// x2 = L_panel (output panel)
// x3 = nb (number of blocks)
// x4 = TS (tile stride in floats)
// ============================================================================
    .globl _s_trsm_rlt_16x16_th16
    .globl _s_trsm_rlt_16x16_th16
    .p2align 2

_s_trsm_rlt_16x16_th16:
    .cfi_startproc
    // Preserve Darwin arm64 callee-saved SIMD lanes v8-v15.d[0].
    stp d8,  d9,  [sp, #-16]!
    stp d10, d11, [sp, #-16]!
    stp d12, d13, [sp, #-16]!
    stp d14, d15, [sp, #-16]!

    // Convert TS to bytes
    lsl x4, x4, #2

    // x5 = end address = P_panel + nb * TS
    mul x5, x3, x4
    add x5, x5, x1

L_blocks_loop_16:
    // ===========
    // Columns 0-3
    // ===========
    // Load columns 0-3 of P (each column is 16 floats = 4 registers)
    mov x6, x1
    ld1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x6], #64    // col0
    ld1 {v4.4s, v5.4s, v6.4s, v7.4s}, [x6], #64    // col1
    ld1 {v8.4s, v9.4s, v10.4s, v11.4s}, [x6], #64  // col2
    ld1 {v12.4s, v13.4s, v14.4s, v15.4s}, [x6]     // col3

    // Solve column 0: scale by L(0,0)^{-1} at offset 0
    ldr s31, [x0, #0]
    fmul v0.4s, v0.4s, v31.s[0]
    fmul v1.4s, v1.4s, v31.s[0]
    fmul v2.4s, v2.4s, v31.s[0]
    fmul v3.4s, v3.4s, v31.s[0]

    // Update cols 1-3 with col 0
    // L(1,0) at offset 4
    ldr s31, [x0, #4]
    fmls v4.4s, v0.4s, v31.s[0]
    fmls v5.4s, v1.4s, v31.s[0]
    fmls v6.4s, v2.4s, v31.s[0]
    fmls v7.4s, v3.4s, v31.s[0]
    // L(2,0) at offset 8
    ldr s31, [x0, #8]
    fmls v8.4s, v0.4s, v31.s[0]
    fmls v9.4s, v1.4s, v31.s[0]
    fmls v10.4s, v2.4s, v31.s[0]
    fmls v11.4s, v3.4s, v31.s[0]
    // L(3,0) at offset 12
    ldr s31, [x0, #12]
    fmls v12.4s, v0.4s, v31.s[0]
    fmls v13.4s, v1.4s, v31.s[0]
    fmls v14.4s, v2.4s, v31.s[0]
    fmls v15.4s, v3.4s, v31.s[0]

    // Solve column 1: L(1,1) at offset 68 (col1 start=64, row1=+4)
    ldr s31, [x0, #68]
    fmul v4.4s, v4.4s, v31.s[0]
    fmul v5.4s, v5.4s, v31.s[0]
    fmul v6.4s, v6.4s, v31.s[0]
    fmul v7.4s, v7.4s, v31.s[0]

    // Update cols 2-3 with col 1
    ldr s31, [x0, #72]   // L(2,1)
    fmls v8.4s, v4.4s, v31.s[0]
    fmls v9.4s, v5.4s, v31.s[0]
    fmls v10.4s, v6.4s, v31.s[0]
    fmls v11.4s, v7.4s, v31.s[0]
    ldr s31, [x0, #76]   // L(3,1)
    fmls v12.4s, v4.4s, v31.s[0]
    fmls v13.4s, v5.4s, v31.s[0]
    fmls v14.4s, v6.4s, v31.s[0]
    fmls v15.4s, v7.4s, v31.s[0]

    // Solve column 2: L(2,2) at offset 136 (col2 start=128, row2=+8)
    ldr s31, [x0, #136]
    fmul v8.4s, v8.4s, v31.s[0]
    fmul v9.4s, v9.4s, v31.s[0]
    fmul v10.4s, v10.4s, v31.s[0]
    fmul v11.4s, v11.4s, v31.s[0]

    // Update col 3 with col 2
    ldr s31, [x0, #140]  // L(3,2)
    fmls v12.4s, v8.4s, v31.s[0]
    fmls v13.4s, v9.4s, v31.s[0]
    fmls v14.4s, v10.4s, v31.s[0]
    fmls v15.4s, v11.4s, v31.s[0]

    // Solve column 3: L(3,3) at offset 204 (col3 start=192, row3=+12)
    ldr s31, [x0, #204]
    fmul v12.4s, v12.4s, v31.s[0]
    fmul v13.4s, v13.4s, v31.s[0]
    fmul v14.4s, v14.4s, v31.s[0]
    fmul v15.4s, v15.4s, v31.s[0]

    // Store cols 0-3 to L_panel
    mov x6, x2
    st1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x6], #64
    st1 {v4.4s, v5.4s, v6.4s, v7.4s}, [x6], #64
    st1 {v8.4s, v9.4s, v10.4s, v11.4s}, [x6], #64
    st1 {v12.4s, v13.4s, v14.4s, v15.4s}, [x6]

    // ===========
    // Columns 4-7
    // ===========
    // Load cols 4-7 into v16-v31
    add x6, x1, #256
    ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x6], #64  // col4
    ld1 {v20.4s, v21.4s, v22.4s, v23.4s}, [x6], #64  // col5
    ld1 {v24.4s, v25.4s, v26.4s, v27.4s}, [x6], #64  // col6
    ld1 {v28.4s, v29.4s, v30.4s, v31.4s}, [x6]       // col7

    // Update cols 4-7 with cols 0-3
    // L(4,0) at offset 16
    ldr s0, [x0, #16]
    mov x6, x2
    ld1 {v1.4s, v2.4s, v3.4s, v4.4s}, [x6]  // reload col0
    fmls v16.4s, v1.4s, v0.s[0]
    fmls v17.4s, v2.4s, v0.s[0]
    fmls v18.4s, v3.4s, v0.s[0]
    fmls v19.4s, v4.4s, v0.s[0]
    // L(5,0) at offset 20
    ldr s0, [x0, #20]
    fmls v20.4s, v1.4s, v0.s[0]
    fmls v21.4s, v2.4s, v0.s[0]
    fmls v22.4s, v3.4s, v0.s[0]
    fmls v23.4s, v4.4s, v0.s[0]
    // L(6,0) at offset 24
    ldr s0, [x0, #24]
    fmls v24.4s, v1.4s, v0.s[0]
    fmls v25.4s, v2.4s, v0.s[0]
    fmls v26.4s, v3.4s, v0.s[0]
    fmls v27.4s, v4.4s, v0.s[0]
    // L(7,0) at offset 28
    ldr s0, [x0, #28]
    fmls v28.4s, v1.4s, v0.s[0]
    fmls v29.4s, v2.4s, v0.s[0]
    fmls v30.4s, v3.4s, v0.s[0]
    fmls v31.4s, v4.4s, v0.s[0]

    // Update 4-7 with col 1 (from memory)
    add x6, x2, #64
    ld1 {v1.4s, v2.4s, v3.4s, v4.4s}, [x6]  // reload col1
    ldr s0, [x0, #80]    // L(4,1)
    fmls v16.4s, v1.4s, v0.s[0]
    fmls v17.4s, v2.4s, v0.s[0]
    fmls v18.4s, v3.4s, v0.s[0]
    fmls v19.4s, v4.4s, v0.s[0]
    ldr s0, [x0, #84]    // L(5,1)
    fmls v20.4s, v1.4s, v0.s[0]
    fmls v21.4s, v2.4s, v0.s[0]
    fmls v22.4s, v3.4s, v0.s[0]
    fmls v23.4s, v4.4s, v0.s[0]
    ldr s0, [x0, #88]    // L(6,1)
    fmls v24.4s, v1.4s, v0.s[0]
    fmls v25.4s, v2.4s, v0.s[0]
    fmls v26.4s, v3.4s, v0.s[0]
    fmls v27.4s, v4.4s, v0.s[0]
    ldr s0, [x0, #92]    // L(7,1)
    fmls v28.4s, v1.4s, v0.s[0]
    fmls v29.4s, v2.4s, v0.s[0]
    fmls v30.4s, v3.4s, v0.s[0]
    fmls v31.4s, v4.4s, v0.s[0]

    // Update 4-7 with col 2
    add x6, x2, #128
    ld1 {v1.4s, v2.4s, v3.4s, v4.4s}, [x6]  // reload col2
    ldr s0, [x0, #144]   // L(4,2)
    fmls v16.4s, v1.4s, v0.s[0]
    fmls v17.4s, v2.4s, v0.s[0]
    fmls v18.4s, v3.4s, v0.s[0]
    fmls v19.4s, v4.4s, v0.s[0]
    ldr s0, [x0, #148]   // L(5,2)
    fmls v20.4s, v1.4s, v0.s[0]
    fmls v21.4s, v2.4s, v0.s[0]
    fmls v22.4s, v3.4s, v0.s[0]
    fmls v23.4s, v4.4s, v0.s[0]
    ldr s0, [x0, #152]   // L(6,2)
    fmls v24.4s, v1.4s, v0.s[0]
    fmls v25.4s, v2.4s, v0.s[0]
    fmls v26.4s, v3.4s, v0.s[0]
    fmls v27.4s, v4.4s, v0.s[0]
    ldr s0, [x0, #156]   // L(7,2)
    fmls v28.4s, v1.4s, v0.s[0]
    fmls v29.4s, v2.4s, v0.s[0]
    fmls v30.4s, v3.4s, v0.s[0]
    fmls v31.4s, v4.4s, v0.s[0]

    // Update 4-7 with col 3
    add x6, x2, #192
    ld1 {v1.4s, v2.4s, v3.4s, v4.4s}, [x6]  // reload col3
    ldr s0, [x0, #208]   // L(4,3)
    fmls v16.4s, v1.4s, v0.s[0]
    fmls v17.4s, v2.4s, v0.s[0]
    fmls v18.4s, v3.4s, v0.s[0]
    fmls v19.4s, v4.4s, v0.s[0]
    ldr s0, [x0, #212]   // L(5,3)
    fmls v20.4s, v1.4s, v0.s[0]
    fmls v21.4s, v2.4s, v0.s[0]
    fmls v22.4s, v3.4s, v0.s[0]
    fmls v23.4s, v4.4s, v0.s[0]
    ldr s0, [x0, #216]   // L(6,3)
    fmls v24.4s, v1.4s, v0.s[0]
    fmls v25.4s, v2.4s, v0.s[0]
    fmls v26.4s, v3.4s, v0.s[0]
    fmls v27.4s, v4.4s, v0.s[0]
    ldr s0, [x0, #220]   // L(7,3)
    fmls v28.4s, v1.4s, v0.s[0]
    fmls v29.4s, v2.4s, v0.s[0]
    fmls v30.4s, v3.4s, v0.s[0]
    fmls v31.4s, v4.4s, v0.s[0]

    // Internal solve for cols 4-7
    // Solve col 4: L(4,4) at offset 272 (col4=256 + row4=16)
    ldr s0, [x0, #272]
    fmul v16.4s, v16.4s, v0.s[0]
    fmul v17.4s, v17.4s, v0.s[0]
    fmul v18.4s, v18.4s, v0.s[0]
    fmul v19.4s, v19.4s, v0.s[0]

    // Update 5,6,7 with 4
    ldr s0, [x0, #276]   // L(5,4)
    fmls v20.4s, v16.4s, v0.s[0]
    fmls v21.4s, v17.4s, v0.s[0]
    fmls v22.4s, v18.4s, v0.s[0]
    fmls v23.4s, v19.4s, v0.s[0]
    ldr s0, [x0, #280]   // L(6,4)
    fmls v24.4s, v16.4s, v0.s[0]
    fmls v25.4s, v17.4s, v0.s[0]
    fmls v26.4s, v18.4s, v0.s[0]
    fmls v27.4s, v19.4s, v0.s[0]
    ldr s0, [x0, #284]   // L(7,4)
    fmls v28.4s, v16.4s, v0.s[0]
    fmls v29.4s, v17.4s, v0.s[0]
    fmls v30.4s, v18.4s, v0.s[0]
    fmls v31.4s, v19.4s, v0.s[0]

    // Solve col 5: L(5,5) at offset 340 (col5=320 + row5=20)
    ldr s0, [x0, #340]
    fmul v20.4s, v20.4s, v0.s[0]
    fmul v21.4s, v21.4s, v0.s[0]
    fmul v22.4s, v22.4s, v0.s[0]
    fmul v23.4s, v23.4s, v0.s[0]

    // Update 6,7 with 5
    ldr s0, [x0, #344]   // L(6,5)
    fmls v24.4s, v20.4s, v0.s[0]
    fmls v25.4s, v21.4s, v0.s[0]
    fmls v26.4s, v22.4s, v0.s[0]
    fmls v27.4s, v23.4s, v0.s[0]
    ldr s0, [x0, #348]   // L(7,5)
    fmls v28.4s, v20.4s, v0.s[0]
    fmls v29.4s, v21.4s, v0.s[0]
    fmls v30.4s, v22.4s, v0.s[0]
    fmls v31.4s, v23.4s, v0.s[0]

    // Solve col 6: L(6,6) at offset 408 (col6=384 + row6=24)
    ldr s0, [x0, #408]
    fmul v24.4s, v24.4s, v0.s[0]
    fmul v25.4s, v25.4s, v0.s[0]
    fmul v26.4s, v26.4s, v0.s[0]
    fmul v27.4s, v27.4s, v0.s[0]

    // Update 7 with 6
    ldr s0, [x0, #412]   // L(7,6)
    fmls v28.4s, v24.4s, v0.s[0]
    fmls v29.4s, v25.4s, v0.s[0]
    fmls v30.4s, v26.4s, v0.s[0]
    fmls v31.4s, v27.4s, v0.s[0]

    // Solve col 7: L(7,7) at offset 476 (col7=448 + row7=28)
    ldr s0, [x0, #476]
    fmul v28.4s, v28.4s, v0.s[0]
    fmul v29.4s, v29.4s, v0.s[0]
    fmul v30.4s, v30.4s, v0.s[0]
    fmul v31.4s, v31.4s, v0.s[0]

    // Store cols 4-7
    add x6, x2, #256
    st1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x6], #64
    st1 {v20.4s, v21.4s, v22.4s, v23.4s}, [x6], #64
    st1 {v24.4s, v25.4s, v26.4s, v27.4s}, [x6], #64
    st1 {v28.4s, v29.4s, v30.4s, v31.4s}, [x6]

    // ===========
    // Columns 8-11
    // ===========
    add x6, x1, #512
    ld1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x6], #64    // col8
    ld1 {v4.4s, v5.4s, v6.4s, v7.4s}, [x6], #64    // col9
    ld1 {v8.4s, v9.4s, v10.4s, v11.4s}, [x6], #64  // col10
    ld1 {v12.4s, v13.4s, v14.4s, v15.4s}, [x6]     // col11

    // Update 8-11 with cols 0-7 from memory
    // We'll process this systematically using loads from L_panel

    // Update with col 0
    mov x6, x2
    ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x6]
    ldr s31, [x0, #32]   // L(8,0)
    fmls v0.4s, v16.4s, v31.s[0]
    fmls v1.4s, v17.4s, v31.s[0]
    fmls v2.4s, v18.4s, v31.s[0]
    fmls v3.4s, v19.4s, v31.s[0]
    ldr s31, [x0, #36]   // L(9,0)
    fmls v4.4s, v16.4s, v31.s[0]
    fmls v5.4s, v17.4s, v31.s[0]
    fmls v6.4s, v18.4s, v31.s[0]
    fmls v7.4s, v19.4s, v31.s[0]
    ldr s31, [x0, #40]   // L(10,0)
    fmls v8.4s, v16.4s, v31.s[0]
    fmls v9.4s, v17.4s, v31.s[0]
    fmls v10.4s, v18.4s, v31.s[0]
    fmls v11.4s, v19.4s, v31.s[0]
    ldr s31, [x0, #44]   // L(11,0)
    fmls v12.4s, v16.4s, v31.s[0]
    fmls v13.4s, v17.4s, v31.s[0]
    fmls v14.4s, v18.4s, v31.s[0]
    fmls v15.4s, v19.4s, v31.s[0]

    // Update with col 1
    add x6, x2, #64
    ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x6]
    ldr s31, [x0, #96]   // L(8,1)
    fmls v0.4s, v16.4s, v31.s[0]
    fmls v1.4s, v17.4s, v31.s[0]
    fmls v2.4s, v18.4s, v31.s[0]
    fmls v3.4s, v19.4s, v31.s[0]
    ldr s31, [x0, #100]  // L(9,1)
    fmls v4.4s, v16.4s, v31.s[0]
    fmls v5.4s, v17.4s, v31.s[0]
    fmls v6.4s, v18.4s, v31.s[0]
    fmls v7.4s, v19.4s, v31.s[0]
    ldr s31, [x0, #104]  // L(10,1)
    fmls v8.4s, v16.4s, v31.s[0]
    fmls v9.4s, v17.4s, v31.s[0]
    fmls v10.4s, v18.4s, v31.s[0]
    fmls v11.4s, v19.4s, v31.s[0]
    ldr s31, [x0, #108]  // L(11,1)
    fmls v12.4s, v16.4s, v31.s[0]
    fmls v13.4s, v17.4s, v31.s[0]
    fmls v14.4s, v18.4s, v31.s[0]
    fmls v15.4s, v19.4s, v31.s[0]

    // Update with col 2
    add x6, x2, #128
    ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x6]
    ldr s31, [x0, #160]  // L(8,2)
    fmls v0.4s, v16.4s, v31.s[0]
    fmls v1.4s, v17.4s, v31.s[0]
    fmls v2.4s, v18.4s, v31.s[0]
    fmls v3.4s, v19.4s, v31.s[0]
    ldr s31, [x0, #164]  // L(9,2)
    fmls v4.4s, v16.4s, v31.s[0]
    fmls v5.4s, v17.4s, v31.s[0]
    fmls v6.4s, v18.4s, v31.s[0]
    fmls v7.4s, v19.4s, v31.s[0]
    ldr s31, [x0, #168]  // L(10,2)
    fmls v8.4s, v16.4s, v31.s[0]
    fmls v9.4s, v17.4s, v31.s[0]
    fmls v10.4s, v18.4s, v31.s[0]
    fmls v11.4s, v19.4s, v31.s[0]
    ldr s31, [x0, #172]  // L(11,2)
    fmls v12.4s, v16.4s, v31.s[0]
    fmls v13.4s, v17.4s, v31.s[0]
    fmls v14.4s, v18.4s, v31.s[0]
    fmls v15.4s, v19.4s, v31.s[0]

    // Update with col 3
    add x6, x2, #192
    ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x6]
    ldr s31, [x0, #224]  // L(8,3)
    fmls v0.4s, v16.4s, v31.s[0]
    fmls v1.4s, v17.4s, v31.s[0]
    fmls v2.4s, v18.4s, v31.s[0]
    fmls v3.4s, v19.4s, v31.s[0]
    ldr s31, [x0, #228]  // L(9,3)
    fmls v4.4s, v16.4s, v31.s[0]
    fmls v5.4s, v17.4s, v31.s[0]
    fmls v6.4s, v18.4s, v31.s[0]
    fmls v7.4s, v19.4s, v31.s[0]
    ldr s31, [x0, #232]  // L(10,3)
    fmls v8.4s, v16.4s, v31.s[0]
    fmls v9.4s, v17.4s, v31.s[0]
    fmls v10.4s, v18.4s, v31.s[0]
    fmls v11.4s, v19.4s, v31.s[0]
    ldr s31, [x0, #236]  // L(11,3)
    fmls v12.4s, v16.4s, v31.s[0]
    fmls v13.4s, v17.4s, v31.s[0]
    fmls v14.4s, v18.4s, v31.s[0]
    fmls v15.4s, v19.4s, v31.s[0]

    // Update with col 4
    add x6, x2, #256
    ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x6]
    ldr s31, [x0, #288]  // L(8,4)
    fmls v0.4s, v16.4s, v31.s[0]
    fmls v1.4s, v17.4s, v31.s[0]
    fmls v2.4s, v18.4s, v31.s[0]
    fmls v3.4s, v19.4s, v31.s[0]
    ldr s31, [x0, #292]  // L(9,4)
    fmls v4.4s, v16.4s, v31.s[0]
    fmls v5.4s, v17.4s, v31.s[0]
    fmls v6.4s, v18.4s, v31.s[0]
    fmls v7.4s, v19.4s, v31.s[0]
    ldr s31, [x0, #296]  // L(10,4)
    fmls v8.4s, v16.4s, v31.s[0]
    fmls v9.4s, v17.4s, v31.s[0]
    fmls v10.4s, v18.4s, v31.s[0]
    fmls v11.4s, v19.4s, v31.s[0]
    ldr s31, [x0, #300]  // L(11,4)
    fmls v12.4s, v16.4s, v31.s[0]
    fmls v13.4s, v17.4s, v31.s[0]
    fmls v14.4s, v18.4s, v31.s[0]
    fmls v15.4s, v19.4s, v31.s[0]

    // Update with col 5
    add x6, x2, #320
    ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x6]
    ldr s31, [x0, #352]  // L(8,5)
    fmls v0.4s, v16.4s, v31.s[0]
    fmls v1.4s, v17.4s, v31.s[0]
    fmls v2.4s, v18.4s, v31.s[0]
    fmls v3.4s, v19.4s, v31.s[0]
    ldr s31, [x0, #356]  // L(9,5)
    fmls v4.4s, v16.4s, v31.s[0]
    fmls v5.4s, v17.4s, v31.s[0]
    fmls v6.4s, v18.4s, v31.s[0]
    fmls v7.4s, v19.4s, v31.s[0]
    ldr s31, [x0, #360]  // L(10,5)
    fmls v8.4s, v16.4s, v31.s[0]
    fmls v9.4s, v17.4s, v31.s[0]
    fmls v10.4s, v18.4s, v31.s[0]
    fmls v11.4s, v19.4s, v31.s[0]
    ldr s31, [x0, #364]  // L(11,5)
    fmls v12.4s, v16.4s, v31.s[0]
    fmls v13.4s, v17.4s, v31.s[0]
    fmls v14.4s, v18.4s, v31.s[0]
    fmls v15.4s, v19.4s, v31.s[0]

    // Update with col 6
    add x6, x2, #384
    ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x6]
    ldr s31, [x0, #416]  // L(8,6)
    fmls v0.4s, v16.4s, v31.s[0]
    fmls v1.4s, v17.4s, v31.s[0]
    fmls v2.4s, v18.4s, v31.s[0]
    fmls v3.4s, v19.4s, v31.s[0]
    ldr s31, [x0, #420]  // L(9,6)
    fmls v4.4s, v16.4s, v31.s[0]
    fmls v5.4s, v17.4s, v31.s[0]
    fmls v6.4s, v18.4s, v31.s[0]
    fmls v7.4s, v19.4s, v31.s[0]
    ldr s31, [x0, #424]  // L(10,6)
    fmls v8.4s, v16.4s, v31.s[0]
    fmls v9.4s, v17.4s, v31.s[0]
    fmls v10.4s, v18.4s, v31.s[0]
    fmls v11.4s, v19.4s, v31.s[0]
    ldr s31, [x0, #428]  // L(11,6)
    fmls v12.4s, v16.4s, v31.s[0]
    fmls v13.4s, v17.4s, v31.s[0]
    fmls v14.4s, v18.4s, v31.s[0]
    fmls v15.4s, v19.4s, v31.s[0]

    // Update with col 7
    add x6, x2, #448
    ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x6]
    ldr s31, [x0, #480]  // L(8,7)
    fmls v0.4s, v16.4s, v31.s[0]
    fmls v1.4s, v17.4s, v31.s[0]
    fmls v2.4s, v18.4s, v31.s[0]
    fmls v3.4s, v19.4s, v31.s[0]
    ldr s31, [x0, #484]  // L(9,7)
    fmls v4.4s, v16.4s, v31.s[0]
    fmls v5.4s, v17.4s, v31.s[0]
    fmls v6.4s, v18.4s, v31.s[0]
    fmls v7.4s, v19.4s, v31.s[0]
    ldr s31, [x0, #488]  // L(10,7)
    fmls v8.4s, v16.4s, v31.s[0]
    fmls v9.4s, v17.4s, v31.s[0]
    fmls v10.4s, v18.4s, v31.s[0]
    fmls v11.4s, v19.4s, v31.s[0]
    ldr s31, [x0, #492]  // L(11,7)
    fmls v12.4s, v16.4s, v31.s[0]
    fmls v13.4s, v17.4s, v31.s[0]
    fmls v14.4s, v18.4s, v31.s[0]
    fmls v15.4s, v19.4s, v31.s[0]

    // Internal solve 8-11
    // Solve col 8: L(8,8) at offset 544 (col8=512 + row8=32)
    ldr s31, [x0, #544]
    fmul v0.4s, v0.4s, v31.s[0]
    fmul v1.4s, v1.4s, v31.s[0]
    fmul v2.4s, v2.4s, v31.s[0]
    fmul v3.4s, v3.4s, v31.s[0]

    // Update 9,10,11 with 8
    ldr s31, [x0, #548]  // L(9,8)
    fmls v4.4s, v0.4s, v31.s[0]
    fmls v5.4s, v1.4s, v31.s[0]
    fmls v6.4s, v2.4s, v31.s[0]
    fmls v7.4s, v3.4s, v31.s[0]
    ldr s31, [x0, #552]  // L(10,8)
    fmls v8.4s, v0.4s, v31.s[0]
    fmls v9.4s, v1.4s, v31.s[0]
    fmls v10.4s, v2.4s, v31.s[0]
    fmls v11.4s, v3.4s, v31.s[0]
    ldr s31, [x0, #556]  // L(11,8)
    fmls v12.4s, v0.4s, v31.s[0]
    fmls v13.4s, v1.4s, v31.s[0]
    fmls v14.4s, v2.4s, v31.s[0]
    fmls v15.4s, v3.4s, v31.s[0]

    // Solve col 9: L(9,9) at offset 612 (col9=576 + row9=36)
    ldr s31, [x0, #612]
    fmul v4.4s, v4.4s, v31.s[0]
    fmul v5.4s, v5.4s, v31.s[0]
    fmul v6.4s, v6.4s, v31.s[0]
    fmul v7.4s, v7.4s, v31.s[0]

    // Update 10,11 with 9
    ldr s31, [x0, #616]  // L(10,9)
    fmls v8.4s, v4.4s, v31.s[0]
    fmls v9.4s, v5.4s, v31.s[0]
    fmls v10.4s, v6.4s, v31.s[0]
    fmls v11.4s, v7.4s, v31.s[0]
    ldr s31, [x0, #620]  // L(11,9)
    fmls v12.4s, v4.4s, v31.s[0]
    fmls v13.4s, v5.4s, v31.s[0]
    fmls v14.4s, v6.4s, v31.s[0]
    fmls v15.4s, v7.4s, v31.s[0]

    // Solve col 10: L(10,10) at offset 680 (col10=640 + row10=40)
    ldr s31, [x0, #680]
    fmul v8.4s, v8.4s, v31.s[0]
    fmul v9.4s, v9.4s, v31.s[0]
    fmul v10.4s, v10.4s, v31.s[0]
    fmul v11.4s, v11.4s, v31.s[0]

    // Update 11 with 10
    ldr s31, [x0, #684]  // L(11,10)
    fmls v12.4s, v8.4s, v31.s[0]
    fmls v13.4s, v9.4s, v31.s[0]
    fmls v14.4s, v10.4s, v31.s[0]
    fmls v15.4s, v11.4s, v31.s[0]

    // Solve col 11: L(11,11) at offset 748 (col11=704 + row11=44)
    ldr s31, [x0, #748]
    fmul v12.4s, v12.4s, v31.s[0]
    fmul v13.4s, v13.4s, v31.s[0]
    fmul v14.4s, v14.4s, v31.s[0]
    fmul v15.4s, v15.4s, v31.s[0]

    // Store cols 8-11
    add x6, x2, #512
    st1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x6], #64
    st1 {v4.4s, v5.4s, v6.4s, v7.4s}, [x6], #64
    st1 {v8.4s, v9.4s, v10.4s, v11.4s}, [x6], #64
    st1 {v12.4s, v13.4s, v14.4s, v15.4s}, [x6]

    // ===========
    // Columns 12-15
    // ===========
    add x6, x1, #768
    ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x6], #64  // col12
    ld1 {v20.4s, v21.4s, v22.4s, v23.4s}, [x6], #64  // col13
    ld1 {v24.4s, v25.4s, v26.4s, v27.4s}, [x6], #64  // col14
    ld1 {v28.4s, v29.4s, v30.4s, v31.4s}, [x6]       // col15

    // Update 12-15 with cols 0-11 from memory
    // col 0
    mov x6, x2
    ld1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x6]
    ldr s4, [x0, #48]    // L(12,0)
    fmls v16.4s, v0.4s, v4.s[0]
    fmls v17.4s, v1.4s, v4.s[0]
    fmls v18.4s, v2.4s, v4.s[0]
    fmls v19.4s, v3.4s, v4.s[0]
    ldr s4, [x0, #52]    // L(13,0)
    fmls v20.4s, v0.4s, v4.s[0]
    fmls v21.4s, v1.4s, v4.s[0]
    fmls v22.4s, v2.4s, v4.s[0]
    fmls v23.4s, v3.4s, v4.s[0]
    ldr s4, [x0, #56]    // L(14,0)
    fmls v24.4s, v0.4s, v4.s[0]
    fmls v25.4s, v1.4s, v4.s[0]
    fmls v26.4s, v2.4s, v4.s[0]
    fmls v27.4s, v3.4s, v4.s[0]
    ldr s4, [x0, #60]    // L(15,0)
    fmls v28.4s, v0.4s, v4.s[0]
    fmls v29.4s, v1.4s, v4.s[0]
    fmls v30.4s, v2.4s, v4.s[0]
    fmls v31.4s, v3.4s, v4.s[0]

    // col 1
    add x6, x2, #64
    ld1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x6]
    ldr s4, [x0, #112]   // L(12,1)
    fmls v16.4s, v0.4s, v4.s[0]
    fmls v17.4s, v1.4s, v4.s[0]
    fmls v18.4s, v2.4s, v4.s[0]
    fmls v19.4s, v3.4s, v4.s[0]
    ldr s4, [x0, #116]   // L(13,1)
    fmls v20.4s, v0.4s, v4.s[0]
    fmls v21.4s, v1.4s, v4.s[0]
    fmls v22.4s, v2.4s, v4.s[0]
    fmls v23.4s, v3.4s, v4.s[0]
    ldr s4, [x0, #120]   // L(14,1)
    fmls v24.4s, v0.4s, v4.s[0]
    fmls v25.4s, v1.4s, v4.s[0]
    fmls v26.4s, v2.4s, v4.s[0]
    fmls v27.4s, v3.4s, v4.s[0]
    ldr s4, [x0, #124]   // L(15,1)
    fmls v28.4s, v0.4s, v4.s[0]
    fmls v29.4s, v1.4s, v4.s[0]
    fmls v30.4s, v2.4s, v4.s[0]
    fmls v31.4s, v3.4s, v4.s[0]

    // col 2
    add x6, x2, #128
    ld1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x6]
    ldr s4, [x0, #176]   // L(12,2)
    fmls v16.4s, v0.4s, v4.s[0]
    fmls v17.4s, v1.4s, v4.s[0]
    fmls v18.4s, v2.4s, v4.s[0]
    fmls v19.4s, v3.4s, v4.s[0]
    ldr s4, [x0, #180]   // L(13,2)
    fmls v20.4s, v0.4s, v4.s[0]
    fmls v21.4s, v1.4s, v4.s[0]
    fmls v22.4s, v2.4s, v4.s[0]
    fmls v23.4s, v3.4s, v4.s[0]
    ldr s4, [x0, #184]   // L(14,2)
    fmls v24.4s, v0.4s, v4.s[0]
    fmls v25.4s, v1.4s, v4.s[0]
    fmls v26.4s, v2.4s, v4.s[0]
    fmls v27.4s, v3.4s, v4.s[0]
    ldr s4, [x0, #188]   // L(15,2)
    fmls v28.4s, v0.4s, v4.s[0]
    fmls v29.4s, v1.4s, v4.s[0]
    fmls v30.4s, v2.4s, v4.s[0]
    fmls v31.4s, v3.4s, v4.s[0]

    // col 3
    add x6, x2, #192
    ld1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x6]
    ldr s4, [x0, #240]   // L(12,3)
    fmls v16.4s, v0.4s, v4.s[0]
    fmls v17.4s, v1.4s, v4.s[0]
    fmls v18.4s, v2.4s, v4.s[0]
    fmls v19.4s, v3.4s, v4.s[0]
    ldr s4, [x0, #244]   // L(13,3)
    fmls v20.4s, v0.4s, v4.s[0]
    fmls v21.4s, v1.4s, v4.s[0]
    fmls v22.4s, v2.4s, v4.s[0]
    fmls v23.4s, v3.4s, v4.s[0]
    ldr s4, [x0, #248]   // L(14,3)
    fmls v24.4s, v0.4s, v4.s[0]
    fmls v25.4s, v1.4s, v4.s[0]
    fmls v26.4s, v2.4s, v4.s[0]
    fmls v27.4s, v3.4s, v4.s[0]
    ldr s4, [x0, #252]   // L(15,3)
    fmls v28.4s, v0.4s, v4.s[0]
    fmls v29.4s, v1.4s, v4.s[0]
    fmls v30.4s, v2.4s, v4.s[0]
    fmls v31.4s, v3.4s, v4.s[0]

    // col 4
    add x6, x2, #256
    ld1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x6]
    ldr s4, [x0, #304]   // L(12,4)
    fmls v16.4s, v0.4s, v4.s[0]
    fmls v17.4s, v1.4s, v4.s[0]
    fmls v18.4s, v2.4s, v4.s[0]
    fmls v19.4s, v3.4s, v4.s[0]
    ldr s4, [x0, #308]   // L(13,4)
    fmls v20.4s, v0.4s, v4.s[0]
    fmls v21.4s, v1.4s, v4.s[0]
    fmls v22.4s, v2.4s, v4.s[0]
    fmls v23.4s, v3.4s, v4.s[0]
    ldr s4, [x0, #312]   // L(14,4)
    fmls v24.4s, v0.4s, v4.s[0]
    fmls v25.4s, v1.4s, v4.s[0]
    fmls v26.4s, v2.4s, v4.s[0]
    fmls v27.4s, v3.4s, v4.s[0]
    ldr s4, [x0, #316]   // L(15,4)
    fmls v28.4s, v0.4s, v4.s[0]
    fmls v29.4s, v1.4s, v4.s[0]
    fmls v30.4s, v2.4s, v4.s[0]
    fmls v31.4s, v3.4s, v4.s[0]

    // col 5
    add x6, x2, #320
    ld1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x6]
    ldr s4, [x0, #368]   // L(12,5)
    fmls v16.4s, v0.4s, v4.s[0]
    fmls v17.4s, v1.4s, v4.s[0]
    fmls v18.4s, v2.4s, v4.s[0]
    fmls v19.4s, v3.4s, v4.s[0]
    ldr s4, [x0, #372]   // L(13,5)
    fmls v20.4s, v0.4s, v4.s[0]
    fmls v21.4s, v1.4s, v4.s[0]
    fmls v22.4s, v2.4s, v4.s[0]
    fmls v23.4s, v3.4s, v4.s[0]
    ldr s4, [x0, #376]   // L(14,5)
    fmls v24.4s, v0.4s, v4.s[0]
    fmls v25.4s, v1.4s, v4.s[0]
    fmls v26.4s, v2.4s, v4.s[0]
    fmls v27.4s, v3.4s, v4.s[0]
    ldr s4, [x0, #380]   // L(15,5)
    fmls v28.4s, v0.4s, v4.s[0]
    fmls v29.4s, v1.4s, v4.s[0]
    fmls v30.4s, v2.4s, v4.s[0]
    fmls v31.4s, v3.4s, v4.s[0]

    // col 6
    add x6, x2, #384
    ld1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x6]
    ldr s4, [x0, #432]   // L(12,6)
    fmls v16.4s, v0.4s, v4.s[0]
    fmls v17.4s, v1.4s, v4.s[0]
    fmls v18.4s, v2.4s, v4.s[0]
    fmls v19.4s, v3.4s, v4.s[0]
    ldr s4, [x0, #436]   // L(13,6)
    fmls v20.4s, v0.4s, v4.s[0]
    fmls v21.4s, v1.4s, v4.s[0]
    fmls v22.4s, v2.4s, v4.s[0]
    fmls v23.4s, v3.4s, v4.s[0]
    ldr s4, [x0, #440]   // L(14,6)
    fmls v24.4s, v0.4s, v4.s[0]
    fmls v25.4s, v1.4s, v4.s[0]
    fmls v26.4s, v2.4s, v4.s[0]
    fmls v27.4s, v3.4s, v4.s[0]
    ldr s4, [x0, #444]   // L(15,6)
    fmls v28.4s, v0.4s, v4.s[0]
    fmls v29.4s, v1.4s, v4.s[0]
    fmls v30.4s, v2.4s, v4.s[0]
    fmls v31.4s, v3.4s, v4.s[0]

    // col 7
    add x6, x2, #448
    ld1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x6]
    ldr s4, [x0, #496]   // L(12,7)
    fmls v16.4s, v0.4s, v4.s[0]
    fmls v17.4s, v1.4s, v4.s[0]
    fmls v18.4s, v2.4s, v4.s[0]
    fmls v19.4s, v3.4s, v4.s[0]
    ldr s4, [x0, #500]   // L(13,7)
    fmls v20.4s, v0.4s, v4.s[0]
    fmls v21.4s, v1.4s, v4.s[0]
    fmls v22.4s, v2.4s, v4.s[0]
    fmls v23.4s, v3.4s, v4.s[0]
    ldr s4, [x0, #504]   // L(14,7)
    fmls v24.4s, v0.4s, v4.s[0]
    fmls v25.4s, v1.4s, v4.s[0]
    fmls v26.4s, v2.4s, v4.s[0]
    fmls v27.4s, v3.4s, v4.s[0]
    ldr s4, [x0, #508]   // L(15,7)
    fmls v28.4s, v0.4s, v4.s[0]
    fmls v29.4s, v1.4s, v4.s[0]
    fmls v30.4s, v2.4s, v4.s[0]
    fmls v31.4s, v3.4s, v4.s[0]

    // col 8
    add x6, x2, #512
    ld1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x6]
    ldr s4, [x0, #560]   // L(12,8)
    fmls v16.4s, v0.4s, v4.s[0]
    fmls v17.4s, v1.4s, v4.s[0]
    fmls v18.4s, v2.4s, v4.s[0]
    fmls v19.4s, v3.4s, v4.s[0]
    ldr s4, [x0, #564]   // L(13,8)
    fmls v20.4s, v0.4s, v4.s[0]
    fmls v21.4s, v1.4s, v4.s[0]
    fmls v22.4s, v2.4s, v4.s[0]
    fmls v23.4s, v3.4s, v4.s[0]
    ldr s4, [x0, #568]   // L(14,8)
    fmls v24.4s, v0.4s, v4.s[0]
    fmls v25.4s, v1.4s, v4.s[0]
    fmls v26.4s, v2.4s, v4.s[0]
    fmls v27.4s, v3.4s, v4.s[0]
    ldr s4, [x0, #572]   // L(15,8)
    fmls v28.4s, v0.4s, v4.s[0]
    fmls v29.4s, v1.4s, v4.s[0]
    fmls v30.4s, v2.4s, v4.s[0]
    fmls v31.4s, v3.4s, v4.s[0]

    // col 9
    add x6, x2, #576
    ld1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x6]
    ldr s4, [x0, #624]   // L(12,9)
    fmls v16.4s, v0.4s, v4.s[0]
    fmls v17.4s, v1.4s, v4.s[0]
    fmls v18.4s, v2.4s, v4.s[0]
    fmls v19.4s, v3.4s, v4.s[0]
    ldr s4, [x0, #628]   // L(13,9)
    fmls v20.4s, v0.4s, v4.s[0]
    fmls v21.4s, v1.4s, v4.s[0]
    fmls v22.4s, v2.4s, v4.s[0]
    fmls v23.4s, v3.4s, v4.s[0]
    ldr s4, [x0, #632]   // L(14,9)
    fmls v24.4s, v0.4s, v4.s[0]
    fmls v25.4s, v1.4s, v4.s[0]
    fmls v26.4s, v2.4s, v4.s[0]
    fmls v27.4s, v3.4s, v4.s[0]
    ldr s4, [x0, #636]   // L(15,9)
    fmls v28.4s, v0.4s, v4.s[0]
    fmls v29.4s, v1.4s, v4.s[0]
    fmls v30.4s, v2.4s, v4.s[0]
    fmls v31.4s, v3.4s, v4.s[0]

    // col 10
    add x6, x2, #640
    ld1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x6]
    ldr s4, [x0, #688]   // L(12,10)
    fmls v16.4s, v0.4s, v4.s[0]
    fmls v17.4s, v1.4s, v4.s[0]
    fmls v18.4s, v2.4s, v4.s[0]
    fmls v19.4s, v3.4s, v4.s[0]
    ldr s4, [x0, #692]   // L(13,10)
    fmls v20.4s, v0.4s, v4.s[0]
    fmls v21.4s, v1.4s, v4.s[0]
    fmls v22.4s, v2.4s, v4.s[0]
    fmls v23.4s, v3.4s, v4.s[0]
    ldr s4, [x0, #696]   // L(14,10)
    fmls v24.4s, v0.4s, v4.s[0]
    fmls v25.4s, v1.4s, v4.s[0]
    fmls v26.4s, v2.4s, v4.s[0]
    fmls v27.4s, v3.4s, v4.s[0]
    ldr s4, [x0, #700]   // L(15,10)
    fmls v28.4s, v0.4s, v4.s[0]
    fmls v29.4s, v1.4s, v4.s[0]
    fmls v30.4s, v2.4s, v4.s[0]
    fmls v31.4s, v3.4s, v4.s[0]

    // col 11
    add x6, x2, #704
    ld1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x6]
    ldr s4, [x0, #752]   // L(12,11)
    fmls v16.4s, v0.4s, v4.s[0]
    fmls v17.4s, v1.4s, v4.s[0]
    fmls v18.4s, v2.4s, v4.s[0]
    fmls v19.4s, v3.4s, v4.s[0]
    ldr s4, [x0, #756]   // L(13,11)
    fmls v20.4s, v0.4s, v4.s[0]
    fmls v21.4s, v1.4s, v4.s[0]
    fmls v22.4s, v2.4s, v4.s[0]
    fmls v23.4s, v3.4s, v4.s[0]
    ldr s4, [x0, #760]   // L(14,11)
    fmls v24.4s, v0.4s, v4.s[0]
    fmls v25.4s, v1.4s, v4.s[0]
    fmls v26.4s, v2.4s, v4.s[0]
    fmls v27.4s, v3.4s, v4.s[0]
    ldr s4, [x0, #764]   // L(15,11)
    fmls v28.4s, v0.4s, v4.s[0]
    fmls v29.4s, v1.4s, v4.s[0]
    fmls v30.4s, v2.4s, v4.s[0]
    fmls v31.4s, v3.4s, v4.s[0]

    // Internal solve 12-15
    // Solve col 12: L(12,12) at offset 816 (col12=768 + row12=48)
    ldr s4, [x0, #816]
    fmul v16.4s, v16.4s, v4.s[0]
    fmul v17.4s, v17.4s, v4.s[0]
    fmul v18.4s, v18.4s, v4.s[0]
    fmul v19.4s, v19.4s, v4.s[0]

    // Update 13-15 with 12
    ldr s4, [x0, #820]   // L(13,12)
    fmls v20.4s, v16.4s, v4.s[0]
    fmls v21.4s, v17.4s, v4.s[0]
    fmls v22.4s, v18.4s, v4.s[0]
    fmls v23.4s, v19.4s, v4.s[0]
    ldr s4, [x0, #824]   // L(14,12)
    fmls v24.4s, v16.4s, v4.s[0]
    fmls v25.4s, v17.4s, v4.s[0]
    fmls v26.4s, v18.4s, v4.s[0]
    fmls v27.4s, v19.4s, v4.s[0]
    ldr s4, [x0, #828]   // L(15,12)
    fmls v28.4s, v16.4s, v4.s[0]
    fmls v29.4s, v17.4s, v4.s[0]
    fmls v30.4s, v18.4s, v4.s[0]
    fmls v31.4s, v19.4s, v4.s[0]

    // Solve col 13: L(13,13) at offset 884 (col13=832 + row13=52)
    ldr s4, [x0, #884]
    fmul v20.4s, v20.4s, v4.s[0]
    fmul v21.4s, v21.4s, v4.s[0]
    fmul v22.4s, v22.4s, v4.s[0]
    fmul v23.4s, v23.4s, v4.s[0]

    // Update 14-15 with 13
    ldr s4, [x0, #888]   // L(14,13)
    fmls v24.4s, v20.4s, v4.s[0]
    fmls v25.4s, v21.4s, v4.s[0]
    fmls v26.4s, v22.4s, v4.s[0]
    fmls v27.4s, v23.4s, v4.s[0]
    ldr s4, [x0, #892]   // L(15,13)
    fmls v28.4s, v20.4s, v4.s[0]
    fmls v29.4s, v21.4s, v4.s[0]
    fmls v30.4s, v22.4s, v4.s[0]
    fmls v31.4s, v23.4s, v4.s[0]

    // Solve col 14: L(14,14) at offset 952 (col14=896 + row14=56)
    ldr s4, [x0, #952]
    fmul v24.4s, v24.4s, v4.s[0]
    fmul v25.4s, v25.4s, v4.s[0]
    fmul v26.4s, v26.4s, v4.s[0]
    fmul v27.4s, v27.4s, v4.s[0]

    // Update 15 with 14
    ldr s4, [x0, #956]   // L(15,14)
    fmls v28.4s, v24.4s, v4.s[0]
    fmls v29.4s, v25.4s, v4.s[0]
    fmls v30.4s, v26.4s, v4.s[0]
    fmls v31.4s, v27.4s, v4.s[0]

    // Solve col 15: L(15,15) at offset 1020 (col15=960 + row15=60)
    ldr s4, [x0, #1020]
    fmul v28.4s, v28.4s, v4.s[0]
    fmul v29.4s, v29.4s, v4.s[0]
    fmul v30.4s, v30.4s, v4.s[0]
    fmul v31.4s, v31.4s, v4.s[0]

    // Store cols 12-15
    add x6, x2, #768
    st1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x6], #64
    st1 {v20.4s, v21.4s, v22.4s, v23.4s}, [x6], #64
    st1 {v24.4s, v25.4s, v26.4s, v27.4s}, [x6], #64
    st1 {v28.4s, v29.4s, v30.4s, v31.4s}, [x6]

    // Advance pointers
    add x2, x2, x4
    add x1, x1, x4
    cmp x1, x5
    b.lt L_blocks_loop_16

    ldp d14, d15, [sp], #16
    ldp d12, d13, [sp], #16
    ldp d10, d11, [sp], #16
    ldp d8,  d9,  [sp], #16
    ret
    .cfi_endproc


// ============================================================================
// d_trsm_right_lower_t_8x8_th8
// Solves X L' = B for one 8x8 diagonal block and nb vertical RHS blocks.
// x0 = L_diag, x1 = B_panel, x2 = X_panel, x3 = nb, x4 = TS (in f64 elements)
// ============================================================================
    .globl _d_trsm_rlt_8x8_th8
    .p2align 2
_d_trsm_rlt_8x8_th8:
    .cfi_startproc
    // x0 = L, x1 = B, x2 = X, x3 = nb, x4 = TS

    lsl x4, x4, #3
    mul x5, x3, x4
    add x5, x1, x5 
    
    // We need all 32 vector registers, so we push
    // q8-q15 to the stack.
    stp q8,  q9,  [sp, #-32]!
    stp q10, q11, [sp, #-32]!
    stp q12, q13, [sp, #-32]!
    stp q14, q15, [sp, #-32]!

    // Vertical loop over blocks.
L_dtrsm_rlt_8x8_th8_main_loop:
    // Load first 7 columns of B block.
    ldp q0,  q1,  [x1]
    ldp q2,  q3,  [x1, #32]
    ldp q4,  q5,  [x1, #64]
    ldp q6,  q7,  [x1, #96]
    ldp q8,  q9,  [x1, #128]
    ldp q10, q11, [x1, #160]
    ldp q12, q13, [x1, #192]
    ldp q14, q15, [x1, #224]
    ldp q16, q17, [x1, #256]
    ldp q18, q19, [x1, #288]
    ldp q20, q21, [x1, #320]
    ldp q22, q23, [x1, #352]
    ldp q24, q25, [x1, #384]
    ldp q26, q27, [x1, #416]

    // ---------------------------------------------------------------------
    // Column 0
    // ---------------------------------------------------------------------
    ldp q28, q29, [x0]
    ldp q30, q31, [x0, #32]

    fmul v0.2d, v0.2d, v28.d[0]
    fmul v1.2d, v1.2d, v28.d[0]
    fmul v2.2d, v2.2d, v28.d[0]
    fmul v3.2d, v3.2d, v28.d[0]

    stp q0, q1, [x2]
    stp q2, q3, [x2, #32]

    fmls v4.2d,  v0.2d, v28.d[1]
    fmls v5.2d,  v1.2d, v28.d[1]
    fmls v6.2d,  v2.2d, v28.d[1]
    fmls v7.2d,  v3.2d, v28.d[1]

    fmls v8.2d,  v0.2d, v29.d[0]
    fmls v9.2d,  v1.2d, v29.d[0]
    fmls v10.2d, v2.2d, v29.d[0]
    fmls v11.2d, v3.2d, v29.d[0]

    fmls v12.2d, v0.2d, v29.d[1]
    fmls v13.2d, v1.2d, v29.d[1]
    fmls v14.2d, v2.2d, v29.d[1]
    fmls v15.2d, v3.2d, v29.d[1]

    fmls v16.2d, v0.2d, v30.d[0]
    fmls v17.2d, v1.2d, v30.d[0]
    fmls v18.2d, v2.2d, v30.d[0]
    fmls v19.2d, v3.2d, v30.d[0]

    fmls v20.2d, v0.2d, v30.d[1]
    fmls v21.2d, v1.2d, v30.d[1]
    fmls v22.2d, v2.2d, v30.d[1]
    fmls v23.2d, v3.2d, v30.d[1]

    fmls v24.2d, v0.2d, v31.d[0]
    fmls v25.2d, v1.2d, v31.d[0]
    fmls v26.2d, v2.2d, v31.d[0]
    fmls v27.2d, v3.2d, v31.d[0]

    ldp q28, q29, [x1, #448]

    fmul v0.2d, v0.2d, v31.d[1]
    fmul v1.2d, v1.2d, v31.d[1]
    fmul v2.2d, v2.2d, v31.d[1]
    fmul v3.2d, v3.2d, v31.d[1]

    ldp q30, q31, [x1, #480]

    fsub v28.2d, v28.2d, v0.2d
    fsub v29.2d, v29.2d, v1.2d
    fsub v30.2d, v30.2d, v2.2d
    fsub v31.2d, v31.2d, v3.2d

    // ---------------------------------------------------------------------
    // Column 1
    // ---------------------------------------------------------------------
    ldp q0, q1, [x0, #64]
    ldp q2, q3, [x0, #96]

    fmul v4.2d, v4.2d, v0.d[1]
    fmul v5.2d, v5.2d, v0.d[1]
    fmul v6.2d, v6.2d, v0.d[1]
    fmul v7.2d, v7.2d, v0.d[1]

    stp q4, q5, [x2, #64]
    stp q6, q7, [x2, #96]

    fmls v8.2d,  v4.2d, v1.d[0]
    fmls v9.2d,  v5.2d, v1.d[0]
    fmls v10.2d, v6.2d, v1.d[0]
    fmls v11.2d, v7.2d, v1.d[0]

    fmls v12.2d, v4.2d, v1.d[1]
    fmls v13.2d, v5.2d, v1.d[1]
    fmls v14.2d, v6.2d, v1.d[1]
    fmls v15.2d, v7.2d, v1.d[1]

    fmls v16.2d, v4.2d, v2.d[0]
    fmls v17.2d, v5.2d, v2.d[0]
    fmls v18.2d, v6.2d, v2.d[0]
    fmls v19.2d, v7.2d, v2.d[0]

    fmls v20.2d, v4.2d, v2.d[1]
    fmls v21.2d, v5.2d, v2.d[1]
    fmls v22.2d, v6.2d, v2.d[1]
    fmls v23.2d, v7.2d, v2.d[1]

    fmls v24.2d, v4.2d, v3.d[0]
    fmls v25.2d, v5.2d, v3.d[0]
    fmls v26.2d, v6.2d, v3.d[0]
    fmls v27.2d, v7.2d, v3.d[0]

    fmls v28.2d, v4.2d, v3.d[1]
    fmls v29.2d, v5.2d, v3.d[1]
    fmls v30.2d, v6.2d, v3.d[1]
    fmls v31.2d, v7.2d, v3.d[1]

    // ---------------------------------------------------------------------
    // Column 2
    // ---------------------------------------------------------------------
    ldp q0, q1, [x0, #128]
    ldp q2, q3, [x0, #160]

    fmul v8.2d,  v8.2d,  v1.d[0]
    fmul v9.2d,  v9.2d,  v1.d[0]
    fmul v10.2d, v10.2d, v1.d[0]
    fmul v11.2d, v11.2d, v1.d[0]

    stp q8,  q9,  [x2, #128]
    stp q10, q11, [x2, #160]

    fmls v12.2d, v8.2d,  v1.d[1]
    fmls v13.2d, v9.2d,  v1.d[1]
    fmls v14.2d, v10.2d, v1.d[1]
    fmls v15.2d, v11.2d, v1.d[1]

    fmls v16.2d, v8.2d,  v2.d[0]
    fmls v17.2d, v9.2d,  v2.d[0]
    fmls v18.2d, v10.2d, v2.d[0]
    fmls v19.2d, v11.2d, v2.d[0]

    fmls v20.2d, v8.2d,  v2.d[1]
    fmls v21.2d, v9.2d,  v2.d[1]
    fmls v22.2d, v10.2d, v2.d[1]
    fmls v23.2d, v11.2d, v2.d[1]

    fmls v24.2d, v8.2d,  v3.d[0]
    fmls v25.2d, v9.2d,  v3.d[0]
    fmls v26.2d, v10.2d, v3.d[0]
    fmls v27.2d, v11.2d, v3.d[0]

    fmls v28.2d, v8.2d,  v3.d[1]
    fmls v29.2d, v9.2d,  v3.d[1]
    fmls v30.2d, v10.2d, v3.d[1]
    fmls v31.2d, v11.2d, v3.d[1]

    // ---------------------------------------------------------------------
    // Column 3
    // ---------------------------------------------------------------------
    ldp q0, q1, [x0, #192]
    ldp q2, q3, [x0, #224]

    fmul v12.2d, v12.2d, v1.d[1]
    fmul v13.2d, v13.2d, v1.d[1]
    fmul v14.2d, v14.2d, v1.d[1]
    fmul v15.2d, v15.2d, v1.d[1]

    stp q12, q13, [x2, #192]
    stp q14, q15, [x2, #224]

    fmls v16.2d, v12.2d, v2.d[0]
    fmls v17.2d, v13.2d, v2.d[0]
    fmls v18.2d, v14.2d, v2.d[0]
    fmls v19.2d, v15.2d, v2.d[0]

    fmls v20.2d, v12.2d, v2.d[1]
    fmls v21.2d, v13.2d, v2.d[1]
    fmls v22.2d, v14.2d, v2.d[1]
    fmls v23.2d, v15.2d, v2.d[1]

    fmls v24.2d, v12.2d, v3.d[0]
    fmls v25.2d, v13.2d, v3.d[0]
    fmls v26.2d, v14.2d, v3.d[0]
    fmls v27.2d, v15.2d, v3.d[0]

    fmls v28.2d, v12.2d, v3.d[1]
    fmls v29.2d, v13.2d, v3.d[1]
    fmls v30.2d, v14.2d, v3.d[1]
    fmls v31.2d, v15.2d, v3.d[1]

    // ---------------------------------------------------------------------
    // Column 4
    // ---------------------------------------------------------------------
    ldp q0, q1, [x0, #256]
    ldp q2, q3, [x0, #288]

    fmul v16.2d, v16.2d, v2.d[0]
    fmul v17.2d, v17.2d, v2.d[0]
    fmul v18.2d, v18.2d, v2.d[0]
    fmul v19.2d, v19.2d, v2.d[0]

    stp q16, q17, [x2, #256]
    stp q18, q19, [x2, #288]

    fmls v20.2d, v16.2d, v2.d[1]
    fmls v21.2d, v17.2d, v2.d[1]
    fmls v22.2d, v18.2d, v2.d[1]
    fmls v23.2d, v19.2d, v2.d[1]

    fmls v24.2d, v16.2d, v3.d[0]
    fmls v25.2d, v17.2d, v3.d[0]
    fmls v26.2d, v18.2d, v3.d[0]
    fmls v27.2d, v19.2d, v3.d[0]

    fmls v28.2d, v16.2d, v3.d[1]
    fmls v29.2d, v17.2d, v3.d[1]
    fmls v30.2d, v18.2d, v3.d[1]
    fmls v31.2d, v19.2d, v3.d[1]

    // ---------------------------------------------------------------------
    // Column 5
    // ---------------------------------------------------------------------
    ldp q0, q1, [x0, #320]
    ldp q2, q3, [x0, #352]

    fmul v20.2d, v20.2d, v2.d[1]
    fmul v21.2d, v21.2d, v2.d[1]
    fmul v22.2d, v22.2d, v2.d[1]
    fmul v23.2d, v23.2d, v2.d[1]

    stp q20, q21, [x2, #320]
    stp q22, q23, [x2, #352]

    fmls v24.2d, v20.2d, v3.d[0]
    fmls v25.2d, v21.2d, v3.d[0]
    fmls v26.2d, v22.2d, v3.d[0]
    fmls v27.2d, v23.2d, v3.d[0]

    fmls v28.2d, v20.2d, v3.d[1]
    fmls v29.2d, v21.2d, v3.d[1]
    fmls v30.2d, v22.2d, v3.d[1]
    fmls v31.2d, v23.2d, v3.d[1]

    // ---------------------------------------------------------------------
    // Column 6
    // ---------------------------------------------------------------------
    ldp q0, q1, [x0, #384]
    ldp q2, q3, [x0, #416]

    fmul v24.2d, v24.2d, v3.d[0]
    fmul v25.2d, v25.2d, v3.d[0]
    fmul v26.2d, v26.2d, v3.d[0]
    fmul v27.2d, v27.2d, v3.d[0]

    stp q24, q25, [x2, #384]
    stp q26, q27, [x2, #416]

    fmls v28.2d, v24.2d, v3.d[1]
    fmls v29.2d, v25.2d, v3.d[1]
    fmls v30.2d, v26.2d, v3.d[1]
    fmls v31.2d, v27.2d, v3.d[1]

    // ---------------------------------------------------------------------
    // Column 7
    // ---------------------------------------------------------------------
    ldp q0, q1, [x0, #448]
    ldp q2, q3, [x0, #480]

    fmul v28.2d, v28.2d, v3.d[1]
    fmul v29.2d, v29.2d, v3.d[1]
    fmul v30.2d, v30.2d, v3.d[1]
    fmul v31.2d, v31.2d, v3.d[1]

    stp q28, q29, [x2, #448]
    stp q30, q31, [x2, #480]

    // Loop epilogue
    add x1, x1, x4
    add x2, x2, x4
    cmp x1, x5
    b.lt L_dtrsm_rlt_8x8_th8_main_loop

    // Restore callee-saved SIMD registers.
    ldp q14, q15, [sp], #32
    ldp q12, q13, [sp], #32
    ldp q10, q11, [sp], #32
    ldp q8,  q9,  [sp], #32

    ret
    .cfi_endproc


// ============================================================================
// d_rank8_update
// B -= X * L' for TH=8 blocked TRSM update
// x0=B_slice, x1=X_slice, x2=L_slice, x3=nbx, x4=ncols, x5=Ts (in f64 elements)
// ============================================================================
    .globl _d_rank8_update
    .p2align 2
_d_rank8_update:
    .cfi_startproc
    stp x19, x20, [sp, #-16]!
    lsl x6, x5, #3               // TS bytes
    and x19, x4, #7              // tail columns
    lsr x4, x4, #3               // full TH-column blocks
    mov x20, x4                  // preserve full block count for tail offset
    mov x7, xzr                  // j

L_drank_j:
    cmp x7, x4
    b.ge L_drank_end

    mul x8, x7, x6
    add x9, x2, x8               // L_j
    lsl x10, x7, #9              // j * 512

    mov x11, xzr                 // i
L_drank_i:
    cmp x11, x3
    b.ge L_drank_next_j

    mul x12, x11, x6
    add x13, x1, x12             // X_i
    add x14, x0, x12
    add x14, x14, x10            // B_ij

    mov x15, xzr                 // c in {0,2,4,6}
L_drank_c:
    cmp x15, #8
    b.ge L_drank_next_i

    lsl x16, x15, #6
    add x17, x14, x16            // B_ij + c*64

    lsl x18, x15, #3
    add x8, x9, x18              // L_j + c*8

    // Two columns of B (c and c+1), each 8x1 -> 4 q-regs
    ldp q0, q1, [x17]
    ldp q2, q3, [x17, #32]
    ldp q4, q5, [x17, #64]
    ldp q6, q7, [x17, #96]

    // k = 0
    ldp q24, q25, [x13]
    ldp q26, q27, [x13, #32]
    ldr q28, [x8]
    fmls v0.2d, v24.2d, v28.d[0]
    fmls v1.2d, v25.2d, v28.d[0]
    fmls v2.2d, v26.2d, v28.d[0]
    fmls v3.2d, v27.2d, v28.d[0]
    fmls v4.2d, v24.2d, v28.d[1]
    fmls v5.2d, v25.2d, v28.d[1]
    fmls v6.2d, v26.2d, v28.d[1]
    fmls v7.2d, v27.2d, v28.d[1]

    // k = 1
    ldp q24, q25, [x13, #64]
    ldp q26, q27, [x13, #96]
    ldr q28, [x8, #64]
    fmls v0.2d, v24.2d, v28.d[0]
    fmls v1.2d, v25.2d, v28.d[0]
    fmls v2.2d, v26.2d, v28.d[0]
    fmls v3.2d, v27.2d, v28.d[0]
    fmls v4.2d, v24.2d, v28.d[1]
    fmls v5.2d, v25.2d, v28.d[1]
    fmls v6.2d, v26.2d, v28.d[1]
    fmls v7.2d, v27.2d, v28.d[1]

    // k = 2
    ldp q24, q25, [x13, #128]
    ldp q26, q27, [x13, #160]
    ldr q28, [x8, #128]
    fmls v0.2d, v24.2d, v28.d[0]
    fmls v1.2d, v25.2d, v28.d[0]
    fmls v2.2d, v26.2d, v28.d[0]
    fmls v3.2d, v27.2d, v28.d[0]
    fmls v4.2d, v24.2d, v28.d[1]
    fmls v5.2d, v25.2d, v28.d[1]
    fmls v6.2d, v26.2d, v28.d[1]
    fmls v7.2d, v27.2d, v28.d[1]

    // k = 3
    ldp q24, q25, [x13, #192]
    ldp q26, q27, [x13, #224]
    ldr q28, [x8, #192]
    fmls v0.2d, v24.2d, v28.d[0]
    fmls v1.2d, v25.2d, v28.d[0]
    fmls v2.2d, v26.2d, v28.d[0]
    fmls v3.2d, v27.2d, v28.d[0]
    fmls v4.2d, v24.2d, v28.d[1]
    fmls v5.2d, v25.2d, v28.d[1]
    fmls v6.2d, v26.2d, v28.d[1]
    fmls v7.2d, v27.2d, v28.d[1]

    // k = 4
    ldp q24, q25, [x13, #256]
    ldp q26, q27, [x13, #288]
    ldr q28, [x8, #256]
    fmls v0.2d, v24.2d, v28.d[0]
    fmls v1.2d, v25.2d, v28.d[0]
    fmls v2.2d, v26.2d, v28.d[0]
    fmls v3.2d, v27.2d, v28.d[0]
    fmls v4.2d, v24.2d, v28.d[1]
    fmls v5.2d, v25.2d, v28.d[1]
    fmls v6.2d, v26.2d, v28.d[1]
    fmls v7.2d, v27.2d, v28.d[1]

    // k = 5
    ldp q24, q25, [x13, #320]
    ldp q26, q27, [x13, #352]
    ldr q28, [x8, #320]
    fmls v0.2d, v24.2d, v28.d[0]
    fmls v1.2d, v25.2d, v28.d[0]
    fmls v2.2d, v26.2d, v28.d[0]
    fmls v3.2d, v27.2d, v28.d[0]
    fmls v4.2d, v24.2d, v28.d[1]
    fmls v5.2d, v25.2d, v28.d[1]
    fmls v6.2d, v26.2d, v28.d[1]
    fmls v7.2d, v27.2d, v28.d[1]

    // k = 6
    ldp q24, q25, [x13, #384]
    ldp q26, q27, [x13, #416]
    ldr q28, [x8, #384]
    fmls v0.2d, v24.2d, v28.d[0]
    fmls v1.2d, v25.2d, v28.d[0]
    fmls v2.2d, v26.2d, v28.d[0]
    fmls v3.2d, v27.2d, v28.d[0]
    fmls v4.2d, v24.2d, v28.d[1]
    fmls v5.2d, v25.2d, v28.d[1]
    fmls v6.2d, v26.2d, v28.d[1]
    fmls v7.2d, v27.2d, v28.d[1]

    // k = 7
    ldp q24, q25, [x13, #448]
    ldp q26, q27, [x13, #480]
    ldr q28, [x8, #448]
    fmls v0.2d, v24.2d, v28.d[0]
    fmls v1.2d, v25.2d, v28.d[0]
    fmls v2.2d, v26.2d, v28.d[0]
    fmls v3.2d, v27.2d, v28.d[0]
    fmls v4.2d, v24.2d, v28.d[1]
    fmls v5.2d, v25.2d, v28.d[1]
    fmls v6.2d, v26.2d, v28.d[1]
    fmls v7.2d, v27.2d, v28.d[1]

    stp q0, q1, [x17]
    stp q2, q3, [x17, #32]
    stp q4, q5, [x17, #64]
    stp q6, q7, [x17, #96]

    add x15, x15, #2
    b L_drank_c

L_drank_next_i:
    add x11, x11, #1
    b L_drank_i

L_drank_next_j:
    add x7, x7, #1
    b L_drank_j

L_drank_end:
    cbz x19, L_drank_restore

    // Tail columns after the full 8-column blocks.
    mul x8, x20, x6
    add x9, x2, x8               // L tail tile
    lsl x10, x20, #9             // B tail column offset
    mov x11, xzr                 // i

L_drank_tail_i:
    cmp x11, x3
    b.ge L_drank_restore

    mul x12, x11, x6
    add x13, x1, x12             // X_i
    add x14, x0, x12
    add x14, x14, x10            // B_i tail base
    mov x15, xzr                 // c

L_drank_tail_col:
    cmp x15, x19
    b.ge L_drank_tail_next_i

    sub x16, x19, x15
    cmp x16, #2
    b.lt L_drank_tail_scalar_col

    lsl x16, x15, #6
    add x17, x14, x16            // B column
    lsl x18, x15, #3
    add x8, x9, x18              // L column coefficients

    ldp q0, q1, [x17]
    ldp q2, q3, [x17, #32]
    ldp q4, q5, [x17, #64]
    ldp q6, q7, [x17, #96]

    mov x18, xzr
L_drank_tail2_k:
    lsl x16, x18, #6
    add x12, x13, x16
    add x7, x8, x16
    ldp q24, q25, [x12]
    ldp q26, q27, [x12, #32]
    ldr q28, [x7]
    fmls v0.2d, v24.2d, v28.d[0]
    fmls v1.2d, v25.2d, v28.d[0]
    fmls v2.2d, v26.2d, v28.d[0]
    fmls v3.2d, v27.2d, v28.d[0]
    fmls v4.2d, v24.2d, v28.d[1]
    fmls v5.2d, v25.2d, v28.d[1]
    fmls v6.2d, v26.2d, v28.d[1]
    fmls v7.2d, v27.2d, v28.d[1]
    add x18, x18, #1
    cmp x18, #8
    b.lt L_drank_tail2_k

    stp q0, q1, [x17]
    stp q2, q3, [x17, #32]
    stp q4, q5, [x17, #64]
    stp q6, q7, [x17, #96]
    add x15, x15, #2
    b L_drank_tail_col

L_drank_tail_scalar_col:
    lsl x16, x15, #6
    add x17, x14, x16            // B column
    lsl x18, x15, #3
    add x8, x9, x18              // L column coefficients

    ldp q0, q1, [x17]
    ldp q2, q3, [x17, #32]

    mov x18, xzr
L_drank_tail_k:
    lsl x16, x18, #6
    add x12, x13, x16
    add x7, x8, x16
    ldp q24, q25, [x12]
    ldp q26, q27, [x12, #32]
    ldr d28, [x7]
    fmls v0.2d, v24.2d, v28.d[0]
    fmls v1.2d, v25.2d, v28.d[0]
    fmls v2.2d, v26.2d, v28.d[0]
    fmls v3.2d, v27.2d, v28.d[0]
    add x18, x18, #1
    cmp x18, #8
    b.lt L_drank_tail_k

    stp q0, q1, [x17]
    stp q2, q3, [x17, #32]
    add x15, x15, #1
    b L_drank_tail_col

L_drank_tail_next_i:
    add x11, x11, #1
    b L_drank_tail_i

L_drank_restore:
    ldp x19, x20, [sp], #16
    ret
    .cfi_endproc

    .subsections_via_symbols
