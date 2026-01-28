.section .text
    .global trsm_cholesky_th8
    .global trsm_cholesky_32x8_reuse_Lii
    .type trsm_cholesky_th8, %function
    .type trsm_cholesky_32x8_reuse_Lii, %function
    .p2align 2

trsm_cholesky_32x8_reuse_Lii:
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
    .size trsm_cholesky_32x8_reuse_Lii, .-trsm_cholesky_32x8_reuse_Lii

    .p2align 2
    
trsm_cholesky_th8:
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
    .size trsm_cholesky_th8, .-trsm_cholesky_th8
    .section .note.GNU-stack,"",@progbits
