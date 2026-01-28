.section .text
    .global cholesky_rank8_update
    .type cholesky_rank8_update, %function
    .p2align 2

cholesky_rank8_update:
    .cfi_startproc
    // Arguments:
    // x0 = L_start (pointer to the first block of the L column)
    // x1 = P_start (pointer to the submatrix of P to be updated)
    // x2 = m (number of blocks in the column)
    // x3 = stride in floats (8 * n)

    // Convert float stride to byte stride (stride * 4)
    lsl x3, x3, #2

    // Save L_start into x4 so we can reuse x0 for inner-loop indexing
    mov x4, x0

    // Initialize outer loop pointers
    // x5 will track L_j (starts at L_start)
    // x6 will track P_j,0 (starts at P_start)
    mov x5, x4
    mov x6, x1
    mov x7, #0          // j = 0

L_Loop_j:
    cmp x7, x2
    b.ge L_End

    // Initialize inner loop pointers
    mov x0, x4          // x0 = L_k pointer (starts at L_start)
    mov x1, x6          // x1 = P_j,k pointer (starts at P_j,0)
    mov x8, #0          // k = 0

L_Loop_k:
    // We only update the lower triangular part, so loop until k > j
    cmp x8, x7
    b.gt L_End_k

    // --- Load 8x8 block of P_j,k into registers ---
    // Using x12 as a temporary pointer so we don't advance x1, 
    // which we need for the store step later.
    mov x12, x1
    ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x12], #64
    ld1 {v20.4s, v21.4s, v22.4s, v23.4s}, [x12], #64
    ld1 {v24.4s, v25.4s, v26.4s, v27.4s}, [x12], #64
    ld1 {v28.4s, v29.4s, v30.4s, v31.4s}, [x12]

    // Set up temp pointers for L_j and L_k so we don't mutate 
    // the base pointers (x5 and x0) during the unrolled z-loop.
    mov x9, x5          // Temp pointer for L_j
    mov x10, x0         // Temp pointer for L_k

    // --- Rank-8 Update: P_j,k -= L_j * L_k' ---
    // Unrolled loop over z = 0..7
    // Using FMLS (Fused Multiply-Subtract) instead of FMLA
    // We load 32 bytes (8 floats) from L_j into {v0, v1}
    // and 32 bytes (8 floats) from L_k into {v2, v3}

    // z = 0
    ld1 {v0.4s, v1.4s}, [x9], #32
    ld1 {v2.4s, v3.4s}, [x10], #32
    fmls v16.4s, v0.4s, v2.s[0]
    fmls v17.4s, v1.4s, v2.s[0]
    fmls v18.4s, v0.4s, v2.s[1]
    fmls v19.4s, v1.4s, v2.s[1]
    fmls v20.4s, v0.4s, v2.s[2]
    fmls v21.4s, v1.4s, v2.s[2]
    fmls v22.4s, v0.4s, v2.s[3]
    fmls v23.4s, v1.4s, v2.s[3]
    fmls v24.4s, v0.4s, v3.s[0]
    fmls v25.4s, v1.4s, v3.s[0]
    fmls v26.4s, v0.4s, v3.s[1]
    fmls v27.4s, v1.4s, v3.s[1]
    fmls v28.4s, v0.4s, v3.s[2]
    fmls v29.4s, v1.4s, v3.s[2]
    fmls v30.4s, v0.4s, v3.s[3]
    fmls v31.4s, v1.4s, v3.s[3]

    // z = 1
    ld1 {v0.4s, v1.4s}, [x9], #32
    ld1 {v2.4s, v3.4s}, [x10], #32
    fmls v16.4s, v0.4s, v2.s[0]
    fmls v17.4s, v1.4s, v2.s[0]
    fmls v18.4s, v0.4s, v2.s[1]
    fmls v19.4s, v1.4s, v2.s[1]
    fmls v20.4s, v0.4s, v2.s[2]
    fmls v21.4s, v1.4s, v2.s[2]
    fmls v22.4s, v0.4s, v2.s[3]
    fmls v23.4s, v1.4s, v2.s[3]
    fmls v24.4s, v0.4s, v3.s[0]
    fmls v25.4s, v1.4s, v3.s[0]
    fmls v26.4s, v0.4s, v3.s[1]
    fmls v27.4s, v1.4s, v3.s[1]
    fmls v28.4s, v0.4s, v3.s[2]
    fmls v29.4s, v1.4s, v3.s[2]
    fmls v30.4s, v0.4s, v3.s[3]
    fmls v31.4s, v1.4s, v3.s[3]

    // z = 2
    ld1 {v0.4s, v1.4s}, [x9], #32
    ld1 {v2.4s, v3.4s}, [x10], #32
    fmls v16.4s, v0.4s, v2.s[0]
    fmls v17.4s, v1.4s, v2.s[0]
    fmls v18.4s, v0.4s, v2.s[1]
    fmls v19.4s, v1.4s, v2.s[1]
    fmls v20.4s, v0.4s, v2.s[2]
    fmls v21.4s, v1.4s, v2.s[2]
    fmls v22.4s, v0.4s, v2.s[3]
    fmls v23.4s, v1.4s, v2.s[3]
    fmls v24.4s, v0.4s, v3.s[0]
    fmls v25.4s, v1.4s, v3.s[0]
    fmls v26.4s, v0.4s, v3.s[1]
    fmls v27.4s, v1.4s, v3.s[1]
    fmls v28.4s, v0.4s, v3.s[2]
    fmls v29.4s, v1.4s, v3.s[2]
    fmls v30.4s, v0.4s, v3.s[3]
    fmls v31.4s, v1.4s, v3.s[3]

    // z = 3
    ld1 {v0.4s, v1.4s}, [x9], #32
    ld1 {v2.4s, v3.4s}, [x10], #32
    fmls v16.4s, v0.4s, v2.s[0]
    fmls v17.4s, v1.4s, v2.s[0]
    fmls v18.4s, v0.4s, v2.s[1]
    fmls v19.4s, v1.4s, v2.s[1]
    fmls v20.4s, v0.4s, v2.s[2]
    fmls v21.4s, v1.4s, v2.s[2]
    fmls v22.4s, v0.4s, v2.s[3]
    fmls v23.4s, v1.4s, v2.s[3]
    fmls v24.4s, v0.4s, v3.s[0]
    fmls v25.4s, v1.4s, v3.s[0]
    fmls v26.4s, v0.4s, v3.s[1]
    fmls v27.4s, v1.4s, v3.s[1]
    fmls v28.4s, v0.4s, v3.s[2]
    fmls v29.4s, v1.4s, v3.s[2]
    fmls v30.4s, v0.4s, v3.s[3]
    fmls v31.4s, v1.4s, v3.s[3]

    // z = 4
    ld1 {v0.4s, v1.4s}, [x9], #32
    ld1 {v2.4s, v3.4s}, [x10], #32
    fmls v16.4s, v0.4s, v2.s[0]
    fmls v17.4s, v1.4s, v2.s[0]
    fmls v18.4s, v0.4s, v2.s[1]
    fmls v19.4s, v1.4s, v2.s[1]
    fmls v20.4s, v0.4s, v2.s[2]
    fmls v21.4s, v1.4s, v2.s[2]
    fmls v22.4s, v0.4s, v2.s[3]
    fmls v23.4s, v1.4s, v2.s[3]
    fmls v24.4s, v0.4s, v3.s[0]
    fmls v25.4s, v1.4s, v3.s[0]
    fmls v26.4s, v0.4s, v3.s[1]
    fmls v27.4s, v1.4s, v3.s[1]
    fmls v28.4s, v0.4s, v3.s[2]
    fmls v29.4s, v1.4s, v3.s[2]
    fmls v30.4s, v0.4s, v3.s[3]
    fmls v31.4s, v1.4s, v3.s[3]

    // z = 5
    ld1 {v0.4s, v1.4s}, [x9], #32
    ld1 {v2.4s, v3.4s}, [x10], #32
    fmls v16.4s, v0.4s, v2.s[0]
    fmls v17.4s, v1.4s, v2.s[0]
    fmls v18.4s, v0.4s, v2.s[1]
    fmls v19.4s, v1.4s, v2.s[1]
    fmls v20.4s, v0.4s, v2.s[2]
    fmls v21.4s, v1.4s, v2.s[2]
    fmls v22.4s, v0.4s, v2.s[3]
    fmls v23.4s, v1.4s, v2.s[3]
    fmls v24.4s, v0.4s, v3.s[0]
    fmls v25.4s, v1.4s, v3.s[0]
    fmls v26.4s, v0.4s, v3.s[1]
    fmls v27.4s, v1.4s, v3.s[1]
    fmls v28.4s, v0.4s, v3.s[2]
    fmls v29.4s, v1.4s, v3.s[2]
    fmls v30.4s, v0.4s, v3.s[3]
    fmls v31.4s, v1.4s, v3.s[3]

    // z = 6
    ld1 {v0.4s, v1.4s}, [x9], #32
    ld1 {v2.4s, v3.4s}, [x10], #32
    fmls v16.4s, v0.4s, v2.s[0]
    fmls v17.4s, v1.4s, v2.s[0]
    fmls v18.4s, v0.4s, v2.s[1]
    fmls v19.4s, v1.4s, v2.s[1]
    fmls v20.4s, v0.4s, v2.s[2]
    fmls v21.4s, v1.4s, v2.s[2]
    fmls v22.4s, v0.4s, v2.s[3]
    fmls v23.4s, v1.4s, v2.s[3]
    fmls v24.4s, v0.4s, v3.s[0]
    fmls v25.4s, v1.4s, v3.s[0]
    fmls v26.4s, v0.4s, v3.s[1]
    fmls v27.4s, v1.4s, v3.s[1]
    fmls v28.4s, v0.4s, v3.s[2]
    fmls v29.4s, v1.4s, v3.s[2]
    fmls v30.4s, v0.4s, v3.s[3]
    fmls v31.4s, v1.4s, v3.s[3]

    // z = 7
    ld1 {v0.4s, v1.4s}, [x9], #32
    ld1 {v2.4s, v3.4s}, [x10], #32
    fmls v16.4s, v0.4s, v2.s[0]
    fmls v17.4s, v1.4s, v2.s[0]
    fmls v18.4s, v0.4s, v2.s[1]
    fmls v19.4s, v1.4s, v2.s[1]
    fmls v20.4s, v0.4s, v2.s[2]
    fmls v21.4s, v1.4s, v2.s[2]
    fmls v22.4s, v0.4s, v2.s[3]
    fmls v23.4s, v1.4s, v2.s[3]
    fmls v24.4s, v0.4s, v3.s[0]
    fmls v25.4s, v1.4s, v3.s[0]
    fmls v26.4s, v0.4s, v3.s[1]
    fmls v27.4s, v1.4s, v3.s[1]
    fmls v28.4s, v0.4s, v3.s[2]
    fmls v29.4s, v1.4s, v3.s[2]
    fmls v30.4s, v0.4s, v3.s[3]
    fmls v31.4s, v1.4s, v3.s[3]

    // --- Store updated 8x8 block back to P_j,k ---
    // x1 is still pointing to the start of P_j,k
    st1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x1], #64
    st1 {v20.4s, v21.4s, v22.4s, v23.4s}, [x1], #64
    st1 {v24.4s, v25.4s, v26.4s, v27.4s}, [x1], #64
    st1 {v28.4s, v29.4s, v30.4s, v31.4s}, [x1], #64

    // --- Advance Inner-loop (k) pointers ---
    add x0, x0, x3      // L_k moves down the L column (+= stride)
    // P_j,k (x1) was already advanced by 256 bytes due to the post-indexed stores
    add x8, x8, #1
    b L_Loop_k

L_End_k:
    // --- Advance outer-loop (j) pointers ---
    add x5, x5, x3      // L_j moves down the L column (+= stride)
    add x6, x6, x3      // P_j,0 moves down to the next P block-row (+= stride)
    add x7, x7, #1
    b L_Loop_j

L_End:
    ret
    .cfi_endproc
    .size cholesky_rank8_update, .-cholesky_rank8_update
    .section .note.GNU-stack,"",@progbits
