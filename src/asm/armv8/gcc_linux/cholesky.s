.section .text
.global cholesky_asm_8x8
.type cholesky_asm_8x8, %function
.global cholesky_rank8_update
.type cholesky_rank8_update, %function

// ===================================================================
// cholesky_asm_8x8
// Arguments:
// x0 = L (output)
// x1 = P (input)
// Registers:
// v0-v15: Columns of P (2 regs per column)
//         Col i: v(2i), v(2i+1)
// v16-v31: Scratch
// ===================================================================
cholesky_asm_8x8:
    .cfi_startproc
    // Load P columns (16 registers, 256 bytes)
    // x1 is input P
    mov x2, x1
    ld1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x2], #64
    ld1 {v4.4s, v5.4s, v6.4s, v7.4s}, [x2], #64
    ld1 {v8.4s, v9.4s, v10.4s, v11.4s}, [x2], #64
    ld1 {v12.4s, v13.4s, v14.4s, v15.4s}, [x2]

    // ================== COLUMN 0 ==================
    // P[0,0] is v0.s[0]
    dup v16.4s, v0.s[0]         // x
    frsqrte v17.4s, v16.4s      // y0
    fmul v18.4s, v17.4s, v17.4s // y0^2
    frsqrts v18.4s, v16.4s, v18.4s // step
    fmul v17.4s, v17.4s, v18.4s // y1
    fmul v18.4s, v17.4s, v17.4s // y1^2
    frsqrts v18.4s, v16.4s, v18.4s // step2
    fmul v17.4s, v17.4s, v18.4s // y2 (1/sqrt(x))

    // Scale Col 0
    fmul v0.4s, v0.4s, v17.4s
    fmul v1.4s, v1.4s, v17.4s
    // Store Col 0 to L (x0)
    st1 {v0.4s, v1.4s}, [x0]
    // Fix diagonal L[0,0] = 1/sqrt(x) stored in v17.s[0]
    st1 {v17.s}[0], [x0]

    // Update Col 1..7
    // Col j -= Col 0 * L[j, 0]
    // L[j,0] is in v0 (if j<4) or v1 (if j>=4)
    // Col 1: L[1,0] is v0.s[1]
    fmls v2.4s, v0.4s, v0.s[1]
    fmls v3.4s, v1.4s, v0.s[1]
    // Col 2: L[2,0] is v0.s[2]
    fmls v4.4s, v0.4s, v0.s[2]
    fmls v5.4s, v1.4s, v0.s[2]
    // Col 3: L[3,0] is v0.s[3]
    fmls v6.4s, v0.4s, v0.s[3]
    fmls v7.4s, v1.4s, v0.s[3]
    // Col 4: L[4,0] is v1.s[0]
    fmls v8.4s, v0.4s, v1.s[0]
    fmls v9.4s, v1.4s, v1.s[0]
    // Col 5: L[5,0] is v1.s[1]
    fmls v10.4s, v0.4s, v1.s[1]
    fmls v11.4s, v1.4s, v1.s[1]
    // Col 6: L[6,0] is v1.s[2]
    fmls v12.4s, v0.4s, v1.s[2]
    fmls v13.4s, v1.4s, v1.s[2]
    // Col 7: L[7,0] is v1.s[3]
    fmls v14.4s, v0.4s, v1.s[3]
    fmls v15.4s, v1.4s, v1.s[3]

    // ================== COLUMN 1 ==================
    // P[1,1] is v2.s[1]
    dup v16.4s, v2.s[1]
    frsqrte v17.4s, v16.4s
    fmul v18.4s, v17.4s, v17.4s
    frsqrts v18.4s, v16.4s, v18.4s
    fmul v17.4s, v17.4s, v18.4s
    fmul v18.4s, v17.4s, v17.4s
    frsqrts v18.4s, v16.4s, v18.4s
    fmul v17.4s, v17.4s, v18.4s

    fmul v2.4s, v2.4s, v17.4s
    fmul v3.4s, v3.4s, v17.4s
    mov x3, x0
    add x3, x3, #32
    st1 {v2.4s, v3.4s}, [x3]
    st1 {v17.s}[0], [x3, #4] // L[1,1] is at offset 4 in Col 1

    // Update Col 2..7: Col j -= Col 1 * L[j, 1]
    // L[j, 1] is in v2/v3
    // Col 2: L[2,1] is v2.s[2]
    fmls v4.4s, v2.4s, v2.s[2]
    fmls v5.4s, v3.4s, v2.s[2]
    // Col 3: L[3,1] is v2.s[3]
    fmls v6.4s, v2.4s, v2.s[3]
    fmls v7.4s, v3.4s, v2.s[3]
    // Col 4: L[4,1] is v3.s[0]
    fmls v8.4s, v2.4s, v3.s[0]
    fmls v9.4s, v3.4s, v3.s[0]
    // Col 5: L[5,1] is v3.s[1]
    fmls v10.4s, v2.4s, v3.s[1]
    fmls v11.4s, v3.4s, v3.s[1]
    // Col 6: L[6,1] is v3.s[2]
    fmls v12.4s, v2.4s, v3.s[2]
    fmls v13.4s, v3.4s, v3.s[2]
    // Col 7: L[7,1] is v3.s[3]
    fmls v14.4s, v2.4s, v3.s[3]
    fmls v15.4s, v3.4s, v3.s[3]

    // ================== COLUMN 2 ==================
    // P[2,2] is v4.s[2]
    dup v16.4s, v4.s[2]
    frsqrte v17.4s, v16.4s
    fmul v18.4s, v17.4s, v17.4s
    frsqrts v18.4s, v16.4s, v18.4s
    fmul v17.4s, v17.4s, v18.4s
    fmul v18.4s, v17.4s, v17.4s
    frsqrts v18.4s, v16.4s, v18.4s
    fmul v17.4s, v17.4s, v18.4s

    fmul v4.4s, v4.4s, v17.4s
    fmul v5.4s, v5.4s, v17.4s
    mov x3, x0
    add x3, x3, #64
    st1 {v4.4s, v5.4s}, [x3]
    st1 {v17.s}[0], [x3, #8] // Offset 8

    // Update Col 3..7
    // L[3,2] is v4.s[3]
    fmls v6.4s, v4.4s, v4.s[3]
    fmls v7.4s, v5.4s, v4.s[3]
    // L[4,2] is v5.s[0]
    fmls v8.4s, v4.4s, v5.s[0]
    fmls v9.4s, v5.4s, v5.s[0]
    // L[5,2] is v5.s[1]
    fmls v10.4s, v4.4s, v5.s[1]
    fmls v11.4s, v5.4s, v5.s[1]
    // L[6,2] is v5.s[2]
    fmls v12.4s, v4.4s, v5.s[2]
    fmls v13.4s, v5.4s, v5.s[2]
    // L[7,2] is v5.s[3]
    fmls v14.4s, v4.4s, v5.s[3]
    fmls v15.4s, v5.4s, v5.s[3]

    // ================== COLUMN 3 ==================
    // P[3,3] is v6.s[3]
    dup v16.4s, v6.s[3]
    frsqrte v17.4s, v16.4s
    fmul v18.4s, v17.4s, v17.4s
    frsqrts v18.4s, v16.4s, v18.4s
    fmul v17.4s, v17.4s, v18.4s
    fmul v18.4s, v17.4s, v17.4s
    frsqrts v18.4s, v16.4s, v18.4s
    fmul v17.4s, v17.4s, v18.4s

    fmul v6.4s, v6.4s, v17.4s
    fmul v7.4s, v7.4s, v17.4s
    mov x3, x0
    add x3, x3, #96
    st1 {v6.4s, v7.4s}, [x3]
    st1 {v17.s}[0], [x3, #12]

    // Update Col 4..7
    // L[4,3] is v7.s[0]
    fmls v8.4s, v6.4s, v7.s[0]
    fmls v9.4s, v7.4s, v7.s[0]
    // L[5,3] is v7.s[1]
    fmls v10.4s, v6.4s, v7.s[1]
    fmls v11.4s, v7.4s, v7.s[1]
    // L[6,3] is v7.s[2]
    fmls v12.4s, v6.4s, v7.s[2]
    fmls v13.4s, v7.4s, v7.s[2]
    // L[7,3] is v7.s[3]
    fmls v14.4s, v6.4s, v7.s[3]
    fmls v15.4s, v7.4s, v7.s[3]

    // ================== COLUMN 4 ==================
    // P[4,4] is v9.s[0] (v8: rows 0-3, v9: rows 4-7)
    dup v16.4s, v9.s[0]
    frsqrte v17.4s, v16.4s
    fmul v18.4s, v17.4s, v17.4s
    frsqrts v18.4s, v16.4s, v18.4s
    fmul v17.4s, v17.4s, v18.4s
    fmul v18.4s, v17.4s, v17.4s
    frsqrts v18.4s, v16.4s, v18.4s
    fmul v17.4s, v17.4s, v18.4s

    fmul v8.4s, v8.4s, v17.4s
    fmul v9.4s, v9.4s, v17.4s
    mov x3, x0
    add x3, x3, #128
    st1 {v8.4s, v9.4s}, [x3]
    st1 {v17.s}[0], [x3, #16]

    // Update Col 5..7
    // L[5,4] is v9.s[1]
    fmls v10.4s, v8.4s, v9.s[1]
    fmls v11.4s, v9.4s, v9.s[1]
    // L[6,4] is v9.s[2]
    fmls v12.4s, v8.4s, v9.s[2]
    fmls v13.4s, v9.4s, v9.s[2]
    // L[7,4] is v9.s[3]
    fmls v14.4s, v8.4s, v9.s[3]
    fmls v15.4s, v9.4s, v9.s[3]

    // ================== COLUMN 5 ==================
    // P[5,5] is v11.s[1]
    dup v16.4s, v11.s[1]
    frsqrte v17.4s, v16.4s
    fmul v18.4s, v17.4s, v17.4s
    frsqrts v18.4s, v16.4s, v18.4s
    fmul v17.4s, v17.4s, v18.4s
    fmul v18.4s, v17.4s, v17.4s
    frsqrts v18.4s, v16.4s, v18.4s
    fmul v17.4s, v17.4s, v18.4s

    fmul v10.4s, v10.4s, v17.4s
    fmul v11.4s, v11.4s, v17.4s
    mov x3, x0
    add x3, x3, #160
    st1 {v10.4s, v11.4s}, [x3]
    st1 {v17.s}[0], [x3, #20]

    // Update Col 6..7
    // L[6,5] is v11.s[2]
    fmls v12.4s, v10.4s, v11.s[2]
    fmls v13.4s, v11.4s, v11.s[2]
    // L[7,5] is v11.s[3]
    fmls v14.4s, v10.4s, v11.s[3]
    fmls v15.4s, v11.4s, v11.s[3]

    // ================== COLUMN 6 ==================
    // P[6,6] is v13.s[2]
    dup v16.4s, v13.s[2]
    frsqrte v17.4s, v16.4s
    fmul v18.4s, v17.4s, v17.4s
    frsqrts v18.4s, v16.4s, v18.4s
    fmul v17.4s, v17.4s, v18.4s
    fmul v18.4s, v17.4s, v17.4s
    frsqrts v18.4s, v16.4s, v18.4s
    fmul v17.4s, v17.4s, v18.4s

    fmul v12.4s, v12.4s, v17.4s
    fmul v13.4s, v13.4s, v17.4s
    mov x3, x0
    add x3, x3, #192
    st1 {v12.4s, v13.4s}, [x3]
    st1 {v17.s}[0], [x3, #24]

    // Update Col 7
    // L[7,6] is v13.s[3]
    fmls v14.4s, v12.4s, v13.s[3]
    fmls v15.4s, v13.4s, v13.s[3]

    // ================== COLUMN 7 ==================
    // P[7,7] is v15.s[3]
    dup v16.4s, v15.s[3]
    frsqrte v17.4s, v16.4s
    fmul v18.4s, v17.4s, v17.4s
    frsqrts v18.4s, v16.4s, v18.4s
    fmul v17.4s, v17.4s, v18.4s
    fmul v18.4s, v17.4s, v17.4s
    frsqrts v18.4s, v16.4s, v18.4s
    fmul v17.4s, v17.4s, v18.4s

    fmul v14.4s, v14.4s, v17.4s
    fmul v15.4s, v15.4s, v17.4s
    mov x3, x0
    add x3, x3, #224
    st1 {v14.4s, v15.4s}, [x3]
    st1 {v17.s}[0], [x3, #28]

    ret
    .cfi_endproc
    .size cholesky_asm_8x8, .-cholesky_asm_8x8


cholesky_rank8_update:
    .cfi_startproc
    // Arguments:
    // x0 = L_start
    // x1 = P_start
    // x2 = m
    // x3 = stride in floats
    lsl x3, x3, #2
    mov x4, x0
    mov x5, x4
    mov x6, x1
    mov x7, #0          // j = 0

.L_Loop_j:
    cmp x7, x2
    b.ge .L_End

    mov x0, x4          // L_k pointer
    mov x1, x6          // P_j,k pointer
    mov x8, #0          // k = 0

.L_Loop_k:
    cmp x8, x7
    b.gt .L_End_k

    mov x12, x1
    ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x12], #64
    ld1 {v20.4s, v21.4s, v22.4s, v23.4s}, [x12], #64
    ld1 {v24.4s, v25.4s, v26.4s, v27.4s}, [x12], #64
    ld1 {v28.4s, v29.4s, v30.4s, v31.4s}, [x12]

    mov x9, x5
    mov x10, x0

    // Rank-8 Update Loop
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

    // z = 1 (repeated for z=1..7, offsets managed by post-index load)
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

    st1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x1], #64
    st1 {v20.4s, v21.4s, v22.4s, v23.4s}, [x1], #64
    st1 {v24.4s, v25.4s, v26.4s, v27.4s}, [x1], #64
    st1 {v28.4s, v29.4s, v30.4s, v31.4s}, [x1], #64

    add x0, x0, x3
    add x8, x8, #1
    b .L_Loop_k

.L_End_k:
    add x5, x5, x3
    add x6, x6, x3
    add x7, x7, #1
    b .L_Loop_j

.L_End:
    ret
    .cfi_endproc
    .size cholesky_rank8_update, .-cholesky_rank8_update
    .section .note.GNU-stack,"",@progbits
