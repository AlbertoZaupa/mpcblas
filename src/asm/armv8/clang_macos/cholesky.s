.section __TEXT,__text,regular,pure_instructions
.build_version macos, 15, 0    sdk_version 15, 2
.globl _s_cholesky_asm_8x8
.p2align 2

_s_cholesky_asm_8x8:
    .cfi_startproc
    // Preserve Darwin arm64 callee-saved SIMD lanes v8-v15.d[0].
    stp d8,  d9,  [sp, #-16]!
    stp d10, d11, [sp, #-16]!
    stp d12, d13, [sp, #-16]!
    stp d14, d15, [sp, #-16]!

    // Load P columns (16 registers, 256 bytes)
    // x1 is input P
    mov x2, x1
    ld1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x2], #64
    ld1 {v4.4s, v5.4s, v6.4s, v7.4s}, [x2], #64
    ld1 {v8.4s, v9.4s, v10.4s, v11.4s}, [x2], #64
    ld1 {v12.4s, v13.4s, v14.4s, v15.4s}, [x2]

    // ================== COLUMN 0 ==================
    dup v16.4s, v0.s[0]         // x
    fsqrt v17.4s, v16.4s
    fmov v18.4s, #1.0
    fdiv v17.4s, v18.4s, v17.4s // 1/sqrt(pivot)

    // Scale Col 0
    fmul v0.4s, v0.4s, v17.4s
    fmul v1.4s, v1.4s, v17.4s
    // Store Col 0 to L (x0)
    st1 {v0.4s, v1.4s}, [x0]
    // Fix diagonal L[0,0] = 1/sqrt(x) stored in v17.s[0]
    st1 {v17.s}[0], [x0]

    // Update Col 1..7 (Col j -= Col 0 * L[j, 0])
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
    dup v16.4s, v2.s[1]
    fsqrt v17.4s, v16.4s
    fmov v18.4s, #1.0
    fdiv v17.4s, v18.4s, v17.4s // 1/sqrt(pivot)

    fmul v2.4s, v2.4s, v17.4s
    fmul v3.4s, v3.4s, v17.4s
    mov x3, x0
    add x3, x3, #32
    st1 {v2.4s, v3.4s}, [x3]
    str s17, [x3, #4] // L[1,1]

    // Update Col 2..7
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
    dup v16.4s, v4.s[2]
    fsqrt v17.4s, v16.4s
    fmov v18.4s, #1.0
    fdiv v17.4s, v18.4s, v17.4s // 1/sqrt(pivot)

    fmul v4.4s, v4.4s, v17.4s
    fmul v5.4s, v5.4s, v17.4s
    mov x3, x0
    add x3, x3, #64
    st1 {v4.4s, v5.4s}, [x3]
    str s17, [x3, #8]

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
    dup v16.4s, v6.s[3]
    fsqrt v17.4s, v16.4s
    fmov v18.4s, #1.0
    fdiv v17.4s, v18.4s, v17.4s // 1/sqrt(pivot)

    fmul v6.4s, v6.4s, v17.4s
    fmul v7.4s, v7.4s, v17.4s
    mov x3, x0
    add x3, x3, #96
    st1 {v6.4s, v7.4s}, [x3]
    str s17, [x3, #12]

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
    dup v16.4s, v9.s[0]
    fsqrt v17.4s, v16.4s
    fmov v18.4s, #1.0
    fdiv v17.4s, v18.4s, v17.4s // 1/sqrt(pivot)

    fmul v8.4s, v8.4s, v17.4s
    fmul v9.4s, v9.4s, v17.4s
    mov x3, x0
    add x3, x3, #128
    st1 {v8.4s, v9.4s}, [x3]
    str s17, [x3, #16]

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
    dup v16.4s, v11.s[1]
    fsqrt v17.4s, v16.4s
    fmov v18.4s, #1.0
    fdiv v17.4s, v18.4s, v17.4s // 1/sqrt(pivot)

    fmul v10.4s, v10.4s, v17.4s
    fmul v11.4s, v11.4s, v17.4s
    mov x3, x0
    add x3, x3, #160
    st1 {v10.4s, v11.4s}, [x3]
    str s17, [x3, #20]

    // Update Col 6..7
    // L[6,5] is v11.s[2]
    fmls v12.4s, v10.4s, v11.s[2]
    fmls v13.4s, v11.4s, v11.s[2]
    // L[7,5] is v11.s[3]
    fmls v14.4s, v10.4s, v11.s[3]
    fmls v15.4s, v11.4s, v11.s[3]

    // ================== COLUMN 6 ==================
    dup v16.4s, v13.s[2]
    fsqrt v17.4s, v16.4s
    fmov v18.4s, #1.0
    fdiv v17.4s, v18.4s, v17.4s // 1/sqrt(pivot)

    fmul v12.4s, v12.4s, v17.4s
    fmul v13.4s, v13.4s, v17.4s
    mov x3, x0
    add x3, x3, #192
    st1 {v12.4s, v13.4s}, [x3]
    str s17, [x3, #24]

    // Update Col 7
    // L[7,6] is v13.s[3]
    fmls v14.4s, v12.4s, v13.s[3]
    fmls v15.4s, v13.4s, v13.s[3]

    // ================== COLUMN 7 ==================
    dup v16.4s, v15.s[3]
    fsqrt v17.4s, v16.4s
    fmov v18.4s, #1.0
    fdiv v17.4s, v18.4s, v17.4s // 1/sqrt(pivot)

    fmul v14.4s, v14.4s, v17.4s
    fmul v15.4s, v15.4s, v17.4s
    mov x3, x0
    add x3, x3, #224
    st1 {v14.4s, v15.4s}, [x3]
    str s17, [x3, #28]

    ldp d14, d15, [sp], #16
    ldp d12, d13, [sp], #16
    ldp d10, d11, [sp], #16
    ldp d8,  d9,  [sp], #16
    ret
    .cfi_endproc

.globl _d_cholesky_asm_8x8
.p2align 2
_d_cholesky_asm_8x8:
    .cfi_startproc
    // x0 = L (8x8 tile, col-major, inverse diagonal convention)
    // x1 = P (8x8 tile, col-major)
    mov x2, x1
    fmov d31, #1.0

    // ================== COLUMN 0 ==================
    ldp q0, q1, [x2]
    ldp q2, q3, [x2, #32]
    mov d29, v0.d[0]
    fsqrt d29, d29
    fdiv d29, d31, d29
    dup v30.2d, v29.d[0]
    fmul v0.2d, v0.2d, v30.2d
    fmul v1.2d, v1.2d, v30.2d
    fmul v2.2d, v2.2d, v30.2d
    fmul v3.2d, v3.2d, v30.2d
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    str d29, [x0]

    // ================== COLUMN 1 ==================
    ldp q0, q1, [x2, #64]
    ldp q2, q3, [x2, #96]
    ldp q4, q5, [x0]
    ldp q6, q7, [x0, #32]
    ldr d28, [x0, #8]        // L(1,0)
    dup v30.2d, v28.d[0]
    fmls v0.2d, v4.2d, v30.2d
    fmls v1.2d, v5.2d, v30.2d
    fmls v2.2d, v6.2d, v30.2d
    fmls v3.2d, v7.2d, v30.2d
    mov d29, v0.d[1]
    fsqrt d29, d29
    fdiv d29, d31, d29
    dup v30.2d, v29.d[0]
    fmul v0.2d, v0.2d, v30.2d
    fmul v1.2d, v1.2d, v30.2d
    fmul v2.2d, v2.2d, v30.2d
    fmul v3.2d, v3.2d, v30.2d
    stp q0, q1, [x0, #64]
    stp q2, q3, [x0, #96]
    str d29, [x0, #72]

    // ================== COLUMN 2 ==================
    ldp q0, q1, [x2, #128]
    ldp q2, q3, [x2, #160]
    ldp q4, q5, [x0]
    ldp q6, q7, [x0, #32]
    ldr d28, [x0, #16]       // L(2,0)
    dup v30.2d, v28.d[0]
    fmls v0.2d, v4.2d, v30.2d
    fmls v1.2d, v5.2d, v30.2d
    fmls v2.2d, v6.2d, v30.2d
    fmls v3.2d, v7.2d, v30.2d
    ldp q4, q5, [x0, #64]
    ldp q6, q7, [x0, #96]
    ldr d28, [x0, #80]       // L(2,1)
    dup v30.2d, v28.d[0]
    fmls v0.2d, v4.2d, v30.2d
    fmls v1.2d, v5.2d, v30.2d
    fmls v2.2d, v6.2d, v30.2d
    fmls v3.2d, v7.2d, v30.2d
    mov d29, v1.d[0]
    fsqrt d29, d29
    fdiv d29, d31, d29
    dup v30.2d, v29.d[0]
    fmul v0.2d, v0.2d, v30.2d
    fmul v1.2d, v1.2d, v30.2d
    fmul v2.2d, v2.2d, v30.2d
    fmul v3.2d, v3.2d, v30.2d
    stp q0, q1, [x0, #128]
    stp q2, q3, [x0, #160]
    str d29, [x0, #144]

    // ================== COLUMN 3 ==================
    ldp q0, q1, [x2, #192]
    ldp q2, q3, [x2, #224]
    ldp q4, q5, [x0]
    ldp q6, q7, [x0, #32]
    ldr d28, [x0, #24]       // L(3,0)
    dup v30.2d, v28.d[0]
    fmls v0.2d, v4.2d, v30.2d
    fmls v1.2d, v5.2d, v30.2d
    fmls v2.2d, v6.2d, v30.2d
    fmls v3.2d, v7.2d, v30.2d
    ldp q4, q5, [x0, #64]
    ldp q6, q7, [x0, #96]
    ldr d28, [x0, #88]       // L(3,1)
    dup v30.2d, v28.d[0]
    fmls v0.2d, v4.2d, v30.2d
    fmls v1.2d, v5.2d, v30.2d
    fmls v2.2d, v6.2d, v30.2d
    fmls v3.2d, v7.2d, v30.2d
    ldp q4, q5, [x0, #128]
    ldp q6, q7, [x0, #160]
    ldr d28, [x0, #152]      // L(3,2)
    dup v30.2d, v28.d[0]
    fmls v0.2d, v4.2d, v30.2d
    fmls v1.2d, v5.2d, v30.2d
    fmls v2.2d, v6.2d, v30.2d
    fmls v3.2d, v7.2d, v30.2d
    mov d29, v1.d[1]
    fsqrt d29, d29
    fdiv d29, d31, d29
    dup v30.2d, v29.d[0]
    fmul v0.2d, v0.2d, v30.2d
    fmul v1.2d, v1.2d, v30.2d
    fmul v2.2d, v2.2d, v30.2d
    fmul v3.2d, v3.2d, v30.2d
    stp q0, q1, [x0, #192]
    stp q2, q3, [x0, #224]
    str d29, [x0, #216]

    // ================== COLUMN 4 ==================
    ldp q0, q1, [x2, #256]
    ldp q2, q3, [x2, #288]
    ldp q4, q5, [x0]
    ldp q6, q7, [x0, #32]
    ldr d28, [x0, #32]       // L(4,0)
    dup v30.2d, v28.d[0]
    fmls v0.2d, v4.2d, v30.2d
    fmls v1.2d, v5.2d, v30.2d
    fmls v2.2d, v6.2d, v30.2d
    fmls v3.2d, v7.2d, v30.2d
    ldp q4, q5, [x0, #64]
    ldp q6, q7, [x0, #96]
    ldr d28, [x0, #96]       // L(4,1)
    dup v30.2d, v28.d[0]
    fmls v0.2d, v4.2d, v30.2d
    fmls v1.2d, v5.2d, v30.2d
    fmls v2.2d, v6.2d, v30.2d
    fmls v3.2d, v7.2d, v30.2d
    ldp q4, q5, [x0, #128]
    ldp q6, q7, [x0, #160]
    ldr d28, [x0, #160]      // L(4,2)
    dup v30.2d, v28.d[0]
    fmls v0.2d, v4.2d, v30.2d
    fmls v1.2d, v5.2d, v30.2d
    fmls v2.2d, v6.2d, v30.2d
    fmls v3.2d, v7.2d, v30.2d
    ldp q4, q5, [x0, #192]
    ldp q6, q7, [x0, #224]
    ldr d28, [x0, #224]      // L(4,3)
    dup v30.2d, v28.d[0]
    fmls v0.2d, v4.2d, v30.2d
    fmls v1.2d, v5.2d, v30.2d
    fmls v2.2d, v6.2d, v30.2d
    fmls v3.2d, v7.2d, v30.2d
    mov d29, v2.d[0]
    fsqrt d29, d29
    fdiv d29, d31, d29
    dup v30.2d, v29.d[0]
    fmul v0.2d, v0.2d, v30.2d
    fmul v1.2d, v1.2d, v30.2d
    fmul v2.2d, v2.2d, v30.2d
    fmul v3.2d, v3.2d, v30.2d
    stp q0, q1, [x0, #256]
    stp q2, q3, [x0, #288]
    str d29, [x0, #288]

    // ================== COLUMN 5 ==================
    ldp q0, q1, [x2, #320]
    ldp q2, q3, [x2, #352]
    ldp q4, q5, [x0]
    ldp q6, q7, [x0, #32]
    ldr d28, [x0, #40]       // L(5,0)
    dup v30.2d, v28.d[0]
    fmls v0.2d, v4.2d, v30.2d
    fmls v1.2d, v5.2d, v30.2d
    fmls v2.2d, v6.2d, v30.2d
    fmls v3.2d, v7.2d, v30.2d
    ldp q4, q5, [x0, #64]
    ldp q6, q7, [x0, #96]
    ldr d28, [x0, #104]      // L(5,1)
    dup v30.2d, v28.d[0]
    fmls v0.2d, v4.2d, v30.2d
    fmls v1.2d, v5.2d, v30.2d
    fmls v2.2d, v6.2d, v30.2d
    fmls v3.2d, v7.2d, v30.2d
    ldp q4, q5, [x0, #128]
    ldp q6, q7, [x0, #160]
    ldr d28, [x0, #168]      // L(5,2)
    dup v30.2d, v28.d[0]
    fmls v0.2d, v4.2d, v30.2d
    fmls v1.2d, v5.2d, v30.2d
    fmls v2.2d, v6.2d, v30.2d
    fmls v3.2d, v7.2d, v30.2d
    ldp q4, q5, [x0, #192]
    ldp q6, q7, [x0, #224]
    ldr d28, [x0, #232]      // L(5,3)
    dup v30.2d, v28.d[0]
    fmls v0.2d, v4.2d, v30.2d
    fmls v1.2d, v5.2d, v30.2d
    fmls v2.2d, v6.2d, v30.2d
    fmls v3.2d, v7.2d, v30.2d
    ldp q4, q5, [x0, #256]
    ldp q6, q7, [x0, #288]
    ldr d28, [x0, #296]      // L(5,4)
    dup v30.2d, v28.d[0]
    fmls v0.2d, v4.2d, v30.2d
    fmls v1.2d, v5.2d, v30.2d
    fmls v2.2d, v6.2d, v30.2d
    fmls v3.2d, v7.2d, v30.2d
    mov d29, v2.d[1]
    fsqrt d29, d29
    fdiv d29, d31, d29
    dup v30.2d, v29.d[0]
    fmul v0.2d, v0.2d, v30.2d
    fmul v1.2d, v1.2d, v30.2d
    fmul v2.2d, v2.2d, v30.2d
    fmul v3.2d, v3.2d, v30.2d
    stp q0, q1, [x0, #320]
    stp q2, q3, [x0, #352]
    str d29, [x0, #360]

    // ================== COLUMN 6 ==================
    ldp q0, q1, [x2, #384]
    ldp q2, q3, [x2, #416]
    ldp q4, q5, [x0]
    ldp q6, q7, [x0, #32]
    ldr d28, [x0, #48]       // L(6,0)
    dup v30.2d, v28.d[0]
    fmls v0.2d, v4.2d, v30.2d
    fmls v1.2d, v5.2d, v30.2d
    fmls v2.2d, v6.2d, v30.2d
    fmls v3.2d, v7.2d, v30.2d
    ldp q4, q5, [x0, #64]
    ldp q6, q7, [x0, #96]
    ldr d28, [x0, #112]      // L(6,1)
    dup v30.2d, v28.d[0]
    fmls v0.2d, v4.2d, v30.2d
    fmls v1.2d, v5.2d, v30.2d
    fmls v2.2d, v6.2d, v30.2d
    fmls v3.2d, v7.2d, v30.2d
    ldp q4, q5, [x0, #128]
    ldp q6, q7, [x0, #160]
    ldr d28, [x0, #176]      // L(6,2)
    dup v30.2d, v28.d[0]
    fmls v0.2d, v4.2d, v30.2d
    fmls v1.2d, v5.2d, v30.2d
    fmls v2.2d, v6.2d, v30.2d
    fmls v3.2d, v7.2d, v30.2d
    ldp q4, q5, [x0, #192]
    ldp q6, q7, [x0, #224]
    ldr d28, [x0, #240]      // L(6,3)
    dup v30.2d, v28.d[0]
    fmls v0.2d, v4.2d, v30.2d
    fmls v1.2d, v5.2d, v30.2d
    fmls v2.2d, v6.2d, v30.2d
    fmls v3.2d, v7.2d, v30.2d
    ldp q4, q5, [x0, #256]
    ldp q6, q7, [x0, #288]
    ldr d28, [x0, #304]      // L(6,4)
    dup v30.2d, v28.d[0]
    fmls v0.2d, v4.2d, v30.2d
    fmls v1.2d, v5.2d, v30.2d
    fmls v2.2d, v6.2d, v30.2d
    fmls v3.2d, v7.2d, v30.2d
    ldp q4, q5, [x0, #320]
    ldp q6, q7, [x0, #352]
    ldr d28, [x0, #368]      // L(6,5)
    dup v30.2d, v28.d[0]
    fmls v0.2d, v4.2d, v30.2d
    fmls v1.2d, v5.2d, v30.2d
    fmls v2.2d, v6.2d, v30.2d
    fmls v3.2d, v7.2d, v30.2d
    mov d29, v3.d[0]
    fsqrt d29, d29
    fdiv d29, d31, d29
    dup v30.2d, v29.d[0]
    fmul v0.2d, v0.2d, v30.2d
    fmul v1.2d, v1.2d, v30.2d
    fmul v2.2d, v2.2d, v30.2d
    fmul v3.2d, v3.2d, v30.2d
    stp q0, q1, [x0, #384]
    stp q2, q3, [x0, #416]
    str d29, [x0, #432]

    // ================== COLUMN 7 ==================
    ldp q0, q1, [x2, #448]
    ldp q2, q3, [x2, #480]
    ldp q4, q5, [x0]
    ldp q6, q7, [x0, #32]
    ldr d28, [x0, #56]       // L(7,0)
    dup v30.2d, v28.d[0]
    fmls v0.2d, v4.2d, v30.2d
    fmls v1.2d, v5.2d, v30.2d
    fmls v2.2d, v6.2d, v30.2d
    fmls v3.2d, v7.2d, v30.2d
    ldp q4, q5, [x0, #64]
    ldp q6, q7, [x0, #96]
    ldr d28, [x0, #120]      // L(7,1)
    dup v30.2d, v28.d[0]
    fmls v0.2d, v4.2d, v30.2d
    fmls v1.2d, v5.2d, v30.2d
    fmls v2.2d, v6.2d, v30.2d
    fmls v3.2d, v7.2d, v30.2d
    ldp q4, q5, [x0, #128]
    ldp q6, q7, [x0, #160]
    ldr d28, [x0, #184]      // L(7,2)
    dup v30.2d, v28.d[0]
    fmls v0.2d, v4.2d, v30.2d
    fmls v1.2d, v5.2d, v30.2d
    fmls v2.2d, v6.2d, v30.2d
    fmls v3.2d, v7.2d, v30.2d
    ldp q4, q5, [x0, #192]
    ldp q6, q7, [x0, #224]
    ldr d28, [x0, #248]      // L(7,3)
    dup v30.2d, v28.d[0]
    fmls v0.2d, v4.2d, v30.2d
    fmls v1.2d, v5.2d, v30.2d
    fmls v2.2d, v6.2d, v30.2d
    fmls v3.2d, v7.2d, v30.2d
    ldp q4, q5, [x0, #256]
    ldp q6, q7, [x0, #288]
    ldr d28, [x0, #312]      // L(7,4)
    dup v30.2d, v28.d[0]
    fmls v0.2d, v4.2d, v30.2d
    fmls v1.2d, v5.2d, v30.2d
    fmls v2.2d, v6.2d, v30.2d
    fmls v3.2d, v7.2d, v30.2d
    ldp q4, q5, [x0, #320]
    ldp q6, q7, [x0, #352]
    ldr d28, [x0, #376]      // L(7,5)
    dup v30.2d, v28.d[0]
    fmls v0.2d, v4.2d, v30.2d
    fmls v1.2d, v5.2d, v30.2d
    fmls v2.2d, v6.2d, v30.2d
    fmls v3.2d, v7.2d, v30.2d
    ldp q4, q5, [x0, #384]
    ldp q6, q7, [x0, #416]
    ldr d28, [x0, #440]      // L(7,6)
    dup v30.2d, v28.d[0]
    fmls v0.2d, v4.2d, v30.2d
    fmls v1.2d, v5.2d, v30.2d
    fmls v2.2d, v6.2d, v30.2d
    fmls v3.2d, v7.2d, v30.2d
    mov d29, v3.d[1]
    fsqrt d29, d29
    fdiv d29, d31, d29
    dup v30.2d, v29.d[0]
    fmul v0.2d, v0.2d, v30.2d
    fmul v1.2d, v1.2d, v30.2d
    fmul v2.2d, v2.2d, v30.2d
    fmul v3.2d, v3.2d, v30.2d
    stp q0, q1, [x0, #448]
    stp q2, q3, [x0, #480]
    str d29, [x0, #504]

    ret
    .cfi_endproc

.globl _d_cholesky_rank8_update
.p2align 2
_d_cholesky_rank8_update:
    .cfi_startproc
    // x0 = L_panel base
    // x1 = P_trailing base
    // x2 = nb
    // x3 = TS in f64 elements
    lsl x3, x3, #3               // TS bytes
    mov x4, x0                   // L_base
    mov x5, x4                   // L_j
    mov x6, x1                   // P_j
    mov x7, xzr                  // j = 0

L_dchol8_j:
    cmp x7, x2
    b.ge L_dchol8_end

    mov x8, x4                   // L_k = L_base
    mov x9, x6                   // P_kj = P_j
    mov x10, xzr                 // k = 0

L_dchol8_k:
    cmp x10, x7
    b.gt L_dchol8_end_k

    mov x11, xzr                 // c in {0,4}
L_dchol8_c:
    cmp x11, #8
    b.ge L_dchol8_next_k

    lsl x12, x11, #6
    add x13, x9, x12             // C(:, c:c+3)

    lsl x14, x11, #3
    add x15, x8, x14             // B(c:c+3, :)

    // 8x4 microtile: 16 accumulators in v0-v7/v16-v23, plus six
    // operand vectors in v24-v29. Avoid callee-saved v8-v15 entirely.
    // Load four columns of C; the reduction has 16 independent FMA chains.
    ldp q0, q1, [x13]
    ldp q2, q3, [x13, #32]
    ldp q4, q5, [x13, #64]
    ldp q6, q7, [x13, #96]
    ldp q16, q17, [x13, #128]
    ldp q18, q19, [x13, #160]
    ldp q20, q21, [x13, #192]
    ldp q22, q23, [x13, #224]

    // z = 0
    ldp q24, q25, [x5]
    ldp q26, q27, [x5, #32]
    ldp q28, q29, [x15]
    fmls v0.2d, v24.2d, v28.d[0]
    fmls v1.2d, v25.2d, v28.d[0]
    fmls v2.2d, v26.2d, v28.d[0]
    fmls v3.2d, v27.2d, v28.d[0]
    fmls v4.2d, v24.2d, v28.d[1]
    fmls v5.2d, v25.2d, v28.d[1]
    fmls v6.2d, v26.2d, v28.d[1]
    fmls v7.2d, v27.2d, v28.d[1]
    fmls v16.2d, v24.2d, v29.d[0]
    fmls v17.2d, v25.2d, v29.d[0]
    fmls v18.2d, v26.2d, v29.d[0]
    fmls v19.2d, v27.2d, v29.d[0]
    fmls v20.2d, v24.2d, v29.d[1]
    fmls v21.2d, v25.2d, v29.d[1]
    fmls v22.2d, v26.2d, v29.d[1]
    fmls v23.2d, v27.2d, v29.d[1]

    // z = 1
    ldp q24, q25, [x5, #64]
    ldp q26, q27, [x5, #96]
    ldp q28, q29, [x15, #64]
    fmls v0.2d, v24.2d, v28.d[0]
    fmls v1.2d, v25.2d, v28.d[0]
    fmls v2.2d, v26.2d, v28.d[0]
    fmls v3.2d, v27.2d, v28.d[0]
    fmls v4.2d, v24.2d, v28.d[1]
    fmls v5.2d, v25.2d, v28.d[1]
    fmls v6.2d, v26.2d, v28.d[1]
    fmls v7.2d, v27.2d, v28.d[1]
    fmls v16.2d, v24.2d, v29.d[0]
    fmls v17.2d, v25.2d, v29.d[0]
    fmls v18.2d, v26.2d, v29.d[0]
    fmls v19.2d, v27.2d, v29.d[0]
    fmls v20.2d, v24.2d, v29.d[1]
    fmls v21.2d, v25.2d, v29.d[1]
    fmls v22.2d, v26.2d, v29.d[1]
    fmls v23.2d, v27.2d, v29.d[1]

    // z = 2
    ldp q24, q25, [x5, #128]
    ldp q26, q27, [x5, #160]
    ldp q28, q29, [x15, #128]
    fmls v0.2d, v24.2d, v28.d[0]
    fmls v1.2d, v25.2d, v28.d[0]
    fmls v2.2d, v26.2d, v28.d[0]
    fmls v3.2d, v27.2d, v28.d[0]
    fmls v4.2d, v24.2d, v28.d[1]
    fmls v5.2d, v25.2d, v28.d[1]
    fmls v6.2d, v26.2d, v28.d[1]
    fmls v7.2d, v27.2d, v28.d[1]
    fmls v16.2d, v24.2d, v29.d[0]
    fmls v17.2d, v25.2d, v29.d[0]
    fmls v18.2d, v26.2d, v29.d[0]
    fmls v19.2d, v27.2d, v29.d[0]
    fmls v20.2d, v24.2d, v29.d[1]
    fmls v21.2d, v25.2d, v29.d[1]
    fmls v22.2d, v26.2d, v29.d[1]
    fmls v23.2d, v27.2d, v29.d[1]

    // z = 3
    ldp q24, q25, [x5, #192]
    ldp q26, q27, [x5, #224]
    ldp q28, q29, [x15, #192]
    fmls v0.2d, v24.2d, v28.d[0]
    fmls v1.2d, v25.2d, v28.d[0]
    fmls v2.2d, v26.2d, v28.d[0]
    fmls v3.2d, v27.2d, v28.d[0]
    fmls v4.2d, v24.2d, v28.d[1]
    fmls v5.2d, v25.2d, v28.d[1]
    fmls v6.2d, v26.2d, v28.d[1]
    fmls v7.2d, v27.2d, v28.d[1]
    fmls v16.2d, v24.2d, v29.d[0]
    fmls v17.2d, v25.2d, v29.d[0]
    fmls v18.2d, v26.2d, v29.d[0]
    fmls v19.2d, v27.2d, v29.d[0]
    fmls v20.2d, v24.2d, v29.d[1]
    fmls v21.2d, v25.2d, v29.d[1]
    fmls v22.2d, v26.2d, v29.d[1]
    fmls v23.2d, v27.2d, v29.d[1]

    // z = 4
    ldp q24, q25, [x5, #256]
    ldp q26, q27, [x5, #288]
    ldp q28, q29, [x15, #256]
    fmls v0.2d, v24.2d, v28.d[0]
    fmls v1.2d, v25.2d, v28.d[0]
    fmls v2.2d, v26.2d, v28.d[0]
    fmls v3.2d, v27.2d, v28.d[0]
    fmls v4.2d, v24.2d, v28.d[1]
    fmls v5.2d, v25.2d, v28.d[1]
    fmls v6.2d, v26.2d, v28.d[1]
    fmls v7.2d, v27.2d, v28.d[1]
    fmls v16.2d, v24.2d, v29.d[0]
    fmls v17.2d, v25.2d, v29.d[0]
    fmls v18.2d, v26.2d, v29.d[0]
    fmls v19.2d, v27.2d, v29.d[0]
    fmls v20.2d, v24.2d, v29.d[1]
    fmls v21.2d, v25.2d, v29.d[1]
    fmls v22.2d, v26.2d, v29.d[1]
    fmls v23.2d, v27.2d, v29.d[1]

    // z = 5
    ldp q24, q25, [x5, #320]
    ldp q26, q27, [x5, #352]
    ldp q28, q29, [x15, #320]
    fmls v0.2d, v24.2d, v28.d[0]
    fmls v1.2d, v25.2d, v28.d[0]
    fmls v2.2d, v26.2d, v28.d[0]
    fmls v3.2d, v27.2d, v28.d[0]
    fmls v4.2d, v24.2d, v28.d[1]
    fmls v5.2d, v25.2d, v28.d[1]
    fmls v6.2d, v26.2d, v28.d[1]
    fmls v7.2d, v27.2d, v28.d[1]
    fmls v16.2d, v24.2d, v29.d[0]
    fmls v17.2d, v25.2d, v29.d[0]
    fmls v18.2d, v26.2d, v29.d[0]
    fmls v19.2d, v27.2d, v29.d[0]
    fmls v20.2d, v24.2d, v29.d[1]
    fmls v21.2d, v25.2d, v29.d[1]
    fmls v22.2d, v26.2d, v29.d[1]
    fmls v23.2d, v27.2d, v29.d[1]

    // z = 6
    ldp q24, q25, [x5, #384]
    ldp q26, q27, [x5, #416]
    ldp q28, q29, [x15, #384]
    fmls v0.2d, v24.2d, v28.d[0]
    fmls v1.2d, v25.2d, v28.d[0]
    fmls v2.2d, v26.2d, v28.d[0]
    fmls v3.2d, v27.2d, v28.d[0]
    fmls v4.2d, v24.2d, v28.d[1]
    fmls v5.2d, v25.2d, v28.d[1]
    fmls v6.2d, v26.2d, v28.d[1]
    fmls v7.2d, v27.2d, v28.d[1]
    fmls v16.2d, v24.2d, v29.d[0]
    fmls v17.2d, v25.2d, v29.d[0]
    fmls v18.2d, v26.2d, v29.d[0]
    fmls v19.2d, v27.2d, v29.d[0]
    fmls v20.2d, v24.2d, v29.d[1]
    fmls v21.2d, v25.2d, v29.d[1]
    fmls v22.2d, v26.2d, v29.d[1]
    fmls v23.2d, v27.2d, v29.d[1]

    // z = 7
    ldp q24, q25, [x5, #448]
    ldp q26, q27, [x5, #480]
    ldp q28, q29, [x15, #448]
    fmls v0.2d, v24.2d, v28.d[0]
    fmls v1.2d, v25.2d, v28.d[0]
    fmls v2.2d, v26.2d, v28.d[0]
    fmls v3.2d, v27.2d, v28.d[0]
    fmls v4.2d, v24.2d, v28.d[1]
    fmls v5.2d, v25.2d, v28.d[1]
    fmls v6.2d, v26.2d, v28.d[1]
    fmls v7.2d, v27.2d, v28.d[1]
    fmls v16.2d, v24.2d, v29.d[0]
    fmls v17.2d, v25.2d, v29.d[0]
    fmls v18.2d, v26.2d, v29.d[0]
    fmls v19.2d, v27.2d, v29.d[0]
    fmls v20.2d, v24.2d, v29.d[1]
    fmls v21.2d, v25.2d, v29.d[1]
    fmls v22.2d, v26.2d, v29.d[1]
    fmls v23.2d, v27.2d, v29.d[1]

    stp q0, q1, [x13]
    stp q2, q3, [x13, #32]
    stp q4, q5, [x13, #64]
    stp q6, q7, [x13, #96]
    stp q16, q17, [x13, #128]
    stp q18, q19, [x13, #160]
    stp q20, q21, [x13, #192]
    stp q22, q23, [x13, #224]

    add x11, x11, #4
    b L_dchol8_c

L_dchol8_next_k:
    add x8, x8, x3
    add x9, x9, #512
    add x10, x10, #1
    b L_dchol8_k

L_dchol8_end_k:
    add x5, x5, x3
    add x6, x6, x3
    add x7, x7, #1
    b L_dchol8_j

L_dchol8_end:
    ret
    .cfi_endproc


.globl _s_cholesky_rank8_update
.p2align 2
_s_cholesky_rank8_update:
    .cfi_startproc
    lsl x3, x3, #2
    mov x4, x0
    mov x5, x4
    mov x6, x1
    mov x7, #0

L_Loop_j:
    cmp x7, x2
    b.ge L_End

    mov x0, x4
    mov x1, x6
    mov x8, #0

L_Loop_k:
    cmp x8, x7
    b.gt L_End_k

    mov x12, x1
    ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x12], #64
    ld1 {v20.4s, v21.4s, v22.4s, v23.4s}, [x12], #64
    ld1 {v24.4s, v25.4s, v26.4s, v27.4s}, [x12], #64
    ld1 {v28.4s, v29.4s, v30.4s, v31.4s}, [x12]

    mov x9, x5
    mov x10, x0

    // Top loop iteration z=0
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

    // z=1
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

    // z=2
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

    // z=3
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

    // z=4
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

    // z=5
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

    // z=6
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

    // z=7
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
    b L_Loop_k

L_End_k:
    add x5, x5, x3
    add x6, x6, x3
    add x7, x7, #1
    b L_Loop_j

L_End:
    ret
    .cfi_endproc

// ============================================================================
// s_cholesky_rank16_update(L_panel, P_trailing, nb, TS)
// P -= L @ L.T for TH=16 blocks
// x0 = L_panel base
// x1 = P_trailing base
// x2 = nb (number of blocks)
// x3 = TS (tile stride in floats)
// ============================================================================
    .globl _s_cholesky_rank16_update
    .p2align 2

_s_cholesky_rank16_update:
    .cfi_startproc
    // Convert TS to bytes
    lsl x3, x3, #2
    
    // Save callee-saved registers we'll use
    stp x19, x20, [sp, #-16]!
    stp x21, x22, [sp, #-16]!
    stp x23, x24, [sp, #-16]!
    stp d8,  d9,  [sp, #-16]!
    stp d10, d11, [sp, #-16]!
    stp d12, d13, [sp, #-16]!
    stp d14, d15, [sp, #-16]!
    
    mov x19, x0              // L_panel base
    mov x20, x1              // P_trailing base
    mov x21, x2              // nb
    mov x22, x3              // TS in bytes
    
    mov x8, #0               // j = 0

L_Loop_j_16:
    cmp x8, x21
    b.ge L_End_16
    
    // r10 = L_j = L_panel + j * TS
    mul x10, x8, x22
    add x10, x19, x10
    
    mov x9, x8               // i = j

L_Loop_i_16:
    cmp x9, x21
    b.ge L_End_i_16
    
    // r11 = L_i = L_panel + i * TS
    mul x11, x9, x22
    add x11, x19, x11
    
    // r12 = P_ij = P_trailing + i * TS + j * 1024 (16*16*4 = 1024)
    mul x12, x9, x22
    mov x13, #1024
    mul x14, x8, x13
    add x12, x12, x14
    add x12, x20, x12
    
    mov x13, #0              // c = 0

L_Loop_c_16:
    cmp x13, #16
    b.ge L_End_c_16
    
    // Address of P block column c: P_ij + c * 64
    lsl x14, x13, #6
    add x14, x12, x14
    
    // Load P block (4 columns, 16 floats each = 16 vectors)
    ld1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x14], #64
    ld1 {v4.4s, v5.4s, v6.4s, v7.4s}, [x14], #64
    ld1 {v8.4s, v9.4s, v10.4s, v11.4s}, [x14], #64
    ld1 {v12.4s, v13.4s, v14.4s, v15.4s}, [x14]
    
    // Precompute c*4 for scalar offsets
    lsl x15, x13, #2
    
    // Unrolled k-loop from 0 to 15
    // For each k: P -= L_i(:,k) * L_j(c:c+3,k)

    // k=0
    mov x14, x11
    ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x14]   // L_i(:,0)
    add x14, x10, x15
    ldr s20, [x14]           // L_j(c,0)
    ldr s21, [x14, #4]       // L_j(c+1,0)
    ldr s22, [x14, #8]       // L_j(c+2,0)
    ldr s23, [x14, #12]      // L_j(c+3,0)
    fmls v0.4s, v16.4s, v20.s[0]
    fmls v1.4s, v17.4s, v20.s[0]
    fmls v2.4s, v18.4s, v20.s[0]
    fmls v3.4s, v19.4s, v20.s[0]
    fmls v4.4s, v16.4s, v21.s[0]
    fmls v5.4s, v17.4s, v21.s[0]
    fmls v6.4s, v18.4s, v21.s[0]
    fmls v7.4s, v19.4s, v21.s[0]
    fmls v8.4s, v16.4s, v22.s[0]
    fmls v9.4s, v17.4s, v22.s[0]
    fmls v10.4s, v18.4s, v22.s[0]
    fmls v11.4s, v19.4s, v22.s[0]
    fmls v12.4s, v16.4s, v23.s[0]
    fmls v13.4s, v17.4s, v23.s[0]
    fmls v14.4s, v18.4s, v23.s[0]
    fmls v15.4s, v19.4s, v23.s[0]

    // k=1
    add x14, x11, #64
    ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x14]
    add x14, x10, #64
    add x14, x14, x15
    ldr s20, [x14]
    ldr s21, [x14, #4]
    ldr s22, [x14, #8]
    ldr s23, [x14, #12]
    fmls v0.4s, v16.4s, v20.s[0]
    fmls v1.4s, v17.4s, v20.s[0]
    fmls v2.4s, v18.4s, v20.s[0]
    fmls v3.4s, v19.4s, v20.s[0]
    fmls v4.4s, v16.4s, v21.s[0]
    fmls v5.4s, v17.4s, v21.s[0]
    fmls v6.4s, v18.4s, v21.s[0]
    fmls v7.4s, v19.4s, v21.s[0]
    fmls v8.4s, v16.4s, v22.s[0]
    fmls v9.4s, v17.4s, v22.s[0]
    fmls v10.4s, v18.4s, v22.s[0]
    fmls v11.4s, v19.4s, v22.s[0]
    fmls v12.4s, v16.4s, v23.s[0]
    fmls v13.4s, v17.4s, v23.s[0]
    fmls v14.4s, v18.4s, v23.s[0]
    fmls v15.4s, v19.4s, v23.s[0]

    // k=2
    add x14, x11, #128
    ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x14]
    add x14, x10, #128
    add x14, x14, x15
    ldr s20, [x14]
    ldr s21, [x14, #4]
    ldr s22, [x14, #8]
    ldr s23, [x14, #12]
    fmls v0.4s, v16.4s, v20.s[0]
    fmls v1.4s, v17.4s, v20.s[0]
    fmls v2.4s, v18.4s, v20.s[0]
    fmls v3.4s, v19.4s, v20.s[0]
    fmls v4.4s, v16.4s, v21.s[0]
    fmls v5.4s, v17.4s, v21.s[0]
    fmls v6.4s, v18.4s, v21.s[0]
    fmls v7.4s, v19.4s, v21.s[0]
    fmls v8.4s, v16.4s, v22.s[0]
    fmls v9.4s, v17.4s, v22.s[0]
    fmls v10.4s, v18.4s, v22.s[0]
    fmls v11.4s, v19.4s, v22.s[0]
    fmls v12.4s, v16.4s, v23.s[0]
    fmls v13.4s, v17.4s, v23.s[0]
    fmls v14.4s, v18.4s, v23.s[0]
    fmls v15.4s, v19.4s, v23.s[0]

    // k=3
    add x14, x11, #192
    ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x14]
    add x14, x10, #192
    add x14, x14, x15
    ldr s20, [x14]
    ldr s21, [x14, #4]
    ldr s22, [x14, #8]
    ldr s23, [x14, #12]
    fmls v0.4s, v16.4s, v20.s[0]
    fmls v1.4s, v17.4s, v20.s[0]
    fmls v2.4s, v18.4s, v20.s[0]
    fmls v3.4s, v19.4s, v20.s[0]
    fmls v4.4s, v16.4s, v21.s[0]
    fmls v5.4s, v17.4s, v21.s[0]
    fmls v6.4s, v18.4s, v21.s[0]
    fmls v7.4s, v19.4s, v21.s[0]
    fmls v8.4s, v16.4s, v22.s[0]
    fmls v9.4s, v17.4s, v22.s[0]
    fmls v10.4s, v18.4s, v22.s[0]
    fmls v11.4s, v19.4s, v22.s[0]
    fmls v12.4s, v16.4s, v23.s[0]
    fmls v13.4s, v17.4s, v23.s[0]
    fmls v14.4s, v18.4s, v23.s[0]
    fmls v15.4s, v19.4s, v23.s[0]

    // k=4
    add x14, x11, #256
    ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x14]
    add x14, x10, #256
    add x14, x14, x15
    ldr s20, [x14]
    ldr s21, [x14, #4]
    ldr s22, [x14, #8]
    ldr s23, [x14, #12]
    fmls v0.4s, v16.4s, v20.s[0]
    fmls v1.4s, v17.4s, v20.s[0]
    fmls v2.4s, v18.4s, v20.s[0]
    fmls v3.4s, v19.4s, v20.s[0]
    fmls v4.4s, v16.4s, v21.s[0]
    fmls v5.4s, v17.4s, v21.s[0]
    fmls v6.4s, v18.4s, v21.s[0]
    fmls v7.4s, v19.4s, v21.s[0]
    fmls v8.4s, v16.4s, v22.s[0]
    fmls v9.4s, v17.4s, v22.s[0]
    fmls v10.4s, v18.4s, v22.s[0]
    fmls v11.4s, v19.4s, v22.s[0]
    fmls v12.4s, v16.4s, v23.s[0]
    fmls v13.4s, v17.4s, v23.s[0]
    fmls v14.4s, v18.4s, v23.s[0]
    fmls v15.4s, v19.4s, v23.s[0]

    // k=5
    add x14, x11, #320
    ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x14]
    add x14, x10, #320
    add x14, x14, x15
    ldr s20, [x14]
    ldr s21, [x14, #4]
    ldr s22, [x14, #8]
    ldr s23, [x14, #12]
    fmls v0.4s, v16.4s, v20.s[0]
    fmls v1.4s, v17.4s, v20.s[0]
    fmls v2.4s, v18.4s, v20.s[0]
    fmls v3.4s, v19.4s, v20.s[0]
    fmls v4.4s, v16.4s, v21.s[0]
    fmls v5.4s, v17.4s, v21.s[0]
    fmls v6.4s, v18.4s, v21.s[0]
    fmls v7.4s, v19.4s, v21.s[0]
    fmls v8.4s, v16.4s, v22.s[0]
    fmls v9.4s, v17.4s, v22.s[0]
    fmls v10.4s, v18.4s, v22.s[0]
    fmls v11.4s, v19.4s, v22.s[0]
    fmls v12.4s, v16.4s, v23.s[0]
    fmls v13.4s, v17.4s, v23.s[0]
    fmls v14.4s, v18.4s, v23.s[0]
    fmls v15.4s, v19.4s, v23.s[0]

    // k=6
    add x14, x11, #384
    ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x14]
    add x14, x10, #384
    add x14, x14, x15
    ldr s20, [x14]
    ldr s21, [x14, #4]
    ldr s22, [x14, #8]
    ldr s23, [x14, #12]
    fmls v0.4s, v16.4s, v20.s[0]
    fmls v1.4s, v17.4s, v20.s[0]
    fmls v2.4s, v18.4s, v20.s[0]
    fmls v3.4s, v19.4s, v20.s[0]
    fmls v4.4s, v16.4s, v21.s[0]
    fmls v5.4s, v17.4s, v21.s[0]
    fmls v6.4s, v18.4s, v21.s[0]
    fmls v7.4s, v19.4s, v21.s[0]
    fmls v8.4s, v16.4s, v22.s[0]
    fmls v9.4s, v17.4s, v22.s[0]
    fmls v10.4s, v18.4s, v22.s[0]
    fmls v11.4s, v19.4s, v22.s[0]
    fmls v12.4s, v16.4s, v23.s[0]
    fmls v13.4s, v17.4s, v23.s[0]
    fmls v14.4s, v18.4s, v23.s[0]
    fmls v15.4s, v19.4s, v23.s[0]

    // k=7
    add x14, x11, #448
    ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x14]
    add x14, x10, #448
    add x14, x14, x15
    ldr s20, [x14]
    ldr s21, [x14, #4]
    ldr s22, [x14, #8]
    ldr s23, [x14, #12]
    fmls v0.4s, v16.4s, v20.s[0]
    fmls v1.4s, v17.4s, v20.s[0]
    fmls v2.4s, v18.4s, v20.s[0]
    fmls v3.4s, v19.4s, v20.s[0]
    fmls v4.4s, v16.4s, v21.s[0]
    fmls v5.4s, v17.4s, v21.s[0]
    fmls v6.4s, v18.4s, v21.s[0]
    fmls v7.4s, v19.4s, v21.s[0]
    fmls v8.4s, v16.4s, v22.s[0]
    fmls v9.4s, v17.4s, v22.s[0]
    fmls v10.4s, v18.4s, v22.s[0]
    fmls v11.4s, v19.4s, v22.s[0]
    fmls v12.4s, v16.4s, v23.s[0]
    fmls v13.4s, v17.4s, v23.s[0]
    fmls v14.4s, v18.4s, v23.s[0]
    fmls v15.4s, v19.4s, v23.s[0]

    // k=8
    add x14, x11, #512
    ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x14]
    add x14, x10, #512
    add x14, x14, x15
    ldr s20, [x14]
    ldr s21, [x14, #4]
    ldr s22, [x14, #8]
    ldr s23, [x14, #12]
    fmls v0.4s, v16.4s, v20.s[0]
    fmls v1.4s, v17.4s, v20.s[0]
    fmls v2.4s, v18.4s, v20.s[0]
    fmls v3.4s, v19.4s, v20.s[0]
    fmls v4.4s, v16.4s, v21.s[0]
    fmls v5.4s, v17.4s, v21.s[0]
    fmls v6.4s, v18.4s, v21.s[0]
    fmls v7.4s, v19.4s, v21.s[0]
    fmls v8.4s, v16.4s, v22.s[0]
    fmls v9.4s, v17.4s, v22.s[0]
    fmls v10.4s, v18.4s, v22.s[0]
    fmls v11.4s, v19.4s, v22.s[0]
    fmls v12.4s, v16.4s, v23.s[0]
    fmls v13.4s, v17.4s, v23.s[0]
    fmls v14.4s, v18.4s, v23.s[0]
    fmls v15.4s, v19.4s, v23.s[0]

    // k=9
    add x14, x11, #576
    ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x14]
    add x14, x10, #576
    add x14, x14, x15
    ldr s20, [x14]
    ldr s21, [x14, #4]
    ldr s22, [x14, #8]
    ldr s23, [x14, #12]
    fmls v0.4s, v16.4s, v20.s[0]
    fmls v1.4s, v17.4s, v20.s[0]
    fmls v2.4s, v18.4s, v20.s[0]
    fmls v3.4s, v19.4s, v20.s[0]
    fmls v4.4s, v16.4s, v21.s[0]
    fmls v5.4s, v17.4s, v21.s[0]
    fmls v6.4s, v18.4s, v21.s[0]
    fmls v7.4s, v19.4s, v21.s[0]
    fmls v8.4s, v16.4s, v22.s[0]
    fmls v9.4s, v17.4s, v22.s[0]
    fmls v10.4s, v18.4s, v22.s[0]
    fmls v11.4s, v19.4s, v22.s[0]
    fmls v12.4s, v16.4s, v23.s[0]
    fmls v13.4s, v17.4s, v23.s[0]
    fmls v14.4s, v18.4s, v23.s[0]
    fmls v15.4s, v19.4s, v23.s[0]

    // k=10
    add x14, x11, #640
    ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x14]
    add x14, x10, #640
    add x14, x14, x15
    ldr s20, [x14]
    ldr s21, [x14, #4]
    ldr s22, [x14, #8]
    ldr s23, [x14, #12]
    fmls v0.4s, v16.4s, v20.s[0]
    fmls v1.4s, v17.4s, v20.s[0]
    fmls v2.4s, v18.4s, v20.s[0]
    fmls v3.4s, v19.4s, v20.s[0]
    fmls v4.4s, v16.4s, v21.s[0]
    fmls v5.4s, v17.4s, v21.s[0]
    fmls v6.4s, v18.4s, v21.s[0]
    fmls v7.4s, v19.4s, v21.s[0]
    fmls v8.4s, v16.4s, v22.s[0]
    fmls v9.4s, v17.4s, v22.s[0]
    fmls v10.4s, v18.4s, v22.s[0]
    fmls v11.4s, v19.4s, v22.s[0]
    fmls v12.4s, v16.4s, v23.s[0]
    fmls v13.4s, v17.4s, v23.s[0]
    fmls v14.4s, v18.4s, v23.s[0]
    fmls v15.4s, v19.4s, v23.s[0]

    // k=11
    add x14, x11, #704
    ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x14]
    add x14, x10, #704
    add x14, x14, x15
    ldr s20, [x14]
    ldr s21, [x14, #4]
    ldr s22, [x14, #8]
    ldr s23, [x14, #12]
    fmls v0.4s, v16.4s, v20.s[0]
    fmls v1.4s, v17.4s, v20.s[0]
    fmls v2.4s, v18.4s, v20.s[0]
    fmls v3.4s, v19.4s, v20.s[0]
    fmls v4.4s, v16.4s, v21.s[0]
    fmls v5.4s, v17.4s, v21.s[0]
    fmls v6.4s, v18.4s, v21.s[0]
    fmls v7.4s, v19.4s, v21.s[0]
    fmls v8.4s, v16.4s, v22.s[0]
    fmls v9.4s, v17.4s, v22.s[0]
    fmls v10.4s, v18.4s, v22.s[0]
    fmls v11.4s, v19.4s, v22.s[0]
    fmls v12.4s, v16.4s, v23.s[0]
    fmls v13.4s, v17.4s, v23.s[0]
    fmls v14.4s, v18.4s, v23.s[0]
    fmls v15.4s, v19.4s, v23.s[0]

    // k=12
    add x14, x11, #768
    ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x14]
    add x14, x10, #768
    add x14, x14, x15
    ldr s20, [x14]
    ldr s21, [x14, #4]
    ldr s22, [x14, #8]
    ldr s23, [x14, #12]
    fmls v0.4s, v16.4s, v20.s[0]
    fmls v1.4s, v17.4s, v20.s[0]
    fmls v2.4s, v18.4s, v20.s[0]
    fmls v3.4s, v19.4s, v20.s[0]
    fmls v4.4s, v16.4s, v21.s[0]
    fmls v5.4s, v17.4s, v21.s[0]
    fmls v6.4s, v18.4s, v21.s[0]
    fmls v7.4s, v19.4s, v21.s[0]
    fmls v8.4s, v16.4s, v22.s[0]
    fmls v9.4s, v17.4s, v22.s[0]
    fmls v10.4s, v18.4s, v22.s[0]
    fmls v11.4s, v19.4s, v22.s[0]
    fmls v12.4s, v16.4s, v23.s[0]
    fmls v13.4s, v17.4s, v23.s[0]
    fmls v14.4s, v18.4s, v23.s[0]
    fmls v15.4s, v19.4s, v23.s[0]

    // k=13
    add x14, x11, #832
    ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x14]
    add x14, x10, #832
    add x14, x14, x15
    ldr s20, [x14]
    ldr s21, [x14, #4]
    ldr s22, [x14, #8]
    ldr s23, [x14, #12]
    fmls v0.4s, v16.4s, v20.s[0]
    fmls v1.4s, v17.4s, v20.s[0]
    fmls v2.4s, v18.4s, v20.s[0]
    fmls v3.4s, v19.4s, v20.s[0]
    fmls v4.4s, v16.4s, v21.s[0]
    fmls v5.4s, v17.4s, v21.s[0]
    fmls v6.4s, v18.4s, v21.s[0]
    fmls v7.4s, v19.4s, v21.s[0]
    fmls v8.4s, v16.4s, v22.s[0]
    fmls v9.4s, v17.4s, v22.s[0]
    fmls v10.4s, v18.4s, v22.s[0]
    fmls v11.4s, v19.4s, v22.s[0]
    fmls v12.4s, v16.4s, v23.s[0]
    fmls v13.4s, v17.4s, v23.s[0]
    fmls v14.4s, v18.4s, v23.s[0]
    fmls v15.4s, v19.4s, v23.s[0]

    // k=14
    add x14, x11, #896
    ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x14]
    add x14, x10, #896
    add x14, x14, x15
    ldr s20, [x14]
    ldr s21, [x14, #4]
    ldr s22, [x14, #8]
    ldr s23, [x14, #12]
    fmls v0.4s, v16.4s, v20.s[0]
    fmls v1.4s, v17.4s, v20.s[0]
    fmls v2.4s, v18.4s, v20.s[0]
    fmls v3.4s, v19.4s, v20.s[0]
    fmls v4.4s, v16.4s, v21.s[0]
    fmls v5.4s, v17.4s, v21.s[0]
    fmls v6.4s, v18.4s, v21.s[0]
    fmls v7.4s, v19.4s, v21.s[0]
    fmls v8.4s, v16.4s, v22.s[0]
    fmls v9.4s, v17.4s, v22.s[0]
    fmls v10.4s, v18.4s, v22.s[0]
    fmls v11.4s, v19.4s, v22.s[0]
    fmls v12.4s, v16.4s, v23.s[0]
    fmls v13.4s, v17.4s, v23.s[0]
    fmls v14.4s, v18.4s, v23.s[0]
    fmls v15.4s, v19.4s, v23.s[0]

    // k=15
    add x14, x11, #960
    ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x14]
    add x14, x10, #960
    add x14, x14, x15
    ldr s20, [x14]
    ldr s21, [x14, #4]
    ldr s22, [x14, #8]
    ldr s23, [x14, #12]
    fmls v0.4s, v16.4s, v20.s[0]
    fmls v1.4s, v17.4s, v20.s[0]
    fmls v2.4s, v18.4s, v20.s[0]
    fmls v3.4s, v19.4s, v20.s[0]
    fmls v4.4s, v16.4s, v21.s[0]
    fmls v5.4s, v17.4s, v21.s[0]
    fmls v6.4s, v18.4s, v21.s[0]
    fmls v7.4s, v19.4s, v21.s[0]
    fmls v8.4s, v16.4s, v22.s[0]
    fmls v9.4s, v17.4s, v22.s[0]
    fmls v10.4s, v18.4s, v22.s[0]
    fmls v11.4s, v19.4s, v22.s[0]
    fmls v12.4s, v16.4s, v23.s[0]
    fmls v13.4s, v17.4s, v23.s[0]
    fmls v14.4s, v18.4s, v23.s[0]
    fmls v15.4s, v19.4s, v23.s[0]

    // Store updated P
    lsl x14, x13, #6
    add x14, x12, x14
    st1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x14], #64
    st1 {v4.4s, v5.4s, v6.4s, v7.4s}, [x14], #64
    st1 {v8.4s, v9.4s, v10.4s, v11.4s}, [x14], #64
    st1 {v12.4s, v13.4s, v14.4s, v15.4s}, [x14]

    add x13, x13, #4
    b L_Loop_c_16

L_End_c_16:
    add x9, x9, #1
    b L_Loop_i_16

L_End_i_16:
    add x8, x8, #1
    b L_Loop_j_16

L_End_16:
    // Restore callee-saved registers
    ldp d14, d15, [sp], #16
    ldp d12, d13, [sp], #16
    ldp d10, d11, [sp], #16
    ldp d8,  d9,  [sp], #16
    ldp x23, x24, [sp], #16
    ldp x21, x22, [sp], #16
    ldp x19, x20, [sp], #16
    ret
    .cfi_endproc

    .subsections_via_symbols
