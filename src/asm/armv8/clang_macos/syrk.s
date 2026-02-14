// syrk_nt_16x4_th16
//
// Compute dst = B - A*A' for TH=16 tiled fp32 matrices.
// void syrk_nt_16x4_th16(f32* dst, f32* B, f32* A, u64 n, u64 k);
//
// Layout assumptions:
//   TH = 16 tiled layout
//   A is n x k (tiled)
//   B and dst are n x n (tiled)
//   n multiple of 16, k multiple of 4
//
// Microkernel: 16x4 output tile.  Each subtile computes 4 columns of the
// 16x16 output block.  Accumulators are initialized from B (not zero),
// then we subtract via fmls.
//
// Register allocation:
//   Accumulators: v0-v3 (col0), v4-v7 (col1), v16-v19 (col2), v20-v23 (col3)
//   Scratch:      v24-v27 (A loads, 4 q-regs = 16 floats)
//                 v28     (B loads, 1 q-reg = 4 floats, lane-indexed)
//   GPRs:
//     x19 = dst_base
//     x20 = B_base
//     x21 = A_base
//     x22 = tile_stride_C = n * 64
//     x23 = k_bytes = k * 64
//     x24 = n_bar = n / 16
//     x25 = bi
//     x26 = bj
//     x27, x28 = scratch for block pointers

.text
    .globl _syrk_nt_16x4_th16
    .p2align 2

_syrk_nt_16x4_th16:
    // Save callee-saved registers
    stp x19, x20, [sp, #-96]!
    stp x21, x22, [sp, #16]
    stp x23, x24, [sp, #32]
    stp x25, x26, [sp, #48]
    stp x27, x28, [sp, #64]
    stp x29, x30, [sp, #80]

    // Keep invariants in callee-saved GPRs
    mov x19, x0                    // dst_base
    mov x20, x1                    // B_base
    mov x21, x2                    // A_base
    lsl x22, x3, #6               // tile_stride_C = n * 64
    lsl x23, x4, #6               // k_bytes = k * 64
    lsr x24, x3, #4               // n_bar = n / 16

    mov x25, xzr                   // bi = 0

L_syrk_loop_bi:
    cmp x25, x24
    b.ge L_syrk_done

    mov x26, xzr                  // bj = 0

L_syrk_loop_bj:
    cmp x26, x25
    b.gt L_syrk_next_bi           // only compute lower triangle (bj <= bi)

    // x10 = Ai_base = A + bi * k_bytes
    mul x10, x25, x23
    add x10, x10, x21

    // x11 = Aj_base = A + bj * k_bytes
    mul x11, x26, x23
    add x11, x11, x21

    // Compute block offset: bi*tile_stride_C + bj*1024
    mul x12, x25, x22
    add x12, x12, x26, lsl #10

    // x13 = dst_block, x14 = B_block
    add x13, x19, x12
    add x14, x20, x12

    // ------------------------------------------------------------------
    // Subtile 0 (columns 0-3)
    // ------------------------------------------------------------------
    // Load B subtile into accumulators
    ldp q0, q1, [x14]
    ldp q2, q3, [x14, #32]
    ldp q4, q5, [x14, #64]
    ldp q6, q7, [x14, #96]
    ldp q16, q17, [x14, #128]
    ldp q18, q19, [x14, #160]
    ldp q20, q21, [x14, #192]
    ldp q22, q23, [x14, #224]

    mov x15, x10                   // Ai ptr
    mov x16, x11                   // Aj ptr
    add x17, x16, x23             // end ptr = Aj + k_bytes

    .p2align 4
L_syrk_kloop_s0:
    // Load A row (16 floats)
    ldp q24, q25, [x15]
    ldp q26, q27, [x15, #32]
    // Load Aj 4 floats (cols 0-3)
    ldr q28, [x16]

    fmls v0.4s, v24.4s, v28.s[0]
    fmls v1.4s, v25.4s, v28.s[0]
    fmls v2.4s, v26.4s, v28.s[0]
    fmls v3.4s, v27.4s, v28.s[0]
    fmls v4.4s, v24.4s, v28.s[1]
    fmls v5.4s, v25.4s, v28.s[1]
    fmls v6.4s, v26.4s, v28.s[1]
    fmls v7.4s, v27.4s, v28.s[1]
    fmls v16.4s, v24.4s, v28.s[2]
    fmls v17.4s, v25.4s, v28.s[2]
    fmls v18.4s, v26.4s, v28.s[2]
    fmls v19.4s, v27.4s, v28.s[2]
    fmls v20.4s, v24.4s, v28.s[3]
    fmls v21.4s, v25.4s, v28.s[3]
    fmls v22.4s, v26.4s, v28.s[3]
    fmls v23.4s, v27.4s, v28.s[3]

    // k+1
    ldp q24, q25, [x15, #64]
    ldp q26, q27, [x15, #96]
    ldr q28, [x16, #64]

    fmls v0.4s, v24.4s, v28.s[0]
    fmls v1.4s, v25.4s, v28.s[0]
    fmls v2.4s, v26.4s, v28.s[0]
    fmls v3.4s, v27.4s, v28.s[0]
    fmls v4.4s, v24.4s, v28.s[1]
    fmls v5.4s, v25.4s, v28.s[1]
    fmls v6.4s, v26.4s, v28.s[1]
    fmls v7.4s, v27.4s, v28.s[1]
    fmls v16.4s, v24.4s, v28.s[2]
    fmls v17.4s, v25.4s, v28.s[2]
    fmls v18.4s, v26.4s, v28.s[2]
    fmls v19.4s, v27.4s, v28.s[2]
    fmls v20.4s, v24.4s, v28.s[3]
    fmls v21.4s, v25.4s, v28.s[3]
    fmls v22.4s, v26.4s, v28.s[3]
    fmls v23.4s, v27.4s, v28.s[3]

    // k+2
    ldp q24, q25, [x15, #128]
    ldp q26, q27, [x15, #160]
    ldr q28, [x16, #128]

    fmls v0.4s, v24.4s, v28.s[0]
    fmls v1.4s, v25.4s, v28.s[0]
    fmls v2.4s, v26.4s, v28.s[0]
    fmls v3.4s, v27.4s, v28.s[0]
    fmls v4.4s, v24.4s, v28.s[1]
    fmls v5.4s, v25.4s, v28.s[1]
    fmls v6.4s, v26.4s, v28.s[1]
    fmls v7.4s, v27.4s, v28.s[1]
    fmls v16.4s, v24.4s, v28.s[2]
    fmls v17.4s, v25.4s, v28.s[2]
    fmls v18.4s, v26.4s, v28.s[2]
    fmls v19.4s, v27.4s, v28.s[2]
    fmls v20.4s, v24.4s, v28.s[3]
    fmls v21.4s, v25.4s, v28.s[3]
    fmls v22.4s, v26.4s, v28.s[3]
    fmls v23.4s, v27.4s, v28.s[3]

    // k+3
    ldp q24, q25, [x15, #192]
    ldp q26, q27, [x15, #224]
    ldr q28, [x16, #192]

    fmls v0.4s, v24.4s, v28.s[0]
    fmls v1.4s, v25.4s, v28.s[0]
    fmls v2.4s, v26.4s, v28.s[0]
    fmls v3.4s, v27.4s, v28.s[0]
    fmls v4.4s, v24.4s, v28.s[1]
    fmls v5.4s, v25.4s, v28.s[1]
    fmls v6.4s, v26.4s, v28.s[1]
    fmls v7.4s, v27.4s, v28.s[1]
    fmls v16.4s, v24.4s, v28.s[2]
    fmls v17.4s, v25.4s, v28.s[2]
    fmls v18.4s, v26.4s, v28.s[2]
    fmls v19.4s, v27.4s, v28.s[2]
    fmls v20.4s, v24.4s, v28.s[3]
    fmls v21.4s, v25.4s, v28.s[3]
    fmls v22.4s, v26.4s, v28.s[3]
    fmls v23.4s, v27.4s, v28.s[3]

    add x15, x15, #256
    add x16, x16, #256
    cmp x16, x17
    b.lo L_syrk_kloop_s0

    // Store subtile 0
    stp q0, q1, [x13]
    stp q2, q3, [x13, #32]
    stp q4, q5, [x13, #64]
    stp q6, q7, [x13, #96]
    stp q16, q17, [x13, #128]
    stp q18, q19, [x13, #160]
    stp q20, q21, [x13, #192]
    stp q22, q23, [x13, #224]

    // ------------------------------------------------------------------
    // Subtile 1 (columns 4-7)
    // ------------------------------------------------------------------
    ldp q0, q1, [x14, #256]
    ldp q2, q3, [x14, #288]
    ldp q4, q5, [x14, #320]
    ldp q6, q7, [x14, #352]
    ldp q16, q17, [x14, #384]
    ldp q18, q19, [x14, #416]
    ldp q20, q21, [x14, #448]
    ldp q22, q23, [x14, #480]

    mov x15, x10                   // Ai ptr
    add x16, x11, #16             // Aj ptr + 16 (cols 4-7)
    add x17, x16, x23             // end ptr

    .p2align 4
L_syrk_kloop_s1:
    ldp q24, q25, [x15]
    ldp q26, q27, [x15, #32]
    ldr q28, [x16]

    fmls v0.4s, v24.4s, v28.s[0]
    fmls v1.4s, v25.4s, v28.s[0]
    fmls v2.4s, v26.4s, v28.s[0]
    fmls v3.4s, v27.4s, v28.s[0]
    fmls v4.4s, v24.4s, v28.s[1]
    fmls v5.4s, v25.4s, v28.s[1]
    fmls v6.4s, v26.4s, v28.s[1]
    fmls v7.4s, v27.4s, v28.s[1]
    fmls v16.4s, v24.4s, v28.s[2]
    fmls v17.4s, v25.4s, v28.s[2]
    fmls v18.4s, v26.4s, v28.s[2]
    fmls v19.4s, v27.4s, v28.s[2]
    fmls v20.4s, v24.4s, v28.s[3]
    fmls v21.4s, v25.4s, v28.s[3]
    fmls v22.4s, v26.4s, v28.s[3]
    fmls v23.4s, v27.4s, v28.s[3]

    ldp q24, q25, [x15, #64]
    ldp q26, q27, [x15, #96]
    ldr q28, [x16, #64]

    fmls v0.4s, v24.4s, v28.s[0]
    fmls v1.4s, v25.4s, v28.s[0]
    fmls v2.4s, v26.4s, v28.s[0]
    fmls v3.4s, v27.4s, v28.s[0]
    fmls v4.4s, v24.4s, v28.s[1]
    fmls v5.4s, v25.4s, v28.s[1]
    fmls v6.4s, v26.4s, v28.s[1]
    fmls v7.4s, v27.4s, v28.s[1]
    fmls v16.4s, v24.4s, v28.s[2]
    fmls v17.4s, v25.4s, v28.s[2]
    fmls v18.4s, v26.4s, v28.s[2]
    fmls v19.4s, v27.4s, v28.s[2]
    fmls v20.4s, v24.4s, v28.s[3]
    fmls v21.4s, v25.4s, v28.s[3]
    fmls v22.4s, v26.4s, v28.s[3]
    fmls v23.4s, v27.4s, v28.s[3]

    ldp q24, q25, [x15, #128]
    ldp q26, q27, [x15, #160]
    ldr q28, [x16, #128]

    fmls v0.4s, v24.4s, v28.s[0]
    fmls v1.4s, v25.4s, v28.s[0]
    fmls v2.4s, v26.4s, v28.s[0]
    fmls v3.4s, v27.4s, v28.s[0]
    fmls v4.4s, v24.4s, v28.s[1]
    fmls v5.4s, v25.4s, v28.s[1]
    fmls v6.4s, v26.4s, v28.s[1]
    fmls v7.4s, v27.4s, v28.s[1]
    fmls v16.4s, v24.4s, v28.s[2]
    fmls v17.4s, v25.4s, v28.s[2]
    fmls v18.4s, v26.4s, v28.s[2]
    fmls v19.4s, v27.4s, v28.s[2]
    fmls v20.4s, v24.4s, v28.s[3]
    fmls v21.4s, v25.4s, v28.s[3]
    fmls v22.4s, v26.4s, v28.s[3]
    fmls v23.4s, v27.4s, v28.s[3]

    ldp q24, q25, [x15, #192]
    ldp q26, q27, [x15, #224]
    ldr q28, [x16, #192]

    fmls v0.4s, v24.4s, v28.s[0]
    fmls v1.4s, v25.4s, v28.s[0]
    fmls v2.4s, v26.4s, v28.s[0]
    fmls v3.4s, v27.4s, v28.s[0]
    fmls v4.4s, v24.4s, v28.s[1]
    fmls v5.4s, v25.4s, v28.s[1]
    fmls v6.4s, v26.4s, v28.s[1]
    fmls v7.4s, v27.4s, v28.s[1]
    fmls v16.4s, v24.4s, v28.s[2]
    fmls v17.4s, v25.4s, v28.s[2]
    fmls v18.4s, v26.4s, v28.s[2]
    fmls v19.4s, v27.4s, v28.s[2]
    fmls v20.4s, v24.4s, v28.s[3]
    fmls v21.4s, v25.4s, v28.s[3]
    fmls v22.4s, v26.4s, v28.s[3]
    fmls v23.4s, v27.4s, v28.s[3]

    add x15, x15, #256
    add x16, x16, #256
    cmp x16, x17
    b.lo L_syrk_kloop_s1

    // Store subtile 1
    stp q0, q1, [x13, #256]
    stp q2, q3, [x13, #288]
    stp q4, q5, [x13, #320]
    stp q6, q7, [x13, #352]
    stp q16, q17, [x13, #384]
    stp q18, q19, [x13, #416]
    stp q20, q21, [x13, #448]
    stp q22, q23, [x13, #480]

    // ------------------------------------------------------------------
    // Subtile 2 (columns 8-11)
    // ------------------------------------------------------------------
    ldp q0, q1, [x14, #512]
    ldp q2, q3, [x14, #544]
    ldp q4, q5, [x14, #576]
    ldp q6, q7, [x14, #608]
    ldp q16, q17, [x14, #640]
    ldp q18, q19, [x14, #672]
    ldp q20, q21, [x14, #704]
    ldp q22, q23, [x14, #736]

    mov x15, x10                   // Ai ptr
    add x16, x11, #32             // Aj ptr + 32 (cols 8-11)
    add x17, x16, x23             // end ptr

    .p2align 4
L_syrk_kloop_s2:
    ldp q24, q25, [x15]
    ldp q26, q27, [x15, #32]
    ldr q28, [x16]

    fmls v0.4s, v24.4s, v28.s[0]
    fmls v1.4s, v25.4s, v28.s[0]
    fmls v2.4s, v26.4s, v28.s[0]
    fmls v3.4s, v27.4s, v28.s[0]
    fmls v4.4s, v24.4s, v28.s[1]
    fmls v5.4s, v25.4s, v28.s[1]
    fmls v6.4s, v26.4s, v28.s[1]
    fmls v7.4s, v27.4s, v28.s[1]
    fmls v16.4s, v24.4s, v28.s[2]
    fmls v17.4s, v25.4s, v28.s[2]
    fmls v18.4s, v26.4s, v28.s[2]
    fmls v19.4s, v27.4s, v28.s[2]
    fmls v20.4s, v24.4s, v28.s[3]
    fmls v21.4s, v25.4s, v28.s[3]
    fmls v22.4s, v26.4s, v28.s[3]
    fmls v23.4s, v27.4s, v28.s[3]

    ldp q24, q25, [x15, #64]
    ldp q26, q27, [x15, #96]
    ldr q28, [x16, #64]

    fmls v0.4s, v24.4s, v28.s[0]
    fmls v1.4s, v25.4s, v28.s[0]
    fmls v2.4s, v26.4s, v28.s[0]
    fmls v3.4s, v27.4s, v28.s[0]
    fmls v4.4s, v24.4s, v28.s[1]
    fmls v5.4s, v25.4s, v28.s[1]
    fmls v6.4s, v26.4s, v28.s[1]
    fmls v7.4s, v27.4s, v28.s[1]
    fmls v16.4s, v24.4s, v28.s[2]
    fmls v17.4s, v25.4s, v28.s[2]
    fmls v18.4s, v26.4s, v28.s[2]
    fmls v19.4s, v27.4s, v28.s[2]
    fmls v20.4s, v24.4s, v28.s[3]
    fmls v21.4s, v25.4s, v28.s[3]
    fmls v22.4s, v26.4s, v28.s[3]
    fmls v23.4s, v27.4s, v28.s[3]

    ldp q24, q25, [x15, #128]
    ldp q26, q27, [x15, #160]
    ldr q28, [x16, #128]

    fmls v0.4s, v24.4s, v28.s[0]
    fmls v1.4s, v25.4s, v28.s[0]
    fmls v2.4s, v26.4s, v28.s[0]
    fmls v3.4s, v27.4s, v28.s[0]
    fmls v4.4s, v24.4s, v28.s[1]
    fmls v5.4s, v25.4s, v28.s[1]
    fmls v6.4s, v26.4s, v28.s[1]
    fmls v7.4s, v27.4s, v28.s[1]
    fmls v16.4s, v24.4s, v28.s[2]
    fmls v17.4s, v25.4s, v28.s[2]
    fmls v18.4s, v26.4s, v28.s[2]
    fmls v19.4s, v27.4s, v28.s[2]
    fmls v20.4s, v24.4s, v28.s[3]
    fmls v21.4s, v25.4s, v28.s[3]
    fmls v22.4s, v26.4s, v28.s[3]
    fmls v23.4s, v27.4s, v28.s[3]

    ldp q24, q25, [x15, #192]
    ldp q26, q27, [x15, #224]
    ldr q28, [x16, #192]

    fmls v0.4s, v24.4s, v28.s[0]
    fmls v1.4s, v25.4s, v28.s[0]
    fmls v2.4s, v26.4s, v28.s[0]
    fmls v3.4s, v27.4s, v28.s[0]
    fmls v4.4s, v24.4s, v28.s[1]
    fmls v5.4s, v25.4s, v28.s[1]
    fmls v6.4s, v26.4s, v28.s[1]
    fmls v7.4s, v27.4s, v28.s[1]
    fmls v16.4s, v24.4s, v28.s[2]
    fmls v17.4s, v25.4s, v28.s[2]
    fmls v18.4s, v26.4s, v28.s[2]
    fmls v19.4s, v27.4s, v28.s[2]
    fmls v20.4s, v24.4s, v28.s[3]
    fmls v21.4s, v25.4s, v28.s[3]
    fmls v22.4s, v26.4s, v28.s[3]
    fmls v23.4s, v27.4s, v28.s[3]

    add x15, x15, #256
    add x16, x16, #256
    cmp x16, x17
    b.lo L_syrk_kloop_s2

    // Store subtile 2
    stp q0, q1, [x13, #512]
    stp q2, q3, [x13, #544]
    stp q4, q5, [x13, #576]
    stp q6, q7, [x13, #608]
    stp q16, q17, [x13, #640]
    stp q18, q19, [x13, #672]
    stp q20, q21, [x13, #704]
    stp q22, q23, [x13, #736]

    // ------------------------------------------------------------------
    // Subtile 3 (columns 12-15)
    // ------------------------------------------------------------------
    ldp q0, q1, [x14, #768]
    ldp q2, q3, [x14, #800]
    ldp q4, q5, [x14, #832]
    ldp q6, q7, [x14, #864]
    ldp q16, q17, [x14, #896]
    ldp q18, q19, [x14, #928]
    ldp q20, q21, [x14, #960]
    ldp q22, q23, [x14, #992]

    mov x15, x10                   // Ai ptr
    add x16, x11, #48             // Aj ptr + 48 (cols 12-15)
    add x17, x16, x23             // end ptr

    .p2align 4
L_syrk_kloop_s3:
    ldp q24, q25, [x15]
    ldp q26, q27, [x15, #32]
    ldr q28, [x16]

    fmls v0.4s, v24.4s, v28.s[0]
    fmls v1.4s, v25.4s, v28.s[0]
    fmls v2.4s, v26.4s, v28.s[0]
    fmls v3.4s, v27.4s, v28.s[0]
    fmls v4.4s, v24.4s, v28.s[1]
    fmls v5.4s, v25.4s, v28.s[1]
    fmls v6.4s, v26.4s, v28.s[1]
    fmls v7.4s, v27.4s, v28.s[1]
    fmls v16.4s, v24.4s, v28.s[2]
    fmls v17.4s, v25.4s, v28.s[2]
    fmls v18.4s, v26.4s, v28.s[2]
    fmls v19.4s, v27.4s, v28.s[2]
    fmls v20.4s, v24.4s, v28.s[3]
    fmls v21.4s, v25.4s, v28.s[3]
    fmls v22.4s, v26.4s, v28.s[3]
    fmls v23.4s, v27.4s, v28.s[3]

    ldp q24, q25, [x15, #64]
    ldp q26, q27, [x15, #96]
    ldr q28, [x16, #64]

    fmls v0.4s, v24.4s, v28.s[0]
    fmls v1.4s, v25.4s, v28.s[0]
    fmls v2.4s, v26.4s, v28.s[0]
    fmls v3.4s, v27.4s, v28.s[0]
    fmls v4.4s, v24.4s, v28.s[1]
    fmls v5.4s, v25.4s, v28.s[1]
    fmls v6.4s, v26.4s, v28.s[1]
    fmls v7.4s, v27.4s, v28.s[1]
    fmls v16.4s, v24.4s, v28.s[2]
    fmls v17.4s, v25.4s, v28.s[2]
    fmls v18.4s, v26.4s, v28.s[2]
    fmls v19.4s, v27.4s, v28.s[2]
    fmls v20.4s, v24.4s, v28.s[3]
    fmls v21.4s, v25.4s, v28.s[3]
    fmls v22.4s, v26.4s, v28.s[3]
    fmls v23.4s, v27.4s, v28.s[3]

    ldp q24, q25, [x15, #128]
    ldp q26, q27, [x15, #160]
    ldr q28, [x16, #128]

    fmls v0.4s, v24.4s, v28.s[0]
    fmls v1.4s, v25.4s, v28.s[0]
    fmls v2.4s, v26.4s, v28.s[0]
    fmls v3.4s, v27.4s, v28.s[0]
    fmls v4.4s, v24.4s, v28.s[1]
    fmls v5.4s, v25.4s, v28.s[1]
    fmls v6.4s, v26.4s, v28.s[1]
    fmls v7.4s, v27.4s, v28.s[1]
    fmls v16.4s, v24.4s, v28.s[2]
    fmls v17.4s, v25.4s, v28.s[2]
    fmls v18.4s, v26.4s, v28.s[2]
    fmls v19.4s, v27.4s, v28.s[2]
    fmls v20.4s, v24.4s, v28.s[3]
    fmls v21.4s, v25.4s, v28.s[3]
    fmls v22.4s, v26.4s, v28.s[3]
    fmls v23.4s, v27.4s, v28.s[3]

    ldp q24, q25, [x15, #192]
    ldp q26, q27, [x15, #224]
    ldr q28, [x16, #192]

    fmls v0.4s, v24.4s, v28.s[0]
    fmls v1.4s, v25.4s, v28.s[0]
    fmls v2.4s, v26.4s, v28.s[0]
    fmls v3.4s, v27.4s, v28.s[0]
    fmls v4.4s, v24.4s, v28.s[1]
    fmls v5.4s, v25.4s, v28.s[1]
    fmls v6.4s, v26.4s, v28.s[1]
    fmls v7.4s, v27.4s, v28.s[1]
    fmls v16.4s, v24.4s, v28.s[2]
    fmls v17.4s, v25.4s, v28.s[2]
    fmls v18.4s, v26.4s, v28.s[2]
    fmls v19.4s, v27.4s, v28.s[2]
    fmls v20.4s, v24.4s, v28.s[3]
    fmls v21.4s, v25.4s, v28.s[3]
    fmls v22.4s, v26.4s, v28.s[3]
    fmls v23.4s, v27.4s, v28.s[3]

    add x15, x15, #256
    add x16, x16, #256
    cmp x16, x17
    b.lo L_syrk_kloop_s3

    // Store subtile 3
    stp q0, q1, [x13, #768]
    stp q2, q3, [x13, #800]
    stp q4, q5, [x13, #832]
    stp q6, q7, [x13, #864]
    stp q16, q17, [x13, #896]
    stp q18, q19, [x13, #928]
    stp q20, q21, [x13, #960]
    stp q22, q23, [x13, #992]

    // ------------------------------------------------------------------
    // Transpose-copy to upper triangle if off-diagonal (bi != bj)
    // ------------------------------------------------------------------
    cmp x25, x26
    b.eq L_syrk_next_bj

    // dst_T = dst + bj*tile_stride_C + bi*1024
    mul x15, x26, x22
    add x15, x15, x25, lsl #10
    add x15, x15, x19             // x15 = dst_T block

    // Scalar 16x16 transpose: dst_T[col*64 + row*4] = src[row*64 + col*4]
    mov x16, xzr                  // col = 0

L_syrk_transpose_col:
    cmp x16, #16
    b.ge L_syrk_next_bj

    // src_base = x13 + col*4
    lsl x17, x16, #2
    add x27, x13, x17

    // dst_base = x15 + col*64
    lsl x17, x16, #6
    add x28, x15, x17

    // Copy 16 elements: src[row*64] -> dst[row*4]
    ldr w2, [x27]
    str w2, [x28]
    ldr w2, [x27, #64]
    str w2, [x28, #4]
    ldr w2, [x27, #128]
    str w2, [x28, #8]
    ldr w2, [x27, #192]
    str w2, [x28, #12]
    ldr w2, [x27, #256]
    str w2, [x28, #16]
    ldr w2, [x27, #320]
    str w2, [x28, #20]
    ldr w2, [x27, #384]
    str w2, [x28, #24]
    ldr w2, [x27, #448]
    str w2, [x28, #28]
    ldr w2, [x27, #512]
    str w2, [x28, #32]
    ldr w2, [x27, #576]
    str w2, [x28, #36]
    ldr w2, [x27, #640]
    str w2, [x28, #40]
    ldr w2, [x27, #704]
    str w2, [x28, #44]
    ldr w2, [x27, #768]
    str w2, [x28, #48]
    ldr w2, [x27, #832]
    str w2, [x28, #52]
    ldr w2, [x27, #896]
    str w2, [x28, #56]
    ldr w2, [x27, #960]
    str w2, [x28, #60]

    add x16, x16, #1
    b L_syrk_transpose_col

L_syrk_next_bj:
    add x26, x26, #1
    b L_syrk_loop_bj

L_syrk_next_bi:
    add x25, x25, #1
    b L_syrk_loop_bi

L_syrk_done:
    ldp x29, x30, [sp, #80]
    ldp x27, x28, [sp, #64]
    ldp x25, x26, [sp, #48]
    ldp x23, x24, [sp, #32]
    ldp x21, x22, [sp, #16]
    ldp x19, x20, [sp], #96
    ret
