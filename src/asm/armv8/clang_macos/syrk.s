// synrk_nt_16x4_th16
//
// Compute dst = B - A*A' (symmetric negative rank update) for TH=16 tiled fp32 matrices.
// void synrk_nt_16x4_th16(f32* dst, f32* B, f32* A, u64 n, u64 k);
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
    .globl _s_synrk_nt_16x4_th16
    .p2align 2

_s_synrk_nt_16x4_th16:
    cbz x3, L_s_synrk_public_ret
    cbz x4, L_s_synrk_generic
    tst x3, #15
    b.ne L_s_synrk_generic
    tst x4, #3
    b.ne L_s_synrk_generic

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

L_synrk_loop_bi:
    cmp x25, x24
    b.ge L_synrk_done

    mov x26, xzr                  // bj = 0

L_synrk_loop_bj:
    cmp x26, x25
    b.gt L_synrk_next_bi           // only compute lower triangle (bj <= bi)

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
L_synrk_kloop_s0:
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
    b.lo L_synrk_kloop_s0

    // Store subtile 0
    stp q0, q1, [x13]
    stp q2, q3, [x13, #32]
    stp q4, q5, [x13, #64]
    stp q6, q7, [x13, #96]
    stp q16, q17, [x13, #128]
    stp q18, q19, [x13, #160]
    stp q20, q21, [x13, #192]
    stp q22, q23, [x13, #224]

    // Diagonal blocks use a specialized path:
    // keep only row chunks that can contain lower-triangular values.
    cmp x25, x26
    b.ne L_synrk_dense_tail
    cmp x24, #1
    b.ne L_synrk_diag_block

L_synrk_dense_tail:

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
L_synrk_kloop_s1:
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
    b.lo L_synrk_kloop_s1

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
L_synrk_kloop_s2:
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
    b.lo L_synrk_kloop_s2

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
L_synrk_kloop_s3:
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
    b.lo L_synrk_kloop_s3

    // Store subtile 3
    stp q0, q1, [x13, #768]
    stp q2, q3, [x13, #800]
    stp q4, q5, [x13, #832]
    stp q6, q7, [x13, #864]
    stp q16, q17, [x13, #896]
    stp q18, q19, [x13, #928]
    stp q20, q21, [x13, #960]
    stp q22, q23, [x13, #992]

    b L_synrk_post_diag_block

L_synrk_diag_block:
    // ------------------------------------------------------------------
    // Diagonal block fast path (bi == bj)
    // We already computed subtile 0 densely (columns 0-3).
    // For subtiles 1/2/3 we skip row chunks that are fully above diagonal:
    //   subtile 1: keep rows 4..15  (3 chunks)
    //   subtile 2: keep rows 8..15  (2 chunks)
    //   subtile 3: keep rows 12..15 (1 chunk)
    // ------------------------------------------------------------------

    // ------------------------------------------------------------------
    // Diagonal subtile 1 (columns 4-7), row chunks 1..3 only
    // ------------------------------------------------------------------
    ldr q4,  [x14, #272]
    ldr q5,  [x14, #336]
    ldr q6,  [x14, #400]
    ldr q7,  [x14, #464]
    ldr q16, [x14, #288]
    ldr q17, [x14, #352]
    ldr q18, [x14, #416]
    ldr q19, [x14, #480]
    ldr q20, [x14, #304]
    ldr q21, [x14, #368]
    ldr q22, [x14, #432]
    ldr q23, [x14, #496]

    mov x15, x10
    add x16, x11, #16
    add x17, x16, x23

    .p2align 4
L_synrk_diag_kloop_s1:
    ldr q25, [x15, #16]
    ldr q26, [x15, #32]
    ldr q27, [x15, #48]
    ldr q28, [x16]

    fmls v4.4s,  v25.4s, v28.s[0]
    fmls v5.4s,  v25.4s, v28.s[1]
    fmls v6.4s,  v25.4s, v28.s[2]
    fmls v7.4s,  v25.4s, v28.s[3]
    fmls v16.4s, v26.4s, v28.s[0]
    fmls v17.4s, v26.4s, v28.s[1]
    fmls v18.4s, v26.4s, v28.s[2]
    fmls v19.4s, v26.4s, v28.s[3]
    fmls v20.4s, v27.4s, v28.s[0]
    fmls v21.4s, v27.4s, v28.s[1]
    fmls v22.4s, v27.4s, v28.s[2]
    fmls v23.4s, v27.4s, v28.s[3]

    ldr q25, [x15, #80]
    ldr q26, [x15, #96]
    ldr q27, [x15, #112]
    ldr q28, [x16, #64]

    fmls v4.4s,  v25.4s, v28.s[0]
    fmls v5.4s,  v25.4s, v28.s[1]
    fmls v6.4s,  v25.4s, v28.s[2]
    fmls v7.4s,  v25.4s, v28.s[3]
    fmls v16.4s, v26.4s, v28.s[0]
    fmls v17.4s, v26.4s, v28.s[1]
    fmls v18.4s, v26.4s, v28.s[2]
    fmls v19.4s, v26.4s, v28.s[3]
    fmls v20.4s, v27.4s, v28.s[0]
    fmls v21.4s, v27.4s, v28.s[1]
    fmls v22.4s, v27.4s, v28.s[2]
    fmls v23.4s, v27.4s, v28.s[3]

    ldr q25, [x15, #144]
    ldr q26, [x15, #160]
    ldr q27, [x15, #176]
    ldr q28, [x16, #128]

    fmls v4.4s,  v25.4s, v28.s[0]
    fmls v5.4s,  v25.4s, v28.s[1]
    fmls v6.4s,  v25.4s, v28.s[2]
    fmls v7.4s,  v25.4s, v28.s[3]
    fmls v16.4s, v26.4s, v28.s[0]
    fmls v17.4s, v26.4s, v28.s[1]
    fmls v18.4s, v26.4s, v28.s[2]
    fmls v19.4s, v26.4s, v28.s[3]
    fmls v20.4s, v27.4s, v28.s[0]
    fmls v21.4s, v27.4s, v28.s[1]
    fmls v22.4s, v27.4s, v28.s[2]
    fmls v23.4s, v27.4s, v28.s[3]

    ldr q25, [x15, #208]
    ldr q26, [x15, #224]
    ldr q27, [x15, #240]
    ldr q28, [x16, #192]

    fmls v4.4s,  v25.4s, v28.s[0]
    fmls v5.4s,  v25.4s, v28.s[1]
    fmls v6.4s,  v25.4s, v28.s[2]
    fmls v7.4s,  v25.4s, v28.s[3]
    fmls v16.4s, v26.4s, v28.s[0]
    fmls v17.4s, v26.4s, v28.s[1]
    fmls v18.4s, v26.4s, v28.s[2]
    fmls v19.4s, v26.4s, v28.s[3]
    fmls v20.4s, v27.4s, v28.s[0]
    fmls v21.4s, v27.4s, v28.s[1]
    fmls v22.4s, v27.4s, v28.s[2]
    fmls v23.4s, v27.4s, v28.s[3]

    add x15, x15, #256
    add x16, x16, #256
    cmp x16, x17
    b.lo L_synrk_diag_kloop_s1

    str q4,  [x13, #272]
    str q5,  [x13, #336]
    str q6,  [x13, #400]
    str q7,  [x13, #464]
    str q16, [x13, #288]
    str q17, [x13, #352]
    str q18, [x13, #416]
    str q19, [x13, #480]
    str q20, [x13, #304]
    str q21, [x13, #368]
    str q22, [x13, #432]
    str q23, [x13, #496]

    // ------------------------------------------------------------------
    // Diagonal subtile 2 (columns 8-11), row chunks 2..3 only
    // ------------------------------------------------------------------
    ldr q16, [x14, #544]
    ldr q17, [x14, #608]
    ldr q18, [x14, #672]
    ldr q19, [x14, #736]
    ldr q20, [x14, #560]
    ldr q21, [x14, #624]
    ldr q22, [x14, #688]
    ldr q23, [x14, #752]

    mov x15, x10
    add x16, x11, #32
    add x17, x16, x23

    .p2align 4
L_synrk_diag_kloop_s2:
    ldr q26, [x15, #32]
    ldr q27, [x15, #48]
    ldr q28, [x16]

    fmls v16.4s, v26.4s, v28.s[0]
    fmls v17.4s, v26.4s, v28.s[1]
    fmls v18.4s, v26.4s, v28.s[2]
    fmls v19.4s, v26.4s, v28.s[3]
    fmls v20.4s, v27.4s, v28.s[0]
    fmls v21.4s, v27.4s, v28.s[1]
    fmls v22.4s, v27.4s, v28.s[2]
    fmls v23.4s, v27.4s, v28.s[3]

    ldr q26, [x15, #96]
    ldr q27, [x15, #112]
    ldr q28, [x16, #64]

    fmls v16.4s, v26.4s, v28.s[0]
    fmls v17.4s, v26.4s, v28.s[1]
    fmls v18.4s, v26.4s, v28.s[2]
    fmls v19.4s, v26.4s, v28.s[3]
    fmls v20.4s, v27.4s, v28.s[0]
    fmls v21.4s, v27.4s, v28.s[1]
    fmls v22.4s, v27.4s, v28.s[2]
    fmls v23.4s, v27.4s, v28.s[3]

    ldr q26, [x15, #160]
    ldr q27, [x15, #176]
    ldr q28, [x16, #128]

    fmls v16.4s, v26.4s, v28.s[0]
    fmls v17.4s, v26.4s, v28.s[1]
    fmls v18.4s, v26.4s, v28.s[2]
    fmls v19.4s, v26.4s, v28.s[3]
    fmls v20.4s, v27.4s, v28.s[0]
    fmls v21.4s, v27.4s, v28.s[1]
    fmls v22.4s, v27.4s, v28.s[2]
    fmls v23.4s, v27.4s, v28.s[3]

    ldr q26, [x15, #224]
    ldr q27, [x15, #240]
    ldr q28, [x16, #192]

    fmls v16.4s, v26.4s, v28.s[0]
    fmls v17.4s, v26.4s, v28.s[1]
    fmls v18.4s, v26.4s, v28.s[2]
    fmls v19.4s, v26.4s, v28.s[3]
    fmls v20.4s, v27.4s, v28.s[0]
    fmls v21.4s, v27.4s, v28.s[1]
    fmls v22.4s, v27.4s, v28.s[2]
    fmls v23.4s, v27.4s, v28.s[3]

    add x15, x15, #256
    add x16, x16, #256
    cmp x16, x17
    b.lo L_synrk_diag_kloop_s2

    str q16, [x13, #544]
    str q17, [x13, #608]
    str q18, [x13, #672]
    str q19, [x13, #736]
    str q20, [x13, #560]
    str q21, [x13, #624]
    str q22, [x13, #688]
    str q23, [x13, #752]

    // ------------------------------------------------------------------
    // Diagonal subtile 3 (columns 12-15), row chunk 3 only
    // ------------------------------------------------------------------
    ldr q20, [x14, #816]
    ldr q21, [x14, #880]
    ldr q22, [x14, #944]
    ldr q23, [x14, #1008]

    mov x15, x10
    add x16, x11, #48
    add x17, x16, x23

    .p2align 4
L_synrk_diag_kloop_s3:
    ldr q27, [x15, #48]
    ldr q28, [x16]

    fmls v20.4s, v27.4s, v28.s[0]
    fmls v21.4s, v27.4s, v28.s[1]
    fmls v22.4s, v27.4s, v28.s[2]
    fmls v23.4s, v27.4s, v28.s[3]

    ldr q27, [x15, #112]
    ldr q28, [x16, #64]

    fmls v20.4s, v27.4s, v28.s[0]
    fmls v21.4s, v27.4s, v28.s[1]
    fmls v22.4s, v27.4s, v28.s[2]
    fmls v23.4s, v27.4s, v28.s[3]

    ldr q27, [x15, #176]
    ldr q28, [x16, #128]

    fmls v20.4s, v27.4s, v28.s[0]
    fmls v21.4s, v27.4s, v28.s[1]
    fmls v22.4s, v27.4s, v28.s[2]
    fmls v23.4s, v27.4s, v28.s[3]

    ldr q27, [x15, #240]
    ldr q28, [x16, #192]

    fmls v20.4s, v27.4s, v28.s[0]
    fmls v21.4s, v27.4s, v28.s[1]
    fmls v22.4s, v27.4s, v28.s[2]
    fmls v23.4s, v27.4s, v28.s[3]

    add x15, x15, #256
    add x16, x16, #256
    cmp x16, x17
    b.lo L_synrk_diag_kloop_s3

    str q20, [x13, #816]
    str q21, [x13, #880]
    str q22, [x13, #944]
    str q23, [x13, #1008]

    // Mirror strictly upper 4x4 blocks via fixed 4x4 transposes.
    // This is faster than scalar row/col copying.

    // (row_blk=0,col_blk=1) <- transpose(row_blk=1,col_blk=0)
    ldr q0, [x13, #16]
    ldr q1, [x13, #80]
    ldr q2, [x13, #144]
    ldr q3, [x13, #208]
    trn1 v24.4s, v0.4s, v1.4s
    trn2 v25.4s, v0.4s, v1.4s
    trn1 v26.4s, v2.4s, v3.4s
    trn2 v27.4s, v2.4s, v3.4s
    trn1 v0.2d, v24.2d, v26.2d
    trn1 v1.2d, v25.2d, v27.2d
    trn2 v2.2d, v24.2d, v26.2d
    trn2 v3.2d, v25.2d, v27.2d
    str q0, [x13, #256]
    str q1, [x13, #320]
    str q2, [x13, #384]
    str q3, [x13, #448]

    // (row_blk=0,col_blk=2) <- transpose(row_blk=2,col_blk=0)
    ldr q0, [x13, #32]
    ldr q1, [x13, #96]
    ldr q2, [x13, #160]
    ldr q3, [x13, #224]
    trn1 v24.4s, v0.4s, v1.4s
    trn2 v25.4s, v0.4s, v1.4s
    trn1 v26.4s, v2.4s, v3.4s
    trn2 v27.4s, v2.4s, v3.4s
    trn1 v0.2d, v24.2d, v26.2d
    trn1 v1.2d, v25.2d, v27.2d
    trn2 v2.2d, v24.2d, v26.2d
    trn2 v3.2d, v25.2d, v27.2d
    str q0, [x13, #512]
    str q1, [x13, #576]
    str q2, [x13, #640]
    str q3, [x13, #704]

    // (row_blk=0,col_blk=3) <- transpose(row_blk=3,col_blk=0)
    ldr q0, [x13, #48]
    ldr q1, [x13, #112]
    ldr q2, [x13, #176]
    ldr q3, [x13, #240]
    trn1 v24.4s, v0.4s, v1.4s
    trn2 v25.4s, v0.4s, v1.4s
    trn1 v26.4s, v2.4s, v3.4s
    trn2 v27.4s, v2.4s, v3.4s
    trn1 v0.2d, v24.2d, v26.2d
    trn1 v1.2d, v25.2d, v27.2d
    trn2 v2.2d, v24.2d, v26.2d
    trn2 v3.2d, v25.2d, v27.2d
    str q0, [x13, #768]
    str q1, [x13, #832]
    str q2, [x13, #896]
    str q3, [x13, #960]

    // (row_blk=1,col_blk=2) <- transpose(row_blk=2,col_blk=1)
    ldr q0, [x13, #288]
    ldr q1, [x13, #352]
    ldr q2, [x13, #416]
    ldr q3, [x13, #480]
    trn1 v24.4s, v0.4s, v1.4s
    trn2 v25.4s, v0.4s, v1.4s
    trn1 v26.4s, v2.4s, v3.4s
    trn2 v27.4s, v2.4s, v3.4s
    trn1 v0.2d, v24.2d, v26.2d
    trn1 v1.2d, v25.2d, v27.2d
    trn2 v2.2d, v24.2d, v26.2d
    trn2 v3.2d, v25.2d, v27.2d
    str q0, [x13, #528]
    str q1, [x13, #592]
    str q2, [x13, #656]
    str q3, [x13, #720]

    // (row_blk=1,col_blk=3) <- transpose(row_blk=3,col_blk=1)
    ldr q0, [x13, #304]
    ldr q1, [x13, #368]
    ldr q2, [x13, #432]
    ldr q3, [x13, #496]
    trn1 v24.4s, v0.4s, v1.4s
    trn2 v25.4s, v0.4s, v1.4s
    trn1 v26.4s, v2.4s, v3.4s
    trn2 v27.4s, v2.4s, v3.4s
    trn1 v0.2d, v24.2d, v26.2d
    trn1 v1.2d, v25.2d, v27.2d
    trn2 v2.2d, v24.2d, v26.2d
    trn2 v3.2d, v25.2d, v27.2d
    str q0, [x13, #784]
    str q1, [x13, #848]
    str q2, [x13, #912]
    str q3, [x13, #976]

    // (row_blk=2,col_blk=3) <- transpose(row_blk=3,col_blk=2)
    ldr q0, [x13, #560]
    ldr q1, [x13, #624]
    ldr q2, [x13, #688]
    ldr q3, [x13, #752]
    trn1 v24.4s, v0.4s, v1.4s
    trn2 v25.4s, v0.4s, v1.4s
    trn1 v26.4s, v2.4s, v3.4s
    trn2 v27.4s, v2.4s, v3.4s
    trn1 v0.2d, v24.2d, v26.2d
    trn1 v1.2d, v25.2d, v27.2d
    trn2 v2.2d, v24.2d, v26.2d
    trn2 v3.2d, v25.2d, v27.2d
    str q0, [x13, #800]
    str q1, [x13, #864]
    str q2, [x13, #928]
    str q3, [x13, #992]

    b L_synrk_next_bj

L_synrk_post_diag_block:
    // ------------------------------------------------------------------
    // Transpose-copy to upper triangle if off-diagonal (bi != bj)
    // ------------------------------------------------------------------
    cmp x25, x26
    b.eq L_synrk_next_bj

    // dst_T = dst + bj*tile_stride_C + bi*1024
    mul x15, x26, x22
    add x15, x15, x25, lsl #10
    add x15, x15, x19             // x15 = dst_T block

    // Scalar 16x16 transpose: dst_T[col*64 + row*4] = src[row*64 + col*4]
    mov x16, xzr                  // col = 0

L_synrk_transpose_col:
    cmp x16, #16
    b.ge L_synrk_next_bj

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
    b L_synrk_transpose_col

L_synrk_next_bj:
    add x26, x26, #1
    b L_synrk_loop_bj

L_synrk_next_bi:
    add x25, x25, #1
    b L_synrk_loop_bi

L_synrk_done:
    ldp x29, x30, [sp, #80]
    ldp x27, x28, [sp, #64]
    ldp x25, x26, [sp, #48]
    ldp x23, x24, [sp, #32]
    ldp x21, x22, [sp, #16]
    ldp x19, x20, [sp], #96
L_s_synrk_public_ret:
    ret

// syrk_nt_16x4_th16
//
// Compute dst = B + A*A' for TH=16 tiled fp32 matrices.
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
// then we add via fmla.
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
    .globl _s_syrk_nt_16x4_th16
    .p2align 2

_s_syrk_nt_16x4_th16:
    cbz x3, L_s_syrk_public_ret
    cbz x4, L_s_syrk_generic
    tst x3, #15
    b.ne L_s_syrk_generic
    tst x4, #3
    b.ne L_s_syrk_generic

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

    fmla v0.4s, v24.4s, v28.s[0]
    fmla v1.4s, v25.4s, v28.s[0]
    fmla v2.4s, v26.4s, v28.s[0]
    fmla v3.4s, v27.4s, v28.s[0]
    fmla v4.4s, v24.4s, v28.s[1]
    fmla v5.4s, v25.4s, v28.s[1]
    fmla v6.4s, v26.4s, v28.s[1]
    fmla v7.4s, v27.4s, v28.s[1]
    fmla v16.4s, v24.4s, v28.s[2]
    fmla v17.4s, v25.4s, v28.s[2]
    fmla v18.4s, v26.4s, v28.s[2]
    fmla v19.4s, v27.4s, v28.s[2]
    fmla v20.4s, v24.4s, v28.s[3]
    fmla v21.4s, v25.4s, v28.s[3]
    fmla v22.4s, v26.4s, v28.s[3]
    fmla v23.4s, v27.4s, v28.s[3]

    // k+1
    ldp q24, q25, [x15, #64]
    ldp q26, q27, [x15, #96]
    ldr q28, [x16, #64]

    fmla v0.4s, v24.4s, v28.s[0]
    fmla v1.4s, v25.4s, v28.s[0]
    fmla v2.4s, v26.4s, v28.s[0]
    fmla v3.4s, v27.4s, v28.s[0]
    fmla v4.4s, v24.4s, v28.s[1]
    fmla v5.4s, v25.4s, v28.s[1]
    fmla v6.4s, v26.4s, v28.s[1]
    fmla v7.4s, v27.4s, v28.s[1]
    fmla v16.4s, v24.4s, v28.s[2]
    fmla v17.4s, v25.4s, v28.s[2]
    fmla v18.4s, v26.4s, v28.s[2]
    fmla v19.4s, v27.4s, v28.s[2]
    fmla v20.4s, v24.4s, v28.s[3]
    fmla v21.4s, v25.4s, v28.s[3]
    fmla v22.4s, v26.4s, v28.s[3]
    fmla v23.4s, v27.4s, v28.s[3]

    // k+2
    ldp q24, q25, [x15, #128]
    ldp q26, q27, [x15, #160]
    ldr q28, [x16, #128]

    fmla v0.4s, v24.4s, v28.s[0]
    fmla v1.4s, v25.4s, v28.s[0]
    fmla v2.4s, v26.4s, v28.s[0]
    fmla v3.4s, v27.4s, v28.s[0]
    fmla v4.4s, v24.4s, v28.s[1]
    fmla v5.4s, v25.4s, v28.s[1]
    fmla v6.4s, v26.4s, v28.s[1]
    fmla v7.4s, v27.4s, v28.s[1]
    fmla v16.4s, v24.4s, v28.s[2]
    fmla v17.4s, v25.4s, v28.s[2]
    fmla v18.4s, v26.4s, v28.s[2]
    fmla v19.4s, v27.4s, v28.s[2]
    fmla v20.4s, v24.4s, v28.s[3]
    fmla v21.4s, v25.4s, v28.s[3]
    fmla v22.4s, v26.4s, v28.s[3]
    fmla v23.4s, v27.4s, v28.s[3]

    // k+3
    ldp q24, q25, [x15, #192]
    ldp q26, q27, [x15, #224]
    ldr q28, [x16, #192]

    fmla v0.4s, v24.4s, v28.s[0]
    fmla v1.4s, v25.4s, v28.s[0]
    fmla v2.4s, v26.4s, v28.s[0]
    fmla v3.4s, v27.4s, v28.s[0]
    fmla v4.4s, v24.4s, v28.s[1]
    fmla v5.4s, v25.4s, v28.s[1]
    fmla v6.4s, v26.4s, v28.s[1]
    fmla v7.4s, v27.4s, v28.s[1]
    fmla v16.4s, v24.4s, v28.s[2]
    fmla v17.4s, v25.4s, v28.s[2]
    fmla v18.4s, v26.4s, v28.s[2]
    fmla v19.4s, v27.4s, v28.s[2]
    fmla v20.4s, v24.4s, v28.s[3]
    fmla v21.4s, v25.4s, v28.s[3]
    fmla v22.4s, v26.4s, v28.s[3]
    fmla v23.4s, v27.4s, v28.s[3]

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

    // Diagonal blocks use a specialized path:
    // keep only row chunks that can contain lower-triangular values.
    cmp x25, x26
    b.ne L_syrk_dense_tail
    cmp x24, #1
    b.ne L_syrk_diag_block

L_syrk_dense_tail:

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

    fmla v0.4s, v24.4s, v28.s[0]
    fmla v1.4s, v25.4s, v28.s[0]
    fmla v2.4s, v26.4s, v28.s[0]
    fmla v3.4s, v27.4s, v28.s[0]
    fmla v4.4s, v24.4s, v28.s[1]
    fmla v5.4s, v25.4s, v28.s[1]
    fmla v6.4s, v26.4s, v28.s[1]
    fmla v7.4s, v27.4s, v28.s[1]
    fmla v16.4s, v24.4s, v28.s[2]
    fmla v17.4s, v25.4s, v28.s[2]
    fmla v18.4s, v26.4s, v28.s[2]
    fmla v19.4s, v27.4s, v28.s[2]
    fmla v20.4s, v24.4s, v28.s[3]
    fmla v21.4s, v25.4s, v28.s[3]
    fmla v22.4s, v26.4s, v28.s[3]
    fmla v23.4s, v27.4s, v28.s[3]

    ldp q24, q25, [x15, #64]
    ldp q26, q27, [x15, #96]
    ldr q28, [x16, #64]

    fmla v0.4s, v24.4s, v28.s[0]
    fmla v1.4s, v25.4s, v28.s[0]
    fmla v2.4s, v26.4s, v28.s[0]
    fmla v3.4s, v27.4s, v28.s[0]
    fmla v4.4s, v24.4s, v28.s[1]
    fmla v5.4s, v25.4s, v28.s[1]
    fmla v6.4s, v26.4s, v28.s[1]
    fmla v7.4s, v27.4s, v28.s[1]
    fmla v16.4s, v24.4s, v28.s[2]
    fmla v17.4s, v25.4s, v28.s[2]
    fmla v18.4s, v26.4s, v28.s[2]
    fmla v19.4s, v27.4s, v28.s[2]
    fmla v20.4s, v24.4s, v28.s[3]
    fmla v21.4s, v25.4s, v28.s[3]
    fmla v22.4s, v26.4s, v28.s[3]
    fmla v23.4s, v27.4s, v28.s[3]

    ldp q24, q25, [x15, #128]
    ldp q26, q27, [x15, #160]
    ldr q28, [x16, #128]

    fmla v0.4s, v24.4s, v28.s[0]
    fmla v1.4s, v25.4s, v28.s[0]
    fmla v2.4s, v26.4s, v28.s[0]
    fmla v3.4s, v27.4s, v28.s[0]
    fmla v4.4s, v24.4s, v28.s[1]
    fmla v5.4s, v25.4s, v28.s[1]
    fmla v6.4s, v26.4s, v28.s[1]
    fmla v7.4s, v27.4s, v28.s[1]
    fmla v16.4s, v24.4s, v28.s[2]
    fmla v17.4s, v25.4s, v28.s[2]
    fmla v18.4s, v26.4s, v28.s[2]
    fmla v19.4s, v27.4s, v28.s[2]
    fmla v20.4s, v24.4s, v28.s[3]
    fmla v21.4s, v25.4s, v28.s[3]
    fmla v22.4s, v26.4s, v28.s[3]
    fmla v23.4s, v27.4s, v28.s[3]

    ldp q24, q25, [x15, #192]
    ldp q26, q27, [x15, #224]
    ldr q28, [x16, #192]

    fmla v0.4s, v24.4s, v28.s[0]
    fmla v1.4s, v25.4s, v28.s[0]
    fmla v2.4s, v26.4s, v28.s[0]
    fmla v3.4s, v27.4s, v28.s[0]
    fmla v4.4s, v24.4s, v28.s[1]
    fmla v5.4s, v25.4s, v28.s[1]
    fmla v6.4s, v26.4s, v28.s[1]
    fmla v7.4s, v27.4s, v28.s[1]
    fmla v16.4s, v24.4s, v28.s[2]
    fmla v17.4s, v25.4s, v28.s[2]
    fmla v18.4s, v26.4s, v28.s[2]
    fmla v19.4s, v27.4s, v28.s[2]
    fmla v20.4s, v24.4s, v28.s[3]
    fmla v21.4s, v25.4s, v28.s[3]
    fmla v22.4s, v26.4s, v28.s[3]
    fmla v23.4s, v27.4s, v28.s[3]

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

    fmla v0.4s, v24.4s, v28.s[0]
    fmla v1.4s, v25.4s, v28.s[0]
    fmla v2.4s, v26.4s, v28.s[0]
    fmla v3.4s, v27.4s, v28.s[0]
    fmla v4.4s, v24.4s, v28.s[1]
    fmla v5.4s, v25.4s, v28.s[1]
    fmla v6.4s, v26.4s, v28.s[1]
    fmla v7.4s, v27.4s, v28.s[1]
    fmla v16.4s, v24.4s, v28.s[2]
    fmla v17.4s, v25.4s, v28.s[2]
    fmla v18.4s, v26.4s, v28.s[2]
    fmla v19.4s, v27.4s, v28.s[2]
    fmla v20.4s, v24.4s, v28.s[3]
    fmla v21.4s, v25.4s, v28.s[3]
    fmla v22.4s, v26.4s, v28.s[3]
    fmla v23.4s, v27.4s, v28.s[3]

    ldp q24, q25, [x15, #64]
    ldp q26, q27, [x15, #96]
    ldr q28, [x16, #64]

    fmla v0.4s, v24.4s, v28.s[0]
    fmla v1.4s, v25.4s, v28.s[0]
    fmla v2.4s, v26.4s, v28.s[0]
    fmla v3.4s, v27.4s, v28.s[0]
    fmla v4.4s, v24.4s, v28.s[1]
    fmla v5.4s, v25.4s, v28.s[1]
    fmla v6.4s, v26.4s, v28.s[1]
    fmla v7.4s, v27.4s, v28.s[1]
    fmla v16.4s, v24.4s, v28.s[2]
    fmla v17.4s, v25.4s, v28.s[2]
    fmla v18.4s, v26.4s, v28.s[2]
    fmla v19.4s, v27.4s, v28.s[2]
    fmla v20.4s, v24.4s, v28.s[3]
    fmla v21.4s, v25.4s, v28.s[3]
    fmla v22.4s, v26.4s, v28.s[3]
    fmla v23.4s, v27.4s, v28.s[3]

    ldp q24, q25, [x15, #128]
    ldp q26, q27, [x15, #160]
    ldr q28, [x16, #128]

    fmla v0.4s, v24.4s, v28.s[0]
    fmla v1.4s, v25.4s, v28.s[0]
    fmla v2.4s, v26.4s, v28.s[0]
    fmla v3.4s, v27.4s, v28.s[0]
    fmla v4.4s, v24.4s, v28.s[1]
    fmla v5.4s, v25.4s, v28.s[1]
    fmla v6.4s, v26.4s, v28.s[1]
    fmla v7.4s, v27.4s, v28.s[1]
    fmla v16.4s, v24.4s, v28.s[2]
    fmla v17.4s, v25.4s, v28.s[2]
    fmla v18.4s, v26.4s, v28.s[2]
    fmla v19.4s, v27.4s, v28.s[2]
    fmla v20.4s, v24.4s, v28.s[3]
    fmla v21.4s, v25.4s, v28.s[3]
    fmla v22.4s, v26.4s, v28.s[3]
    fmla v23.4s, v27.4s, v28.s[3]

    ldp q24, q25, [x15, #192]
    ldp q26, q27, [x15, #224]
    ldr q28, [x16, #192]

    fmla v0.4s, v24.4s, v28.s[0]
    fmla v1.4s, v25.4s, v28.s[0]
    fmla v2.4s, v26.4s, v28.s[0]
    fmla v3.4s, v27.4s, v28.s[0]
    fmla v4.4s, v24.4s, v28.s[1]
    fmla v5.4s, v25.4s, v28.s[1]
    fmla v6.4s, v26.4s, v28.s[1]
    fmla v7.4s, v27.4s, v28.s[1]
    fmla v16.4s, v24.4s, v28.s[2]
    fmla v17.4s, v25.4s, v28.s[2]
    fmla v18.4s, v26.4s, v28.s[2]
    fmla v19.4s, v27.4s, v28.s[2]
    fmla v20.4s, v24.4s, v28.s[3]
    fmla v21.4s, v25.4s, v28.s[3]
    fmla v22.4s, v26.4s, v28.s[3]
    fmla v23.4s, v27.4s, v28.s[3]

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

    fmla v0.4s, v24.4s, v28.s[0]
    fmla v1.4s, v25.4s, v28.s[0]
    fmla v2.4s, v26.4s, v28.s[0]
    fmla v3.4s, v27.4s, v28.s[0]
    fmla v4.4s, v24.4s, v28.s[1]
    fmla v5.4s, v25.4s, v28.s[1]
    fmla v6.4s, v26.4s, v28.s[1]
    fmla v7.4s, v27.4s, v28.s[1]
    fmla v16.4s, v24.4s, v28.s[2]
    fmla v17.4s, v25.4s, v28.s[2]
    fmla v18.4s, v26.4s, v28.s[2]
    fmla v19.4s, v27.4s, v28.s[2]
    fmla v20.4s, v24.4s, v28.s[3]
    fmla v21.4s, v25.4s, v28.s[3]
    fmla v22.4s, v26.4s, v28.s[3]
    fmla v23.4s, v27.4s, v28.s[3]

    ldp q24, q25, [x15, #64]
    ldp q26, q27, [x15, #96]
    ldr q28, [x16, #64]

    fmla v0.4s, v24.4s, v28.s[0]
    fmla v1.4s, v25.4s, v28.s[0]
    fmla v2.4s, v26.4s, v28.s[0]
    fmla v3.4s, v27.4s, v28.s[0]
    fmla v4.4s, v24.4s, v28.s[1]
    fmla v5.4s, v25.4s, v28.s[1]
    fmla v6.4s, v26.4s, v28.s[1]
    fmla v7.4s, v27.4s, v28.s[1]
    fmla v16.4s, v24.4s, v28.s[2]
    fmla v17.4s, v25.4s, v28.s[2]
    fmla v18.4s, v26.4s, v28.s[2]
    fmla v19.4s, v27.4s, v28.s[2]
    fmla v20.4s, v24.4s, v28.s[3]
    fmla v21.4s, v25.4s, v28.s[3]
    fmla v22.4s, v26.4s, v28.s[3]
    fmla v23.4s, v27.4s, v28.s[3]

    ldp q24, q25, [x15, #128]
    ldp q26, q27, [x15, #160]
    ldr q28, [x16, #128]

    fmla v0.4s, v24.4s, v28.s[0]
    fmla v1.4s, v25.4s, v28.s[0]
    fmla v2.4s, v26.4s, v28.s[0]
    fmla v3.4s, v27.4s, v28.s[0]
    fmla v4.4s, v24.4s, v28.s[1]
    fmla v5.4s, v25.4s, v28.s[1]
    fmla v6.4s, v26.4s, v28.s[1]
    fmla v7.4s, v27.4s, v28.s[1]
    fmla v16.4s, v24.4s, v28.s[2]
    fmla v17.4s, v25.4s, v28.s[2]
    fmla v18.4s, v26.4s, v28.s[2]
    fmla v19.4s, v27.4s, v28.s[2]
    fmla v20.4s, v24.4s, v28.s[3]
    fmla v21.4s, v25.4s, v28.s[3]
    fmla v22.4s, v26.4s, v28.s[3]
    fmla v23.4s, v27.4s, v28.s[3]

    ldp q24, q25, [x15, #192]
    ldp q26, q27, [x15, #224]
    ldr q28, [x16, #192]

    fmla v0.4s, v24.4s, v28.s[0]
    fmla v1.4s, v25.4s, v28.s[0]
    fmla v2.4s, v26.4s, v28.s[0]
    fmla v3.4s, v27.4s, v28.s[0]
    fmla v4.4s, v24.4s, v28.s[1]
    fmla v5.4s, v25.4s, v28.s[1]
    fmla v6.4s, v26.4s, v28.s[1]
    fmla v7.4s, v27.4s, v28.s[1]
    fmla v16.4s, v24.4s, v28.s[2]
    fmla v17.4s, v25.4s, v28.s[2]
    fmla v18.4s, v26.4s, v28.s[2]
    fmla v19.4s, v27.4s, v28.s[2]
    fmla v20.4s, v24.4s, v28.s[3]
    fmla v21.4s, v25.4s, v28.s[3]
    fmla v22.4s, v26.4s, v28.s[3]
    fmla v23.4s, v27.4s, v28.s[3]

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

    b L_syrk_post_diag_block

L_syrk_diag_block:
    // ------------------------------------------------------------------
    // Diagonal block fast path (bi == bj)
    // We already computed subtile 0 densely (columns 0-3).
    // For subtiles 1/2/3 we skip row chunks that are fully above diagonal:
    //   subtile 1: keep rows 4..15  (3 chunks)
    //   subtile 2: keep rows 8..15  (2 chunks)
    //   subtile 3: keep rows 12..15 (1 chunk)
    // ------------------------------------------------------------------

    // ------------------------------------------------------------------
    // Diagonal subtile 1 (columns 4-7), row chunks 1..3 only
    // ------------------------------------------------------------------
    ldr q4,  [x14, #272]
    ldr q5,  [x14, #336]
    ldr q6,  [x14, #400]
    ldr q7,  [x14, #464]
    ldr q16, [x14, #288]
    ldr q17, [x14, #352]
    ldr q18, [x14, #416]
    ldr q19, [x14, #480]
    ldr q20, [x14, #304]
    ldr q21, [x14, #368]
    ldr q22, [x14, #432]
    ldr q23, [x14, #496]

    mov x15, x10
    add x16, x11, #16
    add x17, x16, x23

    .p2align 4
L_syrk_diag_kloop_s1:
    ldr q25, [x15, #16]
    ldr q26, [x15, #32]
    ldr q27, [x15, #48]
    ldr q28, [x16]

    fmla v4.4s,  v25.4s, v28.s[0]
    fmla v5.4s,  v25.4s, v28.s[1]
    fmla v6.4s,  v25.4s, v28.s[2]
    fmla v7.4s,  v25.4s, v28.s[3]
    fmla v16.4s, v26.4s, v28.s[0]
    fmla v17.4s, v26.4s, v28.s[1]
    fmla v18.4s, v26.4s, v28.s[2]
    fmla v19.4s, v26.4s, v28.s[3]
    fmla v20.4s, v27.4s, v28.s[0]
    fmla v21.4s, v27.4s, v28.s[1]
    fmla v22.4s, v27.4s, v28.s[2]
    fmla v23.4s, v27.4s, v28.s[3]

    ldr q25, [x15, #80]
    ldr q26, [x15, #96]
    ldr q27, [x15, #112]
    ldr q28, [x16, #64]

    fmla v4.4s,  v25.4s, v28.s[0]
    fmla v5.4s,  v25.4s, v28.s[1]
    fmla v6.4s,  v25.4s, v28.s[2]
    fmla v7.4s,  v25.4s, v28.s[3]
    fmla v16.4s, v26.4s, v28.s[0]
    fmla v17.4s, v26.4s, v28.s[1]
    fmla v18.4s, v26.4s, v28.s[2]
    fmla v19.4s, v26.4s, v28.s[3]
    fmla v20.4s, v27.4s, v28.s[0]
    fmla v21.4s, v27.4s, v28.s[1]
    fmla v22.4s, v27.4s, v28.s[2]
    fmla v23.4s, v27.4s, v28.s[3]

    ldr q25, [x15, #144]
    ldr q26, [x15, #160]
    ldr q27, [x15, #176]
    ldr q28, [x16, #128]

    fmla v4.4s,  v25.4s, v28.s[0]
    fmla v5.4s,  v25.4s, v28.s[1]
    fmla v6.4s,  v25.4s, v28.s[2]
    fmla v7.4s,  v25.4s, v28.s[3]
    fmla v16.4s, v26.4s, v28.s[0]
    fmla v17.4s, v26.4s, v28.s[1]
    fmla v18.4s, v26.4s, v28.s[2]
    fmla v19.4s, v26.4s, v28.s[3]
    fmla v20.4s, v27.4s, v28.s[0]
    fmla v21.4s, v27.4s, v28.s[1]
    fmla v22.4s, v27.4s, v28.s[2]
    fmla v23.4s, v27.4s, v28.s[3]

    ldr q25, [x15, #208]
    ldr q26, [x15, #224]
    ldr q27, [x15, #240]
    ldr q28, [x16, #192]

    fmla v4.4s,  v25.4s, v28.s[0]
    fmla v5.4s,  v25.4s, v28.s[1]
    fmla v6.4s,  v25.4s, v28.s[2]
    fmla v7.4s,  v25.4s, v28.s[3]
    fmla v16.4s, v26.4s, v28.s[0]
    fmla v17.4s, v26.4s, v28.s[1]
    fmla v18.4s, v26.4s, v28.s[2]
    fmla v19.4s, v26.4s, v28.s[3]
    fmla v20.4s, v27.4s, v28.s[0]
    fmla v21.4s, v27.4s, v28.s[1]
    fmla v22.4s, v27.4s, v28.s[2]
    fmla v23.4s, v27.4s, v28.s[3]

    add x15, x15, #256
    add x16, x16, #256
    cmp x16, x17
    b.lo L_syrk_diag_kloop_s1

    str q4,  [x13, #272]
    str q5,  [x13, #336]
    str q6,  [x13, #400]
    str q7,  [x13, #464]
    str q16, [x13, #288]
    str q17, [x13, #352]
    str q18, [x13, #416]
    str q19, [x13, #480]
    str q20, [x13, #304]
    str q21, [x13, #368]
    str q22, [x13, #432]
    str q23, [x13, #496]

    // ------------------------------------------------------------------
    // Diagonal subtile 2 (columns 8-11), row chunks 2..3 only
    // ------------------------------------------------------------------
    ldr q16, [x14, #544]
    ldr q17, [x14, #608]
    ldr q18, [x14, #672]
    ldr q19, [x14, #736]
    ldr q20, [x14, #560]
    ldr q21, [x14, #624]
    ldr q22, [x14, #688]
    ldr q23, [x14, #752]

    mov x15, x10
    add x16, x11, #32
    add x17, x16, x23

    .p2align 4
L_syrk_diag_kloop_s2:
    ldr q26, [x15, #32]
    ldr q27, [x15, #48]
    ldr q28, [x16]

    fmla v16.4s, v26.4s, v28.s[0]
    fmla v17.4s, v26.4s, v28.s[1]
    fmla v18.4s, v26.4s, v28.s[2]
    fmla v19.4s, v26.4s, v28.s[3]
    fmla v20.4s, v27.4s, v28.s[0]
    fmla v21.4s, v27.4s, v28.s[1]
    fmla v22.4s, v27.4s, v28.s[2]
    fmla v23.4s, v27.4s, v28.s[3]

    ldr q26, [x15, #96]
    ldr q27, [x15, #112]
    ldr q28, [x16, #64]

    fmla v16.4s, v26.4s, v28.s[0]
    fmla v17.4s, v26.4s, v28.s[1]
    fmla v18.4s, v26.4s, v28.s[2]
    fmla v19.4s, v26.4s, v28.s[3]
    fmla v20.4s, v27.4s, v28.s[0]
    fmla v21.4s, v27.4s, v28.s[1]
    fmla v22.4s, v27.4s, v28.s[2]
    fmla v23.4s, v27.4s, v28.s[3]

    ldr q26, [x15, #160]
    ldr q27, [x15, #176]
    ldr q28, [x16, #128]

    fmla v16.4s, v26.4s, v28.s[0]
    fmla v17.4s, v26.4s, v28.s[1]
    fmla v18.4s, v26.4s, v28.s[2]
    fmla v19.4s, v26.4s, v28.s[3]
    fmla v20.4s, v27.4s, v28.s[0]
    fmla v21.4s, v27.4s, v28.s[1]
    fmla v22.4s, v27.4s, v28.s[2]
    fmla v23.4s, v27.4s, v28.s[3]

    ldr q26, [x15, #224]
    ldr q27, [x15, #240]
    ldr q28, [x16, #192]

    fmla v16.4s, v26.4s, v28.s[0]
    fmla v17.4s, v26.4s, v28.s[1]
    fmla v18.4s, v26.4s, v28.s[2]
    fmla v19.4s, v26.4s, v28.s[3]
    fmla v20.4s, v27.4s, v28.s[0]
    fmla v21.4s, v27.4s, v28.s[1]
    fmla v22.4s, v27.4s, v28.s[2]
    fmla v23.4s, v27.4s, v28.s[3]

    add x15, x15, #256
    add x16, x16, #256
    cmp x16, x17
    b.lo L_syrk_diag_kloop_s2

    str q16, [x13, #544]
    str q17, [x13, #608]
    str q18, [x13, #672]
    str q19, [x13, #736]
    str q20, [x13, #560]
    str q21, [x13, #624]
    str q22, [x13, #688]
    str q23, [x13, #752]

    // ------------------------------------------------------------------
    // Diagonal subtile 3 (columns 12-15), row chunk 3 only
    // ------------------------------------------------------------------
    ldr q20, [x14, #816]
    ldr q21, [x14, #880]
    ldr q22, [x14, #944]
    ldr q23, [x14, #1008]

    mov x15, x10
    add x16, x11, #48
    add x17, x16, x23

    .p2align 4
L_syrk_diag_kloop_s3:
    ldr q27, [x15, #48]
    ldr q28, [x16]

    fmla v20.4s, v27.4s, v28.s[0]
    fmla v21.4s, v27.4s, v28.s[1]
    fmla v22.4s, v27.4s, v28.s[2]
    fmla v23.4s, v27.4s, v28.s[3]

    ldr q27, [x15, #112]
    ldr q28, [x16, #64]

    fmla v20.4s, v27.4s, v28.s[0]
    fmla v21.4s, v27.4s, v28.s[1]
    fmla v22.4s, v27.4s, v28.s[2]
    fmla v23.4s, v27.4s, v28.s[3]

    ldr q27, [x15, #176]
    ldr q28, [x16, #128]

    fmla v20.4s, v27.4s, v28.s[0]
    fmla v21.4s, v27.4s, v28.s[1]
    fmla v22.4s, v27.4s, v28.s[2]
    fmla v23.4s, v27.4s, v28.s[3]

    ldr q27, [x15, #240]
    ldr q28, [x16, #192]

    fmla v20.4s, v27.4s, v28.s[0]
    fmla v21.4s, v27.4s, v28.s[1]
    fmla v22.4s, v27.4s, v28.s[2]
    fmla v23.4s, v27.4s, v28.s[3]

    add x15, x15, #256
    add x16, x16, #256
    cmp x16, x17
    b.lo L_syrk_diag_kloop_s3

    str q20, [x13, #816]
    str q21, [x13, #880]
    str q22, [x13, #944]
    str q23, [x13, #1008]

    // Mirror strictly upper 4x4 blocks via fixed 4x4 transposes.
    // This is faster than scalar row/col copying.

    // (row_blk=0,col_blk=1) <- transpose(row_blk=1,col_blk=0)
    ldr q0, [x13, #16]
    ldr q1, [x13, #80]
    ldr q2, [x13, #144]
    ldr q3, [x13, #208]
    trn1 v24.4s, v0.4s, v1.4s
    trn2 v25.4s, v0.4s, v1.4s
    trn1 v26.4s, v2.4s, v3.4s
    trn2 v27.4s, v2.4s, v3.4s
    trn1 v0.2d, v24.2d, v26.2d
    trn1 v1.2d, v25.2d, v27.2d
    trn2 v2.2d, v24.2d, v26.2d
    trn2 v3.2d, v25.2d, v27.2d
    str q0, [x13, #256]
    str q1, [x13, #320]
    str q2, [x13, #384]
    str q3, [x13, #448]

    // (row_blk=0,col_blk=2) <- transpose(row_blk=2,col_blk=0)
    ldr q0, [x13, #32]
    ldr q1, [x13, #96]
    ldr q2, [x13, #160]
    ldr q3, [x13, #224]
    trn1 v24.4s, v0.4s, v1.4s
    trn2 v25.4s, v0.4s, v1.4s
    trn1 v26.4s, v2.4s, v3.4s
    trn2 v27.4s, v2.4s, v3.4s
    trn1 v0.2d, v24.2d, v26.2d
    trn1 v1.2d, v25.2d, v27.2d
    trn2 v2.2d, v24.2d, v26.2d
    trn2 v3.2d, v25.2d, v27.2d
    str q0, [x13, #512]
    str q1, [x13, #576]
    str q2, [x13, #640]
    str q3, [x13, #704]

    // (row_blk=0,col_blk=3) <- transpose(row_blk=3,col_blk=0)
    ldr q0, [x13, #48]
    ldr q1, [x13, #112]
    ldr q2, [x13, #176]
    ldr q3, [x13, #240]
    trn1 v24.4s, v0.4s, v1.4s
    trn2 v25.4s, v0.4s, v1.4s
    trn1 v26.4s, v2.4s, v3.4s
    trn2 v27.4s, v2.4s, v3.4s
    trn1 v0.2d, v24.2d, v26.2d
    trn1 v1.2d, v25.2d, v27.2d
    trn2 v2.2d, v24.2d, v26.2d
    trn2 v3.2d, v25.2d, v27.2d
    str q0, [x13, #768]
    str q1, [x13, #832]
    str q2, [x13, #896]
    str q3, [x13, #960]

    // (row_blk=1,col_blk=2) <- transpose(row_blk=2,col_blk=1)
    ldr q0, [x13, #288]
    ldr q1, [x13, #352]
    ldr q2, [x13, #416]
    ldr q3, [x13, #480]
    trn1 v24.4s, v0.4s, v1.4s
    trn2 v25.4s, v0.4s, v1.4s
    trn1 v26.4s, v2.4s, v3.4s
    trn2 v27.4s, v2.4s, v3.4s
    trn1 v0.2d, v24.2d, v26.2d
    trn1 v1.2d, v25.2d, v27.2d
    trn2 v2.2d, v24.2d, v26.2d
    trn2 v3.2d, v25.2d, v27.2d
    str q0, [x13, #528]
    str q1, [x13, #592]
    str q2, [x13, #656]
    str q3, [x13, #720]

    // (row_blk=1,col_blk=3) <- transpose(row_blk=3,col_blk=1)
    ldr q0, [x13, #304]
    ldr q1, [x13, #368]
    ldr q2, [x13, #432]
    ldr q3, [x13, #496]
    trn1 v24.4s, v0.4s, v1.4s
    trn2 v25.4s, v0.4s, v1.4s
    trn1 v26.4s, v2.4s, v3.4s
    trn2 v27.4s, v2.4s, v3.4s
    trn1 v0.2d, v24.2d, v26.2d
    trn1 v1.2d, v25.2d, v27.2d
    trn2 v2.2d, v24.2d, v26.2d
    trn2 v3.2d, v25.2d, v27.2d
    str q0, [x13, #784]
    str q1, [x13, #848]
    str q2, [x13, #912]
    str q3, [x13, #976]

    // (row_blk=2,col_blk=3) <- transpose(row_blk=3,col_blk=2)
    ldr q0, [x13, #560]
    ldr q1, [x13, #624]
    ldr q2, [x13, #688]
    ldr q3, [x13, #752]
    trn1 v24.4s, v0.4s, v1.4s
    trn2 v25.4s, v0.4s, v1.4s
    trn1 v26.4s, v2.4s, v3.4s
    trn2 v27.4s, v2.4s, v3.4s
    trn1 v0.2d, v24.2d, v26.2d
    trn1 v1.2d, v25.2d, v27.2d
    trn2 v2.2d, v24.2d, v26.2d
    trn2 v3.2d, v25.2d, v27.2d
    str q0, [x13, #800]
    str q1, [x13, #864]
    str q2, [x13, #928]
    str q3, [x13, #992]

    b L_syrk_next_bj

L_syrk_post_diag_block:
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
L_s_syrk_public_ret:
    ret

// ============================================================================
// fp64 TH=8 SYRK/SYNRK kernels
// ============================================================================
    .globl _d_synrk_nt_8x4_th8
    .globl _d_syrk_nt_8x4_th8
    .p2align 2

// --------------------------------------------------------------------------
// _d_syrk_subtile_add_8x4_th8
// Computes one 8x4 subtile:
//   dst_sub = B_sub + Ai * Aj_sub'
// Entry:
//   x13 = dst subtile pointer
//   x14 = B subtile pointer
//   x15 = Ai pointer
//   x16 = Aj pointer (with subtile offset)
//   x17 = k (number of columns)
// --------------------------------------------------------------------------
    .p2align 2
_d_syrk_subtile_add_8x4_th8:
    ldp q0, q1, [x14]
    ldp q2, q3, [x14, #32]
    ldp q4, q5, [x14, #64]
    ldp q6, q7, [x14, #96]
    ldp q16, q17, [x14, #128]
    ldp q18, q19, [x14, #160]
    ldp q20, q21, [x14, #192]
    ldp q22, q23, [x14, #224]

    cbz x17, L_dsyrk_sub_add_store

L_dsyrk_sub_add_kloop:
    ldp q24, q25, [x15]
    ldp q26, q27, [x15, #32]
    ldp q28, q29, [x16]

    fmla v0.2d, v24.2d, v28.d[0]
    fmla v1.2d, v25.2d, v28.d[0]
    fmla v2.2d, v26.2d, v28.d[0]
    fmla v3.2d, v27.2d, v28.d[0]

    fmla v4.2d, v24.2d, v28.d[1]
    fmla v5.2d, v25.2d, v28.d[1]
    fmla v6.2d, v26.2d, v28.d[1]
    fmla v7.2d, v27.2d, v28.d[1]

    fmla v16.2d, v24.2d, v29.d[0]
    fmla v17.2d, v25.2d, v29.d[0]
    fmla v18.2d, v26.2d, v29.d[0]
    fmla v19.2d, v27.2d, v29.d[0]

    fmla v20.2d, v24.2d, v29.d[1]
    fmla v21.2d, v25.2d, v29.d[1]
    fmla v22.2d, v26.2d, v29.d[1]
    fmla v23.2d, v27.2d, v29.d[1]

    add x15, x15, #64
    add x16, x16, #64
    subs x17, x17, #1
    b.ne L_dsyrk_sub_add_kloop

L_dsyrk_sub_add_store:
    stp q0, q1, [x13]
    stp q2, q3, [x13, #32]
    stp q4, q5, [x13, #64]
    stp q6, q7, [x13, #96]
    stp q16, q17, [x13, #128]
    stp q18, q19, [x13, #160]
    stp q20, q21, [x13, #192]
    stp q22, q23, [x13, #224]
    ret


// --------------------------------------------------------------------------
// _d_syrk_subtile_sub_8x4_th8
// Computes one 8x4 subtile:
//   dst_sub = B_sub - Ai * Aj_sub'
// Entry is the same as _d_syrk_subtile_add_8x4_th8.
// --------------------------------------------------------------------------
    .p2align 2
_d_syrk_subtile_sub_8x4_th8:
    ldp q0, q1, [x14]
    ldp q2, q3, [x14, #32]
    ldp q4, q5, [x14, #64]
    ldp q6, q7, [x14, #96]
    ldp q16, q17, [x14, #128]
    ldp q18, q19, [x14, #160]
    ldp q20, q21, [x14, #192]
    ldp q22, q23, [x14, #224]

    cbz x17, L_dsyrk_sub_sub_store

L_dsyrk_sub_sub_kloop:
    ldp q24, q25, [x15]
    ldp q26, q27, [x15, #32]
    ldp q28, q29, [x16]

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

    add x15, x15, #64
    add x16, x16, #64
    subs x17, x17, #1
    b.ne L_dsyrk_sub_sub_kloop

L_dsyrk_sub_sub_store:
    stp q0, q1, [x13]
    stp q2, q3, [x13, #32]
    stp q4, q5, [x13, #64]
    stp q6, q7, [x13, #96]
    stp q16, q17, [x13, #128]
    stp q18, q19, [x13, #160]
    stp q20, q21, [x13, #192]
    stp q22, q23, [x13, #224]
    ret


// --------------------------------------------------------------------------
// _d_syrk_nt_8x4_th8
// dst = B + A*A' for TH=8 tiled fp64 matrices.
// x0=dst, x1=B, x2=A, x3=n, x4=k
// --------------------------------------------------------------------------
    .p2align 2
_d_syrk_nt_8x4_th8:
    cbz x3, L_d_syrk_public_ret
    tst x3, #7
    b.ne L_d_syrk_generic

    stp x19, x20, [sp, #-96]!
    stp x21, x22, [sp, #16]
    stp x23, x24, [sp, #32]
    stp x25, x26, [sp, #48]
    stp x27, x28, [sp, #64]
    stp x29, x30, [sp, #80]

    mov x19, x0                // dst_base
    mov x20, x1                // B_base
    mov x21, x2                // A_base
    lsl x22, x3, #6            // tile_stride_C = n * 64
    lsl x23, x4, #6            // k_bytes = k * 64
    lsr x24, x3, #3            // n_bar = n / 8
    mov x28, x4                // k count

    mov x25, xzr               // bi = 0

L_dsyrk_bi_loop:
    cmp x25, x24
    b.ge L_dsyrk_done

    mov x26, xzr               // bj = 0

L_dsyrk_bj_loop:
    cmp x26, x25
    b.gt L_dsyrk_next_bi       // lower triangle only

    // Ai base
    mul x10, x25, x23
    add x10, x10, x21

    // Aj base
    mul x11, x26, x23
    add x11, x11, x21

    // block offset = bi*tile_stride + bj*512
    mul x12, x25, x22
    add x12, x12, x26, lsl #9

    // block pointers
    add x13, x19, x12          // dst block
    add x14, x20, x12          // B block

    // subtile 0 (cols 0..3)
    mov x15, x10
    mov x16, x11
    mov x17, x28
    bl _d_syrk_subtile_add_8x4_th8

    // subtile 1 (cols 4..7)
    add x13, x13, #256
    add x14, x14, #256
    mov x15, x10
    add x16, x11, #32
    mov x17, x28
    bl _d_syrk_subtile_add_8x4_th8

    // restore dst block base
    sub x13, x13, #256

    cmp x25, x26
    b.ne L_dsyrk_offdiag_transpose

    // Diagonal block: enforce symmetry by copying strict lower -> strict upper.
    mov x15, #1                // i = 1
L_dsyrk_diag_i:
    cmp x15, #8
    b.ge L_dsyrk_next_bj

    add x17, x13, x15, lsl #6  // src col i base
    mov x16, xzr               // j = 0

L_dsyrk_diag_j:
    cmp x16, x15
    b.ge L_dsyrk_diag_i_next

    add x0, x13, x16, lsl #6   // src col j base
    ldr d0, [x0, x15, lsl #3]  // src(i,j), strict lower
    str d0, [x17, x16, lsl #3] // dst(j,i), strict upper

    add x16, x16, #1
    b L_dsyrk_diag_j

L_dsyrk_diag_i_next:
    add x15, x15, #1
    b L_dsyrk_diag_i

L_dsyrk_offdiag_transpose:
    // Mirror block dst(bj,bi) = transpose(dst(bi,bj))
    mul x15, x26, x22
    add x15, x15, x25, lsl #9
    add x15, x15, x19

    mov x16, xzr               // i = 0

L_dsyrk_tr_i:
    cmp x16, #8
    b.ge L_dsyrk_next_bj

    add x17, x13, x16, lsl #6  // src column i
    add x9,  x15, x16, lsl #3  // dst row offset i

    ldr d0, [x17]
    str d0, [x9]
    ldr d0, [x17, #8]
    str d0, [x9, #64]
    ldr d0, [x17, #16]
    str d0, [x9, #128]
    ldr d0, [x17, #24]
    str d0, [x9, #192]
    ldr d0, [x17, #32]
    str d0, [x9, #256]
    ldr d0, [x17, #40]
    str d0, [x9, #320]
    ldr d0, [x17, #48]
    str d0, [x9, #384]
    ldr d0, [x17, #56]
    str d0, [x9, #448]

    add x16, x16, #1
    b L_dsyrk_tr_i

L_dsyrk_next_bj:
    add x26, x26, #1
    b L_dsyrk_bj_loop

L_dsyrk_next_bi:
    add x25, x25, #1
    b L_dsyrk_bi_loop

L_dsyrk_done:
    ldp x29, x30, [sp, #80]
    ldp x27, x28, [sp, #64]
    ldp x25, x26, [sp, #48]
    ldp x23, x24, [sp, #32]
    ldp x21, x22, [sp, #16]
    ldp x19, x20, [sp], #96
L_d_syrk_public_ret:
    ret


// --------------------------------------------------------------------------
// _d_synrk_nt_8x4_th8
// dst = B - A*A' for TH=8 tiled fp64 matrices.
// x0=dst, x1=B, x2=A, x3=n, x4=k
// --------------------------------------------------------------------------
    .p2align 2
_d_synrk_nt_8x4_th8:
    cbz x3, L_d_synrk_public_ret
    tst x3, #7
    b.ne L_d_synrk_generic

    stp x19, x20, [sp, #-96]!
    stp x21, x22, [sp, #16]
    stp x23, x24, [sp, #32]
    stp x25, x26, [sp, #48]
    stp x27, x28, [sp, #64]
    stp x29, x30, [sp, #80]

    mov x19, x0                // dst_base
    mov x20, x1                // B_base
    mov x21, x2                // A_base
    lsl x22, x3, #6            // tile_stride_C = n * 64
    lsl x23, x4, #6            // k_bytes = k * 64
    lsr x24, x3, #3            // n_bar = n / 8
    mov x28, x4                // k count

    mov x25, xzr               // bi = 0

L_dsynrk_bi_loop:
    cmp x25, x24
    b.ge L_dsynrk_done

    mov x26, xzr               // bj = 0

L_dsynrk_bj_loop:
    cmp x26, x25
    b.gt L_dsynrk_next_bi      // lower triangle only

    // Ai base
    mul x10, x25, x23
    add x10, x10, x21

    // Aj base
    mul x11, x26, x23
    add x11, x11, x21

    // block offset = bi*tile_stride + bj*512
    mul x12, x25, x22
    add x12, x12, x26, lsl #9

    // block pointers
    add x13, x19, x12          // dst block
    add x14, x20, x12          // B block

    // subtile 0 (cols 0..3)
    mov x15, x10
    mov x16, x11
    mov x17, x28
    bl _d_syrk_subtile_sub_8x4_th8

    // subtile 1 (cols 4..7)
    add x13, x13, #256
    add x14, x14, #256
    mov x15, x10
    add x16, x11, #32
    mov x17, x28
    bl _d_syrk_subtile_sub_8x4_th8

    // restore dst block base
    sub x13, x13, #256

    cmp x25, x26
    b.ne L_dsynrk_offdiag_transpose

    // Diagonal block: enforce symmetry by copying strict lower -> strict upper.
    mov x15, #1                // i = 1
L_dsynrk_diag_i:
    cmp x15, #8
    b.ge L_dsynrk_next_bj

    add x17, x13, x15, lsl #6  // src col i base
    mov x16, xzr               // j = 0

L_dsynrk_diag_j:
    cmp x16, x15
    b.ge L_dsynrk_diag_i_next

    add x0, x13, x16, lsl #6   // src col j base
    ldr d0, [x0, x15, lsl #3]  // src(i,j), strict lower
    str d0, [x17, x16, lsl #3] // dst(j,i), strict upper

    add x16, x16, #1
    b L_dsynrk_diag_j

L_dsynrk_diag_i_next:
    add x15, x15, #1
    b L_dsynrk_diag_i

L_dsynrk_offdiag_transpose:
    // Mirror block dst(bj,bi) = transpose(dst(bi,bj))
    mul x15, x26, x22
    add x15, x15, x25, lsl #9
    add x15, x15, x19

    mov x16, xzr               // i = 0

L_dsynrk_tr_i:
    cmp x16, #8
    b.ge L_dsynrk_next_bj

    add x17, x13, x16, lsl #6  // src column i
    add x9,  x15, x16, lsl #3  // dst row offset i

    ldr d0, [x17]
    str d0, [x9]
    ldr d0, [x17, #8]
    str d0, [x9, #64]
    ldr d0, [x17, #16]
    str d0, [x9, #128]
    ldr d0, [x17, #24]
    str d0, [x9, #192]
    ldr d0, [x17, #32]
    str d0, [x9, #256]
    ldr d0, [x17, #40]
    str d0, [x9, #320]
    ldr d0, [x17, #48]
    str d0, [x9, #384]
    ldr d0, [x17, #56]
    str d0, [x9, #448]

    add x16, x16, #1
    b L_dsynrk_tr_i

L_dsynrk_next_bj:
    add x26, x26, #1
    b L_dsynrk_bj_loop

L_dsynrk_next_bi:
    add x25, x25, #1
    b L_dsynrk_bi_loop

L_dsynrk_done:
    ldp x29, x30, [sp, #80]
    ldp x27, x28, [sp, #64]
    ldp x25, x26, [sp, #48]
    ldp x23, x24, [sp, #32]
    ldp x21, x22, [sp, #16]
    ldp x19, x20, [sp], #96
L_d_synrk_public_ret:
    ret


// ============================================================================
// Generic edge helpers for arbitrary n and k.
// These paths are reached only when the original alignment assumptions do not
// hold. They still operate on full physical row tiles, but they only iterate
// over valid logical columns so they never store past the unpadded column count.
// ============================================================================

// x0=dst_sub, x1=B_sub, x2=Ai, x3=Aj_col, x4=k
    .p2align 2
L_s_syrk_edge4_add:
    ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    ldp q4, q5, [x1, #64]
    ldp q6, q7, [x1, #96]
    ldp q16, q17, [x1, #128]
    ldp q18, q19, [x1, #160]
    ldp q20, q21, [x1, #192]
    ldp q22, q23, [x1, #224]
    cbz x4, L_s_syrk_edge4_add_store
    mov x5, x2
    mov x6, x3
    mov x7, x4
L_s_syrk_edge4_add_k:
    ldp q24, q25, [x5]
    ldp q26, q27, [x5, #32]
    ldr q28, [x6]
    fmla v0.4s, v24.4s, v28.s[0]
    fmla v1.4s, v25.4s, v28.s[0]
    fmla v2.4s, v26.4s, v28.s[0]
    fmla v3.4s, v27.4s, v28.s[0]
    fmla v4.4s, v24.4s, v28.s[1]
    fmla v5.4s, v25.4s, v28.s[1]
    fmla v6.4s, v26.4s, v28.s[1]
    fmla v7.4s, v27.4s, v28.s[1]
    fmla v16.4s, v24.4s, v28.s[2]
    fmla v17.4s, v25.4s, v28.s[2]
    fmla v18.4s, v26.4s, v28.s[2]
    fmla v19.4s, v27.4s, v28.s[2]
    fmla v20.4s, v24.4s, v28.s[3]
    fmla v21.4s, v25.4s, v28.s[3]
    fmla v22.4s, v26.4s, v28.s[3]
    fmla v23.4s, v27.4s, v28.s[3]
    add x5, x5, #64
    add x6, x6, #64
    subs x7, x7, #1
    b.ne L_s_syrk_edge4_add_k
L_s_syrk_edge4_add_store:
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    stp q4, q5, [x0, #64]
    stp q6, q7, [x0, #96]
    stp q16, q17, [x0, #128]
    stp q18, q19, [x0, #160]
    stp q20, q21, [x0, #192]
    stp q22, q23, [x0, #224]
    ret

    .p2align 2
L_s_syrk_edge4_sub:
    ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    ldp q4, q5, [x1, #64]
    ldp q6, q7, [x1, #96]
    ldp q16, q17, [x1, #128]
    ldp q18, q19, [x1, #160]
    ldp q20, q21, [x1, #192]
    ldp q22, q23, [x1, #224]
    cbz x4, L_s_syrk_edge4_sub_store
    mov x5, x2
    mov x6, x3
    mov x7, x4
L_s_syrk_edge4_sub_k:
    ldp q24, q25, [x5]
    ldp q26, q27, [x5, #32]
    ldr q28, [x6]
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
    add x5, x5, #64
    add x6, x6, #64
    subs x7, x7, #1
    b.ne L_s_syrk_edge4_sub_k
L_s_syrk_edge4_sub_store:
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    stp q4, q5, [x0, #64]
    stp q6, q7, [x0, #96]
    stp q16, q17, [x0, #128]
    stp q18, q19, [x0, #160]
    stp q20, q21, [x0, #192]
    stp q22, q23, [x0, #224]
    ret

    .p2align 2
L_s_syrk_edge1_add:
    ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    cbz x4, L_s_syrk_edge1_add_store
    mov x5, x2
    mov x6, x3
    mov x7, x4
L_s_syrk_edge1_add_k:
    ldp q24, q25, [x5]
    ldp q26, q27, [x5, #32]
    ldr s28, [x6]
    fmla v0.4s, v24.4s, v28.s[0]
    fmla v1.4s, v25.4s, v28.s[0]
    fmla v2.4s, v26.4s, v28.s[0]
    fmla v3.4s, v27.4s, v28.s[0]
    add x5, x5, #64
    add x6, x6, #64
    subs x7, x7, #1
    b.ne L_s_syrk_edge1_add_k
L_s_syrk_edge1_add_store:
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    ret

    .p2align 2
L_s_syrk_edge1_sub:
    ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    cbz x4, L_s_syrk_edge1_sub_store
    mov x5, x2
    mov x6, x3
    mov x7, x4
L_s_syrk_edge1_sub_k:
    ldp q24, q25, [x5]
    ldp q26, q27, [x5, #32]
    ldr s28, [x6]
    fmls v0.4s, v24.4s, v28.s[0]
    fmls v1.4s, v25.4s, v28.s[0]
    fmls v2.4s, v26.4s, v28.s[0]
    fmls v3.4s, v27.4s, v28.s[0]
    add x5, x5, #64
    add x6, x6, #64
    subs x7, x7, #1
    b.ne L_s_syrk_edge1_sub_k
L_s_syrk_edge1_sub_store:
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    ret

// 4-row fp32 edge helpers.  These are used by the arbitrary-size driver for
// diagonal tiles and partial row tiles so padded rows do not dominate runtime.
// x0=dst_sub(row chunk), x1=B_sub(row chunk), x2=Ai(row chunk), x3=Aj_col, x4=k
    .p2align 2
L_s_syrk_edge4_r4_add:
    ldr q0, [x1]
    ldr q1, [x1, #64]
    ldr q2, [x1, #128]
    ldr q3, [x1, #192]
    cbz x4, L_s_syrk_edge4_r4_add_store
    mov x5, x2
    mov x6, x3
    mov x7, x4
L_s_syrk_edge4_r4_add_k:
    ldr q24, [x5]
    ldr q28, [x6]
    fmla v0.4s, v24.4s, v28.s[0]
    fmla v1.4s, v24.4s, v28.s[1]
    fmla v2.4s, v24.4s, v28.s[2]
    fmla v3.4s, v24.4s, v28.s[3]
    add x5, x5, #64
    add x6, x6, #64
    subs x7, x7, #1
    b.ne L_s_syrk_edge4_r4_add_k
L_s_syrk_edge4_r4_add_store:
    str q0, [x0]
    str q1, [x0, #64]
    str q2, [x0, #128]
    str q3, [x0, #192]
    ret

    .p2align 2
L_s_syrk_edge4_r4_sub:
    ldr q0, [x1]
    ldr q1, [x1, #64]
    ldr q2, [x1, #128]
    ldr q3, [x1, #192]
    cbz x4, L_s_syrk_edge4_r4_sub_store
    mov x5, x2
    mov x6, x3
    mov x7, x4
L_s_syrk_edge4_r4_sub_k:
    ldr q24, [x5]
    ldr q28, [x6]
    fmls v0.4s, v24.4s, v28.s[0]
    fmls v1.4s, v24.4s, v28.s[1]
    fmls v2.4s, v24.4s, v28.s[2]
    fmls v3.4s, v24.4s, v28.s[3]
    add x5, x5, #64
    add x6, x6, #64
    subs x7, x7, #1
    b.ne L_s_syrk_edge4_r4_sub_k
L_s_syrk_edge4_r4_sub_store:
    str q0, [x0]
    str q1, [x0, #64]
    str q2, [x0, #128]
    str q3, [x0, #192]
    ret

    .p2align 2
L_s_syrk_edge1_r4_add:
    ldr q0, [x1]
    cbz x4, L_s_syrk_edge1_r4_add_store
    mov x5, x2
    mov x6, x3
    mov x7, x4
L_s_syrk_edge1_r4_add_k:
    ldr q24, [x5]
    ldr s28, [x6]
    fmla v0.4s, v24.4s, v28.s[0]
    add x5, x5, #64
    add x6, x6, #64
    subs x7, x7, #1
    b.ne L_s_syrk_edge1_r4_add_k
L_s_syrk_edge1_r4_add_store:
    str q0, [x0]
    ret

    .p2align 2
L_s_syrk_edge1_r4_sub:
    ldr q0, [x1]
    cbz x4, L_s_syrk_edge1_r4_sub_store
    mov x5, x2
    mov x6, x3
    mov x7, x4
L_s_syrk_edge1_r4_sub_k:
    ldr q24, [x5]
    ldr s28, [x6]
    fmls v0.4s, v24.4s, v28.s[0]
    add x5, x5, #64
    add x6, x6, #64
    subs x7, x7, #1
    b.ne L_s_syrk_edge1_r4_sub_k
L_s_syrk_edge1_r4_sub_store:
    str q0, [x0]
    ret

    .p2align 2
L_s_syrk_edge4_r8_add:
    ldp q0, q1, [x1]
    ldp q2, q3, [x1, #64]
    ldp q4, q5, [x1, #128]
    ldp q6, q7, [x1, #192]
    cbz x4, L_s_syrk_edge4_r8_add_store
    mov x5, x2
    mov x6, x3
    mov x7, x4
L_s_syrk_edge4_r8_add_k:
    ldp q24, q25, [x5]
    ldr q28, [x6]
    fmla v0.4s, v24.4s, v28.s[0]
    fmla v1.4s, v25.4s, v28.s[0]
    fmla v2.4s, v24.4s, v28.s[1]
    fmla v3.4s, v25.4s, v28.s[1]
    fmla v4.4s, v24.4s, v28.s[2]
    fmla v5.4s, v25.4s, v28.s[2]
    fmla v6.4s, v24.4s, v28.s[3]
    fmla v7.4s, v25.4s, v28.s[3]
    add x5, x5, #64
    add x6, x6, #64
    subs x7, x7, #1
    b.ne L_s_syrk_edge4_r8_add_k
L_s_syrk_edge4_r8_add_store:
    stp q0, q1, [x0]
    stp q2, q3, [x0, #64]
    stp q4, q5, [x0, #128]
    stp q6, q7, [x0, #192]
    ret

    .p2align 2
L_s_syrk_edge4_r8_sub:
    ldp q0, q1, [x1]
    ldp q2, q3, [x1, #64]
    ldp q4, q5, [x1, #128]
    ldp q6, q7, [x1, #192]
    cbz x4, L_s_syrk_edge4_r8_sub_store
    mov x5, x2
    mov x6, x3
    mov x7, x4
L_s_syrk_edge4_r8_sub_k:
    ldp q24, q25, [x5]
    ldr q28, [x6]
    fmls v0.4s, v24.4s, v28.s[0]
    fmls v1.4s, v25.4s, v28.s[0]
    fmls v2.4s, v24.4s, v28.s[1]
    fmls v3.4s, v25.4s, v28.s[1]
    fmls v4.4s, v24.4s, v28.s[2]
    fmls v5.4s, v25.4s, v28.s[2]
    fmls v6.4s, v24.4s, v28.s[3]
    fmls v7.4s, v25.4s, v28.s[3]
    add x5, x5, #64
    add x6, x6, #64
    subs x7, x7, #1
    b.ne L_s_syrk_edge4_r8_sub_k
L_s_syrk_edge4_r8_sub_store:
    stp q0, q1, [x0]
    stp q2, q3, [x0, #64]
    stp q4, q5, [x0, #128]
    stp q6, q7, [x0, #192]
    ret

    .p2align 2
L_s_syrk_edge1_r8_add:
    ldp q0, q1, [x1]
    cbz x4, L_s_syrk_edge1_r8_add_store
    mov x5, x2
    mov x6, x3
    mov x7, x4
L_s_syrk_edge1_r8_add_k:
    ldp q24, q25, [x5]
    ldr s28, [x6]
    fmla v0.4s, v24.4s, v28.s[0]
    fmla v1.4s, v25.4s, v28.s[0]
    add x5, x5, #64
    add x6, x6, #64
    subs x7, x7, #1
    b.ne L_s_syrk_edge1_r8_add_k
L_s_syrk_edge1_r8_add_store:
    stp q0, q1, [x0]
    ret

    .p2align 2
L_s_syrk_edge1_r8_sub:
    ldp q0, q1, [x1]
    cbz x4, L_s_syrk_edge1_r8_sub_store
    mov x5, x2
    mov x6, x3
    mov x7, x4
L_s_syrk_edge1_r8_sub_k:
    ldp q24, q25, [x5]
    ldr s28, [x6]
    fmls v0.4s, v24.4s, v28.s[0]
    fmls v1.4s, v25.4s, v28.s[0]
    add x5, x5, #64
    add x6, x6, #64
    subs x7, x7, #1
    b.ne L_s_syrk_edge1_r8_sub_k
L_s_syrk_edge1_r8_sub_store:
    stp q0, q1, [x0]
    ret

    .p2align 2
L_s_syrk_edge4_r12_add:
    ldp q0, q1, [x1]
    ldr q2, [x1, #32]
    ldp q3, q4, [x1, #64]
    ldr q5, [x1, #96]
    ldp q6, q7, [x1, #128]
    ldr q16, [x1, #160]
    ldp q17, q18, [x1, #192]
    ldr q19, [x1, #224]
    cbz x4, L_s_syrk_edge4_r12_add_store
    mov x5, x2
    mov x6, x3
    mov x7, x4
L_s_syrk_edge4_r12_add_k:
    ldp q24, q25, [x5]
    ldr q26, [x5, #32]
    ldr q28, [x6]
    fmla v0.4s, v24.4s, v28.s[0]
    fmla v1.4s, v25.4s, v28.s[0]
    fmla v2.4s, v26.4s, v28.s[0]
    fmla v3.4s, v24.4s, v28.s[1]
    fmla v4.4s, v25.4s, v28.s[1]
    fmla v5.4s, v26.4s, v28.s[1]
    fmla v6.4s, v24.4s, v28.s[2]
    fmla v7.4s, v25.4s, v28.s[2]
    fmla v16.4s, v26.4s, v28.s[2]
    fmla v17.4s, v24.4s, v28.s[3]
    fmla v18.4s, v25.4s, v28.s[3]
    fmla v19.4s, v26.4s, v28.s[3]
    add x5, x5, #64
    add x6, x6, #64
    subs x7, x7, #1
    b.ne L_s_syrk_edge4_r12_add_k
L_s_syrk_edge4_r12_add_store:
    stp q0, q1, [x0]
    str q2, [x0, #32]
    stp q3, q4, [x0, #64]
    str q5, [x0, #96]
    stp q6, q7, [x0, #128]
    str q16, [x0, #160]
    stp q17, q18, [x0, #192]
    str q19, [x0, #224]
    ret

    .p2align 2
L_s_syrk_edge4_r12_sub:
    ldp q0, q1, [x1]
    ldr q2, [x1, #32]
    ldp q3, q4, [x1, #64]
    ldr q5, [x1, #96]
    ldp q6, q7, [x1, #128]
    ldr q16, [x1, #160]
    ldp q17, q18, [x1, #192]
    ldr q19, [x1, #224]
    cbz x4, L_s_syrk_edge4_r12_sub_store
    mov x5, x2
    mov x6, x3
    mov x7, x4
L_s_syrk_edge4_r12_sub_k:
    ldp q24, q25, [x5]
    ldr q26, [x5, #32]
    ldr q28, [x6]
    fmls v0.4s, v24.4s, v28.s[0]
    fmls v1.4s, v25.4s, v28.s[0]
    fmls v2.4s, v26.4s, v28.s[0]
    fmls v3.4s, v24.4s, v28.s[1]
    fmls v4.4s, v25.4s, v28.s[1]
    fmls v5.4s, v26.4s, v28.s[1]
    fmls v6.4s, v24.4s, v28.s[2]
    fmls v7.4s, v25.4s, v28.s[2]
    fmls v16.4s, v26.4s, v28.s[2]
    fmls v17.4s, v24.4s, v28.s[3]
    fmls v18.4s, v25.4s, v28.s[3]
    fmls v19.4s, v26.4s, v28.s[3]
    add x5, x5, #64
    add x6, x6, #64
    subs x7, x7, #1
    b.ne L_s_syrk_edge4_r12_sub_k
L_s_syrk_edge4_r12_sub_store:
    stp q0, q1, [x0]
    str q2, [x0, #32]
    stp q3, q4, [x0, #64]
    str q5, [x0, #96]
    stp q6, q7, [x0, #128]
    str q16, [x0, #160]
    stp q17, q18, [x0, #192]
    str q19, [x0, #224]
    ret

    .p2align 2
L_s_syrk_edge1_r12_add:
    ldp q0, q1, [x1]
    ldr q2, [x1, #32]
    cbz x4, L_s_syrk_edge1_r12_add_store
    mov x5, x2
    mov x6, x3
    mov x7, x4
L_s_syrk_edge1_r12_add_k:
    ldp q24, q25, [x5]
    ldr q26, [x5, #32]
    ldr s28, [x6]
    fmla v0.4s, v24.4s, v28.s[0]
    fmla v1.4s, v25.4s, v28.s[0]
    fmla v2.4s, v26.4s, v28.s[0]
    add x5, x5, #64
    add x6, x6, #64
    subs x7, x7, #1
    b.ne L_s_syrk_edge1_r12_add_k
L_s_syrk_edge1_r12_add_store:
    stp q0, q1, [x0]
    str q2, [x0, #32]
    ret

    .p2align 2
L_s_syrk_edge1_r12_sub:
    ldp q0, q1, [x1]
    ldr q2, [x1, #32]
    cbz x4, L_s_syrk_edge1_r12_sub_store
    mov x5, x2
    mov x6, x3
    mov x7, x4
L_s_syrk_edge1_r12_sub_k:
    ldp q24, q25, [x5]
    ldr q26, [x5, #32]
    ldr s28, [x6]
    fmls v0.4s, v24.4s, v28.s[0]
    fmls v1.4s, v25.4s, v28.s[0]
    fmls v2.4s, v26.4s, v28.s[0]
    add x5, x5, #64
    add x6, x6, #64
    subs x7, x7, #1
    b.ne L_s_syrk_edge1_r12_sub_k
L_s_syrk_edge1_r12_sub_store:
    stp q0, q1, [x0]
    str q2, [x0, #32]
    ret

// Shared TH=16 generic driver.
// x0=dst, x1=B, x2=A, x3=n, x4=k, x5=0 for add, nonzero for subtract.
    .p2align 2
L_s_syrk_generic_driver:
    stp x19, x20, [sp, #-128]!
    stp x21, x22, [sp, #16]
    stp x23, x24, [sp, #32]
    stp x25, x26, [sp, #48]
    stp x27, x28, [sp, #64]
    stp x29, x30, [sp, #80]
    str x5, [sp, #96]

    mov x19, x0                    // dst_base
    mov x20, x1                    // B_base
    mov x21, x2                    // A_base
    mov x22, x3                    // n
    mov x23, x4                    // k
    add x24, x3, #15
    lsr x24, x24, #4               // ceil(n / 16)
    lsl x25, x3, #6                // C row-tile stride in bytes
    lsl x26, x4, #6                // A row-tile stride in bytes

    mov x27, xzr                   // bi
L_s_generic_bi:
    cmp x27, x24
    b.ge L_s_generic_done

    mov x28, xzr                   // bj
L_s_generic_bj:
    cmp x28, x27
    b.gt L_s_generic_next_bi

    mov x29, xzr                   // column inside bj tile
    cmp x27, x28
    b.eq L_s_generic_diag_col

L_s_generic_col:
    bl L_s_generic_cols_remaining
    cbz x8, L_s_generic_after_block
    cmp x8, #4
    b.lo L_s_generic_one_col

    bl L_s_generic_row_count
    cmp x8, #16
    b.lo L_s_generic_partial_col4

    bl L_s_generic_make_args
    ldr x5, [sp, #96]
    cbnz x5, L_s_generic_call_sub4
    bl L_s_syrk_edge4_add
    b L_s_generic_after_col4
L_s_generic_call_sub4:
    bl L_s_syrk_edge4_sub
L_s_generic_after_col4:
    add x29, x29, #4
    b L_s_generic_col

L_s_generic_partial_col4:
    str xzr, [sp, #104]             // row chunk start
L_s_generic_partial_col4_row:
    ldr x11, [sp, #104]
    bl L_s_generic_row_count
    cmp x11, x8
    b.hs L_s_generic_after_col4
    sub x12, x8, x11
    bl L_s_generic_make_args_row
    ldr x5, [sp, #96]
    cmp x12, #12
    b.hi L_s_generic_partial_col4_full
    cmp x12, #8
    b.hi L_s_generic_partial_col4_r12
    cmp x12, #4
    b.hi L_s_generic_partial_col4_r8
    cbnz x5, L_s_generic_partial_call_sub4_r4
    bl L_s_syrk_edge4_r4_add
    mov x12, #4
    b L_s_generic_partial_after_row4
L_s_generic_partial_call_sub4_r4:
    bl L_s_syrk_edge4_r4_sub
    mov x12, #4
    b L_s_generic_partial_after_row4
L_s_generic_partial_col4_r8:
    cbnz x5, L_s_generic_partial_call_sub4_r8
    bl L_s_syrk_edge4_r8_add
    mov x12, #8
    b L_s_generic_partial_after_row4
L_s_generic_partial_call_sub4_r8:
    bl L_s_syrk_edge4_r8_sub
    mov x12, #8
    b L_s_generic_partial_after_row4
L_s_generic_partial_col4_r12:
    cbnz x5, L_s_generic_partial_call_sub4_r12
    bl L_s_syrk_edge4_r12_add
    mov x12, #12
    b L_s_generic_partial_after_row4
L_s_generic_partial_call_sub4_r12:
    bl L_s_syrk_edge4_r12_sub
    mov x12, #12
    b L_s_generic_partial_after_row4
L_s_generic_partial_col4_full:
    cbnz x5, L_s_generic_partial_call_sub4_full
    bl L_s_syrk_edge4_add
    mov x12, #16
    b L_s_generic_partial_after_row4
L_s_generic_partial_call_sub4_full:
    bl L_s_syrk_edge4_sub
    mov x12, #16
L_s_generic_partial_after_row4:
    ldr x11, [sp, #104]
    add x11, x11, x12
    str x11, [sp, #104]
    b L_s_generic_partial_col4_row

L_s_generic_one_col:
    bl L_s_generic_row_count
    cmp x8, #16
    b.lo L_s_generic_partial_col1

    bl L_s_generic_make_args
    ldr x5, [sp, #96]
    cbnz x5, L_s_generic_call_sub1
    bl L_s_syrk_edge1_add
    b L_s_generic_after_col1
L_s_generic_call_sub1:
    bl L_s_syrk_edge1_sub
L_s_generic_after_col1:
    add x29, x29, #1
    b L_s_generic_col

L_s_generic_partial_col1:
    str xzr, [sp, #104]             // row chunk start
L_s_generic_partial_col1_row:
    ldr x11, [sp, #104]
    bl L_s_generic_row_count
    cmp x11, x8
    b.hs L_s_generic_after_col1
    sub x12, x8, x11
    bl L_s_generic_make_args_row
    ldr x5, [sp, #96]
    cmp x12, #12
    b.hi L_s_generic_partial_col1_full
    cmp x12, #8
    b.hi L_s_generic_partial_col1_r12
    cmp x12, #4
    b.hi L_s_generic_partial_col1_r8
    cbnz x5, L_s_generic_partial_call_sub1_r4
    bl L_s_syrk_edge1_r4_add
    mov x12, #4
    b L_s_generic_partial_after_row1
L_s_generic_partial_call_sub1_r4:
    bl L_s_syrk_edge1_r4_sub
    mov x12, #4
    b L_s_generic_partial_after_row1
L_s_generic_partial_col1_r8:
    cbnz x5, L_s_generic_partial_call_sub1_r8
    bl L_s_syrk_edge1_r8_add
    mov x12, #8
    b L_s_generic_partial_after_row1
L_s_generic_partial_call_sub1_r8:
    bl L_s_syrk_edge1_r8_sub
    mov x12, #8
    b L_s_generic_partial_after_row1
L_s_generic_partial_col1_r12:
    cbnz x5, L_s_generic_partial_call_sub1_r12
    bl L_s_syrk_edge1_r12_add
    mov x12, #12
    b L_s_generic_partial_after_row1
L_s_generic_partial_call_sub1_r12:
    bl L_s_syrk_edge1_r12_sub
    mov x12, #12
    b L_s_generic_partial_after_row1
L_s_generic_partial_col1_full:
    cbnz x5, L_s_generic_partial_call_sub1_full
    bl L_s_syrk_edge1_add
    mov x12, #16
    b L_s_generic_partial_after_row1
L_s_generic_partial_call_sub1_full:
    bl L_s_syrk_edge1_sub
    mov x12, #16
L_s_generic_partial_after_row1:
    ldr x11, [sp, #104]
    add x11, x11, x12
    str x11, [sp, #104]
    b L_s_generic_partial_col1_row

L_s_generic_diag_col:
    bl L_s_generic_cols_remaining
    cbz x8, L_s_generic_diag_mirror
    cmp x8, #4
    b.lo L_s_generic_diag_one_col

    str x29, [sp, #104]             // row chunks start at the column group
L_s_generic_diag_col4_row:
    ldr x11, [sp, #104]
    bl L_s_generic_row_count
    cmp x11, x8
    b.hs L_s_generic_diag_after_col4
    sub x12, x8, x11
    bl L_s_generic_make_args_row
    ldr x5, [sp, #96]
    cmp x12, #12
    b.hi L_s_generic_diag_col4_full
    cmp x12, #8
    b.hi L_s_generic_diag_col4_r12
    cmp x12, #4
    b.hi L_s_generic_diag_col4_r8
    cbnz x5, L_s_generic_diag_call_sub4_r4
    bl L_s_syrk_edge4_r4_add
    mov x12, #4
    b L_s_generic_diag_after_row4
L_s_generic_diag_call_sub4_r4:
    bl L_s_syrk_edge4_r4_sub
    mov x12, #4
    b L_s_generic_diag_after_row4
L_s_generic_diag_col4_r8:
    cbnz x5, L_s_generic_diag_call_sub4_r8
    bl L_s_syrk_edge4_r8_add
    mov x12, #8
    b L_s_generic_diag_after_row4
L_s_generic_diag_call_sub4_r8:
    bl L_s_syrk_edge4_r8_sub
    mov x12, #8
    b L_s_generic_diag_after_row4
L_s_generic_diag_col4_r12:
    cbnz x5, L_s_generic_diag_call_sub4_r12
    bl L_s_syrk_edge4_r12_add
    mov x12, #12
    b L_s_generic_diag_after_row4
L_s_generic_diag_call_sub4_r12:
    bl L_s_syrk_edge4_r12_sub
    mov x12, #12
    b L_s_generic_diag_after_row4
L_s_generic_diag_col4_full:
    cbnz x5, L_s_generic_diag_call_sub4_full
    bl L_s_syrk_edge4_add
    mov x12, #16
    b L_s_generic_diag_after_row4
L_s_generic_diag_call_sub4_full:
    bl L_s_syrk_edge4_sub
    mov x12, #16
L_s_generic_diag_after_row4:
    ldr x11, [sp, #104]
    add x11, x11, x12
    str x11, [sp, #104]
    b L_s_generic_diag_col4_row
L_s_generic_diag_after_col4:
    add x29, x29, #4
    b L_s_generic_diag_col

L_s_generic_diag_one_col:
    str x29, [sp, #104]             // row chunks start at this column
L_s_generic_diag_col1_row:
    ldr x11, [sp, #104]
    bl L_s_generic_row_count
    cmp x11, x8
    b.hs L_s_generic_diag_after_col1
    sub x12, x8, x11
    bl L_s_generic_make_args_row
    ldr x5, [sp, #96]
    cmp x12, #12
    b.hi L_s_generic_diag_col1_full
    cmp x12, #8
    b.hi L_s_generic_diag_col1_r12
    cmp x12, #4
    b.hi L_s_generic_diag_col1_r8
    cbnz x5, L_s_generic_diag_call_sub1_r4
    bl L_s_syrk_edge1_r4_add
    mov x12, #4
    b L_s_generic_diag_after_row1
L_s_generic_diag_call_sub1_r4:
    bl L_s_syrk_edge1_r4_sub
    mov x12, #4
    b L_s_generic_diag_after_row1
L_s_generic_diag_col1_r8:
    cbnz x5, L_s_generic_diag_call_sub1_r8
    bl L_s_syrk_edge1_r8_add
    mov x12, #8
    b L_s_generic_diag_after_row1
L_s_generic_diag_call_sub1_r8:
    bl L_s_syrk_edge1_r8_sub
    mov x12, #8
    b L_s_generic_diag_after_row1
L_s_generic_diag_col1_r12:
    cbnz x5, L_s_generic_diag_call_sub1_r12
    bl L_s_syrk_edge1_r12_add
    mov x12, #12
    b L_s_generic_diag_after_row1
L_s_generic_diag_call_sub1_r12:
    bl L_s_syrk_edge1_r12_sub
    mov x12, #12
    b L_s_generic_diag_after_row1
L_s_generic_diag_col1_full:
    cbnz x5, L_s_generic_diag_call_sub1_full
    bl L_s_syrk_edge1_add
    mov x12, #16
    b L_s_generic_diag_after_row1
L_s_generic_diag_call_sub1_full:
    bl L_s_syrk_edge1_sub
    mov x12, #16
L_s_generic_diag_after_row1:
    ldr x11, [sp, #104]
    add x11, x11, x12
    str x11, [sp, #104]
    b L_s_generic_diag_col1_row
L_s_generic_diag_after_col1:
    add x29, x29, #1
    b L_s_generic_diag_col

L_s_generic_after_block:
    cmp x27, x28
    b.eq L_s_generic_diag_mirror
    bl L_s_generic_offdiag_mirror
    b L_s_generic_next_bj

L_s_generic_diag_mirror:
    bl L_s_generic_diag_mirror_block

L_s_generic_next_bj:
    add x28, x28, #1
    b L_s_generic_bj

L_s_generic_next_bi:
    add x27, x27, #1
    b L_s_generic_bi

L_s_generic_done:
    ldp x29, x30, [sp, #80]
    ldp x27, x28, [sp, #64]
    ldp x25, x26, [sp, #48]
    ldp x23, x24, [sp, #32]
    ldp x21, x22, [sp, #16]
    ldp x19, x20, [sp], #128
    ret

// Returns x8 = valid columns remaining in the current bj tile after x29.
L_s_generic_cols_remaining:
    lsl x8, x28, #4
    sub x8, x22, x8
    mov x9, #16
    cmp x8, #16
    csel x8, x8, x9, lo
    subs x8, x8, x29
    csel x8, x8, xzr, hi
    ret

// Builds helper arguments for the current block and column offset.
L_s_generic_make_args:
    mul x10, x27, x25
    add x10, x10, x28, lsl #10
    add x0, x19, x10
    add x1, x20, x10
    add x0, x0, x29, lsl #6
    add x1, x1, x29, lsl #6

    mul x10, x27, x26
    add x2, x21, x10

    mul x10, x28, x26
    add x3, x21, x10
    add x3, x3, x29, lsl #2

    mov x4, x23
    ret

L_s_generic_make_args_row:
    mul x10, x27, x25
    add x10, x10, x28, lsl #10
    add x0, x19, x10
    add x1, x20, x10
    add x0, x0, x29, lsl #6
    add x1, x1, x29, lsl #6

    mul x10, x27, x26
    add x2, x21, x10

    mul x10, x28, x26
    add x3, x21, x10
    add x3, x3, x29, lsl #2

    mov x4, x23
    ldr x11, [sp, #104]
    add x0, x0, x11, lsl #2
    add x1, x1, x11, lsl #2
    add x2, x2, x11, lsl #2
    ret

L_s_generic_row_count:
    lsl x8, x27, #4
    sub x8, x22, x8
    mov x9, #16
    cmp x8, #16
    csel x8, x8, x9, lo
    ret

L_s_generic_col_count:
    lsl x9, x28, #4
    sub x9, x22, x9
    mov x10, #16
    cmp x9, #16
    csel x9, x9, x10, lo
    ret

L_s_generic_block_ptr:
    mul x10, x27, x25
    add x10, x10, x28, lsl #10
    add x10, x19, x10
    ret

L_s_generic_offdiag_mirror:
    lsl x8, x27, #4
    sub x8, x22, x8
    mov x9, #16
    cmp x8, #16
    csel x8, x8, x9, lo           // rows in source row tile
    lsl x9, x28, #4
    sub x9, x22, x9
    mov x10, #16
    cmp x9, #16
    csel x9, x9, x10, lo          // cols in source column tile
    mul x10, x27, x25
    add x10, x10, x28, lsl #10
    add x10, x19, x10             // source block
    mul x11, x28, x25
    add x11, x11, x27, lsl #10
    add x11, x19, x11              // destination transposed block
    mov x12, xzr                   // source row
L_s_generic_offdiag_row:
    cmp x12, x8
    b.hs L_s_generic_offdiag_done
    add x13, x10, x12, lsl #2      // source at col 0, row x12
    add x14, x11, x12, lsl #6      // destination column x12
    mov x15, xzr                   // source column
L_s_generic_offdiag_col:
    cmp x15, x9
    b.hs L_s_generic_offdiag_next_row
    ldr s0, [x13]
    str s0, [x14, x15, lsl #2]
    add x13, x13, #64
    add x15, x15, #1
    b L_s_generic_offdiag_col
L_s_generic_offdiag_next_row:
    add x12, x12, #1
    b L_s_generic_offdiag_row
L_s_generic_offdiag_done:
    ret

L_s_generic_diag_mirror_block:
    lsl x9, x28, #4
    sub x9, x22, x9
    mov x10, #16
    cmp x9, #16
    csel x9, x9, x10, lo          // valid rows/cols in this diagonal tile
    mul x10, x27, x25
    add x10, x10, x28, lsl #10
    add x10, x19, x10             // diagonal block
    cmp x9, #16
    b.eq L_s_generic_diag_mirror_16
    mov x11, #1                    // column in upper triangle
L_s_generic_diag_i:
    cmp x11, x9
    b.hs L_s_generic_diag_done
    add x12, x10, x11, lsl #6      // destination upper column i
    mov x13, xzr                   // lower column j
L_s_generic_diag_j:
    cmp x13, x11
    b.hs L_s_generic_diag_next_i
    add x14, x10, x13, lsl #6      // source lower column j
    ldr s0, [x14, x11, lsl #2]
    str s0, [x12, x13, lsl #2]
    add x13, x13, #1
    b L_s_generic_diag_j
L_s_generic_diag_next_i:
    add x11, x11, #1
    b L_s_generic_diag_i
L_s_generic_diag_done:
    ret

L_s_generic_diag_mirror_16:
    ldr q0, [x10, #16]
    ldr q1, [x10, #80]
    ldr q2, [x10, #144]
    ldr q3, [x10, #208]
    trn1 v24.4s, v0.4s, v1.4s
    trn2 v25.4s, v0.4s, v1.4s
    trn1 v26.4s, v2.4s, v3.4s
    trn2 v27.4s, v2.4s, v3.4s
    trn1 v0.2d, v24.2d, v26.2d
    trn1 v1.2d, v25.2d, v27.2d
    trn2 v2.2d, v24.2d, v26.2d
    trn2 v3.2d, v25.2d, v27.2d
    str q0, [x10, #256]
    str q1, [x10, #320]
    str q2, [x10, #384]
    str q3, [x10, #448]

    ldr q0, [x10, #32]
    ldr q1, [x10, #96]
    ldr q2, [x10, #160]
    ldr q3, [x10, #224]
    trn1 v24.4s, v0.4s, v1.4s
    trn2 v25.4s, v0.4s, v1.4s
    trn1 v26.4s, v2.4s, v3.4s
    trn2 v27.4s, v2.4s, v3.4s
    trn1 v0.2d, v24.2d, v26.2d
    trn1 v1.2d, v25.2d, v27.2d
    trn2 v2.2d, v24.2d, v26.2d
    trn2 v3.2d, v25.2d, v27.2d
    str q0, [x10, #512]
    str q1, [x10, #576]
    str q2, [x10, #640]
    str q3, [x10, #704]

    ldr q0, [x10, #48]
    ldr q1, [x10, #112]
    ldr q2, [x10, #176]
    ldr q3, [x10, #240]
    trn1 v24.4s, v0.4s, v1.4s
    trn2 v25.4s, v0.4s, v1.4s
    trn1 v26.4s, v2.4s, v3.4s
    trn2 v27.4s, v2.4s, v3.4s
    trn1 v0.2d, v24.2d, v26.2d
    trn1 v1.2d, v25.2d, v27.2d
    trn2 v2.2d, v24.2d, v26.2d
    trn2 v3.2d, v25.2d, v27.2d
    str q0, [x10, #768]
    str q1, [x10, #832]
    str q2, [x10, #896]
    str q3, [x10, #960]

    ldr q0, [x10, #288]
    ldr q1, [x10, #352]
    ldr q2, [x10, #416]
    ldr q3, [x10, #480]
    trn1 v24.4s, v0.4s, v1.4s
    trn2 v25.4s, v0.4s, v1.4s
    trn1 v26.4s, v2.4s, v3.4s
    trn2 v27.4s, v2.4s, v3.4s
    trn1 v0.2d, v24.2d, v26.2d
    trn1 v1.2d, v25.2d, v27.2d
    trn2 v2.2d, v24.2d, v26.2d
    trn2 v3.2d, v25.2d, v27.2d
    str q0, [x10, #528]
    str q1, [x10, #592]
    str q2, [x10, #656]
    str q3, [x10, #720]

    ldr q0, [x10, #304]
    ldr q1, [x10, #368]
    ldr q2, [x10, #432]
    ldr q3, [x10, #496]
    trn1 v24.4s, v0.4s, v1.4s
    trn2 v25.4s, v0.4s, v1.4s
    trn1 v26.4s, v2.4s, v3.4s
    trn2 v27.4s, v2.4s, v3.4s
    trn1 v0.2d, v24.2d, v26.2d
    trn1 v1.2d, v25.2d, v27.2d
    trn2 v2.2d, v24.2d, v26.2d
    trn2 v3.2d, v25.2d, v27.2d
    str q0, [x10, #784]
    str q1, [x10, #848]
    str q2, [x10, #912]
    str q3, [x10, #976]

    ldr q0, [x10, #560]
    ldr q1, [x10, #624]
    ldr q2, [x10, #688]
    ldr q3, [x10, #752]
    trn1 v24.4s, v0.4s, v1.4s
    trn2 v25.4s, v0.4s, v1.4s
    trn1 v26.4s, v2.4s, v3.4s
    trn2 v27.4s, v2.4s, v3.4s
    trn1 v0.2d, v24.2d, v26.2d
    trn1 v1.2d, v25.2d, v27.2d
    trn2 v2.2d, v24.2d, v26.2d
    trn2 v3.2d, v25.2d, v27.2d
    str q0, [x10, #800]
    str q1, [x10, #864]
    str q2, [x10, #928]
    str q3, [x10, #992]
    ret

L_s_syrk_generic:
    mov x5, xzr
    b L_s_syrk_generic_driver

L_s_synrk_generic:
    mov x5, #1
    b L_s_syrk_generic_driver


// x0=dst_sub, x1=B_sub, x2=Ai, x3=Aj_col, x4=k
    .p2align 2
L_d_syrk_edge1_add:
    ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    cbz x4, L_d_syrk_edge1_add_store
    mov x5, x2
    mov x6, x3
    mov x7, x4
L_d_syrk_edge1_add_k:
    ldp q24, q25, [x5]
    ldp q26, q27, [x5, #32]
    ldr d28, [x6]
    fmla v0.2d, v24.2d, v28.d[0]
    fmla v1.2d, v25.2d, v28.d[0]
    fmla v2.2d, v26.2d, v28.d[0]
    fmla v3.2d, v27.2d, v28.d[0]
    add x5, x5, #64
    add x6, x6, #64
    subs x7, x7, #1
    b.ne L_d_syrk_edge1_add_k
L_d_syrk_edge1_add_store:
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    ret

    .p2align 2
L_d_syrk_edge1_sub:
    ldp q0, q1, [x1]
    ldp q2, q3, [x1, #32]
    cbz x4, L_d_syrk_edge1_sub_store
    mov x5, x2
    mov x6, x3
    mov x7, x4
L_d_syrk_edge1_sub_k:
    ldp q24, q25, [x5]
    ldp q26, q27, [x5, #32]
    ldr d28, [x6]
    fmls v0.2d, v24.2d, v28.d[0]
    fmls v1.2d, v25.2d, v28.d[0]
    fmls v2.2d, v26.2d, v28.d[0]
    fmls v3.2d, v27.2d, v28.d[0]
    add x5, x5, #64
    add x6, x6, #64
    subs x7, x7, #1
    b.ne L_d_syrk_edge1_sub_k
L_d_syrk_edge1_sub_store:
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    ret

// fp64 row-chunk helpers for the arbitrary-size TH=8 driver.
// x0=dst_sub(row chunk), x1=B_sub(row chunk), x2=Ai(row chunk), x3=Aj_col, x4=k
    .p2align 2
L_d_syrk_edge4_r2_add:
    ldr q0, [x1]
    ldr q1, [x1, #64]
    ldr q2, [x1, #128]
    ldr q3, [x1, #192]
    cbz x4, L_d_syrk_edge4_r2_add_store
    mov x5, x2
    mov x6, x3
    mov x7, x4
L_d_syrk_edge4_r2_add_k:
    ldr q24, [x5]
    ldp q28, q29, [x6]
    fmla v0.2d, v24.2d, v28.d[0]
    fmla v1.2d, v24.2d, v28.d[1]
    fmla v2.2d, v24.2d, v29.d[0]
    fmla v3.2d, v24.2d, v29.d[1]
    add x5, x5, #64
    add x6, x6, #64
    subs x7, x7, #1
    b.ne L_d_syrk_edge4_r2_add_k
L_d_syrk_edge4_r2_add_store:
    str q0, [x0]
    str q1, [x0, #64]
    str q2, [x0, #128]
    str q3, [x0, #192]
    ret

    .p2align 2
L_d_syrk_edge4_r2_sub:
    ldr q0, [x1]
    ldr q1, [x1, #64]
    ldr q2, [x1, #128]
    ldr q3, [x1, #192]
    cbz x4, L_d_syrk_edge4_r2_sub_store
    mov x5, x2
    mov x6, x3
    mov x7, x4
L_d_syrk_edge4_r2_sub_k:
    ldr q24, [x5]
    ldp q28, q29, [x6]
    fmls v0.2d, v24.2d, v28.d[0]
    fmls v1.2d, v24.2d, v28.d[1]
    fmls v2.2d, v24.2d, v29.d[0]
    fmls v3.2d, v24.2d, v29.d[1]
    add x5, x5, #64
    add x6, x6, #64
    subs x7, x7, #1
    b.ne L_d_syrk_edge4_r2_sub_k
L_d_syrk_edge4_r2_sub_store:
    str q0, [x0]
    str q1, [x0, #64]
    str q2, [x0, #128]
    str q3, [x0, #192]
    ret

    .p2align 2
L_d_syrk_edge1_r2_add:
    ldr q0, [x1]
    cbz x4, L_d_syrk_edge1_r2_add_store
    mov x5, x2
    mov x6, x3
    mov x7, x4
L_d_syrk_edge1_r2_add_k:
    ldr q24, [x5]
    ldr d28, [x6]
    fmla v0.2d, v24.2d, v28.d[0]
    add x5, x5, #64
    add x6, x6, #64
    subs x7, x7, #1
    b.ne L_d_syrk_edge1_r2_add_k
L_d_syrk_edge1_r2_add_store:
    str q0, [x0]
    ret

    .p2align 2
L_d_syrk_edge1_r2_sub:
    ldr q0, [x1]
    cbz x4, L_d_syrk_edge1_r2_sub_store
    mov x5, x2
    mov x6, x3
    mov x7, x4
L_d_syrk_edge1_r2_sub_k:
    ldr q24, [x5]
    ldr d28, [x6]
    fmls v0.2d, v24.2d, v28.d[0]
    add x5, x5, #64
    add x6, x6, #64
    subs x7, x7, #1
    b.ne L_d_syrk_edge1_r2_sub_k
L_d_syrk_edge1_r2_sub_store:
    str q0, [x0]
    ret

    .p2align 2
L_d_syrk_edge4_r4_add:
    ldp q0, q1, [x1]
    ldp q2, q3, [x1, #64]
    ldp q4, q5, [x1, #128]
    ldp q6, q7, [x1, #192]
    cbz x4, L_d_syrk_edge4_r4_add_store
    mov x5, x2
    mov x6, x3
    mov x7, x4
L_d_syrk_edge4_r4_add_k:
    ldp q24, q25, [x5]
    ldp q28, q29, [x6]
    fmla v0.2d, v24.2d, v28.d[0]
    fmla v1.2d, v25.2d, v28.d[0]
    fmla v2.2d, v24.2d, v28.d[1]
    fmla v3.2d, v25.2d, v28.d[1]
    fmla v4.2d, v24.2d, v29.d[0]
    fmla v5.2d, v25.2d, v29.d[0]
    fmla v6.2d, v24.2d, v29.d[1]
    fmla v7.2d, v25.2d, v29.d[1]
    add x5, x5, #64
    add x6, x6, #64
    subs x7, x7, #1
    b.ne L_d_syrk_edge4_r4_add_k
L_d_syrk_edge4_r4_add_store:
    stp q0, q1, [x0]
    stp q2, q3, [x0, #64]
    stp q4, q5, [x0, #128]
    stp q6, q7, [x0, #192]
    ret

    .p2align 2
L_d_syrk_edge4_r4_sub:
    ldp q0, q1, [x1]
    ldp q2, q3, [x1, #64]
    ldp q4, q5, [x1, #128]
    ldp q6, q7, [x1, #192]
    cbz x4, L_d_syrk_edge4_r4_sub_store
    mov x5, x2
    mov x6, x3
    mov x7, x4
L_d_syrk_edge4_r4_sub_k:
    ldp q24, q25, [x5]
    ldp q28, q29, [x6]
    fmls v0.2d, v24.2d, v28.d[0]
    fmls v1.2d, v25.2d, v28.d[0]
    fmls v2.2d, v24.2d, v28.d[1]
    fmls v3.2d, v25.2d, v28.d[1]
    fmls v4.2d, v24.2d, v29.d[0]
    fmls v5.2d, v25.2d, v29.d[0]
    fmls v6.2d, v24.2d, v29.d[1]
    fmls v7.2d, v25.2d, v29.d[1]
    add x5, x5, #64
    add x6, x6, #64
    subs x7, x7, #1
    b.ne L_d_syrk_edge4_r4_sub_k
L_d_syrk_edge4_r4_sub_store:
    stp q0, q1, [x0]
    stp q2, q3, [x0, #64]
    stp q4, q5, [x0, #128]
    stp q6, q7, [x0, #192]
    ret

    .p2align 2
L_d_syrk_edge1_r4_add:
    ldp q0, q1, [x1]
    cbz x4, L_d_syrk_edge1_r4_add_store
    mov x5, x2
    mov x6, x3
    mov x7, x4
L_d_syrk_edge1_r4_add_k:
    ldp q24, q25, [x5]
    ldr d28, [x6]
    fmla v0.2d, v24.2d, v28.d[0]
    fmla v1.2d, v25.2d, v28.d[0]
    add x5, x5, #64
    add x6, x6, #64
    subs x7, x7, #1
    b.ne L_d_syrk_edge1_r4_add_k
L_d_syrk_edge1_r4_add_store:
    stp q0, q1, [x0]
    ret

    .p2align 2
L_d_syrk_edge1_r4_sub:
    ldp q0, q1, [x1]
    cbz x4, L_d_syrk_edge1_r4_sub_store
    mov x5, x2
    mov x6, x3
    mov x7, x4
L_d_syrk_edge1_r4_sub_k:
    ldp q24, q25, [x5]
    ldr d28, [x6]
    fmls v0.2d, v24.2d, v28.d[0]
    fmls v1.2d, v25.2d, v28.d[0]
    add x5, x5, #64
    add x6, x6, #64
    subs x7, x7, #1
    b.ne L_d_syrk_edge1_r4_sub_k
L_d_syrk_edge1_r4_sub_store:
    stp q0, q1, [x0]
    ret

    .p2align 2
L_d_syrk_edge4_r6_add:
    ldp q0, q1, [x1]
    ldr q2, [x1, #32]
    ldp q3, q4, [x1, #64]
    ldr q5, [x1, #96]
    ldp q6, q7, [x1, #128]
    ldr q16, [x1, #160]
    ldp q17, q18, [x1, #192]
    ldr q19, [x1, #224]
    cbz x4, L_d_syrk_edge4_r6_add_store
    mov x5, x2
    mov x6, x3
    mov x7, x4
L_d_syrk_edge4_r6_add_k:
    ldp q24, q25, [x5]
    ldr q26, [x5, #32]
    ldp q28, q29, [x6]
    fmla v0.2d, v24.2d, v28.d[0]
    fmla v1.2d, v25.2d, v28.d[0]
    fmla v2.2d, v26.2d, v28.d[0]
    fmla v3.2d, v24.2d, v28.d[1]
    fmla v4.2d, v25.2d, v28.d[1]
    fmla v5.2d, v26.2d, v28.d[1]
    fmla v6.2d, v24.2d, v29.d[0]
    fmla v7.2d, v25.2d, v29.d[0]
    fmla v16.2d, v26.2d, v29.d[0]
    fmla v17.2d, v24.2d, v29.d[1]
    fmla v18.2d, v25.2d, v29.d[1]
    fmla v19.2d, v26.2d, v29.d[1]
    add x5, x5, #64
    add x6, x6, #64
    subs x7, x7, #1
    b.ne L_d_syrk_edge4_r6_add_k
L_d_syrk_edge4_r6_add_store:
    stp q0, q1, [x0]
    str q2, [x0, #32]
    stp q3, q4, [x0, #64]
    str q5, [x0, #96]
    stp q6, q7, [x0, #128]
    str q16, [x0, #160]
    stp q17, q18, [x0, #192]
    str q19, [x0, #224]
    ret

    .p2align 2
L_d_syrk_edge4_r6_sub:
    ldp q0, q1, [x1]
    ldr q2, [x1, #32]
    ldp q3, q4, [x1, #64]
    ldr q5, [x1, #96]
    ldp q6, q7, [x1, #128]
    ldr q16, [x1, #160]
    ldp q17, q18, [x1, #192]
    ldr q19, [x1, #224]
    cbz x4, L_d_syrk_edge4_r6_sub_store
    mov x5, x2
    mov x6, x3
    mov x7, x4
L_d_syrk_edge4_r6_sub_k:
    ldp q24, q25, [x5]
    ldr q26, [x5, #32]
    ldp q28, q29, [x6]
    fmls v0.2d, v24.2d, v28.d[0]
    fmls v1.2d, v25.2d, v28.d[0]
    fmls v2.2d, v26.2d, v28.d[0]
    fmls v3.2d, v24.2d, v28.d[1]
    fmls v4.2d, v25.2d, v28.d[1]
    fmls v5.2d, v26.2d, v28.d[1]
    fmls v6.2d, v24.2d, v29.d[0]
    fmls v7.2d, v25.2d, v29.d[0]
    fmls v16.2d, v26.2d, v29.d[0]
    fmls v17.2d, v24.2d, v29.d[1]
    fmls v18.2d, v25.2d, v29.d[1]
    fmls v19.2d, v26.2d, v29.d[1]
    add x5, x5, #64
    add x6, x6, #64
    subs x7, x7, #1
    b.ne L_d_syrk_edge4_r6_sub_k
L_d_syrk_edge4_r6_sub_store:
    stp q0, q1, [x0]
    str q2, [x0, #32]
    stp q3, q4, [x0, #64]
    str q5, [x0, #96]
    stp q6, q7, [x0, #128]
    str q16, [x0, #160]
    stp q17, q18, [x0, #192]
    str q19, [x0, #224]
    ret

    .p2align 2
L_d_syrk_edge1_r6_add:
    ldp q0, q1, [x1]
    ldr q2, [x1, #32]
    cbz x4, L_d_syrk_edge1_r6_add_store
    mov x5, x2
    mov x6, x3
    mov x7, x4
L_d_syrk_edge1_r6_add_k:
    ldp q24, q25, [x5]
    ldr q26, [x5, #32]
    ldr d28, [x6]
    fmla v0.2d, v24.2d, v28.d[0]
    fmla v1.2d, v25.2d, v28.d[0]
    fmla v2.2d, v26.2d, v28.d[0]
    add x5, x5, #64
    add x6, x6, #64
    subs x7, x7, #1
    b.ne L_d_syrk_edge1_r6_add_k
L_d_syrk_edge1_r6_add_store:
    stp q0, q1, [x0]
    str q2, [x0, #32]
    ret

    .p2align 2
L_d_syrk_edge1_r6_sub:
    ldp q0, q1, [x1]
    ldr q2, [x1, #32]
    cbz x4, L_d_syrk_edge1_r6_sub_store
    mov x5, x2
    mov x6, x3
    mov x7, x4
L_d_syrk_edge1_r6_sub_k:
    ldp q24, q25, [x5]
    ldr q26, [x5, #32]
    ldr d28, [x6]
    fmls v0.2d, v24.2d, v28.d[0]
    fmls v1.2d, v25.2d, v28.d[0]
    fmls v2.2d, v26.2d, v28.d[0]
    add x5, x5, #64
    add x6, x6, #64
    subs x7, x7, #1
    b.ne L_d_syrk_edge1_r6_sub_k
L_d_syrk_edge1_r6_sub_store:
    stp q0, q1, [x0]
    str q2, [x0, #32]
    ret

// Shared TH=8 fp64 generic driver.
// x0=dst, x1=B, x2=A, x3=n, x4=k, x5=0 for add, nonzero for subtract.
    .p2align 2
L_d_syrk_generic_driver:
    stp x19, x20, [sp, #-128]!
    stp x21, x22, [sp, #16]
    stp x23, x24, [sp, #32]
    stp x25, x26, [sp, #48]
    stp x27, x28, [sp, #64]
    stp x29, x30, [sp, #80]
    str x5, [sp, #96]

    mov x19, x0
    mov x20, x1
    mov x21, x2
    mov x22, x3
    mov x23, x4
    add x24, x3, #7
    lsr x24, x24, #3               // ceil(n / 8)
    lsl x25, x3, #6                // C row-tile stride in bytes
    lsl x26, x4, #6                // A row-tile stride in bytes

    mov x27, xzr
L_d_generic_bi:
    cmp x27, x24
    b.ge L_d_generic_done
    mov x28, xzr
L_d_generic_bj:
    cmp x28, x27
    b.gt L_d_generic_next_bi

    mov x29, xzr
    cmp x27, x28
    b.eq L_d_generic_diag_col

L_d_generic_col:
    bl L_d_generic_cols_remaining
    cbz x8, L_d_generic_after_block
    cmp x8, #4
    b.lo L_d_generic_one_col

    bl L_d_generic_row_count
    cmp x8, #8
    b.lo L_d_generic_partial_col4

    bl L_d_generic_make_args
    mov x13, x0
    mov x14, x1
    mov x15, x2
    mov x16, x3
    mov x17, x4
    ldr x5, [sp, #96]
    cbnz x5, L_d_generic_call_sub4
    bl _d_syrk_subtile_add_8x4_th8
    b L_d_generic_after_col4
L_d_generic_call_sub4:
    bl _d_syrk_subtile_sub_8x4_th8
L_d_generic_after_col4:
    add x29, x29, #4
    b L_d_generic_col

L_d_generic_partial_col4:
    str xzr, [sp, #104]
L_d_generic_partial_col4_row:
    ldr x11, [sp, #104]
    bl L_d_generic_row_count
    cmp x11, x8
    b.hs L_d_generic_after_col4
    sub x12, x8, x11
    bl L_d_generic_make_args_row
    ldr x5, [sp, #96]
    cmp x12, #6
    b.hi L_d_generic_partial_col4_full
    cmp x12, #4
    b.hi L_d_generic_partial_col4_r6
    cmp x12, #2
    b.hi L_d_generic_partial_col4_r4
    cbnz x5, L_d_generic_partial_call_sub4_r2
    bl L_d_syrk_edge4_r2_add
    mov x12, #2
    b L_d_generic_partial_after_row4
L_d_generic_partial_call_sub4_r2:
    bl L_d_syrk_edge4_r2_sub
    mov x12, #2
    b L_d_generic_partial_after_row4
L_d_generic_partial_col4_r4:
    cbnz x5, L_d_generic_partial_call_sub4_r4
    bl L_d_syrk_edge4_r4_add
    mov x12, #4
    b L_d_generic_partial_after_row4
L_d_generic_partial_call_sub4_r4:
    bl L_d_syrk_edge4_r4_sub
    mov x12, #4
    b L_d_generic_partial_after_row4
L_d_generic_partial_col4_r6:
    cbnz x5, L_d_generic_partial_call_sub4_r6
    bl L_d_syrk_edge4_r6_add
    mov x12, #6
    b L_d_generic_partial_after_row4
L_d_generic_partial_call_sub4_r6:
    bl L_d_syrk_edge4_r6_sub
    mov x12, #6
    b L_d_generic_partial_after_row4
L_d_generic_partial_col4_full:
    mov x13, x0
    mov x14, x1
    mov x15, x2
    mov x16, x3
    mov x17, x4
    cbnz x5, L_d_generic_partial_call_sub4_full
    bl _d_syrk_subtile_add_8x4_th8
    mov x12, #8
    b L_d_generic_partial_after_row4
L_d_generic_partial_call_sub4_full:
    bl _d_syrk_subtile_sub_8x4_th8
    mov x12, #8
L_d_generic_partial_after_row4:
    ldr x11, [sp, #104]
    add x11, x11, x12
    str x11, [sp, #104]
    b L_d_generic_partial_col4_row

L_d_generic_one_col:
    bl L_d_generic_row_count
    cmp x8, #8
    b.lo L_d_generic_partial_col1

    bl L_d_generic_make_args
    ldr x5, [sp, #96]
    cbnz x5, L_d_generic_call_sub1
    bl L_d_syrk_edge1_add
    b L_d_generic_after_col1
L_d_generic_call_sub1:
    bl L_d_syrk_edge1_sub
L_d_generic_after_col1:
    add x29, x29, #1
    b L_d_generic_col

L_d_generic_partial_col1:
    str xzr, [sp, #104]
L_d_generic_partial_col1_row:
    ldr x11, [sp, #104]
    bl L_d_generic_row_count
    cmp x11, x8
    b.hs L_d_generic_after_col1
    sub x12, x8, x11
    bl L_d_generic_make_args_row
    ldr x5, [sp, #96]
    cmp x12, #6
    b.hi L_d_generic_partial_col1_full
    cmp x12, #4
    b.hi L_d_generic_partial_col1_r6
    cmp x12, #2
    b.hi L_d_generic_partial_col1_r4
    cbnz x5, L_d_generic_partial_call_sub1_r2
    bl L_d_syrk_edge1_r2_add
    mov x12, #2
    b L_d_generic_partial_after_row1
L_d_generic_partial_call_sub1_r2:
    bl L_d_syrk_edge1_r2_sub
    mov x12, #2
    b L_d_generic_partial_after_row1
L_d_generic_partial_col1_r4:
    cbnz x5, L_d_generic_partial_call_sub1_r4
    bl L_d_syrk_edge1_r4_add
    mov x12, #4
    b L_d_generic_partial_after_row1
L_d_generic_partial_call_sub1_r4:
    bl L_d_syrk_edge1_r4_sub
    mov x12, #4
    b L_d_generic_partial_after_row1
L_d_generic_partial_col1_r6:
    cbnz x5, L_d_generic_partial_call_sub1_r6
    bl L_d_syrk_edge1_r6_add
    mov x12, #6
    b L_d_generic_partial_after_row1
L_d_generic_partial_call_sub1_r6:
    bl L_d_syrk_edge1_r6_sub
    mov x12, #6
    b L_d_generic_partial_after_row1
L_d_generic_partial_col1_full:
    cbnz x5, L_d_generic_partial_call_sub1_full
    bl L_d_syrk_edge1_add
    mov x12, #8
    b L_d_generic_partial_after_row1
L_d_generic_partial_call_sub1_full:
    bl L_d_syrk_edge1_sub
    mov x12, #8
L_d_generic_partial_after_row1:
    ldr x11, [sp, #104]
    add x11, x11, x12
    str x11, [sp, #104]
    b L_d_generic_partial_col1_row

L_d_generic_diag_col:
    bl L_d_generic_cols_remaining
    cbz x8, L_d_generic_diag_mirror
    cmp x8, #4
    b.lo L_d_generic_diag_one_col

    str x29, [sp, #104]
L_d_generic_diag_col4_row:
    ldr x11, [sp, #104]
    bl L_d_generic_row_count
    cmp x11, x8
    b.hs L_d_generic_diag_after_col4
    sub x12, x8, x11
    bl L_d_generic_make_args_row
    ldr x5, [sp, #96]
    cmp x12, #6
    b.hi L_d_generic_diag_col4_full
    cmp x12, #4
    b.hi L_d_generic_diag_col4_r6
    cmp x12, #2
    b.hi L_d_generic_diag_col4_r4
    cbnz x5, L_d_generic_diag_call_sub4_r2
    bl L_d_syrk_edge4_r2_add
    mov x12, #2
    b L_d_generic_diag_after_row4
L_d_generic_diag_call_sub4_r2:
    bl L_d_syrk_edge4_r2_sub
    mov x12, #2
    b L_d_generic_diag_after_row4
L_d_generic_diag_col4_r4:
    cbnz x5, L_d_generic_diag_call_sub4_r4
    bl L_d_syrk_edge4_r4_add
    mov x12, #4
    b L_d_generic_diag_after_row4
L_d_generic_diag_call_sub4_r4:
    bl L_d_syrk_edge4_r4_sub
    mov x12, #4
    b L_d_generic_diag_after_row4
L_d_generic_diag_col4_r6:
    cbnz x5, L_d_generic_diag_call_sub4_r6
    bl L_d_syrk_edge4_r6_add
    mov x12, #6
    b L_d_generic_diag_after_row4
L_d_generic_diag_call_sub4_r6:
    bl L_d_syrk_edge4_r6_sub
    mov x12, #6
    b L_d_generic_diag_after_row4
L_d_generic_diag_col4_full:
    mov x13, x0
    mov x14, x1
    mov x15, x2
    mov x16, x3
    mov x17, x4
    cbnz x5, L_d_generic_diag_call_sub4_full
    bl _d_syrk_subtile_add_8x4_th8
    mov x12, #8
    b L_d_generic_diag_after_row4
L_d_generic_diag_call_sub4_full:
    bl _d_syrk_subtile_sub_8x4_th8
    mov x12, #8
L_d_generic_diag_after_row4:
    ldr x11, [sp, #104]
    add x11, x11, x12
    str x11, [sp, #104]
    b L_d_generic_diag_col4_row
L_d_generic_diag_after_col4:
    add x29, x29, #4
    b L_d_generic_diag_col

L_d_generic_diag_one_col:
    str x29, [sp, #104]
L_d_generic_diag_col1_row:
    ldr x11, [sp, #104]
    bl L_d_generic_row_count
    cmp x11, x8
    b.hs L_d_generic_diag_after_col1
    sub x12, x8, x11
    bl L_d_generic_make_args_row
    ldr x5, [sp, #96]
    cmp x12, #6
    b.hi L_d_generic_diag_col1_full
    cmp x12, #4
    b.hi L_d_generic_diag_col1_r6
    cmp x12, #2
    b.hi L_d_generic_diag_col1_r4
    cbnz x5, L_d_generic_diag_call_sub1_r2
    bl L_d_syrk_edge1_r2_add
    mov x12, #2
    b L_d_generic_diag_after_row1
L_d_generic_diag_call_sub1_r2:
    bl L_d_syrk_edge1_r2_sub
    mov x12, #2
    b L_d_generic_diag_after_row1
L_d_generic_diag_col1_r4:
    cbnz x5, L_d_generic_diag_call_sub1_r4
    bl L_d_syrk_edge1_r4_add
    mov x12, #4
    b L_d_generic_diag_after_row1
L_d_generic_diag_call_sub1_r4:
    bl L_d_syrk_edge1_r4_sub
    mov x12, #4
    b L_d_generic_diag_after_row1
L_d_generic_diag_col1_r6:
    cbnz x5, L_d_generic_diag_call_sub1_r6
    bl L_d_syrk_edge1_r6_add
    mov x12, #6
    b L_d_generic_diag_after_row1
L_d_generic_diag_call_sub1_r6:
    bl L_d_syrk_edge1_r6_sub
    mov x12, #6
    b L_d_generic_diag_after_row1
L_d_generic_diag_col1_full:
    cbnz x5, L_d_generic_diag_call_sub1_full
    bl L_d_syrk_edge1_add
    mov x12, #8
    b L_d_generic_diag_after_row1
L_d_generic_diag_call_sub1_full:
    bl L_d_syrk_edge1_sub
    mov x12, #8
L_d_generic_diag_after_row1:
    ldr x11, [sp, #104]
    add x11, x11, x12
    str x11, [sp, #104]
    b L_d_generic_diag_col1_row
L_d_generic_diag_after_col1:
    add x29, x29, #1
    b L_d_generic_diag_col

L_d_generic_after_block:
    cmp x27, x28
    b.eq L_d_generic_diag_mirror
    bl L_d_generic_offdiag_mirror
    b L_d_generic_next_bj
L_d_generic_diag_mirror:
    bl L_d_generic_diag_mirror_block

L_d_generic_next_bj:
    add x28, x28, #1
    b L_d_generic_bj
L_d_generic_next_bi:
    add x27, x27, #1
    b L_d_generic_bi

L_d_generic_done:
    ldp x29, x30, [sp, #80]
    ldp x27, x28, [sp, #64]
    ldp x25, x26, [sp, #48]
    ldp x23, x24, [sp, #32]
    ldp x21, x22, [sp, #16]
    ldp x19, x20, [sp], #128
    ret

L_d_generic_cols_remaining:
    lsl x8, x28, #3
    sub x8, x22, x8
    mov x9, #8
    cmp x8, #8
    csel x8, x8, x9, lo
    subs x8, x8, x29
    csel x8, x8, xzr, hi
    ret

L_d_generic_make_args:
    mul x10, x27, x25
    add x10, x10, x28, lsl #9
    add x0, x19, x10
    add x1, x20, x10
    add x0, x0, x29, lsl #6
    add x1, x1, x29, lsl #6

    mul x10, x27, x26
    add x2, x21, x10

    mul x10, x28, x26
    add x3, x21, x10
    add x3, x3, x29, lsl #3

    mov x4, x23
    ret

L_d_generic_make_args_row:
    mul x10, x27, x25
    add x10, x10, x28, lsl #9
    add x0, x19, x10
    add x1, x20, x10
    add x0, x0, x29, lsl #6
    add x1, x1, x29, lsl #6

    mul x10, x27, x26
    add x2, x21, x10

    mul x10, x28, x26
    add x3, x21, x10
    add x3, x3, x29, lsl #3

    mov x4, x23
    ldr x11, [sp, #104]
    add x0, x0, x11, lsl #3
    add x1, x1, x11, lsl #3
    add x2, x2, x11, lsl #3
    ret

L_d_generic_row_count:
    lsl x8, x27, #3
    sub x8, x22, x8
    mov x9, #8
    cmp x8, #8
    csel x8, x8, x9, lo
    ret

L_d_generic_col_count:
    lsl x9, x28, #3
    sub x9, x22, x9
    mov x10, #8
    cmp x9, #8
    csel x9, x9, x10, lo
    ret

L_d_generic_block_ptr:
    mul x10, x27, x25
    add x10, x10, x28, lsl #9
    add x10, x19, x10
    ret

L_d_generic_offdiag_mirror:
    lsl x8, x27, #3
    sub x8, x22, x8
    mov x9, #8
    cmp x8, #8
    csel x8, x8, x9, lo
    lsl x9, x28, #3
    sub x9, x22, x9
    mov x10, #8
    cmp x9, #8
    csel x9, x9, x10, lo
    mul x10, x27, x25
    add x10, x10, x28, lsl #9
    add x10, x19, x10
    mul x11, x28, x25
    add x11, x11, x27, lsl #9
    add x11, x19, x11
    mov x12, xzr
L_d_generic_offdiag_row:
    cmp x12, x8
    b.hs L_d_generic_offdiag_done
    add x13, x10, x12, lsl #3
    add x14, x11, x12, lsl #6
    mov x15, xzr
L_d_generic_offdiag_col:
    cmp x15, x9
    b.hs L_d_generic_offdiag_next_row
    ldr d0, [x13]
    str d0, [x14, x15, lsl #3]
    add x13, x13, #64
    add x15, x15, #1
    b L_d_generic_offdiag_col
L_d_generic_offdiag_next_row:
    add x12, x12, #1
    b L_d_generic_offdiag_row
L_d_generic_offdiag_done:
    ret

L_d_generic_diag_mirror_block:
    lsl x9, x28, #3
    sub x9, x22, x9
    mov x10, #8
    cmp x9, #8
    csel x9, x9, x10, lo
    mul x10, x27, x25
    add x10, x10, x28, lsl #9
    add x10, x19, x10
    mov x11, #1
L_d_generic_diag_i:
    cmp x11, x9
    b.hs L_d_generic_diag_done
    add x12, x10, x11, lsl #6
    mov x13, xzr
L_d_generic_diag_j:
    cmp x13, x11
    b.hs L_d_generic_diag_next_i
    add x14, x10, x13, lsl #6
    ldr d0, [x14, x11, lsl #3]
    str d0, [x12, x13, lsl #3]
    add x13, x13, #1
    b L_d_generic_diag_j
L_d_generic_diag_next_i:
    add x11, x11, #1
    b L_d_generic_diag_i
L_d_generic_diag_done:
    ret

L_d_syrk_generic:
    mov x5, xzr
    b L_d_syrk_generic_driver

L_d_synrk_generic:
    mov x5, #1
    b L_d_syrk_generic_driver
