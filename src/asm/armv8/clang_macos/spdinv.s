// spdinv_UUt_kernel_th16 / spdinv_UUt_kernel_nosym_th16
//
// Compute dst = U * U' where U is upper triangular, TH=16 tiled.
// void spdinv_UUt_kernel_th16(f32* dst, f32* U, u64 n);
// void spdinv_UUt_kernel_nosym_th16(f32* dst, f32* U, u64 n);

.text
    .globl _s_spdinv_UUt_kernel_th16
    .globl _s_spdinv_UUt_kernel_nosym_th16
    .p2align 2

// ============================================================================
// Shared 16x4 subtile kernel (inlined as a macro-like subroutine)
// Called via bl, returns via ret.
//
// Entry:
//   x13 = A pointer
//   x14 = B pointer (with subtile offset applied)
//   x15 = number of 16x16 k-blocks
//
// Returns accumulators in v0-v3 (col0), v4-v7 (col1),
// v16-v19 (col2), v20-v23 (col3).
// Clobbers v24-v28, x13, x14, x15.
// ============================================================================
    .p2align 2
_subtile_16x4_kernel:
    movi v0.4s, #0
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0
    movi v4.4s, #0
    movi v5.4s, #0
    movi v6.4s, #0
    movi v7.4s, #0
    movi v16.4s, #0
    movi v17.4s, #0
    movi v18.4s, #0
    movi v19.4s, #0
    movi v20.4s, #0
    movi v21.4s, #0
    movi v22.4s, #0
    movi v23.4s, #0

    .p2align 4
L_subtile_kblock_loop:
    // Process 16 k-steps within one 16x16 block

    // k=0
    ldp q24, q25, [x13]
    ldp q26, q27, [x13, #32]
    ldr q28, [x14]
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

    // k=1
    ldp q24, q25, [x13, #64]
    ldp q26, q27, [x13, #96]
    ldr q28, [x14, #64]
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

    // k=2
    ldp q24, q25, [x13, #128]
    ldp q26, q27, [x13, #160]
    ldr q28, [x14, #128]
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

    // k=3
    ldp q24, q25, [x13, #192]
    ldp q26, q27, [x13, #224]
    ldr q28, [x14, #192]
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

    // k=4
    ldp q24, q25, [x13, #256]
    ldp q26, q27, [x13, #288]
    ldr q28, [x14, #256]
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

    // k=5
    ldp q24, q25, [x13, #320]
    ldp q26, q27, [x13, #352]
    ldr q28, [x14, #320]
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

    // k=6
    ldp q24, q25, [x13, #384]
    ldp q26, q27, [x13, #416]
    ldr q28, [x14, #384]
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

    // k=7
    ldp q24, q25, [x13, #448]
    ldp q26, q27, [x13, #480]
    ldr q28, [x14, #448]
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

    // k=8
    ldp q24, q25, [x13, #512]
    ldp q26, q27, [x13, #544]
    ldr q28, [x14, #512]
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

    // k=9
    ldp q24, q25, [x13, #576]
    ldp q26, q27, [x13, #608]
    ldr q28, [x14, #576]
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

    // k=10
    ldp q24, q25, [x13, #640]
    ldp q26, q27, [x13, #672]
    ldr q28, [x14, #640]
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

    // k=11
    ldp q24, q25, [x13, #704]
    ldp q26, q27, [x13, #736]
    ldr q28, [x14, #704]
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

    // k=12
    ldp q24, q25, [x13, #768]
    ldp q26, q27, [x13, #800]
    ldr q28, [x14, #768]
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

    // k=13
    ldp q24, q25, [x13, #832]
    ldp q26, q27, [x13, #864]
    ldr q28, [x14, #832]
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

    // k=14
    ldp q24, q25, [x13, #896]
    ldp q26, q27, [x13, #928]
    ldr q28, [x14, #896]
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

    // k=15
    ldp q24, q25, [x13, #960]
    ldp q26, q27, [x13, #992]
    ldr q28, [x14, #960]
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

    add x13, x13, #1024      // A += block
    add x14, x14, #1024      // B += block
    sub x15, x15, #1
    cbnz x15, L_subtile_kblock_loop

    ret


// ============================================================================
// _s_spdinv_UUt_kernel_th16
// Symmetry-exploiting: compute lower triangle (bi >= bj), transpose-copy upper
// x0=dst, x1=U, x2=n
// ============================================================================
    .p2align 2
_s_spdinv_UUt_kernel_th16:
    // Save callee-saved registers
    stp x19, x20, [sp, #-112]!
    stp x21, x22, [sp, #16]
    stp x23, x24, [sp, #32]
    stp x25, x26, [sp, #48]
    stp x27, x28, [sp, #64]
    stp x29, x30, [sp, #80]

    // Stack layout for local vars
    // [sp+96] reserved for alignment

    mov x19, x0              // dst base
    mov x20, x1              // U base
    lsl x21, x2, #6          // tile_stride = n * 64
    lsr x22, x2, #4          // n_bar = n / 16

    mov x23, xzr             // bi = 0

L_sym_loop_bi:
    cmp x23, x22
    b.ge L_sym_done

    mov x24, xzr             // bj = 0

L_sym_loop_bj:
    cmp x24, x23
    b.gt L_sym_next_bi       // bj > bi -> done with this row

    // bk_start = bi (since bi >= bj)
    // num_k_blocks = n_bar - bi
    sub x25, x22, x23
    cbz x25, L_sym_next_bj

    // A_base = U + bi * tile_stride + bi * 1024
    mul x10, x23, x21
    lsl x11, x23, #10
    add x10, x10, x20
    add x10, x10, x11        // x10 = A_base

    // B_base = U + bj * tile_stride + bi * 1024
    mul x12, x24, x21
    add x12, x12, x20
    add x12, x12, x11        // x12 = B_base (same bi*1024 offset)

    // dst_block(bi, bj) = dst + bi * tile_stride + bj * 1024
    mul x26, x23, x21
    lsl x27, x24, #10
    add x26, x26, x19
    add x26, x26, x27        // x26 = dst_block_ptr

    // --- Subtile 0: columns 0-3 ---
    cmp x23, x24
    b.eq L_sym_diag_subtile0

    mov x13, x10
    mov x14, x12
    mov x15, x25
    bl _subtile_16x4_kernel
    stp q0, q1, [x26]
    stp q2, q3, [x26, #32]
    stp q4, q5, [x26, #64]
    stp q6, q7, [x26, #96]
    stp q16, q17, [x26, #128]
    stp q18, q19, [x26, #160]
    stp q20, q21, [x26, #192]
    stp q22, q23, [x26, #224]
    b L_sym_after_subtile0

L_sym_diag_subtile0:
    // Diagonal subtile 0 with triangular-aware first k-block:
    // rows 4..15 are zero for k=0..3, so skip those FMAs.
    movi v0.4s, #0
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0
    movi v4.4s, #0
    movi v5.4s, #0
    movi v6.4s, #0
    movi v7.4s, #0
    movi v16.4s, #0
    movi v17.4s, #0
    movi v18.4s, #0
    movi v19.4s, #0
    movi v20.4s, #0
    movi v21.4s, #0
    movi v22.4s, #0
    movi v23.4s, #0

    // k=0..3, keep only row chunk 0 (v0,v4,v16,v20).
    ldr q24, [x10]
    ldr q28, [x12]
    fmla v0.4s,  v24.4s, v28.s[0]
    fmla v4.4s,  v24.4s, v28.s[1]
    fmla v16.4s, v24.4s, v28.s[2]
    fmla v20.4s, v24.4s, v28.s[3]

    ldr q24, [x10, #64]
    ldr q28, [x12, #64]
    fmla v0.4s,  v24.4s, v28.s[0]
    fmla v4.4s,  v24.4s, v28.s[1]
    fmla v16.4s, v24.4s, v28.s[2]
    fmla v20.4s, v24.4s, v28.s[3]

    ldr q24, [x10, #128]
    ldr q28, [x12, #128]
    fmla v0.4s,  v24.4s, v28.s[0]
    fmla v4.4s,  v24.4s, v28.s[1]
    fmla v16.4s, v24.4s, v28.s[2]
    fmla v20.4s, v24.4s, v28.s[3]

    ldr q24, [x10, #192]
    ldr q28, [x12, #192]
    fmla v0.4s,  v24.4s, v28.s[0]
    fmla v4.4s,  v24.4s, v28.s[1]
    fmla v16.4s, v24.4s, v28.s[2]
    fmla v20.4s, v24.4s, v28.s[3]

    // k=4..15, full 16x4 update.
    ldp q24, q25, [x10, #256]
    ldp q26, q27, [x10, #288]
    ldr q28, [x12, #256]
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

    ldp q24, q25, [x10, #320]
    ldp q26, q27, [x10, #352]
    ldr q28, [x12, #320]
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

    ldp q24, q25, [x10, #384]
    ldp q26, q27, [x10, #416]
    ldr q28, [x12, #384]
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

    ldp q24, q25, [x10, #448]
    ldp q26, q27, [x10, #480]
    ldr q28, [x12, #448]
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

    ldp q24, q25, [x10, #512]
    ldp q26, q27, [x10, #544]
    ldr q28, [x12, #512]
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

    ldp q24, q25, [x10, #576]
    ldp q26, q27, [x10, #608]
    ldr q28, [x12, #576]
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

    ldp q24, q25, [x10, #640]
    ldp q26, q27, [x10, #672]
    ldr q28, [x12, #640]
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

    ldp q24, q25, [x10, #704]
    ldp q26, q27, [x10, #736]
    ldr q28, [x12, #704]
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

    ldp q24, q25, [x10, #768]
    ldp q26, q27, [x10, #800]
    ldr q28, [x12, #768]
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

    ldp q24, q25, [x10, #832]
    ldp q26, q27, [x10, #864]
    ldr q28, [x12, #832]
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

    ldp q24, q25, [x10, #896]
    ldp q26, q27, [x10, #928]
    ldr q28, [x12, #896]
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

    ldp q24, q25, [x10, #960]
    ldp q26, q27, [x10, #992]
    ldr q28, [x12, #960]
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

    // Store first-block contribution.
    stp q0, q1, [x26]
    stp q2, q3, [x26, #32]
    stp q4, q5, [x26, #64]
    stp q6, q7, [x26, #96]
    stp q16, q17, [x26, #128]
    stp q18, q19, [x26, #160]
    stp q20, q21, [x26, #192]
    stp q22, q23, [x26, #224]

    // Remaining k-blocks are dense; accumulate on top of first block.
    subs x9, x25, #1
    b.eq L_sym_after_subtile0

    add x13, x10, #1024
    add x14, x12, #1024
    mov x15, x9
    bl _subtile_16x4_kernel

    ldp q24, q25, [x26]
    fadd v0.4s, v0.4s, v24.4s
    fadd v1.4s, v1.4s, v25.4s
    ldp q24, q25, [x26, #32]
    fadd v2.4s, v2.4s, v24.4s
    fadd v3.4s, v3.4s, v25.4s
    ldp q24, q25, [x26, #64]
    fadd v4.4s, v4.4s, v24.4s
    fadd v5.4s, v5.4s, v25.4s
    ldp q24, q25, [x26, #96]
    fadd v6.4s, v6.4s, v24.4s
    fadd v7.4s, v7.4s, v25.4s
    ldp q24, q25, [x26, #128]
    fadd v16.4s, v16.4s, v24.4s
    fadd v17.4s, v17.4s, v25.4s
    ldp q24, q25, [x26, #160]
    fadd v18.4s, v18.4s, v24.4s
    fadd v19.4s, v19.4s, v25.4s
    ldp q24, q25, [x26, #192]
    fadd v20.4s, v20.4s, v24.4s
    fadd v21.4s, v21.4s, v25.4s
    ldp q24, q25, [x26, #224]
    fadd v22.4s, v22.4s, v24.4s
    fadd v23.4s, v23.4s, v25.4s

    stp q0, q1, [x26]
    stp q2, q3, [x26, #32]
    stp q4, q5, [x26, #64]
    stp q6, q7, [x26, #96]
    stp q16, q17, [x26, #128]
    stp q18, q19, [x26, #160]
    stp q20, q21, [x26, #192]
    stp q22, q23, [x26, #224]

L_sym_after_subtile0:
    // Diagonal blocks use a specialized path.
    cmp x23, x24
    b.eq L_sym_diag_block

L_sym_dense_tail:
    // dst_block(bj, bi) = dst + bj * tile_stride + bi * 1024
    mul x27, x24, x21
    lsl x28, x23, #10
    add x27, x27, x19
    add x27, x27, x28        // x27 = mirror block base

    // Transpose-store subtile 0 directly from accumulators.
    // row chunk 0 -> dst columns 0..3, rows 0..3
    trn1 v24.4s, v0.4s, v4.4s
    trn2 v25.4s, v0.4s, v4.4s
    trn1 v26.4s, v16.4s, v20.4s
    trn2 v27.4s, v16.4s, v20.4s
    trn1 v28.2d, v24.2d, v26.2d
    trn1 v29.2d, v25.2d, v27.2d
    trn2 v30.2d, v24.2d, v26.2d
    trn2 v31.2d, v25.2d, v27.2d
    str q28, [x27]
    str q29, [x27, #64]
    str q30, [x27, #128]
    str q31, [x27, #192]

    // row chunk 1 -> dst columns 4..7, rows 0..3
    trn1 v24.4s, v1.4s, v5.4s
    trn2 v25.4s, v1.4s, v5.4s
    trn1 v26.4s, v17.4s, v21.4s
    trn2 v27.4s, v17.4s, v21.4s
    trn1 v28.2d, v24.2d, v26.2d
    trn1 v29.2d, v25.2d, v27.2d
    trn2 v30.2d, v24.2d, v26.2d
    trn2 v31.2d, v25.2d, v27.2d
    str q28, [x27, #256]
    str q29, [x27, #320]
    str q30, [x27, #384]
    str q31, [x27, #448]

    // row chunk 2 -> dst columns 8..11, rows 0..3
    trn1 v24.4s, v2.4s, v6.4s
    trn2 v25.4s, v2.4s, v6.4s
    trn1 v26.4s, v18.4s, v22.4s
    trn2 v27.4s, v18.4s, v22.4s
    trn1 v28.2d, v24.2d, v26.2d
    trn1 v29.2d, v25.2d, v27.2d
    trn2 v30.2d, v24.2d, v26.2d
    trn2 v31.2d, v25.2d, v27.2d
    str q28, [x27, #512]
    str q29, [x27, #576]
    str q30, [x27, #640]
    str q31, [x27, #704]

    // row chunk 3 -> dst columns 12..15, rows 0..3
    trn1 v24.4s, v3.4s, v7.4s
    trn2 v25.4s, v3.4s, v7.4s
    trn1 v26.4s, v19.4s, v23.4s
    trn2 v27.4s, v19.4s, v23.4s
    trn1 v28.2d, v24.2d, v26.2d
    trn1 v29.2d, v25.2d, v27.2d
    trn2 v30.2d, v24.2d, v26.2d
    trn2 v31.2d, v25.2d, v27.2d
    str q28, [x27, #768]
    str q29, [x27, #832]
    str q30, [x27, #896]
    str q31, [x27, #960]

    // --- Subtile 1: columns 4-7 ---
    mov x13, x10
    add x14, x12, #16
    mov x15, x25
    bl _subtile_16x4_kernel
    stp q0, q1, [x26, #256]
    stp q2, q3, [x26, #288]
    stp q4, q5, [x26, #320]
    stp q6, q7, [x26, #352]
    stp q16, q17, [x26, #384]
    stp q18, q19, [x26, #416]
    stp q20, q21, [x26, #448]
    stp q22, q23, [x26, #480]

    // Transpose-store subtile 1 directly from accumulators (rows 4..7).
    trn1 v24.4s, v0.4s, v4.4s
    trn2 v25.4s, v0.4s, v4.4s
    trn1 v26.4s, v16.4s, v20.4s
    trn2 v27.4s, v16.4s, v20.4s
    trn1 v28.2d, v24.2d, v26.2d
    trn1 v29.2d, v25.2d, v27.2d
    trn2 v30.2d, v24.2d, v26.2d
    trn2 v31.2d, v25.2d, v27.2d
    str q28, [x27, #16]
    str q29, [x27, #80]
    str q30, [x27, #144]
    str q31, [x27, #208]

    trn1 v24.4s, v1.4s, v5.4s
    trn2 v25.4s, v1.4s, v5.4s
    trn1 v26.4s, v17.4s, v21.4s
    trn2 v27.4s, v17.4s, v21.4s
    trn1 v28.2d, v24.2d, v26.2d
    trn1 v29.2d, v25.2d, v27.2d
    trn2 v30.2d, v24.2d, v26.2d
    trn2 v31.2d, v25.2d, v27.2d
    str q28, [x27, #272]
    str q29, [x27, #336]
    str q30, [x27, #400]
    str q31, [x27, #464]

    trn1 v24.4s, v2.4s, v6.4s
    trn2 v25.4s, v2.4s, v6.4s
    trn1 v26.4s, v18.4s, v22.4s
    trn2 v27.4s, v18.4s, v22.4s
    trn1 v28.2d, v24.2d, v26.2d
    trn1 v29.2d, v25.2d, v27.2d
    trn2 v30.2d, v24.2d, v26.2d
    trn2 v31.2d, v25.2d, v27.2d
    str q28, [x27, #528]
    str q29, [x27, #592]
    str q30, [x27, #656]
    str q31, [x27, #720]

    trn1 v24.4s, v3.4s, v7.4s
    trn2 v25.4s, v3.4s, v7.4s
    trn1 v26.4s, v19.4s, v23.4s
    trn2 v27.4s, v19.4s, v23.4s
    trn1 v28.2d, v24.2d, v26.2d
    trn1 v29.2d, v25.2d, v27.2d
    trn2 v30.2d, v24.2d, v26.2d
    trn2 v31.2d, v25.2d, v27.2d
    str q28, [x27, #784]
    str q29, [x27, #848]
    str q30, [x27, #912]
    str q31, [x27, #976]

    // --- Subtile 2: columns 8-11 ---
    mov x13, x10
    add x14, x12, #32
    mov x15, x25
    bl _subtile_16x4_kernel
    stp q0, q1, [x26, #512]
    stp q2, q3, [x26, #544]
    stp q4, q5, [x26, #576]
    stp q6, q7, [x26, #608]
    stp q16, q17, [x26, #640]
    stp q18, q19, [x26, #672]
    stp q20, q21, [x26, #704]
    stp q22, q23, [x26, #736]

    // Transpose-store subtile 2 directly from accumulators (rows 8..11).
    trn1 v24.4s, v0.4s, v4.4s
    trn2 v25.4s, v0.4s, v4.4s
    trn1 v26.4s, v16.4s, v20.4s
    trn2 v27.4s, v16.4s, v20.4s
    trn1 v28.2d, v24.2d, v26.2d
    trn1 v29.2d, v25.2d, v27.2d
    trn2 v30.2d, v24.2d, v26.2d
    trn2 v31.2d, v25.2d, v27.2d
    str q28, [x27, #32]
    str q29, [x27, #96]
    str q30, [x27, #160]
    str q31, [x27, #224]

    trn1 v24.4s, v1.4s, v5.4s
    trn2 v25.4s, v1.4s, v5.4s
    trn1 v26.4s, v17.4s, v21.4s
    trn2 v27.4s, v17.4s, v21.4s
    trn1 v28.2d, v24.2d, v26.2d
    trn1 v29.2d, v25.2d, v27.2d
    trn2 v30.2d, v24.2d, v26.2d
    trn2 v31.2d, v25.2d, v27.2d
    str q28, [x27, #288]
    str q29, [x27, #352]
    str q30, [x27, #416]
    str q31, [x27, #480]

    trn1 v24.4s, v2.4s, v6.4s
    trn2 v25.4s, v2.4s, v6.4s
    trn1 v26.4s, v18.4s, v22.4s
    trn2 v27.4s, v18.4s, v22.4s
    trn1 v28.2d, v24.2d, v26.2d
    trn1 v29.2d, v25.2d, v27.2d
    trn2 v30.2d, v24.2d, v26.2d
    trn2 v31.2d, v25.2d, v27.2d
    str q28, [x27, #544]
    str q29, [x27, #608]
    str q30, [x27, #672]
    str q31, [x27, #736]

    trn1 v24.4s, v3.4s, v7.4s
    trn2 v25.4s, v3.4s, v7.4s
    trn1 v26.4s, v19.4s, v23.4s
    trn2 v27.4s, v19.4s, v23.4s
    trn1 v28.2d, v24.2d, v26.2d
    trn1 v29.2d, v25.2d, v27.2d
    trn2 v30.2d, v24.2d, v26.2d
    trn2 v31.2d, v25.2d, v27.2d
    str q28, [x27, #800]
    str q29, [x27, #864]
    str q30, [x27, #928]
    str q31, [x27, #992]

    // --- Subtile 3: columns 12-15 ---
    mov x13, x10
    add x14, x12, #48
    mov x15, x25
    bl _subtile_16x4_kernel
    stp q0, q1, [x26, #768]
    stp q2, q3, [x26, #800]
    stp q4, q5, [x26, #832]
    stp q6, q7, [x26, #864]
    stp q16, q17, [x26, #896]
    stp q18, q19, [x26, #928]
    stp q20, q21, [x26, #960]
    stp q22, q23, [x26, #992]

    // Transpose-store subtile 3 directly from accumulators (rows 12..15).
    trn1 v24.4s, v0.4s, v4.4s
    trn2 v25.4s, v0.4s, v4.4s
    trn1 v26.4s, v16.4s, v20.4s
    trn2 v27.4s, v16.4s, v20.4s
    trn1 v28.2d, v24.2d, v26.2d
    trn1 v29.2d, v25.2d, v27.2d
    trn2 v30.2d, v24.2d, v26.2d
    trn2 v31.2d, v25.2d, v27.2d
    str q28, [x27, #48]
    str q29, [x27, #112]
    str q30, [x27, #176]
    str q31, [x27, #240]

    trn1 v24.4s, v1.4s, v5.4s
    trn2 v25.4s, v1.4s, v5.4s
    trn1 v26.4s, v17.4s, v21.4s
    trn2 v27.4s, v17.4s, v21.4s
    trn1 v28.2d, v24.2d, v26.2d
    trn1 v29.2d, v25.2d, v27.2d
    trn2 v30.2d, v24.2d, v26.2d
    trn2 v31.2d, v25.2d, v27.2d
    str q28, [x27, #304]
    str q29, [x27, #368]
    str q30, [x27, #432]
    str q31, [x27, #496]

    trn1 v24.4s, v2.4s, v6.4s
    trn2 v25.4s, v2.4s, v6.4s
    trn1 v26.4s, v18.4s, v22.4s
    trn2 v27.4s, v18.4s, v22.4s
    trn1 v28.2d, v24.2d, v26.2d
    trn1 v29.2d, v25.2d, v27.2d
    trn2 v30.2d, v24.2d, v26.2d
    trn2 v31.2d, v25.2d, v27.2d
    str q28, [x27, #560]
    str q29, [x27, #624]
    str q30, [x27, #688]
    str q31, [x27, #752]

    trn1 v24.4s, v3.4s, v7.4s
    trn2 v25.4s, v3.4s, v7.4s
    trn1 v26.4s, v19.4s, v23.4s
    trn2 v27.4s, v19.4s, v23.4s
    trn1 v28.2d, v24.2d, v26.2d
    trn1 v29.2d, v25.2d, v27.2d
    trn2 v30.2d, v24.2d, v26.2d
    trn2 v31.2d, v25.2d, v27.2d
    str q28, [x27, #816]
    str q29, [x27, #880]
    str q30, [x27, #944]
    str q31, [x27, #1008]
    b L_sym_next_bj

L_sym_diag_block:
    // ------------------------------------------------------------------
    // Diagonal block fast path (bi == bj):
    // - computes only lower-block rows for subtiles 1/2/3
    // - exploits upper-triangular U for the first k-block by skipping
    //   early all-zero 4-step groups in those subtiles
    // ------------------------------------------------------------------

    // --- Subtile 1 (cols 4-7), row chunks 1..3 ---
    movi v4.4s, #0
    movi v5.4s, #0
    movi v6.4s, #0
    movi v7.4s, #0
    movi v16.4s, #0
    movi v17.4s, #0
    movi v18.4s, #0
    movi v19.4s, #0
    movi v20.4s, #0
    movi v21.4s, #0
    movi v22.4s, #0
    movi v23.4s, #0

    // First k-block (triangular): skip k=0..3 for this subtile.
    add x13, x10, #16

    // k=4
    ldr q25, [x10, #272]
    ldr q26, [x10, #288]
    ldr q27, [x10, #304]
    ldr q28, [x13, #256]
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

    // k=5
    ldr q25, [x10, #336]
    ldr q26, [x10, #352]
    ldr q27, [x10, #368]
    ldr q28, [x13, #320]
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

    // k=6
    ldr q25, [x10, #400]
    ldr q26, [x10, #416]
    ldr q27, [x10, #432]
    ldr q28, [x13, #384]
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

    // k=7
    ldr q25, [x10, #464]
    ldr q26, [x10, #480]
    ldr q27, [x10, #496]
    ldr q28, [x13, #448]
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

    // k=8..15
    ldr q25, [x10, #528]
    ldr q26, [x10, #544]
    ldr q27, [x10, #560]
    ldr q28, [x13, #512]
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

    ldr q25, [x10, #592]
    ldr q26, [x10, #608]
    ldr q27, [x10, #624]
    ldr q28, [x13, #576]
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

    ldr q25, [x10, #656]
    ldr q26, [x10, #672]
    ldr q27, [x10, #688]
    ldr q28, [x13, #640]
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

    ldr q25, [x10, #720]
    ldr q26, [x10, #736]
    ldr q27, [x10, #752]
    ldr q28, [x13, #704]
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

    ldr q25, [x10, #784]
    ldr q26, [x10, #800]
    ldr q27, [x10, #816]
    ldr q28, [x13, #768]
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

    ldr q25, [x10, #848]
    ldr q26, [x10, #864]
    ldr q27, [x10, #880]
    ldr q28, [x13, #832]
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

    ldr q25, [x10, #912]
    ldr q26, [x10, #928]
    ldr q27, [x10, #944]
    ldr q28, [x13, #896]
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

    ldr q25, [x10, #976]
    ldr q26, [x10, #992]
    ldr q27, [x10, #1008]
    ldr q28, [x13, #960]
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

    subs x9, x25, #1
    b.eq L_sym_diag_store_s1

    add x15, x10, #1024
    add x16, x10, #1040
    lsl x17, x9, #10
    add x17, x16, x17

    .p2align 4
L_sym_diag_kloop_s1:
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
    b.lo L_sym_diag_kloop_s1

L_sym_diag_store_s1:
    str q4,  [x26, #272]
    str q5,  [x26, #336]
    str q6,  [x26, #400]
    str q7,  [x26, #464]
    str q16, [x26, #288]
    str q17, [x26, #352]
    str q18, [x26, #416]
    str q19, [x26, #480]
    str q20, [x26, #304]
    str q21, [x26, #368]
    str q22, [x26, #432]
    str q23, [x26, #496]

    // --- Subtile 2 (cols 8-11), row chunks 2..3 ---
    movi v16.4s, #0
    movi v17.4s, #0
    movi v18.4s, #0
    movi v19.4s, #0
    movi v20.4s, #0
    movi v21.4s, #0
    movi v22.4s, #0
    movi v23.4s, #0

    add x13, x10, #32

    // k=8..11
    ldr q26, [x10, #544]
    ldr q27, [x10, #560]
    ldr q28, [x13, #512]
    fmla v16.4s, v26.4s, v28.s[0]
    fmla v17.4s, v26.4s, v28.s[1]
    fmla v18.4s, v26.4s, v28.s[2]
    fmla v19.4s, v26.4s, v28.s[3]
    fmla v20.4s, v27.4s, v28.s[0]
    fmla v21.4s, v27.4s, v28.s[1]
    fmla v22.4s, v27.4s, v28.s[2]
    fmla v23.4s, v27.4s, v28.s[3]

    ldr q26, [x10, #608]
    ldr q27, [x10, #624]
    ldr q28, [x13, #576]
    fmla v16.4s, v26.4s, v28.s[0]
    fmla v17.4s, v26.4s, v28.s[1]
    fmla v18.4s, v26.4s, v28.s[2]
    fmla v19.4s, v26.4s, v28.s[3]
    fmla v20.4s, v27.4s, v28.s[0]
    fmla v21.4s, v27.4s, v28.s[1]
    fmla v22.4s, v27.4s, v28.s[2]
    fmla v23.4s, v27.4s, v28.s[3]

    ldr q26, [x10, #672]
    ldr q27, [x10, #688]
    ldr q28, [x13, #640]
    fmla v16.4s, v26.4s, v28.s[0]
    fmla v17.4s, v26.4s, v28.s[1]
    fmla v18.4s, v26.4s, v28.s[2]
    fmla v19.4s, v26.4s, v28.s[3]
    fmla v20.4s, v27.4s, v28.s[0]
    fmla v21.4s, v27.4s, v28.s[1]
    fmla v22.4s, v27.4s, v28.s[2]
    fmla v23.4s, v27.4s, v28.s[3]

    ldr q26, [x10, #736]
    ldr q27, [x10, #752]
    ldr q28, [x13, #704]
    fmla v16.4s, v26.4s, v28.s[0]
    fmla v17.4s, v26.4s, v28.s[1]
    fmla v18.4s, v26.4s, v28.s[2]
    fmla v19.4s, v26.4s, v28.s[3]
    fmla v20.4s, v27.4s, v28.s[0]
    fmla v21.4s, v27.4s, v28.s[1]
    fmla v22.4s, v27.4s, v28.s[2]
    fmla v23.4s, v27.4s, v28.s[3]

    // k=12..15
    ldr q26, [x10, #800]
    ldr q27, [x10, #816]
    ldr q28, [x13, #768]
    fmla v16.4s, v26.4s, v28.s[0]
    fmla v17.4s, v26.4s, v28.s[1]
    fmla v18.4s, v26.4s, v28.s[2]
    fmla v19.4s, v26.4s, v28.s[3]
    fmla v20.4s, v27.4s, v28.s[0]
    fmla v21.4s, v27.4s, v28.s[1]
    fmla v22.4s, v27.4s, v28.s[2]
    fmla v23.4s, v27.4s, v28.s[3]

    ldr q26, [x10, #864]
    ldr q27, [x10, #880]
    ldr q28, [x13, #832]
    fmla v16.4s, v26.4s, v28.s[0]
    fmla v17.4s, v26.4s, v28.s[1]
    fmla v18.4s, v26.4s, v28.s[2]
    fmla v19.4s, v26.4s, v28.s[3]
    fmla v20.4s, v27.4s, v28.s[0]
    fmla v21.4s, v27.4s, v28.s[1]
    fmla v22.4s, v27.4s, v28.s[2]
    fmla v23.4s, v27.4s, v28.s[3]

    ldr q26, [x10, #928]
    ldr q27, [x10, #944]
    ldr q28, [x13, #896]
    fmla v16.4s, v26.4s, v28.s[0]
    fmla v17.4s, v26.4s, v28.s[1]
    fmla v18.4s, v26.4s, v28.s[2]
    fmla v19.4s, v26.4s, v28.s[3]
    fmla v20.4s, v27.4s, v28.s[0]
    fmla v21.4s, v27.4s, v28.s[1]
    fmla v22.4s, v27.4s, v28.s[2]
    fmla v23.4s, v27.4s, v28.s[3]

    ldr q26, [x10, #992]
    ldr q27, [x10, #1008]
    ldr q28, [x13, #960]
    fmla v16.4s, v26.4s, v28.s[0]
    fmla v17.4s, v26.4s, v28.s[1]
    fmla v18.4s, v26.4s, v28.s[2]
    fmla v19.4s, v26.4s, v28.s[3]
    fmla v20.4s, v27.4s, v28.s[0]
    fmla v21.4s, v27.4s, v28.s[1]
    fmla v22.4s, v27.4s, v28.s[2]
    fmla v23.4s, v27.4s, v28.s[3]

    subs x9, x25, #1
    b.eq L_sym_diag_store_s2

    add x15, x10, #1024
    add x16, x10, #1056
    lsl x17, x9, #10
    add x17, x16, x17

    .p2align 4
L_sym_diag_kloop_s2:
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
    b.lo L_sym_diag_kloop_s2

L_sym_diag_store_s2:
    str q16, [x26, #544]
    str q17, [x26, #608]
    str q18, [x26, #672]
    str q19, [x26, #736]
    str q20, [x26, #560]
    str q21, [x26, #624]
    str q22, [x26, #688]
    str q23, [x26, #752]

    // --- Subtile 3 (cols 12-15), row chunk 3 ---
    movi v20.4s, #0
    movi v21.4s, #0
    movi v22.4s, #0
    movi v23.4s, #0

    add x13, x10, #48

    // k=12..15
    ldr q27, [x10, #816]
    ldr q28, [x13, #768]
    fmla v20.4s, v27.4s, v28.s[0]
    fmla v21.4s, v27.4s, v28.s[1]
    fmla v22.4s, v27.4s, v28.s[2]
    fmla v23.4s, v27.4s, v28.s[3]

    ldr q27, [x10, #880]
    ldr q28, [x13, #832]
    fmla v20.4s, v27.4s, v28.s[0]
    fmla v21.4s, v27.4s, v28.s[1]
    fmla v22.4s, v27.4s, v28.s[2]
    fmla v23.4s, v27.4s, v28.s[3]

    ldr q27, [x10, #944]
    ldr q28, [x13, #896]
    fmla v20.4s, v27.4s, v28.s[0]
    fmla v21.4s, v27.4s, v28.s[1]
    fmla v22.4s, v27.4s, v28.s[2]
    fmla v23.4s, v27.4s, v28.s[3]

    ldr q27, [x10, #1008]
    ldr q28, [x13, #960]
    fmla v20.4s, v27.4s, v28.s[0]
    fmla v21.4s, v27.4s, v28.s[1]
    fmla v22.4s, v27.4s, v28.s[2]
    fmla v23.4s, v27.4s, v28.s[3]

    subs x9, x25, #1
    b.eq L_sym_diag_store_s3

    add x15, x10, #1024
    add x16, x10, #1072
    lsl x17, x9, #10
    add x17, x16, x17

    .p2align 4
L_sym_diag_kloop_s3:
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
    b.lo L_sym_diag_kloop_s3

L_sym_diag_store_s3:
    str q20, [x26, #816]
    str q21, [x26, #880]
    str q22, [x26, #944]
    str q23, [x26, #1008]

    // Mirror strictly upper 4x4 blocks via fixed 4x4 transposes.
    // (0,1) <- transpose(1,0)
    ldr q0, [x26, #16]
    ldr q1, [x26, #80]
    ldr q2, [x26, #144]
    ldr q3, [x26, #208]
    trn1 v24.4s, v0.4s, v1.4s
    trn2 v25.4s, v0.4s, v1.4s
    trn1 v26.4s, v2.4s, v3.4s
    trn2 v27.4s, v2.4s, v3.4s
    trn1 v0.2d, v24.2d, v26.2d
    trn1 v1.2d, v25.2d, v27.2d
    trn2 v2.2d, v24.2d, v26.2d
    trn2 v3.2d, v25.2d, v27.2d
    str q0, [x26, #256]
    str q1, [x26, #320]
    str q2, [x26, #384]
    str q3, [x26, #448]

    // (0,2) <- transpose(2,0)
    ldr q0, [x26, #32]
    ldr q1, [x26, #96]
    ldr q2, [x26, #160]
    ldr q3, [x26, #224]
    trn1 v24.4s, v0.4s, v1.4s
    trn2 v25.4s, v0.4s, v1.4s
    trn1 v26.4s, v2.4s, v3.4s
    trn2 v27.4s, v2.4s, v3.4s
    trn1 v0.2d, v24.2d, v26.2d
    trn1 v1.2d, v25.2d, v27.2d
    trn2 v2.2d, v24.2d, v26.2d
    trn2 v3.2d, v25.2d, v27.2d
    str q0, [x26, #512]
    str q1, [x26, #576]
    str q2, [x26, #640]
    str q3, [x26, #704]

    // (0,3) <- transpose(3,0)
    ldr q0, [x26, #48]
    ldr q1, [x26, #112]
    ldr q2, [x26, #176]
    ldr q3, [x26, #240]
    trn1 v24.4s, v0.4s, v1.4s
    trn2 v25.4s, v0.4s, v1.4s
    trn1 v26.4s, v2.4s, v3.4s
    trn2 v27.4s, v2.4s, v3.4s
    trn1 v0.2d, v24.2d, v26.2d
    trn1 v1.2d, v25.2d, v27.2d
    trn2 v2.2d, v24.2d, v26.2d
    trn2 v3.2d, v25.2d, v27.2d
    str q0, [x26, #768]
    str q1, [x26, #832]
    str q2, [x26, #896]
    str q3, [x26, #960]

    // (1,2) <- transpose(2,1)
    ldr q0, [x26, #288]
    ldr q1, [x26, #352]
    ldr q2, [x26, #416]
    ldr q3, [x26, #480]
    trn1 v24.4s, v0.4s, v1.4s
    trn2 v25.4s, v0.4s, v1.4s
    trn1 v26.4s, v2.4s, v3.4s
    trn2 v27.4s, v2.4s, v3.4s
    trn1 v0.2d, v24.2d, v26.2d
    trn1 v1.2d, v25.2d, v27.2d
    trn2 v2.2d, v24.2d, v26.2d
    trn2 v3.2d, v25.2d, v27.2d
    str q0, [x26, #528]
    str q1, [x26, #592]
    str q2, [x26, #656]
    str q3, [x26, #720]

    // (1,3) <- transpose(3,1)
    ldr q0, [x26, #304]
    ldr q1, [x26, #368]
    ldr q2, [x26, #432]
    ldr q3, [x26, #496]
    trn1 v24.4s, v0.4s, v1.4s
    trn2 v25.4s, v0.4s, v1.4s
    trn1 v26.4s, v2.4s, v3.4s
    trn2 v27.4s, v2.4s, v3.4s
    trn1 v0.2d, v24.2d, v26.2d
    trn1 v1.2d, v25.2d, v27.2d
    trn2 v2.2d, v24.2d, v26.2d
    trn2 v3.2d, v25.2d, v27.2d
    str q0, [x26, #784]
    str q1, [x26, #848]
    str q2, [x26, #912]
    str q3, [x26, #976]

    // (2,3) <- transpose(3,2)
    ldr q0, [x26, #560]
    ldr q1, [x26, #624]
    ldr q2, [x26, #688]
    ldr q3, [x26, #752]
    trn1 v24.4s, v0.4s, v1.4s
    trn2 v25.4s, v0.4s, v1.4s
    trn1 v26.4s, v2.4s, v3.4s
    trn2 v27.4s, v2.4s, v3.4s
    trn1 v0.2d, v24.2d, v26.2d
    trn1 v1.2d, v25.2d, v27.2d
    trn2 v2.2d, v24.2d, v26.2d
    trn2 v3.2d, v25.2d, v27.2d
    str q0, [x26, #800]
    str q1, [x26, #864]
    str q2, [x26, #928]
    str q3, [x26, #992]

    b L_sym_next_bj

L_sym_post_compute:
    b L_sym_next_bj

L_sym_next_bj:
    add x24, x24, #1
    b L_sym_loop_bj

L_sym_next_bi:
    add x23, x23, #1
    b L_sym_loop_bi

L_sym_done:
    ldp x29, x30, [sp, #80]
    ldp x27, x28, [sp, #64]
    ldp x25, x26, [sp, #48]
    ldp x23, x24, [sp, #32]
    ldp x21, x22, [sp, #16]
    ldp x19, x20, [sp], #112
    ret


// ============================================================================
// _s_spdinv_UUt_kernel_nosym_th16
// Non-symmetry-exploiting version (all blocks)
// x0=dst, x1=U, x2=n
// ============================================================================
    .p2align 2
_s_spdinv_UUt_kernel_nosym_th16:
    stp x19, x20, [sp, #-112]!
    stp x21, x22, [sp, #16]
    stp x23, x24, [sp, #32]
    stp x25, x26, [sp, #48]
    stp x27, x28, [sp, #64]
    stp x29, x30, [sp, #80]

    mov x19, x0
    mov x20, x1
    lsl x21, x2, #6          // tile_stride
    lsr x22, x2, #4          // n_bar

    mov x23, xzr             // bi = 0

L_nosym_loop_bi:
    cmp x23, x22
    b.ge L_nosym_done

    mov x24, xzr             // bj = 0

L_nosym_loop_bj:
    cmp x24, x22
    b.ge L_nosym_next_bi

    // bk_start = max(bi, bj)
    cmp x23, x24
    csel x25, x23, x24, ge   // x25 = max(bi, bj)

    // num_k_blocks = n_bar - bk_start
    sub x25, x22, x25
    cbz x25, L_nosym_next_bj

    // bk_start_val for offset
    cmp x23, x24
    csel x28, x23, x24, ge

    // A_base = U + bi * tile_stride + bk_start * 1024
    mul x10, x23, x21
    lsl x11, x28, #10
    add x10, x10, x20
    add x10, x10, x11

    // B_base = U + bj * tile_stride + bk_start * 1024
    mul x12, x24, x21
    add x12, x12, x20
    add x12, x12, x11

    // dst_block = dst + bi * tile_stride + bj * 1024
    mul x26, x23, x21
    lsl x27, x24, #10
    add x26, x26, x19
    add x26, x26, x27

    // 4 subtiles
    mov x13, x10
    mov x14, x12
    mov x15, x25
    bl _subtile_16x4_kernel
    stp q0, q1, [x26]
    stp q2, q3, [x26, #32]
    stp q4, q5, [x26, #64]
    stp q6, q7, [x26, #96]
    stp q16, q17, [x26, #128]
    stp q18, q19, [x26, #160]
    stp q20, q21, [x26, #192]
    stp q22, q23, [x26, #224]

    mov x13, x10
    add x14, x12, #16
    mov x15, x25
    bl _subtile_16x4_kernel
    stp q0, q1, [x26, #256]
    stp q2, q3, [x26, #288]
    stp q4, q5, [x26, #320]
    stp q6, q7, [x26, #352]
    stp q16, q17, [x26, #384]
    stp q18, q19, [x26, #416]
    stp q20, q21, [x26, #448]
    stp q22, q23, [x26, #480]

    mov x13, x10
    add x14, x12, #32
    mov x15, x25
    bl _subtile_16x4_kernel
    stp q0, q1, [x26, #512]
    stp q2, q3, [x26, #544]
    stp q4, q5, [x26, #576]
    stp q6, q7, [x26, #608]
    stp q16, q17, [x26, #640]
    stp q18, q19, [x26, #672]
    stp q20, q21, [x26, #704]
    stp q22, q23, [x26, #736]

    mov x13, x10
    add x14, x12, #48
    mov x15, x25
    bl _subtile_16x4_kernel
    stp q0, q1, [x26, #768]
    stp q2, q3, [x26, #800]
    stp q4, q5, [x26, #832]
    stp q6, q7, [x26, #864]
    stp q16, q17, [x26, #896]
    stp q18, q19, [x26, #928]
    stp q20, q21, [x26, #960]
    stp q22, q23, [x26, #992]

L_nosym_next_bj:
    add x24, x24, #1
    b L_nosym_loop_bj

L_nosym_next_bi:
    add x23, x23, #1
    b L_nosym_loop_bi

L_nosym_done:
    ldp x29, x30, [sp, #80]
    ldp x27, x28, [sp, #64]
    ldp x25, x26, [sp, #48]
    ldp x23, x24, [sp, #32]
    ldp x21, x22, [sp, #16]
    ldp x19, x20, [sp], #112
    ret

// ============================================================================
// fp64 TH=8 SPDINV kernel helpers
// ============================================================================
    .globl _d_spdinv_UUt_kernel_th8
    .p2align 2

// --------------------------------------------------------------------------
// _d_subtile_8x4_kernel
// Dense 8x4 microkernel over nk 8x8 k-blocks.
// Entry: x13=A, x14=B (subtile offset already applied), x15=nk
// Return accumulators:
//   col0: v0-v3, col1: v4-v7, col2: v16-v19, col3: v20-v23
// Clobbers v24-v29, x9, x16, x17, x13, x14, x15
// --------------------------------------------------------------------------
    .p2align 2
_d_subtile_8x4_kernel:
    eor v0.16b, v0.16b, v0.16b
    eor v1.16b, v1.16b, v1.16b
    eor v2.16b, v2.16b, v2.16b
    eor v3.16b, v3.16b, v3.16b
    eor v4.16b, v4.16b, v4.16b
    eor v5.16b, v5.16b, v5.16b
    eor v6.16b, v6.16b, v6.16b
    eor v7.16b, v7.16b, v7.16b
    eor v16.16b, v16.16b, v16.16b
    eor v17.16b, v17.16b, v17.16b
    eor v18.16b, v18.16b, v18.16b
    eor v19.16b, v19.16b, v19.16b
    eor v20.16b, v20.16b, v20.16b
    eor v21.16b, v21.16b, v21.16b
    eor v22.16b, v22.16b, v22.16b
    eor v23.16b, v23.16b, v23.16b

    cbz x15, L_dsub8x4_ret

L_dsub8x4_block_loop:
    mov x16, x13
    mov x17, x14
    mov x9, #8

L_dsub8x4_k_loop:
    ldp q24, q25, [x16]
    ldp q26, q27, [x16, #32]
    ldp q28, q29, [x17]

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

    add x16, x16, #64
    add x17, x17, #64
    subs x9, x9, #1
    b.ne L_dsub8x4_k_loop

    mov x13, x16
    mov x14, x17
    subs x15, x15, #1
    b.ne L_dsub8x4_block_loop

L_dsub8x4_ret:
    ret


// --------------------------------------------------------------------------
// _d_subtile_4x4_kernel
// Dense 4x4 microkernel over nk 8x8 k-blocks.
// Entry: x13=A(4 rows), x14=B(4 rows), x15=nk
// Return accumulators:
//   col0: v0-v1, col1: v2-v3, col2: v4-v5, col3: v6-v7
// Clobbers v24-v29, x9, x16, x17, x13, x14, x15
// --------------------------------------------------------------------------
    .p2align 2
_d_subtile_4x4_kernel:
    eor v0.16b, v0.16b, v0.16b
    eor v1.16b, v1.16b, v1.16b
    eor v2.16b, v2.16b, v2.16b
    eor v3.16b, v3.16b, v3.16b
    eor v4.16b, v4.16b, v4.16b
    eor v5.16b, v5.16b, v5.16b
    eor v6.16b, v6.16b, v6.16b
    eor v7.16b, v7.16b, v7.16b

    cbz x15, L_dsub4x4_ret

L_dsub4x4_block_loop:
    mov x16, x13
    mov x17, x14
    mov x9, #8

L_dsub4x4_k_loop:
    ldp q24, q25, [x16]
    ldp q28, q29, [x17]

    fmla v0.2d, v24.2d, v28.d[0]
    fmla v1.2d, v25.2d, v28.d[0]

    fmla v2.2d, v24.2d, v28.d[1]
    fmla v3.2d, v25.2d, v28.d[1]

    fmla v4.2d, v24.2d, v29.d[0]
    fmla v5.2d, v25.2d, v29.d[0]

    fmla v6.2d, v24.2d, v29.d[1]
    fmla v7.2d, v25.2d, v29.d[1]

    add x16, x16, #64
    add x17, x17, #64
    subs x9, x9, #1
    b.ne L_dsub4x4_k_loop

    mov x13, x16
    mov x14, x17
    subs x15, x15, #1
    b.ne L_dsub4x4_block_loop

L_dsub4x4_ret:
    ret


// --------------------------------------------------------------------------
// _d_subtile_4x4_kernel_skip4_first
// 4x4 kernel with triangular-aware first block:
// - first k-block processes only k=4..7 (k=0..3 are zero for rows 4..7)
// - remaining blocks are dense.
// Entry: x13=A(4 rows), x14=B(4 rows), x15=nk
// Return accumulators in v0-v7.
// --------------------------------------------------------------------------
    .p2align 2
_d_subtile_4x4_kernel_skip4_first:
    eor v0.16b, v0.16b, v0.16b
    eor v1.16b, v1.16b, v1.16b
    eor v2.16b, v2.16b, v2.16b
    eor v3.16b, v3.16b, v3.16b
    eor v4.16b, v4.16b, v4.16b
    eor v5.16b, v5.16b, v5.16b
    eor v6.16b, v6.16b, v6.16b
    eor v7.16b, v7.16b, v7.16b

    cbz x15, L_dsub4x4s_ret

    // First block: k=4..7 only
    add x16, x13, #256
    add x17, x14, #256
    mov x9, #4

L_dsub4x4s_kfirst:
    ldp q24, q25, [x16]
    ldp q28, q29, [x17]

    fmla v0.2d, v24.2d, v28.d[0]
    fmla v1.2d, v25.2d, v28.d[0]

    fmla v2.2d, v24.2d, v28.d[1]
    fmla v3.2d, v25.2d, v28.d[1]

    fmla v4.2d, v24.2d, v29.d[0]
    fmla v5.2d, v25.2d, v29.d[0]

    fmla v6.2d, v24.2d, v29.d[1]
    fmla v7.2d, v25.2d, v29.d[1]

    add x16, x16, #64
    add x17, x17, #64
    subs x9, x9, #1
    b.ne L_dsub4x4s_kfirst

    subs x15, x15, #1
    b.eq L_dsub4x4s_ret

    mov x13, x16
    mov x14, x17

L_dsub4x4s_block_loop:
    mov x16, x13
    mov x17, x14
    mov x9, #8

L_dsub4x4s_k_loop:
    ldp q24, q25, [x16]
    ldp q28, q29, [x17]

    fmla v0.2d, v24.2d, v28.d[0]
    fmla v1.2d, v25.2d, v28.d[0]

    fmla v2.2d, v24.2d, v28.d[1]
    fmla v3.2d, v25.2d, v28.d[1]

    fmla v4.2d, v24.2d, v29.d[0]
    fmla v5.2d, v25.2d, v29.d[0]

    fmla v6.2d, v24.2d, v29.d[1]
    fmla v7.2d, v25.2d, v29.d[1]

    add x16, x16, #64
    add x17, x17, #64
    subs x9, x9, #1
    b.ne L_dsub4x4s_k_loop

    mov x13, x16
    mov x14, x17
    subs x15, x15, #1
    b.ne L_dsub4x4s_block_loop

L_dsub4x4s_ret:
    ret


// ============================================================================
// _d_spdinv_UUt_kernel_th8
// Symmetry-exploiting fp64 TH=8 kernel: dst = U * U', U upper-triangular.
// x0=dst, x1=U, x2=n
// ============================================================================
    .p2align 2
_d_spdinv_UUt_kernel_th8:
    stp x19, x20, [sp, #-112]!
    stp x21, x22, [sp, #16]
    stp x23, x24, [sp, #32]
    stp x25, x26, [sp, #48]
    stp x27, x28, [sp, #64]
    stp x29, x30, [sp, #80]

    mov x19, x0              // dst base
    mov x20, x1              // U base
    lsl x21, x2, #6          // tile_stride = n * 64 bytes
    lsr x22, x2, #3          // n_bar = n / 8

    mov x23, xzr             // bi = 0

L_dsp_bi_loop:
    cmp x23, x22
    b.ge L_dsp_done

    mov x24, xzr             // bj = 0

L_dsp_bj_loop:
    cmp x24, x23
    b.gt L_dsp_next_bi

    // num_k_blocks = n_bar - bi (we only process lower triangle blocks)
    sub x25, x22, x23
    cbz x25, L_dsp_next_bj

    // A_base = U + bi * tile_stride + bi * 512
    mul x10, x23, x21
    lsl x11, x23, #9
    add x10, x10, x20
    add x10, x10, x11

    // B_base = U + bj * tile_stride + bi * 512
    mul x12, x24, x21
    add x12, x12, x20
    add x12, x12, x11

    // dst_block(bi, bj)
    mul x26, x23, x21
    lsl x27, x24, #9
    add x26, x26, x19
    add x26, x26, x27

    cmp x23, x24
    b.eq L_dsp_diag_block

    // ------------------------------------------------------------------
    // Off-diagonal block: two dense 8x4 subtiles + transpose mirror.
    // ------------------------------------------------------------------

    // Subtile 0 (cols 0..3)
    mov x13, x10
    mov x14, x12
    mov x15, x25
    bl _d_subtile_8x4_kernel

    stp q0, q1, [x26]
    stp q2, q3, [x26, #32]
    stp q4, q5, [x26, #64]
    stp q6, q7, [x26, #96]
    stp q16, q17, [x26, #128]
    stp q18, q19, [x26, #160]
    stp q20, q21, [x26, #192]
    stp q22, q23, [x26, #224]

    // Mirror block base dst_block(bj, bi)
    mul x27, x24, x21
    lsl x28, x23, #9
    add x27, x27, x19
    add x27, x27, x28

    // Transpose subtile 0 -> mirror rows 0..3
    trn1 v24.2d, v0.2d, v4.2d
    trn2 v25.2d, v0.2d, v4.2d
    trn1 v26.2d, v16.2d, v20.2d
    trn2 v27.2d, v16.2d, v20.2d
    stp q24, q26, [x27]
    stp q25, q27, [x27, #64]

    trn1 v24.2d, v1.2d, v5.2d
    trn2 v25.2d, v1.2d, v5.2d
    trn1 v26.2d, v17.2d, v21.2d
    trn2 v27.2d, v17.2d, v21.2d
    stp q24, q26, [x27, #128]
    stp q25, q27, [x27, #192]

    trn1 v24.2d, v2.2d, v6.2d
    trn2 v25.2d, v2.2d, v6.2d
    trn1 v26.2d, v18.2d, v22.2d
    trn2 v27.2d, v18.2d, v22.2d
    stp q24, q26, [x27, #256]
    stp q25, q27, [x27, #320]

    trn1 v24.2d, v3.2d, v7.2d
    trn2 v25.2d, v3.2d, v7.2d
    trn1 v26.2d, v19.2d, v23.2d
    trn2 v27.2d, v19.2d, v23.2d
    stp q24, q26, [x27, #384]
    stp q25, q27, [x27, #448]

    // Subtile 1 (cols 4..7)
    mov x13, x10
    add x14, x12, #32
    mov x15, x25
    bl _d_subtile_8x4_kernel

    stp q0, q1, [x26, #256]
    stp q2, q3, [x26, #288]
    stp q4, q5, [x26, #320]
    stp q6, q7, [x26, #352]
    stp q16, q17, [x26, #384]
    stp q18, q19, [x26, #416]
    stp q20, q21, [x26, #448]
    stp q22, q23, [x26, #480]

    // Transpose subtile 1 -> mirror rows 4..7
    trn1 v24.2d, v0.2d, v4.2d
    trn2 v25.2d, v0.2d, v4.2d
    trn1 v26.2d, v16.2d, v20.2d
    trn2 v27.2d, v16.2d, v20.2d
    stp q24, q26, [x27, #32]
    stp q25, q27, [x27, #96]

    trn1 v24.2d, v1.2d, v5.2d
    trn2 v25.2d, v1.2d, v5.2d
    trn1 v26.2d, v17.2d, v21.2d
    trn2 v27.2d, v17.2d, v21.2d
    stp q24, q26, [x27, #160]
    stp q25, q27, [x27, #224]

    trn1 v24.2d, v2.2d, v6.2d
    trn2 v25.2d, v2.2d, v6.2d
    trn1 v26.2d, v18.2d, v22.2d
    trn2 v27.2d, v18.2d, v22.2d
    stp q24, q26, [x27, #288]
    stp q25, q27, [x27, #352]

    trn1 v24.2d, v3.2d, v7.2d
    trn2 v25.2d, v3.2d, v7.2d
    trn1 v26.2d, v19.2d, v23.2d
    trn2 v27.2d, v19.2d, v23.2d
    stp q24, q26, [x27, #416]
    stp q25, q27, [x27, #480]

    b L_dsp_next_bj

L_dsp_diag_block:
    // ------------------------------------------------------------------
    // Diagonal 8x8 block split into 4x4 subblocks:
    //   [C00  C01]
    //   [C10  C11]
    // We compute C00, C10, C11 and mirror C01 = C10'.
    // C10 and C11 exploit upper-triangular first block (skip k=0..3).
    // ------------------------------------------------------------------

    // C00: rows 0..3, cols 0..3 (dense 4x4)
    mov x13, x10
    mov x14, x12
    mov x15, x25
    bl _d_subtile_4x4_kernel

    stp q0, q1, [x26]
    stp q2, q3, [x26, #64]
    stp q4, q5, [x26, #128]
    stp q6, q7, [x26, #192]

    // C10: rows 4..7, cols 0..3 (triangular-aware first block)
    add x13, x10, #32
    mov x14, x12
    mov x15, x25
    bl _d_subtile_4x4_kernel_skip4_first

    stp q0, q1, [x26, #32]
    stp q2, q3, [x26, #96]
    stp q4, q5, [x26, #160]
    stp q6, q7, [x26, #224]

    // C01 = C10' (rows 0..3, cols 4..7)
    trn1 v24.2d, v0.2d, v2.2d
    trn2 v25.2d, v0.2d, v2.2d
    trn1 v26.2d, v4.2d, v6.2d
    trn2 v27.2d, v4.2d, v6.2d
    trn1 v28.2d, v1.2d, v3.2d
    trn2 v29.2d, v1.2d, v3.2d
    trn1 v30.2d, v5.2d, v7.2d
    trn2 v31.2d, v5.2d, v7.2d

    stp q24, q26, [x26, #256]
    stp q25, q27, [x26, #320]
    stp q28, q30, [x26, #384]
    stp q29, q31, [x26, #448]

    // C11: rows 4..7, cols 4..7 (triangular-aware first block)
    add x13, x10, #32
    add x14, x12, #32
    mov x15, x25
    bl _d_subtile_4x4_kernel_skip4_first

    stp q0, q1, [x26, #288]
    stp q2, q3, [x26, #352]
    stp q4, q5, [x26, #416]
    stp q6, q7, [x26, #480]

L_dsp_next_bj:
    add x24, x24, #1
    b L_dsp_bj_loop

L_dsp_next_bi:
    add x23, x23, #1
    b L_dsp_bi_loop

L_dsp_done:
    ldp x29, x30, [sp, #80]
    ldp x27, x28, [sp, #64]
    ldp x25, x26, [sp, #48]
    ldp x23, x24, [sp, #32]
    ldp x21, x22, [sp, #16]
    ldp x19, x20, [sp], #112
    ret
