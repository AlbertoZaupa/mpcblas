// spdinv_UUt_kernel_th16 / spdinv_UUt_kernel_nosym_th16
//
// Compute dst = U * U' where U is upper triangular, TH=16 tiled.
// void spdinv_UUt_kernel_th16(f32* dst, f32* U, u64 n);
// void spdinv_UUt_kernel_nosym_th16(f32* dst, f32* U, u64 n);

.text
    .globl _spdinv_UUt_kernel_th16
    .globl _spdinv_UUt_kernel_nosym_th16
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
// _spdinv_UUt_kernel_th16
// Symmetry-exploiting: compute lower triangle (bi >= bj), transpose-copy upper
// x0=dst, x1=U, x2=n
// ============================================================================
    .p2align 2
_spdinv_UUt_kernel_th16:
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

    // Transpose-copy if off-diagonal (bi != bj)
    cmp x23, x24
    b.eq L_sym_next_bj

    // dst_block(bj, bi) = dst + bj * tile_stride + bi * 1024
    mul x27, x24, x21
    lsl x28, x23, #10
    add x27, x27, x19
    add x27, x27, x28        // x27 = dst of transposed block

    // Scalar 16x16 transpose:
    // dst_T[col*64 + row*4] = src[row*64 + col*4]
    mov x10, xzr             // col = 0
L_sym_transpose_col:
    cmp x10, #16
    b.ge L_sym_next_bj

    // src_base = x26 + col*4
    lsl x11, x10, #2
    add x13, x26, x11

    // dst_base = x27 + col*64
    lsl x12, x10, #6
    add x14, x27, x12

    // Copy 16 elements: src[row*64] -> dst[row*4]
    ldr w2, [x13]
    str w2, [x14]
    ldr w2, [x13, #64]
    str w2, [x14, #4]
    ldr w2, [x13, #128]
    str w2, [x14, #8]
    ldr w2, [x13, #192]
    str w2, [x14, #12]
    ldr w2, [x13, #256]
    str w2, [x14, #16]
    ldr w2, [x13, #320]
    str w2, [x14, #20]
    ldr w2, [x13, #384]
    str w2, [x14, #24]
    ldr w2, [x13, #448]
    str w2, [x14, #28]
    ldr w2, [x13, #512]
    str w2, [x14, #32]
    ldr w2, [x13, #576]
    str w2, [x14, #36]
    ldr w2, [x13, #640]
    str w2, [x14, #40]
    ldr w2, [x13, #704]
    str w2, [x14, #44]
    ldr w2, [x13, #768]
    str w2, [x14, #48]
    ldr w2, [x13, #832]
    str w2, [x14, #52]
    ldr w2, [x13, #896]
    str w2, [x14, #56]
    ldr w2, [x13, #960]
    str w2, [x14, #60]

    add x10, x10, #1
    b L_sym_transpose_col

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
// _spdinv_UUt_kernel_nosym_th16
// Non-symmetry-exploiting version (all blocks)
// x0=dst, x1=U, x2=n
// ============================================================================
    .p2align 2
_spdinv_UUt_kernel_nosym_th16:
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
