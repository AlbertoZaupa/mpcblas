.text
    .globl _s_fma_mm_nt_8x8_th8
    .globl _s_fma_mm_nt_16x4_th16
    .globl _d_fma_mm_nt_8x4_th8
    .globl _s_rank16_update
    .p2align 2

// ============================================================================
// _s_fma_mm_nt_16x4_th16
// C += A * B'   (NT matmul with TH=16 tiling)
// x0=C, x1=A, x2=B, x3=n, x4=m, x5=k
//
// Microkernel: 16x4 output tile.  For each (A row-block, B col-block)
// we split the 16x16 output into 4 subtiles of 4 B-columns each.
//
// Each subtile uses 16 ACCumulators: v0-v3 (col0), v4-v7 (col1),
// v16-v19 (col2), v20-v23 (col3).
// Scratch: v24-v27 (A loads), v28 (B loads).
// ============================================================================
    .p2align 2
_s_fma_mm_nt_16x4_th16:
    cbz x4, L_s16_public_ret
    cbz x5, L_s16_public_ret
    cbz x6, L_s16_hybrid
    tst x4, #15
    b.ne L_s16_hybrid
    tst x5, #15
    b.ne L_s16_hybrid
    b _s_fma_mm_nt_16x4_th16_core

L_s16_public_ret:
    ret

L_s16_hybrid:
    stp x19, x20, [sp, #-96]!
    stp x21, x22, [sp, #16]
    stp x23, x24, [sp, #32]
    stp x25, x26, [sp, #48]
    stp x27, x28, [sp, #64]
    stp x29, x30, [sp, #80]

    mov x19, x0              // dst row-tile pointer
    mov x20, x1              // C row-tile pointer
    mov x21, x2              // A row-tile pointer
    mov x22, x3              // B base pointer
    mov x23, x4              // rows remaining
    mov x24, x5              // m
    mov x25, x6              // k
    and x26, x5, #0xfffffffffffffff0  // full_m = floor(m / 16) * 16
    lsl x27, x5, #6          // C/dst row-tile stride = m * 16 * sizeof(f32)
    lsl x28, x6, #6          // A/B row-tile stride = k * 16 * sizeof(f32)

L_s16_h_row:
    cmp x23, #16
    b.lo L_s16_h_tail_row

    cbz x25, L_s16_h_full_row_edge_all
    cbz x26, L_s16_h_full_row_edge_all

    mov x0, x19
    mov x1, x20
    mov x2, x21
    mov x3, x22
    mov x4, #16
    mov x5, x26
    mov x6, x25
    bl _s_fma_mm_nt_16x4_th16_core

    cmp x26, x24
    b.eq L_s16_h_row_done

    lsl x7, x26, #6
    add x0, x19, x7
    add x1, x20, x7
    mul x7, x26, x25
    lsl x7, x7, #2
    add x3, x22, x7
    mov x2, x21
    mov x4, #16
    sub x5, x24, x26
    mov x6, x25
    bl L_s_fma_mm_nt_edge_th16
    b L_s16_h_row_done

L_s16_h_full_row_edge_all:
    mov x0, x19
    mov x1, x20
    mov x2, x21
    mov x3, x22
    mov x4, #16
    mov x5, x24
    mov x6, x25
    bl L_s_fma_mm_nt_edge_th16

L_s16_h_row_done:
    add x19, x19, x27
    add x20, x20, x27
    add x21, x21, x28
    subs x23, x23, #16
    b.hi L_s16_h_row
    b L_s16_h_done

L_s16_h_tail_row:
    mov x0, x19
    mov x1, x20
    mov x2, x21
    mov x3, x22
    mov x4, x23
    mov x5, x24
    mov x6, x25
    bl L_s_fma_mm_nt_edge_th16

L_s16_h_done:
    ldp x29, x30, [sp, #80]
    ldp x27, x28, [sp, #64]
    ldp x25, x26, [sp, #48]
    ldp x23, x24, [sp, #32]
    ldp x21, x22, [sp, #16]
    ldp x19, x20, [sp], #96
    ret

_s_fma_mm_nt_16x4_th16_core:
    stp x19, x20, [sp, #-16]!
    mov x19, x1
    mov x1, x2
    mov x2, x3
    mov x3, x4
    mov x4, x5
    mov x5, x6
    // Save callee-saved v8-v15 (we use them for subtiles 1-3 context)
    // Actually, we process subtiles sequentially and only need v0-v7,v16-v23
    // which are all caller-saved. No need to save v8-v15.

    // Compute C_end = C + n * m * 4
    mul x6, x3, x4
    lsl x6, x6, #2
    add x6, x0, x6           // x6 = C_end

    // Compute B_end = B + m * k * 4
    mul x7, x4, x5
    lsl x7, x7, #2
    add x7, x2, x7           // x7 = B_end

    // k_bytes = k * 4 (size of k floats)
    lsl x5, x5, #2           // x5 = k * 4
    // k_stride = k * 64 (stride between TH=16 tiles)
    lsl x8, x5, #4           // x8 = k * 64

    .p2align 4
L_RowloopA_16x4:
    mov x9, x2               // Reset B_ptr to beginning of B

    .p2align 4
L_TileloopB_16x4:
    // Process one 16x16 output block as 4 subtiles of 4 B-columns.

    // --- Subtile 0 (B cols 0-3) ---
    mov x10, x9               // B_ptr (points to col0 of tile)
    mov x11, x1               // A_ptr

    // Load C subtile (4 cols × 16 rows = 16 q-regs)
    ldp q0, q1, [x19]          // col0: rows 0-7
    ldp q2, q3, [x19, #32]     // col0: rows 8-15
    ldp q4, q5, [x19, #64]     // col1: rows 0-7
    ldp q6, q7, [x19, #96]     // col1: rows 8-15
    ldp q16, q17, [x19, #128]  // col2: rows 0-7
    ldp q18, q19, [x19, #160]  // col2: rows 8-15
    ldp q20, q21, [x19, #192]  // col3: rows 0-7
    ldp q22, q23, [x19, #224]  // col3: rows 8-15

    mov x12, xzr

    .p2align 4
L_Kloop_s0:
    // Load A column (16 floats = 4 q-regs)
    ldp q24, q25, [x11]
    ldp q26, q27, [x11, #32]
    // Load B row (4 floats from subtile cols 0-3)
    ldr q28, [x10]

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

    add x11, x11, #64
    add x10, x10, #64
    add x12, x12, #4
    cmp x12, x5
    b.lt L_Kloop_s0

    // Store C subtile 0
    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    stp q4, q5, [x0, #64]
    stp q6, q7, [x0, #96]
    stp q16, q17, [x0, #128]
    stp q18, q19, [x0, #160]
    stp q20, q21, [x0, #192]
    stp q22, q23, [x0, #224]

    // --- Subtile 1 (B cols 4-7) ---
    add x10, x9, #16          // B_ptr offset to col4 of tile
    mov x11, x1

    ldp q0, q1, [x19, #256]
    ldp q2, q3, [x19, #288]
    ldp q4, q5, [x19, #320]
    ldp q6, q7, [x19, #352]
    ldp q16, q17, [x19, #384]
    ldp q18, q19, [x19, #416]
    ldp q20, q21, [x19, #448]
    ldp q22, q23, [x19, #480]

    mov x12, xzr

    .p2align 4
L_Kloop_s1:
    ldp q24, q25, [x11]
    ldp q26, q27, [x11, #32]
    ldr q28, [x10]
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
    add x11, x11, #64
    add x10, x10, #64
    add x12, x12, #4
    cmp x12, x5
    b.lt L_Kloop_s1

    stp q0, q1, [x0, #256]
    stp q2, q3, [x0, #288]
    stp q4, q5, [x0, #320]
    stp q6, q7, [x0, #352]
    stp q16, q17, [x0, #384]
    stp q18, q19, [x0, #416]
    stp q20, q21, [x0, #448]
    stp q22, q23, [x0, #480]

    // --- Subtile 2 (B cols 8-11) ---
    add x10, x9, #32
    mov x11, x1

    ldp q0, q1, [x19, #512]
    ldp q2, q3, [x19, #544]
    ldp q4, q5, [x19, #576]
    ldp q6, q7, [x19, #608]
    ldp q16, q17, [x19, #640]
    ldp q18, q19, [x19, #672]
    ldp q20, q21, [x19, #704]
    ldp q22, q23, [x19, #736]

    mov x12, xzr

    .p2align 4
L_Kloop_s2:
    ldp q24, q25, [x11]
    ldp q26, q27, [x11, #32]
    ldr q28, [x10]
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
    add x11, x11, #64
    add x10, x10, #64
    add x12, x12, #4
    cmp x12, x5
    b.lt L_Kloop_s2

    stp q0, q1, [x0, #512]
    stp q2, q3, [x0, #544]
    stp q4, q5, [x0, #576]
    stp q6, q7, [x0, #608]
    stp q16, q17, [x0, #640]
    stp q18, q19, [x0, #672]
    stp q20, q21, [x0, #704]
    stp q22, q23, [x0, #736]

    // --- Subtile 3 (B cols 12-15) ---
    add x10, x9, #48
    mov x11, x1

    ldp q0, q1, [x19, #768]
    ldp q2, q3, [x19, #800]
    ldp q4, q5, [x19, #832]
    ldp q6, q7, [x19, #864]
    ldp q16, q17, [x19, #896]
    ldp q18, q19, [x19, #928]
    ldp q20, q21, [x19, #960]
    ldp q22, q23, [x19, #992]

    mov x12, xzr

    .p2align 4
L_Kloop_s3:
    ldp q24, q25, [x11]
    ldp q26, q27, [x11, #32]
    ldr q28, [x10]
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
    add x11, x11, #64
    add x10, x10, #64
    add x12, x12, #4
    cmp x12, x5
    b.lt L_Kloop_s3

    stp q0, q1, [x0, #768]
    stp q2, q3, [x0, #800]
    stp q4, q5, [x0, #832]
    stp q6, q7, [x0, #864]
    stp q16, q17, [x0, #896]
    stp q18, q19, [x0, #928]
    stp q20, q21, [x0, #960]
    stp q22, q23, [x0, #992]

    // Advance B to next tile and C past 16x16 block
    add x9, x9, x8           // B += k * 64
    add x0, x0, #1024        // C += 16x16 * 4 bytes
    add x19, x19, #1024      // C_src += 16x16 * 4 bytes

    cmp x9, x7               // B_ptr < B_end?
    b.lt L_TileloopB_16x4

    // Move to next A tile
    add x1, x1, x8           // A += k * 64

    cmp x0, x6               // C < C_end?
    b.lt L_RowloopA_16x4

    ldp x19, x20, [sp], #16
    ret


// Vector cleanup for one TH=8 f64 row tile.  Computes the physical tile height
// and relies on the padded row storage for partial row tiles.
// x0=dst row tile, x1=C row tile, x2=A row tile, x3=B row tile base,
// x4=valid rows in A/C/dst tile, x5=logical B/C columns, x6=k.
L_d_fma_mm_nt_edge_th8:
    cbz x4, L_d_edge8_ret
    cbz x5, L_d_edge8_ret

    mov x7, x5               // columns remaining
    mov x8, x3               // current B tile
    mov x9, x0               // current dst column-tile
    mov x10, x1              // current C column-tile

L_d_edge8_coltile:
    mov x11, #8
    cmp x7, #8
    csel x11, x7, x11, lo    // columns in this B tile
    mov x12, xzr             // column within current tile

L_d_edge8_col:
    cmp x12, x11
    b.hs L_d_edge8_next_coltile

    lsl x13, x12, #6         // column stride = 8 * sizeof(f64)
    add x14, x10, x13        // C column pointer
    add x15, x9, x13         // dst column pointer
    add x16, x8, x12, lsl #3 // B row pointer at k=0

    ldp q0, q1, [x14]
    ldp q2, q3, [x14, #32]
    cbz x6, L_d_edge8_store

    mov x0, x2               // A column pointer at k=0
    mov x1, x16              // B row pointer at k=0
    mov x3, x6               // k counter

L_d_edge8_k:
    ldp q4, q5, [x0]
    ldp q6, q7, [x0, #32]
    ldr d16, [x1]
    fmla v0.2d, v4.2d, v16.d[0]
    fmla v1.2d, v5.2d, v16.d[0]
    fmla v2.2d, v6.2d, v16.d[0]
    fmla v3.2d, v7.2d, v16.d[0]
    add x0, x0, #64
    add x1, x1, #64
    subs x3, x3, #1
    b.ne L_d_edge8_k

L_d_edge8_store:
    stp q0, q1, [x15]
    stp q2, q3, [x15, #32]
    add x12, x12, #1
    b L_d_edge8_col

L_d_edge8_next_coltile:
    sub x7, x7, x11
    cbz x7, L_d_edge8_ret
    add x9, x9, #512
    add x10, x10, #512
    lsl x12, x6, #6
    add x8, x8, x12
    b L_d_edge8_coltile

L_d_edge8_ret:
    ret


// Vector cleanup for one TH=16 f32 row tile.  Computes the physical tile height
// and relies on the padded row storage for partial row tiles.
// x0=dst row tile, x1=C row tile, x2=A row tile, x3=B row tile base,
// x4=valid rows in A/C/dst tile, x5=logical B/C columns, x6=k.
L_s_fma_mm_nt_edge_th16:
    cbz x4, L_s_edge16_ret
    cbz x5, L_s_edge16_ret
    cmp x4, #4
    b.ls L_s_edge16_rows4
    cmp x4, #8
    b.ls L_s_edge16_rows8

    mov x7, x5               // columns remaining
    mov x8, x3               // current B tile
    mov x9, x0               // current dst column-tile
    mov x10, x1              // current C column-tile

L_s_edge16_coltile:
    mov x11, #16
    cmp x7, #16
    csel x11, x7, x11, lo    // columns in this B tile
    mov x17, x11             // preserve tile column count
    mov x12, xzr             // column within current tile

L_s_edge16_4col:
    cmp x11, #4
    b.lo L_s_edge16_1col

    lsl x13, x12, #6         // column stride = 16 * sizeof(f32)
    add x14, x10, x13        // C column pointer
    add x15, x9, x13         // dst column pointer
    add x16, x8, x12, lsl #2 // B row pointer at k=0

    ldp q0, q1, [x14]
    ldp q2, q3, [x14, #32]
    ldp q4, q5, [x14, #64]
    ldp q6, q7, [x14, #96]
    ldp q16, q17, [x14, #128]
    ldp q18, q19, [x14, #160]
    ldp q20, q21, [x14, #192]
    ldp q22, q23, [x14, #224]
    cbz x6, L_s_edge16_store4

    mov x0, x2               // A column pointer at k=0
    mov x1, x16              // B row pointer at k=0
    mov x3, x6               // k counter

L_s_edge16_k4:
    ldp q24, q25, [x0]
    ldp q26, q27, [x0, #32]
    ldr q28, [x1]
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
    add x0, x0, #64
    add x1, x1, #64
    subs x3, x3, #1
    b.ne L_s_edge16_k4

L_s_edge16_store4:
    stp q0, q1, [x15]
    stp q2, q3, [x15, #32]
    stp q4, q5, [x15, #64]
    stp q6, q7, [x15, #96]
    stp q16, q17, [x15, #128]
    stp q18, q19, [x15, #160]
    stp q20, q21, [x15, #192]
    stp q22, q23, [x15, #224]
    add x12, x12, #4
    sub x11, x11, #4
    b L_s_edge16_4col

L_s_edge16_1col:
    cbz x11, L_s_edge16_next_coltile

    lsl x13, x12, #6
    add x14, x10, x13
    add x15, x9, x13
    add x16, x8, x12, lsl #2

    ldp q0, q1, [x14]
    ldp q2, q3, [x14, #32]
    cbz x6, L_s_edge16_store1

    mov x0, x2
    mov x1, x16
    mov x3, x6

L_s_edge16_k1:
    ldp q4, q5, [x0]
    ldp q6, q7, [x0, #32]
    ldr s16, [x1]
    fmla v0.4s, v4.4s, v16.s[0]
    fmla v1.4s, v5.4s, v16.s[0]
    fmla v2.4s, v6.4s, v16.s[0]
    fmla v3.4s, v7.4s, v16.s[0]
    add x0, x0, #64
    add x1, x1, #64
    subs x3, x3, #1
    b.ne L_s_edge16_k1

L_s_edge16_store1:
    stp q0, q1, [x15]
    stp q2, q3, [x15, #32]
    add x12, x12, #1
    subs x11, x11, #1
    b.ne L_s_edge16_1col

L_s_edge16_next_coltile:
    sub x7, x7, x17
    cbz x7, L_s_edge16_ret
    add x9, x9, #1024
    add x10, x10, #1024
    lsl x12, x6, #6
    add x8, x8, x12
    b L_s_edge16_coltile

L_s_edge16_ret:
    ret

L_s_edge16_rows4:
    mov x7, x5
    mov x8, x3
    mov x9, x0
    mov x10, x1

L_s_edge16_r4_coltile:
    mov x11, #16
    cmp x7, #16
    csel x11, x7, x11, lo
    mov x17, x11
    mov x12, xzr

L_s_edge16_r4_4col:
    cmp x11, #4
    b.lo L_s_edge16_r4_1col

    lsl x13, x12, #6
    add x14, x10, x13
    add x15, x9, x13
    add x16, x8, x12, lsl #2

    ldr q0, [x14]
    ldr q1, [x14, #64]
    ldr q2, [x14, #128]
    ldr q3, [x14, #192]
    cbz x6, L_s_edge16_r4_store4

    mov x0, x2
    mov x1, x16
    mov x3, x6

L_s_edge16_r4_k4:
    ldr q24, [x0]
    ldr q28, [x1]
    fmla v0.4s, v24.4s, v28.s[0]
    fmla v1.4s, v24.4s, v28.s[1]
    fmla v2.4s, v24.4s, v28.s[2]
    fmla v3.4s, v24.4s, v28.s[3]
    add x0, x0, #64
    add x1, x1, #64
    subs x3, x3, #1
    b.ne L_s_edge16_r4_k4

L_s_edge16_r4_store4:
    str q0, [x15]
    str q1, [x15, #64]
    str q2, [x15, #128]
    str q3, [x15, #192]
    add x12, x12, #4
    sub x11, x11, #4
    b L_s_edge16_r4_4col

L_s_edge16_r4_1col:
    cbz x11, L_s_edge16_r4_next_coltile

    lsl x13, x12, #6
    add x14, x10, x13
    add x15, x9, x13
    add x16, x8, x12, lsl #2

    ldr q0, [x14]
    cbz x6, L_s_edge16_r4_store1

    mov x0, x2
    mov x1, x16
    mov x3, x6

L_s_edge16_r4_k1:
    ldr q24, [x0]
    ldr s16, [x1]
    fmla v0.4s, v24.4s, v16.s[0]
    add x0, x0, #64
    add x1, x1, #64
    subs x3, x3, #1
    b.ne L_s_edge16_r4_k1

L_s_edge16_r4_store1:
    str q0, [x15]
    add x12, x12, #1
    subs x11, x11, #1
    b.ne L_s_edge16_r4_1col

L_s_edge16_r4_next_coltile:
    sub x7, x7, x17
    cbz x7, L_s_edge16_ret
    add x9, x9, #1024
    add x10, x10, #1024
    lsl x12, x6, #6
    add x8, x8, x12
    b L_s_edge16_r4_coltile

L_s_edge16_rows8:
    mov x7, x5
    mov x8, x3
    mov x9, x0
    mov x10, x1

L_s_edge16_r8_coltile:
    mov x11, #16
    cmp x7, #16
    csel x11, x7, x11, lo
    mov x17, x11
    mov x12, xzr

L_s_edge16_r8_4col:
    cmp x11, #4
    b.lo L_s_edge16_r8_1col

    lsl x13, x12, #6
    add x14, x10, x13
    add x15, x9, x13
    add x16, x8, x12, lsl #2

    ldp q0, q1, [x14]
    ldp q2, q3, [x14, #64]
    ldp q4, q5, [x14, #128]
    ldp q6, q7, [x14, #192]
    cbz x6, L_s_edge16_r8_store4

    mov x0, x2
    mov x1, x16
    mov x3, x6

L_s_edge16_r8_k4:
    ldp q24, q25, [x0]
    ldr q28, [x1]
    fmla v0.4s, v24.4s, v28.s[0]
    fmla v1.4s, v25.4s, v28.s[0]
    fmla v2.4s, v24.4s, v28.s[1]
    fmla v3.4s, v25.4s, v28.s[1]
    fmla v4.4s, v24.4s, v28.s[2]
    fmla v5.4s, v25.4s, v28.s[2]
    fmla v6.4s, v24.4s, v28.s[3]
    fmla v7.4s, v25.4s, v28.s[3]
    add x0, x0, #64
    add x1, x1, #64
    subs x3, x3, #1
    b.ne L_s_edge16_r8_k4

L_s_edge16_r8_store4:
    stp q0, q1, [x15]
    stp q2, q3, [x15, #64]
    stp q4, q5, [x15, #128]
    stp q6, q7, [x15, #192]
    add x12, x12, #4
    sub x11, x11, #4
    b L_s_edge16_r8_4col

L_s_edge16_r8_1col:
    cbz x11, L_s_edge16_r8_next_coltile

    lsl x13, x12, #6
    add x14, x10, x13
    add x15, x9, x13
    add x16, x8, x12, lsl #2

    ldp q0, q1, [x14]
    cbz x6, L_s_edge16_r8_store1

    mov x0, x2
    mov x1, x16
    mov x3, x6

L_s_edge16_r8_k1:
    ldp q24, q25, [x0]
    ldr s16, [x1]
    fmla v0.4s, v24.4s, v16.s[0]
    fmla v1.4s, v25.4s, v16.s[0]
    add x0, x0, #64
    add x1, x1, #64
    subs x3, x3, #1
    b.ne L_s_edge16_r8_k1

L_s_edge16_r8_store1:
    stp q0, q1, [x15]
    add x12, x12, #1
    subs x11, x11, #1
    b.ne L_s_edge16_r8_1col

L_s_edge16_r8_next_coltile:
    sub x7, x7, x17
    cbz x7, L_s_edge16_ret
    add x9, x9, #1024
    add x10, x10, #1024
    lsl x12, x6, #6
    add x8, x8, x12
    b L_s_edge16_r8_coltile


// ============================================================================
// _s_rank16_update
// B -= X * L'  (rank-16 blocked update for TRSM)
// x0=B_slice, x1=X_slice, x2=L_slice, x3=nbx, x4=ncols, x5=Ts
//
// Triple nested loop:
//   j over full TH-column L blocks (0..ncols/16-1)
//     i over X blocks (0..nbx-1)
//       c over 4-column groups (0,4,8,12)
//   then scalar-column epilogue over ncols % 16 columns
//
// Inner kernel: 16x4 -= 16x16 * 16x4' fully unrolled
// Accumulators: v0-v3 (col c+0), v4-v7 (col c+1),
//               v16-v19 (col c+2), v20-v23 (col c+3)
// Scratch: v24-v27 (X column), v28 (L broadcast)
// ============================================================================
    .p2align 2
_s_rank16_update:
    // Save callee-saved registers
    stp x19, x20, [sp, #-96]!
    stp x21, x22, [sp, #16]
    stp x23, x24, [sp, #32]
    stp x25, x26, [sp, #48]
    stp x27, x28, [sp, #64]
    stp x29, x30, [sp, #80]

    mov x19, x0              // x19 = ptr_Bi (base of B)
    mov x20, x1              // x20 = ptr_Xi (base of X)
    mov x21, x2              // x21 = ptr_Li (base of L)
    mov x22, x3              // x22 = nb_X
    and x29, x4, #15         // x29 = tail columns
    lsr x23, x4, #4          // x23 = full TH-column blocks
    lsl x24, x5, #2          // x24 = TS_bytes = Ts * 4

    mov x25, xzr             // j = 0

L_rank16_j:
    cmp x25, x23
    b.ge L_rank16_end

    // L_j = ptr_Li + j * TS_bytes
    mul x10, x25, x24
    add x10, x21, x10        // x10 = L_j ptr

    // B_col_j_offset = j * 1024
    lsl x26, x25, #10        // x26 = j * 1024

    mov x27, xzr             // i = 0

L_rank16_i:
    cmp x27, x22
    b.ge L_rank16_end_i

    // X_i = ptr_Xi + i * TS_bytes
    mul x11, x27, x24
    add x11, x20, x11        // x11 = X_i ptr

    // B_ij = ptr_Bi + i * TS_bytes + j * 1024
    add x12, x19, x11
    sub x12, x12, x20        // x12 = ptr_Bi + i*TS_bytes
    add x12, x12, x26        // x12 = B_ij ptr

    mov x28, xzr             // c = 0

L_rank16_c:
    cmp x28, #16
    b.ge L_rank16_end_c

    // B_ij_c = B_ij + c * 64
    lsl x13, x28, #6
    add x14, x12, x13        // x14 = B_ij + c*64

    // Column offset for L = c * 4
    lsl x15, x28, #2

    // Load 4 columns of B at rows [c..c+3] of the 16x16 output block
    // Each column is 16 floats = 4 q-regs
    ldp q0, q1, [x14]        // col c+0, rows 0-7
    ldp q2, q3, [x14, #32]   // col c+0, rows 8-15
    ldp q4, q5, [x14, #64]   // col c+1, rows 0-7
    ldp q6, q7, [x14, #96]   // col c+1, rows 8-15
    ldp q16, q17, [x14, #128] // col c+2, rows 0-7
    ldp q18, q19, [x14, #160] // col c+2, rows 8-15
    ldp q20, q21, [x14, #192] // col c+3, rows 0-7
    ldp q22, q23, [x14, #224] // col c+3, rows 8-15

    // x16 = L_j + c_byte_offset
    add x16, x10, x15

    // Fully unrolled k=0..15
    // For each k: load X col k (4 q-regs at x11 + k*64), load L[k,c..c+3] (1 q-reg), 16 FMLS

    // k=0
    ldp q24, q25, [x11]
    ldp q26, q27, [x11, #32]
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

    // k=1
    ldp q24, q25, [x11, #64]
    ldp q26, q27, [x11, #96]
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

    // k=2
    ldp q24, q25, [x11, #128]
    ldp q26, q27, [x11, #160]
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

    // k=3
    ldp q24, q25, [x11, #192]
    ldp q26, q27, [x11, #224]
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

    // k=4
    ldp q24, q25, [x11, #256]
    ldp q26, q27, [x11, #288]
    ldr q28, [x16, #256]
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

    // k=5
    ldp q24, q25, [x11, #320]
    ldp q26, q27, [x11, #352]
    ldr q28, [x16, #320]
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

    // k=6
    ldp q24, q25, [x11, #384]
    ldp q26, q27, [x11, #416]
    ldr q28, [x16, #384]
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

    // k=7
    ldp q24, q25, [x11, #448]
    ldp q26, q27, [x11, #480]
    ldr q28, [x16, #448]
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

    // k=8
    ldp q24, q25, [x11, #512]
    ldp q26, q27, [x11, #544]
    ldr q28, [x16, #512]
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

    // k=9
    ldp q24, q25, [x11, #576]
    ldp q26, q27, [x11, #608]
    ldr q28, [x16, #576]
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

    // k=10
    ldp q24, q25, [x11, #640]
    ldp q26, q27, [x11, #672]
    ldr q28, [x16, #640]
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

    // k=11
    ldp q24, q25, [x11, #704]
    ldp q26, q27, [x11, #736]
    ldr q28, [x16, #704]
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

    // k=12
    ldp q24, q25, [x11, #768]
    ldp q26, q27, [x11, #800]
    ldr q28, [x16, #768]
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

    // k=13
    ldp q24, q25, [x11, #832]
    ldp q26, q27, [x11, #864]
    ldr q28, [x16, #832]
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

    // k=14
    ldp q24, q25, [x11, #896]
    ldp q26, q27, [x11, #928]
    ldr q28, [x16, #896]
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

    // k=15
    ldp q24, q25, [x11, #960]
    ldp q26, q27, [x11, #992]
    ldr q28, [x16, #960]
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

    // Store results back
    stp q0, q1, [x14]
    stp q2, q3, [x14, #32]
    stp q4, q5, [x14, #64]
    stp q6, q7, [x14, #96]
    stp q16, q17, [x14, #128]
    stp q18, q19, [x14, #160]
    stp q20, q21, [x14, #192]
    stp q22, q23, [x14, #224]

    add x28, x28, #4
    b L_rank16_c

L_rank16_end_c:
    add x27, x27, #1
    b L_rank16_i

L_rank16_end_i:
    add x25, x25, #1
    b L_rank16_j

L_rank16_end:
    cbz x29, L_rank16_restore

    // Tail columns after the full 16-column blocks.  This updates only the
    // actual trailing columns, so it is safe when matrix columns are not padded.
    mul x10, x23, x24
    add x10, x21, x10        // x10 = L tail tile
    lsl x26, x23, #10        // x26 = B tail column offset
    mov x27, xzr             // i = 0

L_rank16_tail_i:
    cmp x27, x22
    b.ge L_rank16_restore

    mul x11, x27, x24
    add x12, x19, x11
    add x12, x12, x26        // x12 = B_i tail base
    add x11, x20, x11        // x11 = X_i
    mov x28, xzr             // c = 0

L_rank16_tail_col:
    cmp x28, x29
    b.ge L_rank16_tail_next_i

    sub x15, x29, x28
    cmp x15, #4
    b.lt L_rank16_tail_scalar_col

    lsl x13, x28, #6
    add x14, x12, x13        // B column
    lsl x13, x28, #2
    add x16, x10, x13        // L column coefficients

    ldp q0, q1, [x14]
    ldp q2, q3, [x14, #32]
    ldp q4, q5, [x14, #64]
    ldp q6, q7, [x14, #96]
    ldp q16, q17, [x14, #128]
    ldp q18, q19, [x14, #160]
    ldp q20, q21, [x14, #192]
    ldp q22, q23, [x14, #224]

    mov x15, xzr
L_rank16_tail4_k:
    lsl x17, x15, #6
    add x0, x11, x17
    add x1, x16, x17
    ldp q24, q25, [x0]
    ldp q26, q27, [x0, #32]
    ldr q28, [x1]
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
    add x15, x15, #1
    cmp x15, #16
    b.lt L_rank16_tail4_k

    stp q0, q1, [x14]
    stp q2, q3, [x14, #32]
    stp q4, q5, [x14, #64]
    stp q6, q7, [x14, #96]
    stp q16, q17, [x14, #128]
    stp q18, q19, [x14, #160]
    stp q20, q21, [x14, #192]
    stp q22, q23, [x14, #224]
    add x28, x28, #4
    b L_rank16_tail_col

L_rank16_tail_scalar_col:
    lsl x13, x28, #6
    add x14, x12, x13        // B column
    lsl x13, x28, #2
    add x16, x10, x13        // L column coefficients

    ldp q0, q1, [x14]
    ldp q2, q3, [x14, #32]

    mov x15, xzr
L_rank16_tail_k:
    lsl x17, x15, #6
    add x0, x11, x17
    add x1, x16, x17
    ldp q24, q25, [x0]
    ldp q26, q27, [x0, #32]
    ldr s28, [x1]
    fmls v0.4s, v24.4s, v28.s[0]
    fmls v1.4s, v25.4s, v28.s[0]
    fmls v2.4s, v26.4s, v28.s[0]
    fmls v3.4s, v27.4s, v28.s[0]
    add x15, x15, #1
    cmp x15, #16
    b.lt L_rank16_tail_k

    stp q0, q1, [x14]
    stp q2, q3, [x14, #32]
    add x28, x28, #1
    b L_rank16_tail_col

L_rank16_tail_next_i:
    add x27, x27, #1
    b L_rank16_tail_i

L_rank16_restore:
    ldp x29, x30, [sp, #80]
    ldp x27, x28, [sp, #64]
    ldp x25, x26, [sp, #48]
    ldp x23, x24, [sp, #32]
    ldp x21, x22, [sp, #16]
    ldp x19, x20, [sp], #96
    ret


// ============================================================================
// _s_fma_mm_nt_8x8_th8
// C += A * B'   (TH=8)
// x0=C, x1=A, x2=B, x3=n, x4=m, x5=k
// ============================================================================
_s_fma_mm_nt_8x8_th8:
    cbz x4, L_s8_public_ret
    cbz x5, L_s8_public_ret
    cbz x6, L_s8_hybrid
    tst x4, #7
    b.ne L_s8_hybrid
    tst x5, #7
    b.ne L_s8_hybrid
    b _s_fma_mm_nt_8x8_th8_core

L_s8_public_ret:
    ret

L_s8_hybrid:
    stp x19, x20, [sp, #-96]!
    stp x21, x22, [sp, #16]
    stp x23, x24, [sp, #32]
    stp x25, x26, [sp, #48]
    stp x27, x28, [sp, #64]
    stp x29, x30, [sp, #80]

    mov x19, x0              // dst row-tile pointer
    mov x20, x1              // C row-tile pointer
    mov x21, x2              // A row-tile pointer
    mov x22, x3              // B base pointer
    mov x23, x4              // rows remaining
    mov x24, x5              // m
    mov x25, x6              // k
    and x26, x5, #0xfffffffffffffff8  // full_m = floor(m / 8) * 8
    lsl x27, x5, #5          // C/dst row-tile stride = m * 8 * sizeof(f32)
    lsl x28, x6, #5          // A/B row-tile stride = k * 8 * sizeof(f32)

L_s8_h_row:
    cmp x23, #8
    b.lo L_s8_h_tail_row

    cbz x25, L_s8_h_full_row_edge_all
    cbz x26, L_s8_h_full_row_edge_all

    mov x0, x19
    mov x1, x20
    mov x2, x21
    mov x3, x22
    mov x4, #8
    mov x5, x26
    mov x6, x25
    bl _s_fma_mm_nt_8x8_th8_core

    cmp x26, x24
    b.eq L_s8_h_row_done

    lsl x7, x26, #5
    add x0, x19, x7
    add x1, x20, x7
    mul x7, x26, x25
    lsl x7, x7, #2
    add x3, x22, x7
    mov x2, x21
    mov x4, #8
    sub x5, x24, x26
    mov x6, x25
    bl L_s_fma_mm_nt_edge_th8
    b L_s8_h_row_done

L_s8_h_full_row_edge_all:
    mov x0, x19
    mov x1, x20
    mov x2, x21
    mov x3, x22
    mov x4, #8
    mov x5, x24
    mov x6, x25
    bl L_s_fma_mm_nt_edge_th8

L_s8_h_row_done:
    add x19, x19, x27
    add x20, x20, x27
    add x21, x21, x28
    subs x23, x23, #8
    b.hi L_s8_h_row
    b L_s8_h_done

L_s8_h_tail_row:
    cbz x25, L_s8_h_tail_row_edge_all
    cbz x26, L_s8_h_tail_row_edge_all

    mov x0, x19
    mov x1, x20
    mov x2, x21
    mov x3, x22
    mov x4, #8
    mov x5, x26
    mov x6, x25
    bl _s_fma_mm_nt_8x8_th8_core

    cmp x26, x24
    b.eq L_s8_h_done

    lsl x7, x26, #5
    add x0, x19, x7
    add x1, x20, x7
    mul x7, x26, x25
    lsl x7, x7, #2
    add x3, x22, x7
    mov x2, x21
    mov x4, x23
    sub x5, x24, x26
    mov x6, x25
    bl L_s_fma_mm_nt_edge_th8
    b L_s8_h_done

L_s8_h_tail_row_edge_all:
    mov x0, x19
    mov x1, x20
    mov x2, x21
    mov x3, x22
    mov x4, x23
    mov x5, x24
    mov x6, x25
    bl L_s_fma_mm_nt_edge_th8

L_s8_h_done:
    ldp x29, x30, [sp, #80]
    ldp x27, x28, [sp, #64]
    ldp x25, x26, [sp, #48]
    ldp x23, x24, [sp, #32]
    ldp x21, x22, [sp, #16]
    ldp x19, x20, [sp], #96
    ret

_s_fma_mm_nt_8x8_th8_core:
    stp x19, x20, [sp, #-16]!
    mov x19, x1
    mov x1, x2
    mov x2, x3
    mov x3, x4
    mov x4, x5
    mov x5, x6
    and x15, x5, #3          // k tail after the 4-way unrolled loop
    and x13, x5, #0xfffffffffffffffc
    mul x6, x3, x4      
    lsl x6, x6, #2      
    add x6, x0, x6           // x6 = C_end

    mul x7, x5, x4      
    lsl x7, x7, #2      
    add x7, x2, x7           // x7 = B_end

    lsl x5, x5, #2           // x5 = k * 4 
    lsl x13, x13, #2         // x13 = floor(k / 4) * 4 * sizeof(f32)
    lsl x9, x5, #3           // x9 = k * 32 

L_RowloopA:
    mov x10, x2

L_RowloopB:
    ldp q0, q1, [x19]
    ldp q2, q3, [x19, #32]
    ldp q4, q5, [x19, #64]
    ldp q6, q7, [x19, #96]
    ldp q16, q17, [x19, #128]
    ldp q18, q19, [x19, #160]
    ldp q20, q21, [x19, #192]
    ldp q22, q23, [x19, #224]

    mov x11, x1
    mov x12, xzr
    cbz x13, L_Ktail_start

L_Kloop_unrolled_4:
    ldp q24, q25, [x11]
    ldp q26, q27, [x10]

    fmla v0.4s, v24.4s, v26.s[0]
    fmla v1.4s, v25.4s, v26.s[0]
    fmla v2.4s, v24.4s, v26.s[1]
    fmla v3.4s, v25.4s, v26.s[1]
    fmla v4.4s, v24.4s, v26.s[2]
    fmla v5.4s, v25.4s, v26.s[2]
    fmla v6.4s, v24.4s, v26.s[3]
    fmla v7.4s, v25.4s, v26.s[3]
    fmla v16.4s, v24.4s, v27.s[0]
    fmla v17.4s, v25.4s, v27.s[0]
    fmla v18.4s, v24.4s, v27.s[1]
    fmla v19.4s, v25.4s, v27.s[1]
    fmla v20.4s, v24.4s, v27.s[2]
    fmla v21.4s, v25.4s, v27.s[2]
    fmla v22.4s, v24.4s, v27.s[3]
    fmla v23.4s, v25.4s, v27.s[3]

    ldp q24, q25, [x11, #32]
    ldp q26, q27, [x10, #32]

    fmla v0.4s, v24.4s, v26.s[0]
    fmla v1.4s, v25.4s, v26.s[0]
    fmla v2.4s, v24.4s, v26.s[1]
    fmla v3.4s, v25.4s, v26.s[1]
    fmla v4.4s, v24.4s, v26.s[2]
    fmla v5.4s, v25.4s, v26.s[2]
    fmla v6.4s, v24.4s, v26.s[3]
    fmla v7.4s, v25.4s, v26.s[3]
    fmla v16.4s, v24.4s, v27.s[0]
    fmla v17.4s, v25.4s, v27.s[0]
    fmla v18.4s, v24.4s, v27.s[1]
    fmla v19.4s, v25.4s, v27.s[1]
    fmla v20.4s, v24.4s, v27.s[2]
    fmla v21.4s, v25.4s, v27.s[2]
    fmla v22.4s, v24.4s, v27.s[3]
    fmla v23.4s, v25.4s, v27.s[3]

    ldp q24, q25, [x11, #64]
    ldp q26, q27, [x10, #64]

    fmla v0.4s, v24.4s, v26.s[0]
    fmla v1.4s, v25.4s, v26.s[0]
    fmla v2.4s, v24.4s, v26.s[1]
    fmla v3.4s, v25.4s, v26.s[1]
    fmla v4.4s, v24.4s, v26.s[2]
    fmla v5.4s, v25.4s, v26.s[2]
    fmla v6.4s, v24.4s, v26.s[3]
    fmla v7.4s, v25.4s, v26.s[3]
    fmla v16.4s, v24.4s, v27.s[0]
    fmla v17.4s, v25.4s, v27.s[0]
    fmla v18.4s, v24.4s, v27.s[1]
    fmla v19.4s, v25.4s, v27.s[1]
    fmla v20.4s, v24.4s, v27.s[2]
    fmla v21.4s, v25.4s, v27.s[2]
    fmla v22.4s, v24.4s, v27.s[3]
    fmla v23.4s, v25.4s, v27.s[3]

    ldp q24, q25, [x11, #96]
    ldp q26, q27, [x10, #96]

    fmla v0.4s, v24.4s, v26.s[0]
    fmla v1.4s, v25.4s, v26.s[0]
    fmla v2.4s, v24.4s, v26.s[1]
    fmla v3.4s, v25.4s, v26.s[1]
    fmla v4.4s, v24.4s, v26.s[2]
    fmla v5.4s, v25.4s, v26.s[2]
    fmla v6.4s, v24.4s, v26.s[3]
    fmla v7.4s, v25.4s, v26.s[3]
    fmla v16.4s, v24.4s, v27.s[0]
    fmla v17.4s, v25.4s, v27.s[0]
    fmla v18.4s, v24.4s, v27.s[1]
    fmla v19.4s, v25.4s, v27.s[1]
    fmla v20.4s, v24.4s, v27.s[2]
    fmla v21.4s, v25.4s, v27.s[2]
    fmla v22.4s, v24.4s, v27.s[3]
    fmla v23.4s, v25.4s, v27.s[3]

    add x10, x10, #128  
    add x11, x11, #128  
    add x12, x12, #16   
    cmp x12, x13
    b.ne L_Kloop_unrolled_4

L_Ktail_start:
    mov x14, x15
    cbz x14, L_Kloop_done

L_Ktail:
    ldp q24, q25, [x11]
    ldp q26, q27, [x10]

    fmla v0.4s, v24.4s, v26.s[0]
    fmla v1.4s, v25.4s, v26.s[0]
    fmla v2.4s, v24.4s, v26.s[1]
    fmla v3.4s, v25.4s, v26.s[1]
    fmla v4.4s, v24.4s, v26.s[2]
    fmla v5.4s, v25.4s, v26.s[2]
    fmla v6.4s, v24.4s, v26.s[3]
    fmla v7.4s, v25.4s, v26.s[3]
    fmla v16.4s, v24.4s, v27.s[0]
    fmla v17.4s, v25.4s, v27.s[0]
    fmla v18.4s, v24.4s, v27.s[1]
    fmla v19.4s, v25.4s, v27.s[1]
    fmla v20.4s, v24.4s, v27.s[2]
    fmla v21.4s, v25.4s, v27.s[2]
    fmla v22.4s, v24.4s, v27.s[3]
    fmla v23.4s, v25.4s, v27.s[3]

    add x10, x10, #32
    add x11, x11, #32
    subs x14, x14, #1
    b.ne L_Ktail

L_Kloop_done:

    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    stp q4, q5, [x0, #64]
    stp q6, q7, [x0, #96]
    stp q16, q17, [x0, #128]
    stp q18, q19, [x0, #160]
    stp q20, q21, [x0, #192]
    stp q22, q23, [x0, #224]
    add x0, x0, #256
    add x19, x19, #256

    cmp x10, x7
    b.ne L_RowloopB

    add x1, x1, x9      
    cmp x0, x6
    b.ne L_RowloopA

    ldp x19, x20, [sp], #16
    ret


// Vector cleanup for one TH=8 f32 row tile.  Computes the physical tile height
// and relies on the padded row storage for partial row tiles.
// x0=dst row tile, x1=C row tile, x2=A row tile, x3=B row tile base,
// x4=valid rows in A/C/dst tile, x5=logical B/C columns, x6=k.
L_s_fma_mm_nt_edge_th8:
    cbz x4, L_s_edge8_ret
    cbz x5, L_s_edge8_ret

    mov x7, x5               // columns remaining
    mov x8, x3               // current B tile
    mov x9, x0               // current dst column-tile
    mov x10, x1              // current C column-tile

L_s_edge8_coltile:
    mov x11, #8
    cmp x7, #8
    csel x11, x7, x11, lo    // columns in this B tile
    mov x12, xzr             // column within current tile

L_s_edge8_col:
    cmp x12, x11
    b.hs L_s_edge8_next_coltile

    lsl x13, x12, #5         // column stride = 8 * sizeof(f32)
    add x14, x10, x13        // C column pointer
    add x15, x9, x13         // dst column pointer
    add x16, x8, x12, lsl #2 // B row pointer at k=0

    ldp q0, q1, [x14]
    cbz x6, L_s_edge8_store

    mov x0, x2               // A column pointer at k=0
    mov x1, x16              // B row pointer at k=0
    mov x3, x6               // k counter

L_s_edge8_k:
    ldp q4, q5, [x0]
    ldr s16, [x1]
    fmla v0.4s, v4.4s, v16.s[0]
    fmla v1.4s, v5.4s, v16.s[0]
    add x0, x0, #32
    add x1, x1, #32
    subs x3, x3, #1
    b.ne L_s_edge8_k

L_s_edge8_store:
    stp q0, q1, [x15]
    add x12, x12, #1
    b L_s_edge8_col

L_s_edge8_next_coltile:
    sub x7, x7, x11
    cbz x7, L_s_edge8_ret
    add x9, x9, #256
    add x10, x10, #256
    lsl x12, x6, #5
    add x8, x8, x12
    b L_s_edge8_coltile

L_s_edge8_ret:
    ret


// ============================================================================
// _d_fma_mm_nt_8x4_th8
// dst = C + A * B'   (TH=8, f64)
// x0=dst, x1=C, x2=A, x3=B, x4=n, x5=m, x6=k
// ============================================================================
    .p2align 2
_d_fma_mm_nt_8x4_th8:
    cbz x4, L_d8_public_ret
    cbz x5, L_d8_public_ret
    cbz x6, L_d8_hybrid
    tst x4, #7
    b.ne L_d8_hybrid
    tst x5, #7
    b.ne L_d8_hybrid
    b _d_fma_mm_nt_8x4_th8_core

L_d8_public_ret:
    ret

L_d8_hybrid:
    stp x19, x20, [sp, #-96]!
    stp x21, x22, [sp, #16]
    stp x23, x24, [sp, #32]
    stp x25, x26, [sp, #48]
    stp x27, x28, [sp, #64]
    stp x29, x30, [sp, #80]

    mov x19, x0              // dst row-tile pointer
    mov x20, x1              // C row-tile pointer
    mov x21, x2              // A row-tile pointer
    mov x22, x3              // B base pointer
    mov x23, x4              // rows remaining
    mov x24, x5              // m
    mov x25, x6              // k
    and x26, x5, #0xfffffffffffffff8  // full_m = floor(m / 8) * 8
    lsl x27, x5, #6          // C/dst row-tile stride = m * 8 * sizeof(f64)
    lsl x28, x6, #6          // A/B row-tile stride = k * 8 * sizeof(f64)

L_d8_h_row:
    cmp x23, #8
    b.lo L_d8_h_tail_row

    cbz x25, L_d8_h_full_row_edge_all
    cbz x26, L_d8_h_full_row_edge_all

    mov x0, x19
    mov x1, x20
    mov x2, x21
    mov x3, x22
    mov x4, #8
    mov x5, x26
    mov x6, x25
    bl _d_fma_mm_nt_8x4_th8_core

    cmp x26, x24
    b.eq L_d8_h_row_done

    lsl x7, x26, #6
    add x0, x19, x7
    add x1, x20, x7
    mul x7, x26, x25
    lsl x7, x7, #3
    add x3, x22, x7
    mov x2, x21
    mov x4, #8
    sub x5, x24, x26
    mov x6, x25
    bl L_d_fma_mm_nt_edge_th8
    b L_d8_h_row_done

L_d8_h_full_row_edge_all:
    mov x0, x19
    mov x1, x20
    mov x2, x21
    mov x3, x22
    mov x4, #8
    mov x5, x24
    mov x6, x25
    bl L_d_fma_mm_nt_edge_th8

L_d8_h_row_done:
    add x19, x19, x27
    add x20, x20, x27
    add x21, x21, x28
    subs x23, x23, #8
    b.hi L_d8_h_row
    b L_d8_h_done

L_d8_h_tail_row:
    cbz x25, L_d8_h_tail_row_edge_all
    cbz x26, L_d8_h_tail_row_edge_all

    mov x0, x19
    mov x1, x20
    mov x2, x21
    mov x3, x22
    mov x4, #8
    mov x5, x26
    mov x6, x25
    bl _d_fma_mm_nt_8x4_th8_core

    cmp x26, x24
    b.eq L_d8_h_done

    lsl x7, x26, #6
    add x0, x19, x7
    add x1, x20, x7
    mul x7, x26, x25
    lsl x7, x7, #3
    add x3, x22, x7
    mov x2, x21
    mov x4, x23
    sub x5, x24, x26
    mov x6, x25
    bl L_d_fma_mm_nt_edge_th8
    b L_d8_h_done

L_d8_h_tail_row_edge_all:
    mov x0, x19
    mov x1, x20
    mov x2, x21
    mov x3, x22
    mov x4, x23
    mov x5, x24
    mov x6, x25
    bl L_d_fma_mm_nt_edge_th8

L_d8_h_done:
    ldp x29, x30, [sp, #80]
    ldp x27, x28, [sp, #64]
    ldp x25, x26, [sp, #48]
    ldp x23, x24, [sp, #32]
    ldp x21, x22, [sp, #16]
    ldp x19, x20, [sp], #96
    ret

_d_fma_mm_nt_8x4_th8_core:
    stp x19, x20, [sp, #-16]!
    mov x19, x1
    mov x1, x2
    mov x2, x3
    mov x3, x4
    mov x4, x5
    mov x5, x6

    // dst_end = dst + (n * m) * 8
    mul x6, x3, x4
    lsl x6, x6, #3
    add x6, x0, x6

    // B_end = B + (m * k) * 8
    mul x7, x5, x4
    lsl x7, x7, #3
    add x7, x2, x7

    // k_bytes = k * 8, tile_stride = k * 64
    lsl x5, x5, #3
    lsl x13, x5, #3

L_dmm_rowA:
    mov x16, x2

L_dmm_rowB:
    // ---- Subtile 0: columns [0..3] ----
    mov x10, x16
    mov x11, x1
    mov x12, xzr

    ldp q0, q1, [x19]
    ldp q2, q3, [x19, #32]
    ldp q4, q5, [x19, #64]
    ldp q6, q7, [x19, #96]
    ldp q16, q17, [x19, #128]
    ldp q18, q19, [x19, #160]
    ldp q20, q21, [x19, #192]
    ldp q22, q23, [x19, #224]

L_dmm_k_s0:
    ldp q24, q25, [x11]
    ldp q26, q27, [x11, #32]
    ldp q28, q29, [x10]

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

    add x10, x10, #64
    add x11, x11, #64
    add x12, x12, #8
    cmp x12, x5
    b.ne L_dmm_k_s0

    stp q0, q1, [x0]
    stp q2, q3, [x0, #32]
    stp q4, q5, [x0, #64]
    stp q6, q7, [x0, #96]
    stp q16, q17, [x0, #128]
    stp q18, q19, [x0, #160]
    stp q20, q21, [x0, #192]
    stp q22, q23, [x0, #224]

    // ---- Subtile 1: columns [4..7] ----
    add x10, x16, #32
    mov x11, x1
    mov x12, xzr

    ldp q0, q1, [x19, #256]
    ldp q2, q3, [x19, #288]
    ldp q4, q5, [x19, #320]
    ldp q6, q7, [x19, #352]
    ldp q16, q17, [x19, #384]
    ldp q18, q19, [x19, #416]
    ldp q20, q21, [x19, #448]
    ldp q22, q23, [x19, #480]

L_dmm_k_s1:
    ldp q24, q25, [x11]
    ldp q26, q27, [x11, #32]
    ldp q28, q29, [x10]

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

    add x10, x10, #64
    add x11, x11, #64
    add x12, x12, #8
    cmp x12, x5
    b.ne L_dmm_k_s1

    stp q0, q1, [x0, #256]
    stp q2, q3, [x0, #288]
    stp q4, q5, [x0, #320]
    stp q6, q7, [x0, #352]
    stp q16, q17, [x0, #384]
    stp q18, q19, [x0, #416]
    stp q20, q21, [x0, #448]
    stp q22, q23, [x0, #480]

    // Advance along m (one TH=8 tile)
    add x16, x16, x13
    add x0, x0, #512
    add x19, x19, #512

    cmp x16, x7
    b.ne L_dmm_rowB

    // Advance along n (one TH=8 tile)
    add x1, x1, x13
    cmp x0, x6
    b.ne L_dmm_rowA

    ldp x19, x20, [sp], #16
    ret
