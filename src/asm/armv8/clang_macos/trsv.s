.text
    .globl _s_trsv_ln_th16
    .globl _s_trsv_lt_th16
    .globl _s_trsv_ln_th8
    .globl _s_trsv_lt_th8
    .globl _d_trsv_ln_th8
    .globl _d_trsv_lt_th8
    .p2align 2

// -----------------------------------------------------------------------------
// Shared macros
// -----------------------------------------------------------------------------

// 4x4 lower solve for TH{8,16} non-transposed path.
// Data layout: columns are contiguous blocks (col stride = TH*4 bytes).
// xptr points to 4 consecutive rhs/solution entries.
.macro TRSV4N_SOLVE_COL_STRIDE cstride, xptr, aptr
    ldr q0, [\xptr]

    ldr q24, [\aptr, #0]
    ldr s16, [\aptr, #0]
    fmul v17.4s, v0.4s, v16.s[0]
    fmls v0.4s, v24.4s, v17.s[0]

    ldr q25, [\aptr, #(\cstride)]
    ldr s16, [\aptr, #(\cstride + 4)]
    fmul v18.4s, v0.4s, v16.s[0]
    fmls v0.4s, v25.4s, v18.s[1]

    ldr q26, [\aptr, #(2 * \cstride)]
    ldr s16, [\aptr, #(2 * \cstride + 8)]
    fmul v19.4s, v0.4s, v16.s[0]
    fmls v0.4s, v26.4s, v19.s[2]

    ldr s16, [\aptr, #(3 * \cstride + 12)]
    fmul v20.4s, v0.4s, v16.s[0]

    ins v0.s[0], v17.s[0]
    ins v0.s[1], v18.s[1]
    ins v0.s[2], v19.s[2]
    ins v0.s[3], v20.s[3]

    str q0, [\xptr]
.endm

// Update 4 rows (packed in one vector) from 4 solved columns.
// Layout is same as TRSV4N_SOLVE_COL_STRIDE.
.macro TRSV4N_UPDATE4_COL_STRIDE cstride, xptr, aptr, roff, c0
    ldr q2, [\xptr, #(\roff)]

    ldr s4, [\xptr, #((\c0 + 0) * 4)]
    ldr q20, [\aptr, #(\roff + (\c0 + 0) * (\cstride))]
    fmls v2.4s, v20.4s, v4.s[0]

    ldr s4, [\xptr, #((\c0 + 1) * 4)]
    ldr q20, [\aptr, #(\roff + (\c0 + 1) * (\cstride))]
    fmls v2.4s, v20.4s, v4.s[0]

    ldr s4, [\xptr, #((\c0 + 2) * 4)]
    ldr q20, [\aptr, #(\roff + (\c0 + 2) * (\cstride))]
    fmls v2.4s, v20.4s, v4.s[0]

    ldr s4, [\xptr, #((\c0 + 3) * 4)]
    ldr q20, [\aptr, #(\roff + (\c0 + 3) * (\cstride))]
    fmls v2.4s, v20.4s, v4.s[0]

    str q2, [\xptr, #(\roff)]
.endm

// 4x4 upper solve for TH{8,16} transposed path (row-major rows, fixed row stride).
.macro TRSV4T_SOLVE_ROW_STRIDE rstride, xptr, aptr
    // k = 3
    ldr s0, [\xptr, #12]
    ldr s1, [\aptr, #(3 * \rstride + 12)]
    fmul s0, s0, s1
    str s0, [\xptr, #12]

    // k = 2
    ldr s2, [\xptr, #8]
    ldr s1, [\aptr, #(2 * \rstride + 12)]
    fmsub s2, s1, s0, s2
    ldr s1, [\aptr, #(2 * \rstride + 8)]
    fmul s2, s2, s1
    str s2, [\xptr, #8]

    // k = 1
    ldr s3, [\xptr, #4]
    ldr s1, [\aptr, #(1 * \rstride + 8)]
    fmsub s3, s1, s2, s3
    ldr s1, [\aptr, #(1 * \rstride + 12)]
    fmsub s3, s1, s0, s3
    ldr s1, [\aptr, #(1 * \rstride + 4)]
    fmul s3, s3, s1
    str s3, [\xptr, #4]

    // k = 0
    ldr s4, [\xptr, #0]
    ldr s1, [\aptr, #(0 * \rstride + 4)]
    fmsub s4, s1, s3, s4
    ldr s1, [\aptr, #(0 * \rstride + 8)]
    fmsub s4, s1, s2, s4
    ldr s1, [\aptr, #(0 * \rstride + 12)]
    fmsub s4, s1, s0, s4
    ldr s1, [\aptr, #0]
    fmul s4, s4, s1
    str s4, [\xptr, #0]
.endm

// y4 -= A4x4 * x4, where A rows are row-major and separated by rstride bytes.
.macro TRSV4T_UPDATE4_ROW_STRIDE rstride, rowptr, xptr, yptr
    ldr q30, [\xptr]

    ldr q0, [\rowptr, #0]
    fmul v1.4s, v0.4s, v30.4s
    faddp v1.4s, v1.4s, v1.4s
    faddp v1.4s, v1.4s, v1.4s
    fmov s2, s1
    ldr s3, [\yptr, #0]
    fsub s3, s3, s2
    str s3, [\yptr, #0]

    ldr q0, [\rowptr, #(\rstride)]
    fmul v1.4s, v0.4s, v30.4s
    faddp v1.4s, v1.4s, v1.4s
    faddp v1.4s, v1.4s, v1.4s
    fmov s2, s1
    ldr s3, [\yptr, #4]
    fsub s3, s3, s2
    str s3, [\yptr, #4]

    ldr q0, [\rowptr, #(2 * \rstride)]
    fmul v1.4s, v0.4s, v30.4s
    faddp v1.4s, v1.4s, v1.4s
    faddp v1.4s, v1.4s, v1.4s
    fmov s2, s1
    ldr s3, [\yptr, #8]
    fsub s3, s3, s2
    str s3, [\yptr, #8]

    ldr q0, [\rowptr, #(3 * \rstride)]
    fmul v1.4s, v0.4s, v30.4s
    faddp v1.4s, v1.4s, v1.4s
    faddp v1.4s, v1.4s, v1.4s
    fmov s2, s1
    ldr s3, [\yptr, #12]
    fsub s3, s3, s2
    str s3, [\yptr, #12]
.endm

// 8x8 lower solve for TH{8,16} non-transposed path.
// Data layout: columns are contiguous blocks (col stride = TH*4 bytes).
// xptr points to 8 consecutive rhs/solution entries.
.macro TRSV8N_SOLVE_COL_STRIDE cstride, xptr, aptr
    ldr s0, [\xptr, #0]
    ldr s24, [\aptr, #0]
    fmul s0, s0, s24
    str s0, [\xptr, #0]

    ldr s1, [\xptr, #4]
    ldr s24, [\aptr, #4]
    fmsub s1, s24, s0, s1
    ldr s24, [\aptr, #(\cstride + 4)]
    fmul s1, s1, s24
    str s1, [\xptr, #4]

    ldr s2, [\xptr, #8]
    ldr s24, [\aptr, #8]
    fmsub s2, s24, s0, s2
    ldr s24, [\aptr, #(\cstride + 8)]
    fmsub s2, s24, s1, s2
    ldr s24, [\aptr, #(2 * \cstride + 8)]
    fmul s2, s2, s24
    str s2, [\xptr, #8]

    ldr s3, [\xptr, #12]
    ldr s24, [\aptr, #12]
    fmsub s3, s24, s0, s3
    ldr s24, [\aptr, #(\cstride + 12)]
    fmsub s3, s24, s1, s3
    ldr s24, [\aptr, #(2 * \cstride + 12)]
    fmsub s3, s24, s2, s3
    ldr s24, [\aptr, #(3 * \cstride + 12)]
    fmul s3, s3, s24
    str s3, [\xptr, #12]

    ldr s4, [\xptr, #16]
    ldr s24, [\aptr, #16]
    fmsub s4, s24, s0, s4
    ldr s24, [\aptr, #(\cstride + 16)]
    fmsub s4, s24, s1, s4
    ldr s24, [\aptr, #(2 * \cstride + 16)]
    fmsub s4, s24, s2, s4
    ldr s24, [\aptr, #(3 * \cstride + 16)]
    fmsub s4, s24, s3, s4
    ldr s24, [\aptr, #(4 * \cstride + 16)]
    fmul s4, s4, s24
    str s4, [\xptr, #16]

    ldr s5, [\xptr, #20]
    ldr s24, [\aptr, #20]
    fmsub s5, s24, s0, s5
    ldr s24, [\aptr, #(\cstride + 20)]
    fmsub s5, s24, s1, s5
    ldr s24, [\aptr, #(2 * \cstride + 20)]
    fmsub s5, s24, s2, s5
    ldr s24, [\aptr, #(3 * \cstride + 20)]
    fmsub s5, s24, s3, s5
    ldr s24, [\aptr, #(4 * \cstride + 20)]
    fmsub s5, s24, s4, s5
    ldr s24, [\aptr, #(5 * \cstride + 20)]
    fmul s5, s5, s24
    str s5, [\xptr, #20]

    ldr s6, [\xptr, #24]
    ldr s24, [\aptr, #24]
    fmsub s6, s24, s0, s6
    ldr s24, [\aptr, #(\cstride + 24)]
    fmsub s6, s24, s1, s6
    ldr s24, [\aptr, #(2 * \cstride + 24)]
    fmsub s6, s24, s2, s6
    ldr s24, [\aptr, #(3 * \cstride + 24)]
    fmsub s6, s24, s3, s6
    ldr s24, [\aptr, #(4 * \cstride + 24)]
    fmsub s6, s24, s4, s6
    ldr s24, [\aptr, #(5 * \cstride + 24)]
    fmsub s6, s24, s5, s6
    ldr s24, [\aptr, #(6 * \cstride + 24)]
    fmul s6, s6, s24
    str s6, [\xptr, #24]

    ldr s7, [\xptr, #28]
    ldr s24, [\aptr, #28]
    fmsub s7, s24, s0, s7
    ldr s24, [\aptr, #(\cstride + 28)]
    fmsub s7, s24, s1, s7
    ldr s24, [\aptr, #(2 * \cstride + 28)]
    fmsub s7, s24, s2, s7
    ldr s24, [\aptr, #(3 * \cstride + 28)]
    fmsub s7, s24, s3, s7
    ldr s24, [\aptr, #(4 * \cstride + 28)]
    fmsub s7, s24, s4, s7
    ldr s24, [\aptr, #(5 * \cstride + 28)]
    fmsub s7, s24, s5, s7
    ldr s24, [\aptr, #(6 * \cstride + 28)]
    fmsub s7, s24, s6, s7
    ldr s24, [\aptr, #(7 * \cstride + 28)]
    fmul s7, s7, s24
    str s7, [\xptr, #28]
.endm

// Update 8 rows from 8 solved columns.
.macro TRSV8N_UPDATE8_COL_STRIDE cstride, xptr, aptr, roff, c0
    ldp q2, q3, [\xptr, #(\roff)]

    ldr s4, [\xptr, #((\c0 + 0) * 4)]
    ldr q20, [\aptr, #(\roff + (\c0 + 0) * (\cstride))]
    ldr q21, [\aptr, #(\roff + (\c0 + 0) * (\cstride) + 16)]
    fmls v2.4s, v20.4s, v4.s[0]
    fmls v3.4s, v21.4s, v4.s[0]

    ldr s4, [\xptr, #((\c0 + 1) * 4)]
    ldr q20, [\aptr, #(\roff + (\c0 + 1) * (\cstride))]
    ldr q21, [\aptr, #(\roff + (\c0 + 1) * (\cstride) + 16)]
    fmls v2.4s, v20.4s, v4.s[0]
    fmls v3.4s, v21.4s, v4.s[0]

    ldr s4, [\xptr, #((\c0 + 2) * 4)]
    ldr q20, [\aptr, #(\roff + (\c0 + 2) * (\cstride))]
    ldr q21, [\aptr, #(\roff + (\c0 + 2) * (\cstride) + 16)]
    fmls v2.4s, v20.4s, v4.s[0]
    fmls v3.4s, v21.4s, v4.s[0]

    ldr s4, [\xptr, #((\c0 + 3) * 4)]
    ldr q20, [\aptr, #(\roff + (\c0 + 3) * (\cstride))]
    ldr q21, [\aptr, #(\roff + (\c0 + 3) * (\cstride) + 16)]
    fmls v2.4s, v20.4s, v4.s[0]
    fmls v3.4s, v21.4s, v4.s[0]

    ldr s4, [\xptr, #((\c0 + 4) * 4)]
    ldr q20, [\aptr, #(\roff + (\c0 + 4) * (\cstride))]
    ldr q21, [\aptr, #(\roff + (\c0 + 4) * (\cstride) + 16)]
    fmls v2.4s, v20.4s, v4.s[0]
    fmls v3.4s, v21.4s, v4.s[0]

    ldr s4, [\xptr, #((\c0 + 5) * 4)]
    ldr q20, [\aptr, #(\roff + (\c0 + 5) * (\cstride))]
    ldr q21, [\aptr, #(\roff + (\c0 + 5) * (\cstride) + 16)]
    fmls v2.4s, v20.4s, v4.s[0]
    fmls v3.4s, v21.4s, v4.s[0]

    ldr s4, [\xptr, #((\c0 + 6) * 4)]
    ldr q20, [\aptr, #(\roff + (\c0 + 6) * (\cstride))]
    ldr q21, [\aptr, #(\roff + (\c0 + 6) * (\cstride) + 16)]
    fmls v2.4s, v20.4s, v4.s[0]
    fmls v3.4s, v21.4s, v4.s[0]

    ldr s4, [\xptr, #((\c0 + 7) * 4)]
    ldr q20, [\aptr, #(\roff + (\c0 + 7) * (\cstride))]
    ldr q21, [\aptr, #(\roff + (\c0 + 7) * (\cstride) + 16)]
    fmls v2.4s, v20.4s, v4.s[0]
    fmls v3.4s, v21.4s, v4.s[0]

    stp q2, q3, [\xptr, #(\roff)]
.endm

// 8x8 upper solve for TH{8,16} transposed path (row-major rows, fixed row stride).
.macro TRSV8T_SOLVE_ROW_STRIDE rstride, xptr, aptr
    ldr s7, [\xptr, #28]
    ldr s24, [\aptr, #(7 * \rstride + 28)]
    fmul s7, s7, s24
    str s7, [\xptr, #28]

    ldr s6, [\xptr, #24]
    ldr s24, [\aptr, #(6 * \rstride + 28)]
    fmsub s6, s24, s7, s6
    ldr s24, [\aptr, #(6 * \rstride + 24)]
    fmul s6, s6, s24
    str s6, [\xptr, #24]

    ldr s5, [\xptr, #20]
    ldr s24, [\aptr, #(5 * \rstride + 28)]
    fmsub s5, s24, s7, s5
    ldr s24, [\aptr, #(5 * \rstride + 24)]
    fmsub s5, s24, s6, s5
    ldr s24, [\aptr, #(5 * \rstride + 20)]
    fmul s5, s5, s24
    str s5, [\xptr, #20]

    ldr s4, [\xptr, #16]
    ldr s24, [\aptr, #(4 * \rstride + 28)]
    fmsub s4, s24, s7, s4
    ldr s24, [\aptr, #(4 * \rstride + 24)]
    fmsub s4, s24, s6, s4
    ldr s24, [\aptr, #(4 * \rstride + 20)]
    fmsub s4, s24, s5, s4
    ldr s24, [\aptr, #(4 * \rstride + 16)]
    fmul s4, s4, s24
    str s4, [\xptr, #16]

    ldr s3, [\xptr, #12]
    ldr s24, [\aptr, #(3 * \rstride + 28)]
    fmsub s3, s24, s7, s3
    ldr s24, [\aptr, #(3 * \rstride + 24)]
    fmsub s3, s24, s6, s3
    ldr s24, [\aptr, #(3 * \rstride + 20)]
    fmsub s3, s24, s5, s3
    ldr s24, [\aptr, #(3 * \rstride + 16)]
    fmsub s3, s24, s4, s3
    ldr s24, [\aptr, #(3 * \rstride + 12)]
    fmul s3, s3, s24
    str s3, [\xptr, #12]

    ldr s2, [\xptr, #8]
    ldr s24, [\aptr, #(2 * \rstride + 28)]
    fmsub s2, s24, s7, s2
    ldr s24, [\aptr, #(2 * \rstride + 24)]
    fmsub s2, s24, s6, s2
    ldr s24, [\aptr, #(2 * \rstride + 20)]
    fmsub s2, s24, s5, s2
    ldr s24, [\aptr, #(2 * \rstride + 16)]
    fmsub s2, s24, s4, s2
    ldr s24, [\aptr, #(2 * \rstride + 12)]
    fmsub s2, s24, s3, s2
    ldr s24, [\aptr, #(2 * \rstride + 8)]
    fmul s2, s2, s24
    str s2, [\xptr, #8]

    ldr s1, [\xptr, #4]
    ldr s24, [\aptr, #(1 * \rstride + 28)]
    fmsub s1, s24, s7, s1
    ldr s24, [\aptr, #(1 * \rstride + 24)]
    fmsub s1, s24, s6, s1
    ldr s24, [\aptr, #(1 * \rstride + 20)]
    fmsub s1, s24, s5, s1
    ldr s24, [\aptr, #(1 * \rstride + 16)]
    fmsub s1, s24, s4, s1
    ldr s24, [\aptr, #(1 * \rstride + 12)]
    fmsub s1, s24, s3, s1
    ldr s24, [\aptr, #(1 * \rstride + 8)]
    fmsub s1, s24, s2, s1
    ldr s24, [\aptr, #(1 * \rstride + 4)]
    fmul s1, s1, s24
    str s1, [\xptr, #4]

    ldr s0, [\xptr, #0]
    ldr s24, [\aptr, #(0 * \rstride + 28)]
    fmsub s0, s24, s7, s0
    ldr s24, [\aptr, #(0 * \rstride + 24)]
    fmsub s0, s24, s6, s0
    ldr s24, [\aptr, #(0 * \rstride + 20)]
    fmsub s0, s24, s5, s0
    ldr s24, [\aptr, #(0 * \rstride + 16)]
    fmsub s0, s24, s4, s0
    ldr s24, [\aptr, #(0 * \rstride + 12)]
    fmsub s0, s24, s3, s0
    ldr s24, [\aptr, #(0 * \rstride + 8)]
    fmsub s0, s24, s2, s0
    ldr s24, [\aptr, #(0 * \rstride + 4)]
    fmsub s0, s24, s1, s0
    ldr s24, [\aptr, #(0 * \rstride + 0)]
    fmul s0, s0, s24
    str s0, [\xptr, #0]
.endm

// y8 -= A8x8 * x8, where A rows are row-major and separated by rstride bytes.
.macro TRSV8T_UPDATE8_ROW_STRIDE rstride, rowptr, xptr, yptr
    ldr q30, [\xptr, #0]
    ldr q31, [\xptr, #16]

    ldp q0, q1, [\rowptr, #(0 * \rstride)]
    fmul v2.4s, v0.4s, v30.4s
    fmla v2.4s, v1.4s, v31.4s
    faddp v2.4s, v2.4s, v2.4s
    faddp v2.4s, v2.4s, v2.4s
    fmov s3, s2
    ldr s4, [\yptr, #0]
    fsub s4, s4, s3
    str s4, [\yptr, #0]

    ldp q0, q1, [\rowptr, #(1 * \rstride)]
    fmul v2.4s, v0.4s, v30.4s
    fmla v2.4s, v1.4s, v31.4s
    faddp v2.4s, v2.4s, v2.4s
    faddp v2.4s, v2.4s, v2.4s
    fmov s3, s2
    ldr s4, [\yptr, #4]
    fsub s4, s4, s3
    str s4, [\yptr, #4]

    ldp q0, q1, [\rowptr, #(2 * \rstride)]
    fmul v2.4s, v0.4s, v30.4s
    fmla v2.4s, v1.4s, v31.4s
    faddp v2.4s, v2.4s, v2.4s
    faddp v2.4s, v2.4s, v2.4s
    fmov s3, s2
    ldr s4, [\yptr, #8]
    fsub s4, s4, s3
    str s4, [\yptr, #8]

    ldp q0, q1, [\rowptr, #(3 * \rstride)]
    fmul v2.4s, v0.4s, v30.4s
    fmla v2.4s, v1.4s, v31.4s
    faddp v2.4s, v2.4s, v2.4s
    faddp v2.4s, v2.4s, v2.4s
    fmov s3, s2
    ldr s4, [\yptr, #12]
    fsub s4, s4, s3
    str s4, [\yptr, #12]

    ldp q0, q1, [\rowptr, #(4 * \rstride)]
    fmul v2.4s, v0.4s, v30.4s
    fmla v2.4s, v1.4s, v31.4s
    faddp v2.4s, v2.4s, v2.4s
    faddp v2.4s, v2.4s, v2.4s
    fmov s3, s2
    ldr s4, [\yptr, #16]
    fsub s4, s4, s3
    str s4, [\yptr, #16]

    ldp q0, q1, [\rowptr, #(5 * \rstride)]
    fmul v2.4s, v0.4s, v30.4s
    fmla v2.4s, v1.4s, v31.4s
    faddp v2.4s, v2.4s, v2.4s
    faddp v2.4s, v2.4s, v2.4s
    fmov s3, s2
    ldr s4, [\yptr, #20]
    fsub s4, s4, s3
    str s4, [\yptr, #20]

    ldp q0, q1, [\rowptr, #(6 * \rstride)]
    fmul v2.4s, v0.4s, v30.4s
    fmla v2.4s, v1.4s, v31.4s
    faddp v2.4s, v2.4s, v2.4s
    faddp v2.4s, v2.4s, v2.4s
    fmov s3, s2
    ldr s4, [\yptr, #24]
    fsub s4, s4, s3
    str s4, [\yptr, #24]

    ldp q0, q1, [\rowptr, #(7 * \rstride)]
    fmul v2.4s, v0.4s, v30.4s
    fmla v2.4s, v1.4s, v31.4s
    faddp v2.4s, v2.4s, v2.4s
    faddp v2.4s, v2.4s, v2.4s
    fmov s3, s2
    ldr s4, [\yptr, #28]
    fsub s4, s4, s3
    str s4, [\yptr, #28]
.endm

// Scalar lower solve for a partial final tile.
// x4 = number of full tiles, x16 = edge rows, x9 = tile stride in bytes.
.macro STRSV_LN_EDGE cshift, eshift, thlog
    lsl x6, x4, #\thlog        // start = full_tiles * TH
    add x7, x1, x6, lsl #\eshift
    add x8, x0, x6, lsl #\eshift
    mul x10, x4, x9
    add x10, x2, x10           // final tile base

    mov x12, xzr               // q = local row in edge tile
1:
    cmp x12, x16
    b.ge 4f

    ldr s0, [x8, x12, lsl #\eshift]
    add x14, x6, x12           // global row / previous-column limit
    mov x11, xzr               // c = 0
2:
    cmp x11, x14
    b.ge 3f
    ldr s1, [x1, x11, lsl #\eshift]
    add x13, x10, x11, lsl #\cshift
    add x13, x13, x12, lsl #\eshift
    ldr s2, [x13]
    fmsub s0, s2, s1, s0
    add x11, x11, #1
    b 2b

3:
    add x13, x10, x14, lsl #\cshift
    add x13, x13, x12, lsl #\eshift
    ldr s2, [x13]
    fmul s0, s0, s2
    str s0, [x7, x12, lsl #\eshift]

    add x12, x12, #1
    b 1b
4:
.endm

// Scalar transposed-lower solve for a partial final tile, then update y above it.
// x4 = number of full tiles, x16 = edge rows, x9 = tile stride in bytes.
.macro STRSV_LT_EDGE cshift, eshift, thlog
    lsl x6, x4, #\thlog        // start = full_tiles * TH
    add x7, x1, x6, lsl #\eshift
    add x8, x0, x6, lsl #\eshift
    mul x10, x4, x9
    add x10, x2, x10           // final tile base

    mov x12, x16               // q = edge rows, decremented before use
1:
    cbz x12, 4f
    sub x12, x12, #1
    ldr s0, [x8, x12, lsl #\eshift]

    add x14, x12, #1           // k = q + 1
2:
    cmp x14, x16
    b.ge 3f
    ldr s1, [x7, x14, lsl #\eshift]
    add x15, x6, x12           // global column q
    add x13, x10, x15, lsl #\cshift
    add x13, x13, x14, lsl #\eshift
    ldr s2, [x13]
    fmsub s0, s2, s1, s0
    add x14, x14, #1
    b 2b

3:
    add x15, x6, x12
    add x13, x10, x15, lsl #\cshift
    add x13, x13, x12, lsl #\eshift
    ldr s2, [x13]
    fmul s0, s0, s2
    str s0, [x7, x12, lsl #\eshift]
    b 1b

4:
    cbz x6, 7f
    mov x11, xzr               // c = row above the edge tile
5:
    cmp x11, x6
    b.ge 7f
    ldr s0, [x0, x11, lsl #\eshift]
    mov x12, xzr               // q = 0
6:
    cmp x12, x16
    b.ge 8f
    ldr s1, [x7, x12, lsl #\eshift]
    add x13, x10, x11, lsl #\cshift
    add x13, x13, x12, lsl #\eshift
    ldr s2, [x13]
    fmsub s0, s2, s1, s0
    add x12, x12, #1
    b 6b
8:
    str s0, [x0, x11, lsl #\eshift]
    add x11, x11, #1
    b 5b
7:
.endm

// f64 variants of the scalar edge helpers.
.macro DTRSV_LN_EDGE cshift, eshift, thlog
    lsl x6, x4, #\thlog
    add x7, x1, x6, lsl #\eshift
    add x8, x0, x6, lsl #\eshift
    mul x10, x4, x9
    add x10, x2, x10

    mov x12, xzr
1:
    cmp x12, x16
    b.ge 4f

    ldr d0, [x8, x12, lsl #\eshift]
    add x14, x6, x12
    mov x11, xzr
2:
    cmp x11, x14
    b.ge 3f
    ldr d1, [x1, x11, lsl #\eshift]
    add x13, x10, x11, lsl #\cshift
    add x13, x13, x12, lsl #\eshift
    ldr d2, [x13]
    fmsub d0, d2, d1, d0
    add x11, x11, #1
    b 2b

3:
    add x13, x10, x14, lsl #\cshift
    add x13, x13, x12, lsl #\eshift
    ldr d2, [x13]
    fmul d0, d0, d2
    str d0, [x7, x12, lsl #\eshift]

    add x12, x12, #1
    b 1b
4:
.endm

.macro DTRSV_LT_EDGE cshift, eshift, thlog
    lsl x6, x4, #\thlog
    add x7, x1, x6, lsl #\eshift
    add x8, x0, x6, lsl #\eshift
    mul x10, x4, x9
    add x10, x2, x10

    mov x12, x16
1:
    cbz x12, 4f
    sub x12, x12, #1
    ldr d0, [x8, x12, lsl #\eshift]

    add x14, x12, #1
2:
    cmp x14, x16
    b.ge 3f
    ldr d1, [x7, x14, lsl #\eshift]
    add x15, x6, x12
    add x13, x10, x15, lsl #\cshift
    add x13, x13, x14, lsl #\eshift
    ldr d2, [x13]
    fmsub d0, d2, d1, d0
    add x14, x14, #1
    b 2b

3:
    add x15, x6, x12
    add x13, x10, x15, lsl #\cshift
    add x13, x13, x12, lsl #\eshift
    ldr d2, [x13]
    fmul d0, d0, d2
    str d0, [x7, x12, lsl #\eshift]
    b 1b

4:
    cbz x6, 7f
    mov x11, xzr
5:
    cmp x11, x6
    b.ge 7f
    ldr d0, [x0, x11, lsl #\eshift]
    mov x12, xzr
6:
    cmp x12, x16
    b.ge 8f
    ldr d1, [x7, x12, lsl #\eshift]
    add x13, x10, x11, lsl #\cshift
    add x13, x13, x12, lsl #\eshift
    ldr d2, [x13]
    fmsub d0, d2, d1, d0
    add x12, x12, #1
    b 6b
8:
    str d0, [x0, x11, lsl #\eshift]
    add x11, x11, #1
    b 5b
7:
.endm

// TH16 f32 edge path with a vectorized 8-row prefix.
// Handles x16 in [8, 15]. x4 = full tiles, x9 = n * 64 bytes.
.macro STRSV_LN_EDGE8PLUS_TH16
    lsl x6, x4, #4
    add x7, x1, x6, lsl #2
    add x8, x0, x6, lsl #2
    mul x10, x4, x9
    add x10, x2, x10           // final tile base

    ld1 {v0.4s, v1.4s}, [x8]
    cbz x6, 3f

    mov x11, xzr
    lsr x14, x6, #2
    movi v20.16b, #0
    movi v21.16b, #0
1:
    add x15, x1, x11, lsl #2
    ldr q24, [x15]

    add x13, x10, x11, lsl #6
    ldp q16, q17, [x13, #0]
    fmls v0.4s, v16.4s, v24.s[0]
    fmls v1.4s, v17.4s, v24.s[0]

    ldp q16, q17, [x13, #64]
    fmls v20.4s, v16.4s, v24.s[1]
    fmls v21.4s, v17.4s, v24.s[1]

    ldp q16, q17, [x13, #128]
    fmls v0.4s, v16.4s, v24.s[2]
    fmls v1.4s, v17.4s, v24.s[2]

    ldp q16, q17, [x13, #192]
    fmls v20.4s, v16.4s, v24.s[3]
    fmls v21.4s, v17.4s, v24.s[3]

    add x11, x11, #4
    subs x14, x14, #1
    b.ne 1b

    fadd v0.4s, v0.4s, v20.4s
    fadd v1.4s, v1.4s, v21.4s

3:
    st1 {v0.4s, v1.4s}, [x7]

    add x13, x10, x6, lsl #6
    TRSV8N_SOLVE_COL_STRIDE 64, x7, x13

    cmp x16, #8
    b.eq 7f

    mov x12, #8
4:
    cmp x12, x16
    b.ge 7f

    ldr s0, [x8, x12, lsl #2]
    add x14, x6, x12
    mov x11, xzr
5:
    cmp x11, x14
    b.ge 6f
    ldr s1, [x1, x11, lsl #2]
    add x13, x10, x11, lsl #6
    add x13, x13, x12, lsl #2
    ldr s2, [x13]
    fmsub s0, s2, s1, s0
    add x11, x11, #1
    b 5b

6:
    add x13, x10, x14, lsl #6
    add x13, x13, x12, lsl #2
    ldr s2, [x13]
    fmul s0, s0, s2
    str s0, [x7, x12, lsl #2]

    add x12, x12, #1
    b 4b
7:
.endm

// TH16 f32 transposed edge path with a vectorized 8-row suffix.
// Handles x16 in [8, 15]. x4 = full tiles, x9 = n * 64 bytes.
.macro STRSV_LT_EDGE8_TH16
    lsl x6, x4, #4
    add x7, x1, x6, lsl #2
    add x8, x0, x6, lsl #2
    mul x10, x4, x9
    add x10, x2, x10           // final tile base

    ld1 {v0.4s, v1.4s}, [x8]
    st1 {v0.4s, v1.4s}, [x7]

    cmp x16, #8
    b.eq 8f

    // Solve local rows r-1 down to 8 using scalar back-substitution.
    mov x12, x16
1:
    cmp x12, #8
    b.eq 4f
    sub x12, x12, #1
    ldr s0, [x8, x12, lsl #2]

    add x14, x12, #1
2:
    cmp x14, x16
    b.ge 3f
    ldr s1, [x7, x14, lsl #2]
    add x15, x6, x12
    add x13, x10, x15, lsl #6
    add x13, x13, x14, lsl #2
    ldr s2, [x13]
    fmsub s0, s2, s1, s0
    add x14, x14, #1
    b 2b

3:
    add x15, x6, x12
    add x13, x10, x15, lsl #6
    add x13, x13, x12, lsl #2
    ldr s2, [x13]
    fmul s0, s0, s2
    str s0, [x7, x12, lsl #2]
    b 1b

    // Apply rows 8..r-1 to the first 8 equations before the 8x8 solve.
4:
    mov x12, #8
5:
    cmp x12, x16
    b.ge 8f
    ldr s1, [x7, x12, lsl #2]
    mov x11, xzr
6:
    cmp x11, #8
    b.ge 7f
    ldr s0, [x7, x11, lsl #2]
    add x15, x6, x11
    add x13, x10, x15, lsl #6
    add x13, x13, x12, lsl #2
    ldr s2, [x13]
    fmsub s0, s2, s1, s0
    str s0, [x7, x11, lsl #2]
    add x11, x11, #1
    b 6b
7:
    add x12, x12, #1
    b 5b

8:
    add x13, x10, x6, lsl #6
    TRSV8T_SOLVE_ROW_STRIDE 64, x7, x13

    cbz x6, 13f
    ld1 {v16.4s, v17.4s}, [x7]
    mov x11, x6
    mov x14, x10
    mov x15, x0
9:
    ldp q0, q1, [x14]
    fmul v2.4s, v0.4s, v16.4s
    fmla v2.4s, v1.4s, v17.4s
    faddp v2.4s, v2.4s, v2.4s
    faddp v2.4s, v2.4s, v2.4s
    fmov s4, s2

    ldr s6, [x15]
    fsub s6, s6, s4

    cmp x16, #8
    b.eq 12f

    mov x12, #8
10:
    cmp x12, x16
    b.ge 12f
    ldr s1, [x7, x12, lsl #2]
    add x13, x14, x12, lsl #2
    ldr s2, [x13]
    fmsub s6, s2, s1, s6
    add x12, x12, #1
    b 10b

12:
    str s6, [x15]

    add x14, x14, #64
    add x15, x15, #4
    subs x11, x11, #1
    b.ne 9b
13:
.endm

// -----------------------------------------------------------------------------
// _s_trsv_ln_th16(y, x, L, n)
// -----------------------------------------------------------------------------
_s_trsv_ln_th16:
    cbz x3, L_trsvn16_done

    and x16, x3, #15            // edge rows
    lsr x4, x3, #4              // ntiles = n / 16
    lsl x9, x3, #6              // row-strip stride bytes = n * 64
    mov x5, #0                  // b = 0

L_trsvn16_block_loop:
    cmp x5, x4
    b.ge L_trsvn16_after_full

    lsl x6, x5, #4              // start = b * 16
    add x7, x1, x6, lsl #2      // x_local
    add x8, x0, x6, lsl #2      // y_local

    ld1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x8]

    cbz x6, L_trsvn16_skip_prev

    mul x10, x5, x9
    add x10, x2, x10            // block-row base (16 x n view)

    mov x11, #0                 // c = 0
    lsr x14, x6, #2             // 4-col groups
    cbz x14, L_trsvn16_prev_tail
    movi v20.16b, #0
    movi v21.16b, #0
    movi v22.16b, #0
    movi v23.16b, #0

L_trsvn16_prev_loop4:
    add x15, x1, x11, lsl #2
    ldr q24, [x15]              // x[c:c+3]

    lsl x12, x11, #6
    add x13, x10, x12

    ldp q16, q17, [x13, #0]
    ldp q18, q19, [x13, #32]
    fmls v0.4s, v16.4s, v24.s[0]
    fmls v1.4s, v17.4s, v24.s[0]
    fmls v2.4s, v18.4s, v24.s[0]
    fmls v3.4s, v19.4s, v24.s[0]

    ldp q16, q17, [x13, #64]
    ldp q18, q19, [x13, #96]
    fmls v20.4s, v16.4s, v24.s[1]
    fmls v21.4s, v17.4s, v24.s[1]
    fmls v22.4s, v18.4s, v24.s[1]
    fmls v23.4s, v19.4s, v24.s[1]

    ldp q16, q17, [x13, #128]
    ldp q18, q19, [x13, #160]
    fmls v0.4s, v16.4s, v24.s[2]
    fmls v1.4s, v17.4s, v24.s[2]
    fmls v2.4s, v18.4s, v24.s[2]
    fmls v3.4s, v19.4s, v24.s[2]

    ldp q16, q17, [x13, #192]
    ldp q18, q19, [x13, #224]
    fmls v20.4s, v16.4s, v24.s[3]
    fmls v21.4s, v17.4s, v24.s[3]
    fmls v22.4s, v18.4s, v24.s[3]
    fmls v23.4s, v19.4s, v24.s[3]

    add x11, x11, #4
    subs x14, x14, #1
    b.ne L_trsvn16_prev_loop4

    fadd v0.4s, v0.4s, v20.4s
    fadd v1.4s, v1.4s, v21.4s
    fadd v2.4s, v2.4s, v22.4s
    fadd v3.4s, v3.4s, v23.4s

L_trsvn16_prev_tail:
    cmp x11, x6
    b.ge L_trsvn16_skip_prev

L_trsvn16_prev_loop1:
    ldr s4, [x1, x11, lsl #2]
    lsl x12, x11, #6
    add x13, x10, x12
    ldp q16, q17, [x13, #0]
    ldp q18, q19, [x13, #32]
    fmls v0.4s, v16.4s, v4.s[0]
    fmls v1.4s, v17.4s, v4.s[0]
    fmls v2.4s, v18.4s, v4.s[0]
    fmls v3.4s, v19.4s, v4.s[0]
    add x11, x11, #1
    cmp x11, x6
    b.lt L_trsvn16_prev_loop1

L_trsvn16_skip_prev:
    st1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x7]

    // Diagonal block pointer
    mul x10, x5, x9
    add x10, x2, x10
    lsl x12, x6, #6
    add x10, x10, x12

    // Solve first 8 columns, update trailing 8 rows, then solve trailing 8x8.
    TRSV8N_SOLVE_COL_STRIDE 64, x7, x10
    TRSV8N_UPDATE8_COL_STRIDE 64, x7, x10, 32, 0

    add x11, x10, #544          // sub-block (8,8)
    add x12, x7, #32
    TRSV8N_SOLVE_COL_STRIDE 64, x12, x11

    add x5, x5, #1
    b L_trsvn16_block_loop

L_trsvn16_after_full:
    cbz x16, L_trsvn16_done
    cmp x16, #8
    b.lt L_trsvn16_scalar_edge
    STRSV_LN_EDGE8PLUS_TH16
    b L_trsvn16_done

L_trsvn16_scalar_edge:
    STRSV_LN_EDGE 6, 2, 4

L_trsvn16_done:
    ret

// -----------------------------------------------------------------------------
// _s_trsv_lt_th16(y, x, L, n)
// -----------------------------------------------------------------------------
_s_trsv_lt_th16:
    cbz x3, L_trsvt16_done

    and x16, x3, #15            // edge rows
    lsr x4, x3, #4              // ntiles = n / 16
    lsl x9, x3, #6              // strip stride bytes = n * 64

    cbz x16, L_trsvt16_no_edge
    cbnz x4, L_trsvt16_check_vector_edge
    cmp x16, #13
    b.ge L_trsvt16_scalar_edge
L_trsvt16_check_vector_edge:
    cmp x16, #8
    b.lt L_trsvt16_scalar_edge
    STRSV_LT_EDGE8_TH16
    b L_trsvt16_no_edge

L_trsvt16_scalar_edge:
    STRSV_LT_EDGE 6, 2, 4

L_trsvt16_no_edge:
    cbz x4, L_trsvt16_done
    sub x4, x4, #1              // b = ntiles - 1

L_trsvt16_block_loop:
    lsl x6, x4, #4              // start = b * 16

    mul x10, x4, x9
    add x10, x2, x10            // strip base (n x 16, row-major view)

    lsl x12, x6, #6
    add x13, x10, x12           // diagonal 16x16 base

    add x7, x1, x6, lsl #2      // x_local
    add x8, x0, x6, lsl #2      // y_local

    ld1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x8]
    st1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x7]

    // Solve bottom 8x8, update top 8 rows, then solve top 8x8.
    add x11, x13, #544          // sub-block (8,8)
    add x12, x7, #32
    TRSV8T_SOLVE_ROW_STRIDE 64, x12, x11

    add x14, x13, #32           // rows 0..7, cols 8..15
    add x12, x7, #32
    mov x15, x7
    TRSV8T_UPDATE8_ROW_STRIDE 64, x14, x12, x15

    TRSV8T_SOLVE_ROW_STRIDE 64, x7, x13

    cbz x6, L_trsvt16_next_block

    ld1 {v16.4s, v17.4s, v18.4s, v19.4s}, [x7]

    mov x11, x6
    mov x14, x10                // row pointer in strip
    mov x15, x0                 // y top pointer

L_trsvt16_update_top_loop:
    ld1 {v0.4s, v1.4s, v2.4s, v3.4s}, [x14]

    fmul v4.4s, v0.4s, v16.4s
    fmla v4.4s, v1.4s, v17.4s
    fmla v4.4s, v2.4s, v18.4s
    fmla v4.4s, v3.4s, v19.4s
    faddp v4.4s, v4.4s, v4.4s
    faddp v4.4s, v4.4s, v4.4s
    fmov s20, s4

    ldr s21, [x15]
    fsub s21, s21, s20
    str s21, [x15]

    add x14, x14, #64
    add x15, x15, #4
    subs x11, x11, #1
    b.ne L_trsvt16_update_top_loop

L_trsvt16_next_block:
    subs x4, x4, #1
    b.ge L_trsvt16_block_loop

L_trsvt16_done:
    ret

// -----------------------------------------------------------------------------
// _s_trsv_ln_th8(y, x, L, n)
// -----------------------------------------------------------------------------
_s_trsv_ln_th8:
    cbz x3, L_trsvn8_done

    and x16, x3, #7             // edge rows
    lsr x4, x3, #3              // ntiles = n / 8
    lsl x9, x3, #5              // row-strip stride bytes = n * 32
    mov x5, #0                  // b = 0

L_trsvn8_block_loop:
    cmp x5, x4
    b.ge L_trsvn8_after_full

    lsl x6, x5, #3              // start = b * 8
    add x7, x1, x6, lsl #2      // x_local
    add x8, x0, x6, lsl #2      // y_local

    ld1 {v0.4s, v1.4s}, [x8]

    cbz x6, L_trsvn8_skip_prev

    mul x10, x5, x9
    add x10, x2, x10            // block-row base (8 x n view)

    mov x11, #0
    lsr x14, x6, #2             // 4-col groups
    cbz x14, L_trsvn8_prev_tail
    movi v20.16b, #0
    movi v21.16b, #0

L_trsvn8_prev_loop4:
    add x15, x1, x11, lsl #2
    ldr q24, [x15]              // x[c:c+3]

    lsl x12, x11, #5
    add x13, x10, x12

    ldp q16, q17, [x13, #0]
    fmls v0.4s, v16.4s, v24.s[0]
    fmls v1.4s, v17.4s, v24.s[0]

    ldp q16, q17, [x13, #32]
    fmls v20.4s, v16.4s, v24.s[1]
    fmls v21.4s, v17.4s, v24.s[1]

    ldp q16, q17, [x13, #64]
    fmls v0.4s, v16.4s, v24.s[2]
    fmls v1.4s, v17.4s, v24.s[2]

    ldp q16, q17, [x13, #96]
    fmls v20.4s, v16.4s, v24.s[3]
    fmls v21.4s, v17.4s, v24.s[3]

    add x11, x11, #4
    subs x14, x14, #1
    b.ne L_trsvn8_prev_loop4

    fadd v0.4s, v0.4s, v20.4s
    fadd v1.4s, v1.4s, v21.4s

L_trsvn8_prev_tail:
    cmp x11, x6
    b.ge L_trsvn8_skip_prev

L_trsvn8_prev_loop1:
    ldr s4, [x1, x11, lsl #2]
    lsl x12, x11, #5
    add x13, x10, x12
    ldp q16, q17, [x13, #0]
    fmls v0.4s, v16.4s, v4.s[0]
    fmls v1.4s, v17.4s, v4.s[0]
    add x11, x11, #1
    cmp x11, x6
    b.lt L_trsvn8_prev_loop1

L_trsvn8_skip_prev:
    st1 {v0.4s, v1.4s}, [x7]

    mul x10, x5, x9
    add x10, x2, x10
    lsl x12, x6, #5
    add x10, x10, x12           // diagonal 8x8 block base

    TRSV8N_SOLVE_COL_STRIDE 32, x7, x10

    add x5, x5, #1
    b L_trsvn8_block_loop

L_trsvn8_after_full:
    cbz x16, L_trsvn8_done
    STRSV_LN_EDGE 5, 2, 3

L_trsvn8_done:
    ret

// -----------------------------------------------------------------------------
// _s_trsv_lt_th8(y, x, L, n)
// -----------------------------------------------------------------------------
_s_trsv_lt_th8:
    cbz x3, L_trsvt8_done

    and x16, x3, #7             // edge rows
    lsr x4, x3, #3              // ntiles = n / 8
    lsl x9, x3, #5              // strip stride bytes = n * 32

    cbz x16, L_trsvt8_no_edge
    STRSV_LT_EDGE 5, 2, 3

L_trsvt8_no_edge:
    cbz x4, L_trsvt8_done
    sub x4, x4, #1              // b = ntiles - 1

L_trsvt8_block_loop:
    lsl x6, x4, #3              // start = b * 8

    mul x10, x4, x9
    add x10, x2, x10            // strip base (n x 8, row-major view)

    lsl x12, x6, #5
    add x13, x10, x12           // diagonal 8x8 block base

    add x7, x1, x6, lsl #2      // x_local
    add x8, x0, x6, lsl #2      // y_local

    ld1 {v0.4s, v1.4s}, [x8]
    st1 {v0.4s, v1.4s}, [x7]

    TRSV8T_SOLVE_ROW_STRIDE 32, x7, x13

    cbz x6, L_trsvt8_next_block

    ld1 {v16.4s, v17.4s}, [x7]
    mov x11, x6
    mov x14, x10                // row pointer
    mov x15, x0                 // y top pointer

L_trsvt8_update_top_loop:
    ld1 {v0.4s, v1.4s}, [x14]
    fmul v2.4s, v0.4s, v16.4s
    fmla v2.4s, v1.4s, v17.4s
    faddp v2.4s, v2.4s, v2.4s
    faddp v2.4s, v2.4s, v2.4s
    fmov s4, s2

    ldr s6, [x15]
    fsub s6, s6, s4
    str s6, [x15]

    add x14, x14, #32
    add x15, x15, #4
    subs x11, x11, #1
    b.ne L_trsvt8_update_top_loop

L_trsvt8_next_block:
    subs x4, x4, #1
    b.ge L_trsvt8_block_loop

L_trsvt8_done:
    ret


// -----------------------------------------------------------------------------
// _d_trsv_ln_th8(y, x, L, n)
// -----------------------------------------------------------------------------
_d_trsv_ln_th8:
    cbz x3, L_dtrsvn8_done

    and x16, x3, #7             // edge rows
    lsr x4, x3, #3              // ntiles = n / 8
    lsl x9, x3, #6              // row-strip stride bytes = n * 64
    mov x5, xzr                 // b = 0

L_dtrsvn8_block_loop:
    cmp x5, x4
    b.ge L_dtrsvn8_after_full

    lsl x6, x5, #3              // start = b * 8
    add x7, x1, x6, lsl #3      // x_local
    add x8, x0, x6, lsl #3      // y_local

    ldp q0, q1, [x8]
    ldp q2, q3, [x8, #32]

    cbz x6, L_dtrsvn8_skip_prev

    mul x10, x5, x9
    add x10, x2, x10            // block-row base (8 x n view)

    mov x11, xzr
    lsr x14, x6, #1             // 2-col groups
    cbz x14, L_dtrsvn8_prev_tail
    movi v20.16b, #0
    movi v21.16b, #0
    movi v22.16b, #0
    movi v23.16b, #0

L_dtrsvn8_prev_loop2:
    add x15, x1, x11, lsl #3
    ldr q24, [x15]              // x[c:c+1]

    lsl x12, x11, #6
    add x13, x10, x12

    ldp q16, q17, [x13, #0]
    ldp q18, q19, [x13, #32]
    fmls v0.2d, v16.2d, v24.d[0]
    fmls v1.2d, v17.2d, v24.d[0]
    fmls v2.2d, v18.2d, v24.d[0]
    fmls v3.2d, v19.2d, v24.d[0]

    ldp q16, q17, [x13, #64]
    ldp q18, q19, [x13, #96]
    fmls v20.2d, v16.2d, v24.d[1]
    fmls v21.2d, v17.2d, v24.d[1]
    fmls v22.2d, v18.2d, v24.d[1]
    fmls v23.2d, v19.2d, v24.d[1]

    add x11, x11, #2
    subs x14, x14, #1
    b.ne L_dtrsvn8_prev_loop2

    fadd v0.2d, v0.2d, v20.2d
    fadd v1.2d, v1.2d, v21.2d
    fadd v2.2d, v2.2d, v22.2d
    fadd v3.2d, v3.2d, v23.2d

L_dtrsvn8_prev_tail:
    cmp x11, x6
    b.ge L_dtrsvn8_skip_prev

L_dtrsvn8_prev_loop1:
    ldr d4, [x1, x11, lsl #3]
    lsl x12, x11, #6
    add x13, x10, x12
    ldp q16, q17, [x13, #0]
    ldp q18, q19, [x13, #32]
    fmls v0.2d, v16.2d, v4.d[0]
    fmls v1.2d, v17.2d, v4.d[0]
    fmls v2.2d, v18.2d, v4.d[0]
    fmls v3.2d, v19.2d, v4.d[0]
    add x11, x11, #1
    cmp x11, x6
    b.lt L_dtrsvn8_prev_loop1

L_dtrsvn8_skip_prev:
    stp q0, q1, [x7]
    stp q2, q3, [x7, #32]

    // Diagonal 8x8 block base.
    mul x10, x5, x9
    add x10, x2, x10
    lsl x12, x6, #6
    add x10, x10, x12

    // Unrolled lower-triangular solve for the 8x8 diagonal block.
    ldr d0, [x7, #0]
    ldr d24, [x10, #0]
    fmul d0, d0, d24
    str d0, [x7, #0]

    ldr d1, [x7, #8]
    ldr d24, [x10, #8]
    fmsub d1, d24, d0, d1
    ldr d24, [x10, #72]
    fmul d1, d1, d24
    str d1, [x7, #8]

    ldr d2, [x7, #16]
    ldr d24, [x10, #16]
    fmsub d2, d24, d0, d2
    ldr d24, [x10, #80]
    fmsub d2, d24, d1, d2
    ldr d24, [x10, #144]
    fmul d2, d2, d24
    str d2, [x7, #16]

    ldr d3, [x7, #24]
    ldr d24, [x10, #24]
    fmsub d3, d24, d0, d3
    ldr d24, [x10, #88]
    fmsub d3, d24, d1, d3
    ldr d24, [x10, #152]
    fmsub d3, d24, d2, d3
    ldr d24, [x10, #216]
    fmul d3, d3, d24
    str d3, [x7, #24]

    ldr d4, [x7, #32]
    ldr d24, [x10, #32]
    fmsub d4, d24, d0, d4
    ldr d24, [x10, #96]
    fmsub d4, d24, d1, d4
    ldr d24, [x10, #160]
    fmsub d4, d24, d2, d4
    ldr d24, [x10, #224]
    fmsub d4, d24, d3, d4
    ldr d24, [x10, #288]
    fmul d4, d4, d24
    str d4, [x7, #32]

    ldr d5, [x7, #40]
    ldr d24, [x10, #40]
    fmsub d5, d24, d0, d5
    ldr d24, [x10, #104]
    fmsub d5, d24, d1, d5
    ldr d24, [x10, #168]
    fmsub d5, d24, d2, d5
    ldr d24, [x10, #232]
    fmsub d5, d24, d3, d5
    ldr d24, [x10, #296]
    fmsub d5, d24, d4, d5
    ldr d24, [x10, #360]
    fmul d5, d5, d24
    str d5, [x7, #40]

    ldr d6, [x7, #48]
    ldr d24, [x10, #48]
    fmsub d6, d24, d0, d6
    ldr d24, [x10, #112]
    fmsub d6, d24, d1, d6
    ldr d24, [x10, #176]
    fmsub d6, d24, d2, d6
    ldr d24, [x10, #240]
    fmsub d6, d24, d3, d6
    ldr d24, [x10, #304]
    fmsub d6, d24, d4, d6
    ldr d24, [x10, #368]
    fmsub d6, d24, d5, d6
    ldr d24, [x10, #432]
    fmul d6, d6, d24
    str d6, [x7, #48]

    ldr d7, [x7, #56]
    ldr d24, [x10, #56]
    fmsub d7, d24, d0, d7
    ldr d24, [x10, #120]
    fmsub d7, d24, d1, d7
    ldr d24, [x10, #184]
    fmsub d7, d24, d2, d7
    ldr d24, [x10, #248]
    fmsub d7, d24, d3, d7
    ldr d24, [x10, #312]
    fmsub d7, d24, d4, d7
    ldr d24, [x10, #376]
    fmsub d7, d24, d5, d7
    ldr d24, [x10, #440]
    fmsub d7, d24, d6, d7
    ldr d24, [x10, #504]
    fmul d7, d7, d24
    str d7, [x7, #56]

L_dtrsvn8_next_block:
    add x5, x5, #1
    b L_dtrsvn8_block_loop

L_dtrsvn8_after_full:
    cbz x16, L_dtrsvn8_done
    DTRSV_LN_EDGE 6, 3, 3

L_dtrsvn8_done:
    ret


// -----------------------------------------------------------------------------
// _d_trsv_lt_th8(y, x, L, n)
// -----------------------------------------------------------------------------
_d_trsv_lt_th8:
    cbz x3, L_dtrsvt8_done

    and x16, x3, #7             // edge rows
    lsr x4, x3, #3              // ntiles = n / 8
    lsl x9, x3, #6              // strip stride bytes = n * 64

    cbz x16, L_dtrsvt8_no_edge
    DTRSV_LT_EDGE 6, 3, 3

L_dtrsvt8_no_edge:
    cbz x4, L_dtrsvt8_done
    sub x4, x4, #1              // b = ntiles - 1

L_dtrsvt8_block_loop:
    lsl x6, x4, #3              // start = b * 8

    mul x10, x4, x9
    add x10, x2, x10            // strip base (n x 8, row-major view)

    lsl x12, x6, #6
    add x13, x10, x12           // diagonal 8x8 block base

    add x7, x1, x6, lsl #3      // x_local
    add x8, x0, x6, lsl #3      // y_local

    ldp q0, q1, [x8]
    ldp q2, q3, [x8, #32]
    stp q0, q1, [x7]
    stp q2, q3, [x7, #32]

    // Unrolled upper-triangular solve for the 8x8 diagonal block.
    ldr d7, [x7, #56]
    ldr d24, [x13, #504]
    fmul d7, d7, d24
    str d7, [x7, #56]

    ldr d6, [x7, #48]
    ldr d24, [x13, #440]
    fmsub d6, d24, d7, d6
    ldr d24, [x13, #432]
    fmul d6, d6, d24
    str d6, [x7, #48]

    ldr d5, [x7, #40]
    ldr d24, [x13, #376]
    fmsub d5, d24, d7, d5
    ldr d24, [x13, #368]
    fmsub d5, d24, d6, d5
    ldr d24, [x13, #360]
    fmul d5, d5, d24
    str d5, [x7, #40]

    ldr d4, [x7, #32]
    ldr d24, [x13, #312]
    fmsub d4, d24, d7, d4
    ldr d24, [x13, #304]
    fmsub d4, d24, d6, d4
    ldr d24, [x13, #296]
    fmsub d4, d24, d5, d4
    ldr d24, [x13, #288]
    fmul d4, d4, d24
    str d4, [x7, #32]

    ldr d3, [x7, #24]
    ldr d24, [x13, #248]
    fmsub d3, d24, d7, d3
    ldr d24, [x13, #240]
    fmsub d3, d24, d6, d3
    ldr d24, [x13, #232]
    fmsub d3, d24, d5, d3
    ldr d24, [x13, #224]
    fmsub d3, d24, d4, d3
    ldr d24, [x13, #216]
    fmul d3, d3, d24
    str d3, [x7, #24]

    ldr d2, [x7, #16]
    ldr d24, [x13, #184]
    fmsub d2, d24, d7, d2
    ldr d24, [x13, #176]
    fmsub d2, d24, d6, d2
    ldr d24, [x13, #168]
    fmsub d2, d24, d5, d2
    ldr d24, [x13, #160]
    fmsub d2, d24, d4, d2
    ldr d24, [x13, #152]
    fmsub d2, d24, d3, d2
    ldr d24, [x13, #144]
    fmul d2, d2, d24
    str d2, [x7, #16]

    ldr d1, [x7, #8]
    ldr d24, [x13, #120]
    fmsub d1, d24, d7, d1
    ldr d24, [x13, #112]
    fmsub d1, d24, d6, d1
    ldr d24, [x13, #104]
    fmsub d1, d24, d5, d1
    ldr d24, [x13, #96]
    fmsub d1, d24, d4, d1
    ldr d24, [x13, #88]
    fmsub d1, d24, d3, d1
    ldr d24, [x13, #80]
    fmsub d1, d24, d2, d1
    ldr d24, [x13, #72]
    fmul d1, d1, d24
    str d1, [x7, #8]

    ldr d0, [x7, #0]
    ldr d24, [x13, #56]
    fmsub d0, d24, d7, d0
    ldr d24, [x13, #48]
    fmsub d0, d24, d6, d0
    ldr d24, [x13, #40]
    fmsub d0, d24, d5, d0
    ldr d24, [x13, #32]
    fmsub d0, d24, d4, d0
    ldr d24, [x13, #24]
    fmsub d0, d24, d3, d0
    ldr d24, [x13, #16]
    fmsub d0, d24, d2, d0
    ldr d24, [x13, #8]
    fmsub d0, d24, d1, d0
    ldr d24, [x13, #0]
    fmul d0, d0, d24
    str d0, [x7, #0]

    cbz x6, L_dtrsvt8_next_block

    // Update top part: y_top -= strip_top * x_local
    ldp q16, q17, [x7]
    ldp q18, q19, [x7, #32]

    mov x11, x6
    mov x14, x10                // strip row pointer
    mov x15, x0                 // y top pointer
L_dtrsvt8_update_top_loop:
    ldp q0, q1, [x14]
    ldp q2, q3, [x14, #32]

    fmul v4.2d, v0.2d, v16.2d
    fmla v4.2d, v1.2d, v17.2d
    fmla v4.2d, v2.2d, v18.2d
    fmla v4.2d, v3.2d, v19.2d
    faddp d5, v4.2d

    ldr d6, [x15]
    fsub d6, d6, d5
    str d6, [x15]

    add x14, x14, #64
    add x15, x15, #8
    subs x11, x11, #1
    b.ne L_dtrsvt8_update_top_loop

L_dtrsvt8_next_block:
    subs x4, x4, #1
    b.ge L_dtrsvt8_block_loop

L_dtrsvt8_done:
    ret
