.section .text
    .global crunchaway 
    .type crunchaway, %function

// ==========================================
// crunchaway
// Tests max FP32 throughput.
// x0 = number of FLOPs to process (roughly)
// ==========================================
crunchaway:
    mov x1, xzr         // loop counter = 0

    // Initialize 16 vector registers (v0-v15) to 0.0f
    // (We use a harmless value so FMAs don't overflow/NaN)
    movi v0.4s, #0
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0
    movi v4.4s, #0
    movi v5.4s, #0
    movi v6.4s, #0
    movi v7.4s, #0
    movi v8.4s, #0
    movi v9.4s, #0
    movi v10.4s, #0
    movi v11.4s, #0
    movi v12.4s, #0
    movi v13.4s, #0
    movi v14.4s, #0
    movi v15.4s, #0

    .p2align 4
.Lloop:
    // 16 independent FMA operations to saturate the execution units.
    // v_i = v_i + v_i * v_i
    fmla v0.4s, v0.4s, v0.4s
    fmla v1.4s, v1.4s, v1.4s
    fmla v2.4s, v2.4s, v2.4s
    fmla v3.4s, v3.4s, v3.4s
    fmla v4.4s, v4.4s, v4.4s
    fmla v5.4s, v5.4s, v5.4s
    fmla v6.4s, v6.4s, v6.4s
    fmla v7.4s, v7.4s, v7.4s
    fmla v8.4s, v8.4s, v8.4s
    fmla v9.4s, v9.4s, v9.4s
    fmla v10.4s, v10.4s, v10.4s
    fmla v11.4s, v11.4s, v11.4s
    fmla v12.4s, v12.4s, v12.4s
    fmla v13.4s, v13.4s, v13.4s
    fmla v14.4s, v14.4s, v14.4s
    fmla v15.4s, v15.4s, v15.4s

    // Increment by 64 (representing 16 vectors * 4 floats)
    add x1, x1, #64
    cmp x1, x0
    b.ne .Lloop

    ret
    .size crunchaway, .-crunchaway
    .section .note.GNU-stack,"",@progbits