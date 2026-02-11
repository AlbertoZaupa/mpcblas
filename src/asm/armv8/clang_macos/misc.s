.text
    .globl _materialize_identity_th16
    .globl _materialize_identity_th8
    .globl _zero_64
    .p2align 2

// ============================================================================
// _zero_64
// Zeroes out n f32 elements at dst.  n must be a multiple of 64.
// x0 = f32* dst, x1 = u64 n
// ============================================================================
_zero_64:
    // Compute end pointer
    lsl x1, x1, #2           // n * 4 = byte count
    add x1, x0, x1           // x1 = end pointer

    movi v0.4s, #0

    .p2align 4
L_zero_loop:
    // 256 bytes per iteration (64 floats * 4 bytes)
    stp q0, q0, [x0]
    stp q0, q0, [x0, #32]
    stp q0, q0, [x0, #64]
    stp q0, q0, [x0, #96]
    stp q0, q0, [x0, #128]
    stp q0, q0, [x0, #160]
    stp q0, q0, [x0, #192]
    stp q0, q0, [x0, #224]

    add x0, x0, #256
    cmp x0, x1
    b.lt L_zero_loop

    ret


// ============================================================================
// _materialize_identity_th16
// Write TH=16 tiled identity matrix.
// x0 = f32* dst, x1 = u64 n (must be multiple of 16)
// Block size = 16x16 = 1024 bytes
// ============================================================================
    .p2align 2
_materialize_identity_th16:
    // Zero register
    movi v0.4s, #0

    // Write first 16x16 identity block (1024 bytes of zeros + diagonal 1.0f)
    // Zero out 1024 bytes = 64 q-regs worth, but we use 32 stp pairs
    stp q0, q0, [x0]
    stp q0, q0, [x0, #32]
    stp q0, q0, [x0, #64]
    stp q0, q0, [x0, #96]
    stp q0, q0, [x0, #128]
    stp q0, q0, [x0, #160]
    stp q0, q0, [x0, #192]
    stp q0, q0, [x0, #224]
    stp q0, q0, [x0, #256]
    stp q0, q0, [x0, #288]
    stp q0, q0, [x0, #320]
    stp q0, q0, [x0, #352]
    stp q0, q0, [x0, #384]
    stp q0, q0, [x0, #416]
    stp q0, q0, [x0, #448]
    stp q0, q0, [x0, #480]
    stp q0, q0, [x0, #512]
    stp q0, q0, [x0, #544]
    stp q0, q0, [x0, #576]
    stp q0, q0, [x0, #608]
    stp q0, q0, [x0, #640]
    stp q0, q0, [x0, #672]
    stp q0, q0, [x0, #704]
    stp q0, q0, [x0, #736]
    stp q0, q0, [x0, #768]
    stp q0, q0, [x0, #800]
    stp q0, q0, [x0, #832]
    stp q0, q0, [x0, #864]
    stp q0, q0, [x0, #896]
    stp q0, q0, [x0, #928]
    stp q0, q0, [x0, #960]
    stp q0, q0, [x0, #992]

    // Store 1.0f on the diagonal
    // Element (i,i) is at byte offset i*(TH*4 + 4) = i*68
    mov w2, #0x3f800000       // IEEE-754 1.0f
    str w2, [x0]              // (0,0)
    str w2, [x0, #68]         // (1,1)
    str w2, [x0, #136]        // (2,2)
    str w2, [x0, #204]        // (3,3)
    str w2, [x0, #272]        // (4,4)
    str w2, [x0, #340]        // (5,5)
    str w2, [x0, #408]        // (6,6)
    str w2, [x0, #476]        // (7,7)
    str w2, [x0, #544]        // (8,8)
    str w2, [x0, #612]        // (9,9)
    str w2, [x0, #680]        // (10,10)
    str w2, [x0, #748]        // (11,11)
    str w2, [x0, #816]        // (12,12)
    str w2, [x0, #884]        // (13,13)
    str w2, [x0, #952]        // (14,14)
    str w2, [x0, #1020]       // (15,15)

    // Save reference pointer & advance dst
    mov x8, x0                // x8 = pointer to reference identity block
    add x0, x0, #1024         // advance past first block

    // Compute loop bounds
    lsr x9, x1, #4            // x9 = n/16 (blocks per tile row)

    sub x10, x9, #1           // x10 = n/16 - 1 (outer loop count)
    cbz x10, L_done_th16      // if n == 16, done

    .p2align 4
L_outer_th16:
    // Write n/16 zero blocks (inner loop)
    mov x3, x9                // inner loop counter

    .p2align 4
L_zero_block_th16:
    stp q0, q0, [x0]
    stp q0, q0, [x0, #32]
    stp q0, q0, [x0, #64]
    stp q0, q0, [x0, #96]
    stp q0, q0, [x0, #128]
    stp q0, q0, [x0, #160]
    stp q0, q0, [x0, #192]
    stp q0, q0, [x0, #224]
    stp q0, q0, [x0, #256]
    stp q0, q0, [x0, #288]
    stp q0, q0, [x0, #320]
    stp q0, q0, [x0, #352]
    stp q0, q0, [x0, #384]
    stp q0, q0, [x0, #416]
    stp q0, q0, [x0, #448]
    stp q0, q0, [x0, #480]
    stp q0, q0, [x0, #512]
    stp q0, q0, [x0, #544]
    stp q0, q0, [x0, #576]
    stp q0, q0, [x0, #608]
    stp q0, q0, [x0, #640]
    stp q0, q0, [x0, #672]
    stp q0, q0, [x0, #704]
    stp q0, q0, [x0, #736]
    stp q0, q0, [x0, #768]
    stp q0, q0, [x0, #800]
    stp q0, q0, [x0, #832]
    stp q0, q0, [x0, #864]
    stp q0, q0, [x0, #896]
    stp q0, q0, [x0, #928]
    stp q0, q0, [x0, #960]
    stp q0, q0, [x0, #992]
    add x0, x0, #1024
    sub x3, x3, #1
    cbnz x3, L_zero_block_th16

    // Copy reference identity block (1024 bytes)
    // Use 8 q-regs at a time, 4 rounds
    // Round 1: bytes 0-255
    ldp q1, q2, [x8]
    ldp q3, q4, [x8, #32]
    ldp q5, q6, [x8, #64]
    ldp q7, q16, [x8, #96]
    ldp q17, q18, [x8, #128]
    ldp q19, q20, [x8, #160]
    ldp q21, q22, [x8, #192]
    ldp q23, q24, [x8, #224]
    stp q1, q2, [x0]
    stp q3, q4, [x0, #32]
    stp q5, q6, [x0, #64]
    stp q7, q16, [x0, #96]
    stp q17, q18, [x0, #128]
    stp q19, q20, [x0, #160]
    stp q21, q22, [x0, #192]
    stp q23, q24, [x0, #224]

    // Round 2: bytes 256-511
    ldp q1, q2, [x8, #256]
    ldp q3, q4, [x8, #288]
    ldp q5, q6, [x8, #320]
    ldp q7, q16, [x8, #352]
    ldp q17, q18, [x8, #384]
    ldp q19, q20, [x8, #416]
    ldp q21, q22, [x8, #448]
    ldp q23, q24, [x8, #480]
    stp q1, q2, [x0, #256]
    stp q3, q4, [x0, #288]
    stp q5, q6, [x0, #320]
    stp q7, q16, [x0, #352]
    stp q17, q18, [x0, #384]
    stp q19, q20, [x0, #416]
    stp q21, q22, [x0, #448]
    stp q23, q24, [x0, #480]

    // Round 3: bytes 512-767
    ldp q1, q2, [x8, #512]
    ldp q3, q4, [x8, #544]
    ldp q5, q6, [x8, #576]
    ldp q7, q16, [x8, #608]
    ldp q17, q18, [x8, #640]
    ldp q19, q20, [x8, #672]
    ldp q21, q22, [x8, #704]
    ldp q23, q24, [x8, #736]
    stp q1, q2, [x0, #512]
    stp q3, q4, [x0, #544]
    stp q5, q6, [x0, #576]
    stp q7, q16, [x0, #608]
    stp q17, q18, [x0, #640]
    stp q19, q20, [x0, #672]
    stp q21, q22, [x0, #704]
    stp q23, q24, [x0, #736]

    // Round 4: bytes 768-1023
    ldp q1, q2, [x8, #768]
    ldp q3, q4, [x8, #800]
    ldp q5, q6, [x8, #832]
    ldp q7, q16, [x8, #864]
    ldp q17, q18, [x8, #896]
    ldp q19, q20, [x8, #928]
    ldp q21, q22, [x8, #960]
    ldp q23, q24, [x8, #992]
    stp q1, q2, [x0, #768]
    stp q3, q4, [x0, #800]
    stp q5, q6, [x0, #832]
    stp q7, q16, [x0, #864]
    stp q17, q18, [x0, #896]
    stp q19, q20, [x0, #928]
    stp q21, q22, [x0, #960]
    stp q23, q24, [x0, #992]

    add x0, x0, #1024

    sub x10, x10, #1
    cbnz x10, L_outer_th16

L_done_th16:
    ret


// ============================================================================
// _materialize_identity_th8
// Write TH=8 tiled identity matrix.
// x0 = f32* dst, x1 = u64 n (must be multiple of 8)
// Block size = 8x8 = 256 bytes
// ============================================================================
    .p2align 2
_materialize_identity_th8:
    movi v0.4s, #0

    // Zero out first 8x8 block (256 bytes)
    stp q0, q0, [x0]
    stp q0, q0, [x0, #32]
    stp q0, q0, [x0, #64]
    stp q0, q0, [x0, #96]
    stp q0, q0, [x0, #128]
    stp q0, q0, [x0, #160]
    stp q0, q0, [x0, #192]
    stp q0, q0, [x0, #224]

    // Store 1.0f on diagonal: element (i,i) at offset i*(TH*4 + 4) = i*36
    mov w2, #0x3f800000
    str w2, [x0]              // (0,0)
    str w2, [x0, #36]         // (1,1)
    str w2, [x0, #72]         // (2,2)
    str w2, [x0, #108]        // (3,3)
    str w2, [x0, #144]        // (4,4)
    str w2, [x0, #180]        // (5,5)
    str w2, [x0, #216]        // (6,6)
    str w2, [x0, #252]        // (7,7)

    mov x8, x0
    add x0, x0, #256

    lsr x9, x1, #3            // n/8
    sub x10, x9, #1
    cbz x10, L_done_th8

    .p2align 4
L_outer_th8:
    mov x3, x9

    .p2align 4
L_zero_block_th8:
    stp q0, q0, [x0]
    stp q0, q0, [x0, #32]
    stp q0, q0, [x0, #64]
    stp q0, q0, [x0, #96]
    stp q0, q0, [x0, #128]
    stp q0, q0, [x0, #160]
    stp q0, q0, [x0, #192]
    stp q0, q0, [x0, #224]
    add x0, x0, #256
    sub x3, x3, #1
    cbnz x3, L_zero_block_th8

    // Copy reference identity block (256 bytes)
    ldp q1, q2, [x8]
    ldp q3, q4, [x8, #32]
    ldp q5, q6, [x8, #64]
    ldp q7, q16, [x8, #96]
    ldp q17, q18, [x8, #128]
    ldp q19, q20, [x8, #160]
    ldp q21, q22, [x8, #192]
    ldp q23, q24, [x8, #224]
    stp q1, q2, [x0]
    stp q3, q4, [x0, #32]
    stp q5, q6, [x0, #64]
    stp q7, q16, [x0, #96]
    stp q17, q18, [x0, #128]
    stp q19, q20, [x0, #160]
    stp q21, q22, [x0, #192]
    stp q23, q24, [x0, #224]
    add x0, x0, #256

    sub x10, x10, #1
    cbnz x10, L_outer_th8

L_done_th8:
    ret
