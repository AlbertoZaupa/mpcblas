.text
    .globl _memread
    .p2align 2

// ==========================================
// _memread
// ==========================================
_memread:
    add x1, x0, x1

    .p2align 4
L_Lloop:
    ldp q0, q1, [x0]
    ldp q0, q1, [x0, #32]
    ldp q0, q1, [x0, #64]
    ldp q0, q1, [x0, #96]
    ldp q0, q1, [x0, #128]
    ldp q0, q1, [x0, #160]
    ldp q0, q1, [x0, #192]
    ldp q0, q1, [x0, #224]

    add x0, x0, #256
    cmp x0, x1
    b.ne L_Lloop

    ret