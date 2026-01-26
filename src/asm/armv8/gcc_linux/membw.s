.section .text
    .global memread
    .type memread, %function

// ==========================================
// memread
// Tests max memory read bandwidth.
// x0 = array pointer (start)
// x1 = size in bytes
// ==========================================
memread:
    // Calculate the end pointer: x1 = start_ptr + size
    add x1, x0, x1

    .p2align 4
.Lloop:
    // ldp loads 256 bits (32 bytes) at a time.
    // 8 ldp instructions = 256 bytes per iteration.
    // We overwrite v0 and v1 repeatedly as we only care about memory traffic.
    ldp q0, q1, [x0]
    ldp q0, q1, [x0, #32]
    ldp q0, q1, [x0, #64]
    ldp q0, q1, [x0, #96]
    ldp q0, q1, [x0, #128]
    ldp q0, q1, [x0, #160]
    ldp q0, q1, [x0, #192]
    ldp q0, q1, [x0, #224]

    // Advance pointer by 256 bytes
    add x0, x0, #256
    
    // Check if we reached the end
    cmp x0, x1
    b.ne .Lloop

    ret
    .size memread, .-memread
    .section .note.GNU-stack,"",@progbits