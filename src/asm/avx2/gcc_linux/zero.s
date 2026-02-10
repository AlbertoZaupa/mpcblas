# ============================================================================
# zero_16(f32* dst, u64 n)
#
# Zeroes out n f32 elements at dst.
# n must be a multiple of 32 (128 bytes => 2 vmovups per iteration,
# unroll factor 2 => 16 ymm stores = 512 bytes per loop iteration).
#
# Arguments:
#   rdi = f32* dst
#   rsi = u64  n   (number of f32 elements)
# ============================================================================

.section .text
    .global zero_16
    .type zero_16, @function

zero_16:
    # Convert element count to byte count
    shlq $2, %rsi               # rsi = n * 4 (bytes)
    addq %rdi, %rsi             # rsi = dst + n*4 = end pointer

    # Zero out ymm0
    vxorps %ymm0, %ymm0, %ymm0

    .p2align 4
.Lzero_loop:
    # Iteration 1: 256 bytes
    vmovups %ymm0,   0(%rdi)
    vmovups %ymm0,  32(%rdi)
    vmovups %ymm0,  64(%rdi)
    vmovups %ymm0,  96(%rdi)
    vmovups %ymm0, 128(%rdi)
    vmovups %ymm0, 160(%rdi)
    vmovups %ymm0, 192(%rdi)
    vmovups %ymm0, 224(%rdi)

    # Iteration 2: 256 bytes
    vmovups %ymm0, 256(%rdi)
    vmovups %ymm0, 288(%rdi)
    vmovups %ymm0, 320(%rdi)
    vmovups %ymm0, 352(%rdi)
    vmovups %ymm0, 384(%rdi)
    vmovups %ymm0, 416(%rdi)
    vmovups %ymm0, 448(%rdi)
    vmovups %ymm0, 480(%rdi)

    addq $512, %rdi
    cmpq %rsi, %rdi
    jb .Lzero_loop

    vzeroupper
    ret

    .size zero_16, .-zero_16
    .section .note.GNU-stack,"",@progbits
