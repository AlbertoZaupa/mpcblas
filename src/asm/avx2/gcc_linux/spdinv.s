# s_spdinv_UUt_kernel_th16 / s_spdinv_UUt_kernel_nosym_th16
#
# Compute dst = U * U' where U is upper triangular, TH=16 tiled.
# This is an NT matmul (C += A * B') with A = B = U.
#
# void s_spdinv_UUt_kernel_th16(f32* dst, f32* U, u64 n);
# void s_spdinv_UUt_kernel_nosym_th16(f32* dst, f32* U, u64 n);

.section .text

# ============================================================================
# Shared 16x16 microkernel subroutine
#
# Computes a 16x4 subtile: accum[16x4] += A_strip[16 x nk*16] * B_strip[4 x nk*16]'
# where accum starts as s_zero.
#
# Entry:
#   r13 = A pointer (to first column of A in this k-range)
#   rcx = B pointer (to first 4 rows within tiles, offset as needed for subtile)
#   rax = number of 16x16 k-blocks
#   r15 = 1024 (block stride in bytes)
#
# Returns accumulators in ymm0-7. Clobbers ymm8-10, r13, rcx, rax, r14.
# ============================================================================
.p2align 5
subtile_16x4_kernel:
    vxorps %ymm0, %ymm0, %ymm0
    vxorps %ymm1, %ymm1, %ymm1
    vxorps %ymm2, %ymm2, %ymm2
    vxorps %ymm3, %ymm3, %ymm3
    vxorps %ymm4, %ymm4, %ymm4
    vxorps %ymm5, %ymm5, %ymm5
    vxorps %ymm6, %ymm6, %ymm6
    vxorps %ymm7, %ymm7, %ymm7

.subtile_kblock_loop:
    # Process 16 k-steps within one 16x16 block, unrolled in groups of 4

    # k = 0..3
    vmovaps (%r13), %ymm8
    vmovaps 32(%r13), %ymm9
    vbroadcastss (%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 4(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm1
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 8(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 12(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm3
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovaps 64(%r13), %ymm8
    vmovaps 96(%r13), %ymm9
    vbroadcastss 64(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 68(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm1
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 72(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 76(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm3
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovaps 128(%r13), %ymm8
    vmovaps 160(%r13), %ymm9
    vbroadcastss 128(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 132(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm1
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 136(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 140(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm3
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovaps 192(%r13), %ymm8
    vmovaps 224(%r13), %ymm9
    vbroadcastss 192(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 196(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm1
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 200(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 204(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm3
    vfmadd231ps %ymm9, %ymm10, %ymm7

    # k = 4..7
    vmovaps 256(%r13), %ymm8
    vmovaps 288(%r13), %ymm9
    vbroadcastss 256(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 260(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm1
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 264(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 268(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm3
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovaps 320(%r13), %ymm8
    vmovaps 352(%r13), %ymm9
    vbroadcastss 320(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 324(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm1
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 328(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 332(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm3
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovaps 384(%r13), %ymm8
    vmovaps 416(%r13), %ymm9
    vbroadcastss 384(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 388(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm1
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 392(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 396(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm3
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovaps 448(%r13), %ymm8
    vmovaps 480(%r13), %ymm9
    vbroadcastss 448(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 452(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm1
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 456(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 460(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm3
    vfmadd231ps %ymm9, %ymm10, %ymm7

    # k = 8..11
    vmovaps 512(%r13), %ymm8
    vmovaps 544(%r13), %ymm9
    vbroadcastss 512(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 516(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm1
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 520(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 524(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm3
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovaps 576(%r13), %ymm8
    vmovaps 608(%r13), %ymm9
    vbroadcastss 576(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 580(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm1
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 584(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 588(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm3
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovaps 640(%r13), %ymm8
    vmovaps 672(%r13), %ymm9
    vbroadcastss 640(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 644(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm1
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 648(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 652(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm3
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovaps 704(%r13), %ymm8
    vmovaps 736(%r13), %ymm9
    vbroadcastss 704(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 708(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm1
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 712(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 716(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm3
    vfmadd231ps %ymm9, %ymm10, %ymm7

    # k = 12..15
    vmovaps 768(%r13), %ymm8
    vmovaps 800(%r13), %ymm9
    vbroadcastss 768(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 772(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm1
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 776(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 780(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm3
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovaps 832(%r13), %ymm8
    vmovaps 864(%r13), %ymm9
    vbroadcastss 832(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 836(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm1
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 840(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 844(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm3
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovaps 896(%r13), %ymm8
    vmovaps 928(%r13), %ymm9
    vbroadcastss 896(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 900(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm1
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 904(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 908(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm3
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovaps 960(%r13), %ymm8
    vmovaps 992(%r13), %ymm9
    vbroadcastss 960(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 964(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm1
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 968(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 972(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm3
    vfmadd231ps %ymm9, %ymm10, %ymm7

    addq %r15, %r13            # A += 1024
    addq %r15, %rcx            # B += 1024
    decq %rax
    jnz .subtile_kblock_loop

    ret

# ============================================================================
# s_spdinv_UUt_kernel_nosym_th16
# ============================================================================
    .global s_spdinv_UUt_kernel_nosym_th16
    .type s_spdinv_UUt_kernel_nosym_th16, @function
    .p2align 5

s_spdinv_UUt_kernel_nosym_th16:
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    pushq %rbx
    pushq %rbp

    # Stack layout: we need space for saved variables across subtile calls
    # [rsp+0]  = saved rdi (dst base)
    # [rsp+8]  = saved rsi (U base)
    # [rsp+16] = tile_stride
    # [rsp+24] = n_bar
    # [rsp+32] = bi
    # [rsp+40] = bj
    # [rsp+48] = A_base (for this bi,bj pair's k-range)
    # [rsp+56] = B_base
    # [rsp+64] = num_k_blocks
    # [rsp+72] = dst_block_ptr
    subq $80, %rsp

    movq %rdi, 0(%rsp)        # dst base
    movq %rsi, 8(%rsp)        # U base
    movq %rdx, %rax
    shl $6, %rax
    movq %rax, 16(%rsp)       # tile_stride = n * 64
    shrq $4, %rdx
    movq %rdx, 24(%rsp)       # n_bar = n / 16
    movq $1024, %r15

    # Outer loop bi
    movq $0, 32(%rsp)

.nosym_loop_bi:
    movq 32(%rsp), %r8
    cmpq 24(%rsp), %r8
    jge .nosym_done

    movq $0, 40(%rsp)

.nosym_loop_bj:
    movq 40(%rsp), %r9
    cmpq 24(%rsp), %r9
    jge .nosym_next_bi

    # bk_start = max(bi, bj)
    movq 32(%rsp), %r8
    movq 40(%rsp), %r9
    movq %r8, %rax
    cmpq %r9, %rax
    cmovbq %r9, %rax           # rax = max(bi, bj) = bk_start

    # num_k_blocks = n_bar - bk_start
    movq 24(%rsp), %rdx
    subq %rax, %rdx
    testq %rdx, %rdx
    jz .nosym_next_bj
    movq %rdx, 64(%rsp)

    # A_base = U + bi * tile_stride + bk_start * 1024
    movq %r8, %r11
    imulq 16(%rsp), %r11
    movq %rax, %rcx
    shl $10, %rcx
    addq 8(%rsp), %r11
    addq %rcx, %r11
    movq %r11, 48(%rsp)

    # B_base = U + bj * tile_stride + bk_start * 1024
    movq %r9, %r10
    imulq 16(%rsp), %r10
    addq 8(%rsp), %r10
    addq %rcx, %r10
    movq %r10, 56(%rsp)

    # dst_block_ptr = dst + bi * tile_stride + bj * 1024
    movq %r8, %rdi
    imulq 16(%rsp), %rdi
    movq %r9, %rcx
    shl $10, %rcx
    addq 0(%rsp), %rdi
    addq %rcx, %rdi
    movq %rdi, 72(%rsp)

    # ---- Subtile 0: columns 0-3 of B ----
    movq 48(%rsp), %r13        # A ptr
    movq 56(%rsp), %rcx        # B ptr (subtile offset 0)
    movq 64(%rsp), %rax        # num k blocks
    call subtile_16x4_kernel
    movq 72(%rsp), %rdi
    vmovaps %ymm0, (%rdi)
    vmovaps %ymm4, 32(%rdi)
    vmovaps %ymm1, 64(%rdi)
    vmovaps %ymm5, 96(%rdi)
    vmovaps %ymm2, 128(%rdi)
    vmovaps %ymm6, 160(%rdi)
    vmovaps %ymm3, 192(%rdi)
    vmovaps %ymm7, 224(%rdi)

    # ---- Subtile 1: columns 4-7 ----
    movq 48(%rsp), %r13
    movq 56(%rsp), %rcx
    addq $16, %rcx
    movq 64(%rsp), %rax
    call subtile_16x4_kernel
    movq 72(%rsp), %rdi
    vmovaps %ymm0, 256(%rdi)
    vmovaps %ymm4, 288(%rdi)
    vmovaps %ymm1, 320(%rdi)
    vmovaps %ymm5, 352(%rdi)
    vmovaps %ymm2, 384(%rdi)
    vmovaps %ymm6, 416(%rdi)
    vmovaps %ymm3, 448(%rdi)
    vmovaps %ymm7, 480(%rdi)

    # ---- Subtile 2: columns 8-11 ----
    movq 48(%rsp), %r13
    movq 56(%rsp), %rcx
    addq $32, %rcx
    movq 64(%rsp), %rax
    call subtile_16x4_kernel
    movq 72(%rsp), %rdi
    vmovaps %ymm0, 512(%rdi)
    vmovaps %ymm4, 544(%rdi)
    vmovaps %ymm1, 576(%rdi)
    vmovaps %ymm5, 608(%rdi)
    vmovaps %ymm2, 640(%rdi)
    vmovaps %ymm6, 672(%rdi)
    vmovaps %ymm3, 704(%rdi)
    vmovaps %ymm7, 736(%rdi)

    # ---- Subtile 3: columns 12-15 ----
    movq 48(%rsp), %r13
    movq 56(%rsp), %rcx
    addq $48, %rcx
    movq 64(%rsp), %rax
    call subtile_16x4_kernel
    movq 72(%rsp), %rdi
    vmovaps %ymm0, 768(%rdi)
    vmovaps %ymm4, 800(%rdi)
    vmovaps %ymm1, 832(%rdi)
    vmovaps %ymm5, 864(%rdi)
    vmovaps %ymm2, 896(%rdi)
    vmovaps %ymm6, 928(%rdi)
    vmovaps %ymm3, 960(%rdi)
    vmovaps %ymm7, 992(%rdi)

.nosym_next_bj:
    incq 40(%rsp)
    jmp .nosym_loop_bj

.nosym_next_bi:
    incq 32(%rsp)
    jmp .nosym_loop_bi

.nosym_done:
    addq $80, %rsp
    popq %rbp
    popq %rbx
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    vzeroupper
    ret

    .size s_spdinv_UUt_kernel_nosym_th16, .-s_spdinv_UUt_kernel_nosym_th16


# ============================================================================
# s_spdinv_UUt_kernel_th16
# Symmetry-exploiting: compute lower triangle (bi >= bj), transpose-copy upper
# ============================================================================
    .global s_spdinv_UUt_kernel_th16
    .type s_spdinv_UUt_kernel_th16, @function
    .p2align 5

s_spdinv_UUt_kernel_th16:
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    pushq %rbx
    pushq %rbp

    # Stack: same layout as nosym + extra for transpose
    subq $80, %rsp

    movq %rdi, 0(%rsp)
    movq %rsi, 8(%rsp)
    movq %rdx, %rax
    shl $6, %rax
    movq %rax, 16(%rsp)       # tile_stride
    shrq $4, %rdx
    movq %rdx, 24(%rsp)       # n_bar
    movq $1024, %r15

    movq $0, 32(%rsp)

.sym_loop_bi:
    movq 32(%rsp), %r8
    cmpq 24(%rsp), %r8
    jge .sym_done

    movq $0, 40(%rsp)

.sym_loop_bj:
    movq 40(%rsp), %r9
    movq 32(%rsp), %r8
    cmpq %r8, %r9
    jg .sym_next_bi            # bj > bi -> done with this row

    # bk_start = bi (since bi >= bj)
    movq 24(%rsp), %rdx
    subq %r8, %rdx            # num_k = n_bar - bi
    testq %rdx, %rdx
    jz .sym_next_bj
    movq %rdx, 64(%rsp)

    # A_base = U + bi * tile_stride + bi * 1024
    movq %r8, %r11
    imulq 16(%rsp), %r11
    movq %r8, %rcx
    shl $10, %rcx
    addq 8(%rsp), %r11
    addq %rcx, %r11
    movq %r11, 48(%rsp)

    # B_base = U + bj * tile_stride + bi * 1024
    movq %r9, %r10
    imulq 16(%rsp), %r10
    addq 8(%rsp), %r10
    addq %rcx, %r10
    movq %r10, 56(%rsp)

    # dst_block(bi, bj) = dst + bi * tile_stride + bj * 1024
    movq %r8, %rdi
    imulq 16(%rsp), %rdi
    movq %r9, %rcx
    shl $10, %rcx
    addq 0(%rsp), %rdi
    addq %rcx, %rdi
    movq %rdi, 72(%rsp)

    # ---- 4 subtiles ----
    movq 48(%rsp), %r13
    movq 56(%rsp), %rcx
    movq 64(%rsp), %rax
    call subtile_16x4_kernel
    movq 72(%rsp), %rdi
    vmovaps %ymm0, (%rdi)
    vmovaps %ymm4, 32(%rdi)
    vmovaps %ymm1, 64(%rdi)
    vmovaps %ymm5, 96(%rdi)
    vmovaps %ymm2, 128(%rdi)
    vmovaps %ymm6, 160(%rdi)
    vmovaps %ymm3, 192(%rdi)
    vmovaps %ymm7, 224(%rdi)

    movq 48(%rsp), %r13
    movq 56(%rsp), %rcx
    addq $16, %rcx
    movq 64(%rsp), %rax
    call subtile_16x4_kernel
    movq 72(%rsp), %rdi
    vmovaps %ymm0, 256(%rdi)
    vmovaps %ymm4, 288(%rdi)
    vmovaps %ymm1, 320(%rdi)
    vmovaps %ymm5, 352(%rdi)
    vmovaps %ymm2, 384(%rdi)
    vmovaps %ymm6, 416(%rdi)
    vmovaps %ymm3, 448(%rdi)
    vmovaps %ymm7, 480(%rdi)

    movq 48(%rsp), %r13
    movq 56(%rsp), %rcx
    addq $32, %rcx
    movq 64(%rsp), %rax
    call subtile_16x4_kernel
    movq 72(%rsp), %rdi
    vmovaps %ymm0, 512(%rdi)
    vmovaps %ymm4, 544(%rdi)
    vmovaps %ymm1, 576(%rdi)
    vmovaps %ymm5, 608(%rdi)
    vmovaps %ymm2, 640(%rdi)
    vmovaps %ymm6, 672(%rdi)
    vmovaps %ymm3, 704(%rdi)
    vmovaps %ymm7, 736(%rdi)

    movq 48(%rsp), %r13
    movq 56(%rsp), %rcx
    addq $48, %rcx
    movq 64(%rsp), %rax
    call subtile_16x4_kernel
    movq 72(%rsp), %rdi
    vmovaps %ymm0, 768(%rdi)
    vmovaps %ymm4, 800(%rdi)
    vmovaps %ymm1, 832(%rdi)
    vmovaps %ymm5, 864(%rdi)
    vmovaps %ymm2, 896(%rdi)
    vmovaps %ymm6, 928(%rdi)
    vmovaps %ymm3, 960(%rdi)
    vmovaps %ymm7, 992(%rdi)

    # ---- Transpose-copy if off-diagonal ----
    movq 32(%rsp), %r8
    movq 40(%rsp), %r9
    cmpq %r8, %r9
    je .sym_next_bj

    # dst_block(bj, bi) = dst + bj * tile_stride + bi * 1024
    movq %r9, %r14
    imulq 16(%rsp), %r14
    movq %r8, %rcx
    shl $10, %rcx
    addq 0(%rsp), %r14
    addq %rcx, %r14            # r14 = dst of transposed block

    # Scalar 16x16 transpose: dst_T[r14 + col*64 + row*4] = src[rdi + row*64 + col*4]
    movq 72(%rsp), %rdi        # source block
    xorq %rax, %rax            # col = 0
.sym_transpose_col:
    cmpq $16, %rax
    jge .sym_next_bj

    # src_base = rdi + col*4, stride 64 between rows
    # dst_base = r14 + col*64, stride 4 between rows
    leaq (%rdi, %rax, 4), %r13       # src: rdi + col*4
    movq %rax, %r10
    shl $6, %r10
    addq %r14, %r10                  # dst: r14 + col*64

    # Copy 16 elements with stride conversion
    .irp row, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
        movl \row*64(%r13), %edx
        movl %edx, \row*4(%r10)
    .endr

    incq %rax
    jmp .sym_transpose_col

.sym_next_bj:
    incq 40(%rsp)
    jmp .sym_loop_bj

.sym_next_bi:
    incq 32(%rsp)
    jmp .sym_loop_bi

.sym_done:
    addq $80, %rsp
    popq %rbp
    popq %rbx
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    vzeroupper
    ret

    .size s_spdinv_UUt_kernel_th16, .-s_spdinv_UUt_kernel_th16

    .section .note.GNU-stack,"",@progbits
