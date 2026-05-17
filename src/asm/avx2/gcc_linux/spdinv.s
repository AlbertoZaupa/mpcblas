# s_spdinv_UUt_kernel_th16 / s_spdinv_UUt_kernel_nosym_th16 / d_spdinv_UUt_kernel_th8
#
# Compute dst = U * U' where U is upper triangular, TH=16 tiled.
# This is an NT matmul (C += A * B') with A = B = U.
#
# void s_spdinv_UUt_kernel_th16(f32* dst, f32* U, u64 n);
# void s_spdinv_UUt_kernel_nosym_th16(f32* dst, f32* U, u64 n);
# void d_spdinv_UUt_kernel_th8(f64* dst, f64* U, u64 n);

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
    subq $96, %rsp

    movq %rdi, 0(%rsp)
    movq %rsi, 8(%rsp)
    movq %rdx, 80(%rsp)       # n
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
    movq 80(%rsp), %r8        # n
    movq %r8, %r9
    andq $15, %r9             # rem = n % 16
    testq %r9, %r9
    jz .sym_restore
    movq 24(%rsp), %r10
    shlq $4, %r10             # n_full = floor(n/16) * 16
    testq %r10, %r10
    jz .s_edge_tail_rows

    # Add tail-column contributions to full rows/columns:
    # dst[i,j] += sum_{k=n_full}^{n-1} U[i,k] * U[j,k], mirrored.
    xorq %r11, %r11           # i
.s_edge_full_i:
    cmpq %r10, %r11
    jge .s_edge_tail_rows
    xorq %r12, %r12           # j
.s_edge_full_j:
    cmpq %r11, %r12
    jg .s_edge_full_i_next

    movq %r11, %rax
    shrq $4, %rax
    imulq 16(%rsp), %rax
    movq 0(%rsp), %r13
    addq %rax, %r13
    movq %r12, %rbx
    shlq $6, %rbx
    addq %rbx, %r13
    movq %r11, %rbp
    andq $15, %rbp
    leaq (%r13,%rbp,4), %r13  # dst(i,j)
    vmovss (%r13), %xmm0

    movq %r11, %rax
    shrq $4, %rax
    imulq 16(%rsp), %rax
    movq 8(%rsp), %r14
    addq %rax, %r14
    movq %r10, %rcx
    shlq $6, %rcx
    addq %rcx, %r14
    leaq (%r14,%rbp,4), %r14  # U(i,n_full)

    movq %r12, %rax
    shrq $4, %rax
    imulq 16(%rsp), %rax
    movq 8(%rsp), %r15
    addq %rax, %r15
    addq %rcx, %r15
    movq %r12, %rbx
    andq $15, %rbx
    leaq (%r15,%rbx,4), %r15  # U(j,n_full)

    movq %r9, %rdx
.s_edge_full_k:
    vmovss (%r14), %xmm1
    vmovss (%r15), %xmm2
    vfmadd231ss %xmm1, %xmm2, %xmm0
    addq $64, %r14
    addq $64, %r15
    decq %rdx
    jnz .s_edge_full_k

    vmovss %xmm0, (%r13)
    cmpq %r12, %r11
    je .s_edge_full_no_mirror
    movq %r12, %rax
    shrq $4, %rax
    imulq 16(%rsp), %rax
    movq 0(%rsp), %r14
    addq %rax, %r14
    movq %r11, %rcx
    shlq $6, %rcx
    addq %rcx, %r14
    leaq (%r14,%rbx,4), %r14  # dst(j,i)
    vmovss %xmm0, (%r14)
.s_edge_full_no_mirror:
    incq %r12
    jmp .s_edge_full_j

.s_edge_full_i_next:
    incq %r11
    jmp .s_edge_full_i

    # Compute the final partial row tile and mirror it into tail columns.
.s_edge_tail_rows:
    movq %r10, %r11           # i = n_full
.s_edge_tail_i:
    cmpq %r8, %r11
    jge .sym_restore
    xorq %r12, %r12           # j
.s_edge_tail_j:
    cmpq %r11, %r12
    jg .s_edge_tail_i_next

    vxorps %xmm0, %xmm0, %xmm0
    movq %r11, %rax
    shrq $4, %rax
    imulq 16(%rsp), %rax
    movq 8(%rsp), %r14
    addq %rax, %r14
    movq %r11, %rcx
    shlq $6, %rcx
    addq %rcx, %r14
    movq %r11, %rbp
    andq $15, %rbp
    leaq (%r14,%rbp,4), %r14  # U(i,i)

    movq %r12, %rax
    shrq $4, %rax
    imulq 16(%rsp), %rax
    movq 8(%rsp), %r15
    addq %rax, %r15
    addq %rcx, %r15
    movq %r12, %rbx
    andq $15, %rbx
    leaq (%r15,%rbx,4), %r15  # U(j,i)

    movq %r8, %rdx
    subq %r11, %rdx
.s_edge_tail_k:
    vmovss (%r14), %xmm1
    vmovss (%r15), %xmm2
    vfmadd231ss %xmm1, %xmm2, %xmm0
    addq $64, %r14
    addq $64, %r15
    decq %rdx
    jnz .s_edge_tail_k

    movq %r11, %rax
    shrq $4, %rax
    imulq 16(%rsp), %rax
    movq 0(%rsp), %r13
    addq %rax, %r13
    movq %r12, %rcx
    shlq $6, %rcx
    addq %rcx, %r13
    leaq (%r13,%rbp,4), %r13  # dst(i,j)
    vmovss %xmm0, (%r13)
    cmpq %r12, %r11
    je .s_edge_tail_no_mirror
    movq %r12, %rax
    shrq $4, %rax
    imulq 16(%rsp), %rax
    movq 0(%rsp), %r14
    addq %rax, %r14
    movq %r11, %rcx
    shlq $6, %rcx
    addq %rcx, %r14
    leaq (%r14,%rbx,4), %r14  # dst(j,i)
    vmovss %xmm0, (%r14)
.s_edge_tail_no_mirror:
    incq %r12
    jmp .s_edge_tail_j

.s_edge_tail_i_next:
    incq %r11
    jmp .s_edge_tail_i

.sym_restore:
    addq $96, %rsp
    popq %rbp
    popq %rbx
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    vzeroupper
    ret

    .size s_spdinv_UUt_kernel_th16, .-s_spdinv_UUt_kernel_th16

# ============================================================================
# fp64 TH=8 SPDINV U*U' kernel helpers
# ============================================================================

    .macro D_UUT_8X4_KSTEP a0, a1, b0, b1, b2, b3
    vmovapd \a0(%r13), %ymm8
    vmovapd \a1(%r13), %ymm9
    vbroadcastsd \b0(%rcx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm0
    vfmadd231pd %ymm9, %ymm10, %ymm1
    vbroadcastsd \b1(%rcx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm2
    vfmadd231pd %ymm9, %ymm10, %ymm3
    vbroadcastsd \b2(%rcx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm4
    vfmadd231pd %ymm9, %ymm10, %ymm5
    vbroadcastsd \b3(%rcx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm6
    vfmadd231pd %ymm9, %ymm10, %ymm7
    .endm

    .macro D_UUT_4X4_KSTEP off
    vmovapd \off(%r13), %ymm8
    vbroadcastsd \off(%rcx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm0
    vbroadcastsd \off+8(%rcx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm1
    vbroadcastsd \off+16(%rcx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm2
    vbroadcastsd \off+24(%rcx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm3
    .endm

    .macro D_UUT_TRANSPOSE4_REG c0, c1, c2, c3, dst_off
    vunpcklpd \c1, \c0, %ymm11
    vunpckhpd \c1, \c0, %ymm12
    vunpcklpd \c3, \c2, %ymm13
    vunpckhpd \c3, \c2, %ymm14

    vperm2f128 $0x20, %ymm13, %ymm11, %ymm15
    vmovapd %ymm15, \dst_off(%r14)
    vperm2f128 $0x20, %ymm14, %ymm12, %ymm15
    vmovapd %ymm15, \dst_off+64(%r14)
    vperm2f128 $0x31, %ymm13, %ymm11, %ymm15
    vmovapd %ymm15, \dst_off+128(%r14)
    vperm2f128 $0x31, %ymm14, %ymm12, %ymm15
    vmovapd %ymm15, \dst_off+192(%r14)
    .endm

# ============================================================================
# Shared dense 8x4 fp64 microkernel
#
# Computes accum[8x4] += A_strip[8 x nk*8] * B_strip[4 x nk*8]'
#
# Entry:
#   r13 = A pointer
#   rcx = B pointer with row-subtile offset applied
#   rax = number of 8x8 k-blocks
#
# Returns accumulators:
#   ymm0/1 = col0 rows 0..3 / 4..7
#   ymm2/3 = col1 rows 0..3 / 4..7
#   ymm4/5 = col2 rows 0..3 / 4..7
#   ymm6/7 = col3 rows 0..3 / 4..7
# Clobbers ymm8-10, r13, rcx, rax.
# ============================================================================
    .p2align 5
d_subtile_8x4_kernel:
    vxorpd %ymm0, %ymm0, %ymm0
    vxorpd %ymm1, %ymm1, %ymm1
    vxorpd %ymm2, %ymm2, %ymm2
    vxorpd %ymm3, %ymm3, %ymm3
    vxorpd %ymm4, %ymm4, %ymm4
    vxorpd %ymm5, %ymm5, %ymm5
    vxorpd %ymm6, %ymm6, %ymm6
    vxorpd %ymm7, %ymm7, %ymm7

    testq %rax, %rax
    jz .d_subtile_8x4_ret

.d_subtile_8x4_loop:
    D_UUT_8X4_KSTEP 0,   32,  0,   8,   16,  24
    D_UUT_8X4_KSTEP 64,  96,  64,  72,  80,  88
    D_UUT_8X4_KSTEP 128, 160, 128, 136, 144, 152
    D_UUT_8X4_KSTEP 192, 224, 192, 200, 208, 216
    D_UUT_8X4_KSTEP 256, 288, 256, 264, 272, 280
    D_UUT_8X4_KSTEP 320, 352, 320, 328, 336, 344
    D_UUT_8X4_KSTEP 384, 416, 384, 392, 400, 408
    D_UUT_8X4_KSTEP 448, 480, 448, 456, 464, 472

    addq $512, %r13
    addq $512, %rcx
    decq %rax
    jnz .d_subtile_8x4_loop

.d_subtile_8x4_ret:
    ret

# ============================================================================
# Shared dense 4x4 fp64 microkernel
#
# Entry:
#   r13 = A pointer, possibly row-offset inside an 8-row tile
#   rcx = B pointer, possibly row-offset inside an 8-row tile
#   rax = number of 8x8 k-blocks
#
# Returns ymm0-3 = columns 0..3, each with 4 rows.
# Clobbers ymm8, ymm10, r13, rcx, rax.
# ============================================================================
    .p2align 5
d_subtile_4x4_kernel:
    vxorpd %ymm0, %ymm0, %ymm0
    vxorpd %ymm1, %ymm1, %ymm1
    vxorpd %ymm2, %ymm2, %ymm2
    vxorpd %ymm3, %ymm3, %ymm3

    testq %rax, %rax
    jz .d_subtile_4x4_ret

.d_subtile_4x4_loop:
    D_UUT_4X4_KSTEP 0
    D_UUT_4X4_KSTEP 64
    D_UUT_4X4_KSTEP 128
    D_UUT_4X4_KSTEP 192
    D_UUT_4X4_KSTEP 256
    D_UUT_4X4_KSTEP 320
    D_UUT_4X4_KSTEP 384
    D_UUT_4X4_KSTEP 448

    addq $512, %r13
    addq $512, %rcx
    decq %rax
    jnz .d_subtile_4x4_loop

.d_subtile_4x4_ret:
    ret

# ============================================================================
# Shared 4x4 fp64 microkernel for diagonal lower-half subblocks.
#
# For the first 8x8 diagonal k-block, rows 4..7 of U are zero for k=0..3.
# This variant skips those four k-steps, then processes remaining k-blocks
# densely.
# ============================================================================
    .p2align 5
d_subtile_4x4_kernel_skip4_first:
    vxorpd %ymm0, %ymm0, %ymm0
    vxorpd %ymm1, %ymm1, %ymm1
    vxorpd %ymm2, %ymm2, %ymm2
    vxorpd %ymm3, %ymm3, %ymm3

    testq %rax, %rax
    jz .d_subtile_4x4_skip_ret

    D_UUT_4X4_KSTEP 256
    D_UUT_4X4_KSTEP 320
    D_UUT_4X4_KSTEP 384
    D_UUT_4X4_KSTEP 448

    addq $512, %r13
    addq $512, %rcx
    decq %rax
    jz .d_subtile_4x4_skip_ret

.d_subtile_4x4_skip_loop:
    D_UUT_4X4_KSTEP 0
    D_UUT_4X4_KSTEP 64
    D_UUT_4X4_KSTEP 128
    D_UUT_4X4_KSTEP 192
    D_UUT_4X4_KSTEP 256
    D_UUT_4X4_KSTEP 320
    D_UUT_4X4_KSTEP 384
    D_UUT_4X4_KSTEP 448

    addq $512, %r13
    addq $512, %rcx
    decq %rax
    jnz .d_subtile_4x4_skip_loop

.d_subtile_4x4_skip_ret:
    ret

# ============================================================================
# d_spdinv_UUt_kernel_th8
# Symmetry-exploiting fp64 TH=8 kernel: dst = U * U', U upper-triangular.
# ============================================================================
    .global d_spdinv_UUt_kernel_th8
    .type d_spdinv_UUt_kernel_th8, @function
    .p2align 5

d_spdinv_UUt_kernel_th8:
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    pushq %rbx
    pushq %rbp

    # Stack layout:
    # [rsp+0]  = dst base
    # [rsp+8]  = U base
    # [rsp+16] = tile_stride = n * 64 bytes
    # [rsp+24] = n_bar = n / 8
    # [rsp+32] = bi
    # [rsp+40] = bj
    # [rsp+48] = A_base
    # [rsp+56] = B_base
    # [rsp+64] = num_k_blocks
    # [rsp+72] = dst_block_ptr
    subq $96, %rsp

    movq %rdi, 0(%rsp)
    movq %rsi, 8(%rsp)
    movq %rdx, 80(%rsp)
    movq %rdx, %rax
    shlq $6, %rax
    movq %rax, 16(%rsp)
    shrq $3, %rdx
    movq %rdx, 24(%rsp)

    movq $0, 32(%rsp)

.d_spdinv_loop_bi:
    movq 32(%rsp), %r8
    cmpq 24(%rsp), %r8
    jge .d_spdinv_done

    movq $0, 40(%rsp)

.d_spdinv_loop_bj:
    movq 40(%rsp), %r9
    movq 32(%rsp), %r8
    cmpq %r8, %r9
    jg .d_spdinv_next_bi

    movq 24(%rsp), %rdx
    subq %r8, %rdx
    testq %rdx, %rdx
    jz .d_spdinv_next_bj
    movq %rdx, 64(%rsp)

    # A_base = U + bi * tile_stride + bi * 512
    movq %r8, %r11
    imulq 16(%rsp), %r11
    movq %r8, %rcx
    shlq $9, %rcx
    addq 8(%rsp), %r11
    addq %rcx, %r11
    movq %r11, 48(%rsp)

    # B_base = U + bj * tile_stride + bi * 512
    movq %r9, %r10
    imulq 16(%rsp), %r10
    addq 8(%rsp), %r10
    addq %rcx, %r10
    movq %r10, 56(%rsp)

    # dst_block(bi, bj) = dst + bi * tile_stride + bj * 512
    movq %r8, %rdi
    imulq 16(%rsp), %rdi
    movq %r9, %rcx
    shlq $9, %rcx
    addq 0(%rsp), %rdi
    addq %rcx, %rdi
    movq %rdi, 72(%rsp)

    cmpq %r8, %r9
    je .d_spdinv_diag_block

    # ---- Off-diagonal block: compute the lower block and transpose-copy it. ----
    # dst_block(bj, bi) = transpose(dst_block(bi, bj))
    movq 40(%rsp), %r9
    movq %r9, %r14
    imulq 16(%rsp), %r14
    movq 32(%rsp), %r8
    movq %r8, %rcx
    shlq $9, %rcx
    addq 0(%rsp), %r14
    addq %rcx, %r14

    movq 48(%rsp), %r13
    movq 56(%rsp), %rcx
    movq 64(%rsp), %rax
    call d_subtile_8x4_kernel
    movq 72(%rsp), %rdi
    vmovapd %ymm0, (%rdi)
    vmovapd %ymm1, 32(%rdi)
    vmovapd %ymm2, 64(%rdi)
    vmovapd %ymm3, 96(%rdi)
    vmovapd %ymm4, 128(%rdi)
    vmovapd %ymm5, 160(%rdi)
    vmovapd %ymm6, 192(%rdi)
    vmovapd %ymm7, 224(%rdi)
    D_UUT_TRANSPOSE4_REG %ymm0, %ymm2, %ymm4, %ymm6, 0
    D_UUT_TRANSPOSE4_REG %ymm1, %ymm3, %ymm5, %ymm7, 256

    movq 48(%rsp), %r13
    movq 56(%rsp), %rcx
    addq $32, %rcx
    movq 64(%rsp), %rax
    call d_subtile_8x4_kernel
    movq 72(%rsp), %rdi
    vmovapd %ymm0, 256(%rdi)
    vmovapd %ymm1, 288(%rdi)
    vmovapd %ymm2, 320(%rdi)
    vmovapd %ymm3, 352(%rdi)
    vmovapd %ymm4, 384(%rdi)
    vmovapd %ymm5, 416(%rdi)
    vmovapd %ymm6, 448(%rdi)
    vmovapd %ymm7, 480(%rdi)
    D_UUT_TRANSPOSE4_REG %ymm0, %ymm2, %ymm4, %ymm6, 32
    D_UUT_TRANSPOSE4_REG %ymm1, %ymm3, %ymm5, %ymm7, 288

    jmp .d_spdinv_next_bj

.d_spdinv_diag_block:
    # C00: rows 0..3, columns 0..3
    movq 48(%rsp), %r13
    movq 56(%rsp), %rcx
    movq 64(%rsp), %rax
    call d_subtile_4x4_kernel
    movq 72(%rsp), %rdi
    vmovapd %ymm0, (%rdi)
    vmovapd %ymm1, 64(%rdi)
    vmovapd %ymm2, 128(%rdi)
    vmovapd %ymm3, 192(%rdi)

    # C10: rows 4..7, columns 0..3; C01 is its transpose.
    movq 48(%rsp), %r13
    addq $32, %r13
    movq 56(%rsp), %rcx
    movq 64(%rsp), %rax
    call d_subtile_4x4_kernel_skip4_first
    movq 72(%rsp), %rdi
    vmovapd %ymm0, 32(%rdi)
    vmovapd %ymm1, 96(%rdi)
    vmovapd %ymm2, 160(%rdi)
    vmovapd %ymm3, 224(%rdi)
    movq %rdi, %r14
    D_UUT_TRANSPOSE4_REG %ymm0, %ymm1, %ymm2, %ymm3, 256

    # C11: rows 4..7, columns 4..7
    movq 48(%rsp), %r13
    addq $32, %r13
    movq 56(%rsp), %rcx
    addq $32, %rcx
    movq 64(%rsp), %rax
    call d_subtile_4x4_kernel_skip4_first
    movq 72(%rsp), %rdi
    vmovapd %ymm0, 288(%rdi)
    vmovapd %ymm1, 352(%rdi)
    vmovapd %ymm2, 416(%rdi)
    vmovapd %ymm3, 480(%rdi)

.d_spdinv_next_bj:
    incq 40(%rsp)
    jmp .d_spdinv_loop_bj

.d_spdinv_next_bi:
    incq 32(%rsp)
    jmp .d_spdinv_loop_bi

.d_spdinv_done:
    movq 80(%rsp), %r8        # n
    movq %r8, %r9
    andq $7, %r9              # rem = n % 8
    testq %r9, %r9
    jz .d_spdinv_restore
    movq 24(%rsp), %r10
    shlq $3, %r10             # n_full = floor(n/8) * 8
    testq %r10, %r10
    jz .d_edge_tail_rows

    # Add tail-column contributions to full rows/columns.
    xorq %r11, %r11           # i
.d_edge_full_i:
    cmpq %r10, %r11
    jge .d_edge_tail_rows
    xorq %r12, %r12           # j
.d_edge_full_j:
    cmpq %r11, %r12
    jg .d_edge_full_i_next

    movq %r11, %rax
    shrq $3, %rax
    imulq 16(%rsp), %rax
    movq 0(%rsp), %r13
    addq %rax, %r13
    movq %r12, %rbx
    shlq $6, %rbx
    addq %rbx, %r13
    movq %r11, %rbp
    andq $7, %rbp
    leaq (%r13,%rbp,8), %r13  # dst(i,j)
    vmovsd (%r13), %xmm0

    movq %r11, %rax
    shrq $3, %rax
    imulq 16(%rsp), %rax
    movq 8(%rsp), %r14
    addq %rax, %r14
    movq %r10, %rcx
    shlq $6, %rcx
    addq %rcx, %r14
    leaq (%r14,%rbp,8), %r14  # U(i,n_full)

    movq %r12, %rax
    shrq $3, %rax
    imulq 16(%rsp), %rax
    movq 8(%rsp), %r15
    addq %rax, %r15
    addq %rcx, %r15
    movq %r12, %rbx
    andq $7, %rbx
    leaq (%r15,%rbx,8), %r15  # U(j,n_full)

    movq %r9, %rdx
.d_edge_full_k:
    vmovsd (%r14), %xmm1
    vmovsd (%r15), %xmm2
    vfmadd231sd %xmm1, %xmm2, %xmm0
    addq $64, %r14
    addq $64, %r15
    decq %rdx
    jnz .d_edge_full_k

    vmovsd %xmm0, (%r13)
    cmpq %r12, %r11
    je .d_edge_full_no_mirror
    movq %r12, %rax
    shrq $3, %rax
    imulq 16(%rsp), %rax
    movq 0(%rsp), %r14
    addq %rax, %r14
    movq %r11, %rcx
    shlq $6, %rcx
    addq %rcx, %r14
    leaq (%r14,%rbx,8), %r14  # dst(j,i)
    vmovsd %xmm0, (%r14)
.d_edge_full_no_mirror:
    incq %r12
    jmp .d_edge_full_j

.d_edge_full_i_next:
    incq %r11
    jmp .d_edge_full_i

    # Compute the final partial row tile and mirror it into tail columns.
.d_edge_tail_rows:
    movq %r10, %r11           # i = n_full
.d_edge_tail_i:
    cmpq %r8, %r11
    jge .d_spdinv_restore
    xorq %r12, %r12           # j
.d_edge_tail_j:
    cmpq %r11, %r12
    jg .d_edge_tail_i_next

    vxorpd %xmm0, %xmm0, %xmm0
    movq %r11, %rax
    shrq $3, %rax
    imulq 16(%rsp), %rax
    movq 8(%rsp), %r14
    addq %rax, %r14
    movq %r11, %rcx
    shlq $6, %rcx
    addq %rcx, %r14
    movq %r11, %rbp
    andq $7, %rbp
    leaq (%r14,%rbp,8), %r14  # U(i,i)

    movq %r12, %rax
    shrq $3, %rax
    imulq 16(%rsp), %rax
    movq 8(%rsp), %r15
    addq %rax, %r15
    addq %rcx, %r15
    movq %r12, %rbx
    andq $7, %rbx
    leaq (%r15,%rbx,8), %r15  # U(j,i)

    movq %r8, %rdx
    subq %r11, %rdx
.d_edge_tail_k:
    vmovsd (%r14), %xmm1
    vmovsd (%r15), %xmm2
    vfmadd231sd %xmm1, %xmm2, %xmm0
    addq $64, %r14
    addq $64, %r15
    decq %rdx
    jnz .d_edge_tail_k

    movq %r11, %rax
    shrq $3, %rax
    imulq 16(%rsp), %rax
    movq 0(%rsp), %r13
    addq %rax, %r13
    movq %r12, %rcx
    shlq $6, %rcx
    addq %rcx, %r13
    leaq (%r13,%rbp,8), %r13  # dst(i,j)
    vmovsd %xmm0, (%r13)
    cmpq %r12, %r11
    je .d_edge_tail_no_mirror
    movq %r12, %rax
    shrq $3, %rax
    imulq 16(%rsp), %rax
    movq 0(%rsp), %r14
    addq %rax, %r14
    movq %r11, %rcx
    shlq $6, %rcx
    addq %rcx, %r14
    leaq (%r14,%rbx,8), %r14  # dst(j,i)
    vmovsd %xmm0, (%r14)
.d_edge_tail_no_mirror:
    incq %r12
    jmp .d_edge_tail_j

.d_edge_tail_i_next:
    incq %r11
    jmp .d_edge_tail_i

.d_spdinv_restore:
    addq $96, %rsp
    popq %rbp
    popq %rbx
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    vzeroupper
    ret

    .size d_spdinv_UUt_kernel_th8, .-d_spdinv_UUt_kernel_th8

    .purgem D_UUT_8X4_KSTEP
    .purgem D_UUT_4X4_KSTEP
    .purgem D_UUT_TRANSPOSE4_REG

    .section .note.GNU-stack,"",@progbits
