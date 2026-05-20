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

    cmpq %r8, %r9
    jne .sym_dense_block
    cmpq $1, 24(%rsp)
    jne .sym_dense_block
    movq 72(%rsp), %rdi
    movq 48(%rsp), %rsi
    movq 64(%rsp), %rdx
    subq $8, %rsp
    call s_spdinv_UUt_diag_th16
    addq $8, %rsp
    jmp .sym_next_bj

.sym_dense_block:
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
    movq 0(%rsp), %rdi
    movq 8(%rsp), %rsi
    movq 80(%rsp), %rdx
    subq $8, %rsp
    call s_spdinv_UUt_edge_th16
    addq $8, %rsp
    jmp .sym_restore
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
    movq 0(%rsp), %rdi
    movq 8(%rsp), %rsi
    movq 80(%rsp), %rdx
    subq $8, %rsp
    call d_spdinv_UUt_edge_th8
    addq $8, %rsp
    jmp .d_spdinv_restore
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


# ============================================================================
# AVX2 edge helpers for arbitrary-size U*U' kernels.
#
# These are the assembly translation of the former intrinsics edge paths.
# They live here with the rest of the AVX2/GCC/Linux SPD inverse kernels.
# ============================================================================
	.p2align 4
	.globl	s_spdinv_UUt_diag_th16
	.type	s_spdinv_UUt_diag_th16, @function
s_spdinv_UUt_diag_th16:
.LFB6434:
	.cfi_startproc
	endbr64
	pushq	%r12
	.cfi_def_cfa_offset 16
	.cfi_offset 12, -16
	movq	%rsi, %r11
	xorl	%r9d, %r9d
	pushq	%rbp
	.cfi_def_cfa_offset 24
	.cfi_offset 6, -24
	movq	%rdx, %rbp
	salq	$10, %rdx
	pushq	%rbx
	.cfi_def_cfa_offset 32
	.cfi_offset 3, -32
	salq	$4, %rbp
	movq	%rdi, %rbx
	leaq	(%rsi,%rdx), %r12
.L2:
	movq	%r9, %r8
	leaq	(%rbx,%r9,4), %rdi
	movq	%r12, %r10
	movq	%r9, %rdx
	salq	$6, %r8
	xorl	%esi, %esi
	addq	%rbx, %r8
.L7:
	cmpq	%rsi, %r9
	movq	%rsi, %rax
	cmovnb	%r9, %rax
	cmpq	%rbp, %rax
	jnb	.L9
	salq	$4, %rax
	movq	%r10, %rcx
	vxorps	%xmm0, %xmm0, %xmm0
	vmovaps	%xmm0, %xmm3
	vmovaps	%xmm0, %xmm4
	vmovaps	%xmm0, %xmm5
	addq	%rsi, %rax
	leaq	(%r11,%rax,4), %rax
	subq	%rax, %rcx
	subq	$64, %rcx
	shrq	$6, %rcx
	addq	$1, %rcx
	andl	$3, %ecx
	je	.L4
	cmpq	$1, %rcx
	je	.L22
	cmpq	$2, %rcx
	je	.L23
	vmovaps	(%rax,%rdx,4), %xmm1
	vbroadcastss	(%rax), %xmm5
	addq	$64, %rax
	vbroadcastss	-60(%rax), %xmm4
	vbroadcastss	-56(%rax), %xmm3
	vbroadcastss	-52(%rax), %xmm2
	vfmadd132ps	%xmm1, %xmm0, %xmm5
	vfmadd132ps	%xmm1, %xmm0, %xmm4
	vfmadd132ps	%xmm1, %xmm0, %xmm3
	vfmadd231ps	%xmm2, %xmm1, %xmm0
.L23:
	vmovaps	(%rax,%rdx,4), %xmm6
	vbroadcastss	(%rax), %xmm7
	addq	$64, %rax
	vbroadcastss	-60(%rax), %xmm8
	vbroadcastss	-56(%rax), %xmm9
	vbroadcastss	-52(%rax), %xmm10
	vfmadd231ps	%xmm7, %xmm6, %xmm5
	vfmadd231ps	%xmm8, %xmm6, %xmm4
	vfmadd231ps	%xmm9, %xmm6, %xmm3
	vfmadd231ps	%xmm10, %xmm6, %xmm0
.L22:
	vmovaps	(%rax,%rdx,4), %xmm11
	vbroadcastss	(%rax), %xmm12
	addq	$64, %rax
	vbroadcastss	-60(%rax), %xmm13
	vbroadcastss	-56(%rax), %xmm14
	vbroadcastss	-52(%rax), %xmm15
	vfmadd231ps	%xmm12, %xmm11, %xmm5
	vfmadd231ps	%xmm13, %xmm11, %xmm4
	vfmadd231ps	%xmm14, %xmm11, %xmm3
	vfmadd231ps	%xmm15, %xmm11, %xmm0
	cmpq	%rax, %r10
	je	.L3
.L4:
	vmovaps	(%rax,%rdx,4), %xmm1
	vbroadcastss	(%rax), %xmm2
	leaq	64(%rax), %rcx
	vbroadcastss	64(%rax), %xmm6
	vbroadcastss	68(%rax), %xmm7
	vfmadd132ps	%xmm1, %xmm5, %xmm2
	vbroadcastss	4(%rax), %xmm5
	vbroadcastss	72(%rax), %xmm8
	vbroadcastss	128(%rax), %xmm10
	vbroadcastss	76(%rax), %xmm9
	vbroadcastss	132(%rax), %xmm11
	vfmadd132ps	%xmm1, %xmm4, %xmm5
	vbroadcastss	8(%rax), %xmm4
	vbroadcastss	136(%rax), %xmm12
	vbroadcastss	140(%rax), %xmm13
	vbroadcastss	204(%rax), %xmm15
	vfmadd132ps	%xmm1, %xmm3, %xmm4
	vbroadcastss	12(%rax), %xmm3
	vfmadd132ps	%xmm3, %xmm0, %xmm1
	vmovaps	(%rcx,%rdx,4), %xmm0
	leaq	128(%rax), %rcx
	vbroadcastss	200(%rax), %xmm3
	vfmadd132ps	%xmm0, %xmm5, %xmm7
	vfmadd132ps	%xmm0, %xmm2, %xmm6
	vbroadcastss	192(%rax), %xmm5
	vfmadd132ps	%xmm0, %xmm4, %xmm8
	vbroadcastss	196(%rax), %xmm4
	vfmadd231ps	%xmm9, %xmm0, %xmm1
	vmovaps	(%rcx,%rdx,4), %xmm0
	leaq	192(%rax), %rcx
	addq	$256, %rax
	vmovaps	(%rcx,%rdx,4), %xmm14
	vfmadd132ps	%xmm0, %xmm6, %xmm10
	vfmadd132ps	%xmm0, %xmm7, %xmm11
	vfmadd132ps	%xmm0, %xmm8, %xmm12
	vfmadd132ps	%xmm13, %xmm1, %xmm0
	vfmadd132ps	%xmm14, %xmm10, %xmm5
	vfmadd132ps	%xmm14, %xmm11, %xmm4
	vfmadd132ps	%xmm14, %xmm12, %xmm3
	vfmadd231ps	%xmm15, %xmm14, %xmm0
	cmpq	%rax, %r10
	jne	.L4
.L3:
	vmovaps	%xmm5, (%rdi)
	vmovaps	%xmm4, 64(%rdi)
	vmovaps	%xmm3, 128(%rdi)
	vmovaps	%xmm0, 192(%rdi)
	cmpq	%rsi, %r9
	je	.L8
	vunpcklps	%xmm0, %xmm3, %xmm2
	vunpcklps	%xmm4, %xmm5, %xmm1
	vunpckhps	%xmm0, %xmm3, %xmm0
	addq	$4, %rsi
	vunpckhps	%xmm4, %xmm5, %xmm5
	vmovhlps	%xmm1, %xmm2, %xmm6
	vmovlhps	%xmm2, %xmm1, %xmm4
	addq	$16, %r8
	vmovlhps	%xmm0, %xmm5, %xmm3
	vmovhlps	%xmm5, %xmm0, %xmm7
	subq	$4, %rdx
	addq	$16, %r10
	vmovaps	%xmm4, -16(%r8)
	addq	$256, %rdi
	vmovaps	%xmm6, 48(%r8)
	vmovaps	%xmm3, 112(%r8)
	vmovaps	%xmm7, 176(%r8)
	cmpq	%rsi, %r9
	jnb	.L7
	.p2align 4,,10
	.p2align 3
.L8:
	addq	$4, %r9
	cmpq	$16, %r9
	jne	.L2
	popq	%rbx
	.cfi_remember_state
	.cfi_def_cfa_offset 24
	popq	%rbp
	.cfi_def_cfa_offset 16
	popq	%r12
	.cfi_def_cfa_offset 8
	ret
	.p2align 4,,10
	.p2align 3
.L9:
	.cfi_restore_state
	vxorps	%xmm0, %xmm0, %xmm0
	vmovaps	%xmm0, %xmm3
	vmovaps	%xmm0, %xmm4
	vmovaps	%xmm0, %xmm5
	jmp	.L3
	.cfi_endproc
.LFE6434:
	.size	s_spdinv_UUt_diag_th16, .-s_spdinv_UUt_diag_th16
	.p2align 4
	.globl	s_spdinv_UUt_edge_th16
	.type	s_spdinv_UUt_edge_th16, @function
s_spdinv_UUt_edge_th16:
.LFB6435:
	.cfi_startproc
	endbr64
	pushq	%rbp
	.cfi_def_cfa_offset 16
	.cfi_offset 6, -16
	movq	%rsp, %rbp
	.cfi_def_cfa_register 6
	pushq	%r15
	pushq	%r14
	pushq	%r13
	pushq	%r12
	pushq	%rbx
	andq	$-32, %rsp
	subq	$448, %rsp
	.cfi_offset 15, -24
	.cfi_offset 14, -32
	.cfi_offset 13, -40
	.cfi_offset 12, -48
	.cfi_offset 3, -56
	movq	%rdi, 48(%rsp)
	movq	%rsi, 40(%rsp)
	movq	%fs:40, %rax
	movq	%rax, 440(%rsp)
	movq	%rdx, %rax
	andl	$15, %eax
	movq	%rax, 144(%rsp)
	je	.L32
	movq	%rdx, %r9
	movq	%rsi, %rbx
	movq	%rdx, %r15
	andq	$-16, %r9
	movq	%r9, 56(%rsp)
	je	.L63
	xorl	%r10d, %r10d
	movq	%rdi, %r12
.L38:
	movq	%r10, %rcx
	xorl	%r11d, %r11d
	shrq	$4, %rcx
	imulq	%r15, %rcx
	salq	$6, %rcx
	leaq	(%r12,%rcx), %rdx
	.p2align 4,,10
	.p2align 3
.L37:
	movq	%r11, %r13
	movq	%r11, %r8
	vmovaps	(%rdx), %ymm6
	vmovaps	32(%rdx), %ymm2
	shrq	$4, %r13
	vmovaps	64(%rdx), %ymm7
	vmovaps	96(%rdx), %ymm1
	andl	$15, %r8d
	imulq	%r15, %r13
	vmovaps	128(%rdx), %ymm3
	vmovaps	160(%rdx), %ymm4
	vmovaps	192(%rdx), %ymm8
	vmovaps	224(%rdx), %ymm0
	cmpq	%r15, %r9
	jnb	.L35
	leaq	(%r9,%r13), %rsi
	negq	%r13
	salq	$4, %rsi
	salq	$6, %r13
	addq	%r8, %rsi
	negq	%r8
	leaq	(%rbx,%rsi,4), %rdi
	leaq	0(%r13,%r8,4), %r14
	movq	%r9, %r13
	leaq	(%r14,%rdi), %rax
	vbroadcastss	(%rdi), %ymm13
	notq	%r13
	leaq	1(%r9), %r8
	vmovaps	(%rax,%rcx), %ymm9
	vmovaps	32(%rax,%rcx), %ymm5
	addq	%r15, %r13
	leaq	64(%rdi), %rsi
	vbroadcastss	4(%rdi), %ymm12
	vbroadcastss	8(%rdi), %ymm11
	andl	$1, %r13d
	vbroadcastss	12(%rdi), %ymm10
	vfmadd231ps	%ymm13, %ymm9, %ymm6
	vfmadd231ps	%ymm13, %ymm5, %ymm2
	vfmadd231ps	%ymm12, %ymm9, %ymm7
	vfmadd231ps	%ymm12, %ymm5, %ymm1
	vfmadd231ps	%ymm11, %ymm9, %ymm3
	vfmadd231ps	%ymm11, %ymm5, %ymm4
	vfmadd231ps	%ymm10, %ymm9, %ymm8
	vfmadd231ps	%ymm10, %ymm5, %ymm0
	cmpq	%r15, %r8
	jnb	.L35
	testq	%r13, %r13
	je	.L36
	addq	%r14, %rsi
	vbroadcastss	64(%rdi), %ymm9
	leaq	2(%r9), %r8
	vbroadcastss	68(%rdi), %ymm5
	vmovaps	(%rsi,%rcx), %ymm14
	vmovaps	32(%rsi,%rcx), %ymm15
	leaq	128(%rdi), %rsi
	vbroadcastss	72(%rdi), %ymm13
	vbroadcastss	76(%rdi), %ymm12
	vfmadd231ps	%ymm9, %ymm14, %ymm6
	vfmadd231ps	%ymm9, %ymm15, %ymm2
	vfmadd231ps	%ymm5, %ymm14, %ymm7
	vfmadd231ps	%ymm5, %ymm15, %ymm1
	vfmadd231ps	%ymm13, %ymm14, %ymm3
	vfmadd231ps	%ymm13, %ymm15, %ymm4
	vfmadd231ps	%ymm12, %ymm14, %ymm8
	vfmadd231ps	%ymm12, %ymm15, %ymm0
	cmpq	%r15, %r8
	jnb	.L35
	.p2align 4,,10
	.p2align 3
.L36:
	leaq	(%r14,%rsi), %rdi
	vbroadcastss	(%rsi), %ymm15
	addq	$2, %r8
	vbroadcastss	4(%rsi), %ymm5
	vmovaps	(%rdi,%rcx), %ymm10
	vmovaps	32(%rdi,%rcx), %ymm14
	leaq	64(%r14,%rsi), %r13
	subq	$-128, %rsi
	vbroadcastss	-120(%rsi), %ymm9
	vbroadcastss	-116(%rsi), %ymm11
	vfmadd231ps	%ymm15, %ymm10, %ymm6
	vfmadd231ps	%ymm5, %ymm10, %ymm7
	vmovaps	0(%r13,%rcx), %ymm12
	vfmadd132ps	%ymm14, %ymm2, %ymm15
	vfmadd132ps	%ymm14, %ymm1, %ymm5
	vbroadcastss	-64(%rsi), %ymm2
	vbroadcastss	-60(%rsi), %ymm1
	vfmadd231ps	%ymm9, %ymm14, %ymm4
	vfmadd132ps	%ymm11, %ymm0, %ymm14
	vmovaps	32(%r13,%rcx), %ymm0
	vfmadd231ps	%ymm9, %ymm10, %ymm3
	vfmadd231ps	%ymm11, %ymm10, %ymm8
	vbroadcastss	-56(%rsi), %ymm10
	vfmadd231ps	%ymm2, %ymm12, %ymm6
	vfmadd231ps	%ymm1, %ymm12, %ymm7
	vfmadd132ps	%ymm0, %ymm15, %ymm2
	vfmadd132ps	%ymm0, %ymm5, %ymm1
	vmovaps	%ymm14, %ymm13
	vbroadcastss	-52(%rsi), %ymm14
	vfmadd231ps	%ymm10, %ymm0, %ymm4
	vfmadd231ps	%ymm10, %ymm12, %ymm3
	vfmadd231ps	%ymm14, %ymm12, %ymm8
	vfmadd132ps	%ymm14, %ymm13, %ymm0
	cmpq	%r15, %r8
	jb	.L36
.L35:
	addq	$4, %r11
	vmovaps	%ymm6, (%rdx)
	addq	$256, %rdx
	vmovaps	%ymm2, -224(%rdx)
	vmovaps	%ymm7, -192(%rdx)
	vmovaps	%ymm1, -160(%rdx)
	vmovaps	%ymm3, -128(%rdx)
	vmovaps	%ymm4, -96(%rdx)
	vmovaps	%ymm8, -64(%rdx)
	vmovaps	%ymm0, -32(%rdx)
	cmpq	%r9, %r11
	jb	.L37
	addq	$16, %r10
	cmpq	%r9, %r10
	jb	.L38
	movq	56(%rsp), %r8
	movq	40(%rsp), %rax
	movq	48(%rsp), %rsi
	movq	%r8, %r14
	shrq	$4, %r14
	imulq	%r15, %r14
	salq	$6, %r14
	leaq	(%rax,%r14), %rdx
	leaq	(%rsi,%r14), %r14
	cmpq	%r15, %r8
	jnb	.L115
.L34:
	movq	56(%rsp), %rbx
	movq	%r14, %r12
	xorl	%edi, %edi
	movq	%r14, %r8
	movq	%rbx, %r9
	salq	$6, %r9
	addq	%r9, %rdx
	movq	%r9, 16(%rsp)
	movq	%r15, %r9
	movq	%rbx, %r15
	movq	%rdx, 64(%rsp)
	movq	%rdx, 8(%rsp)
.L41:
	cmpq	$0, 56(%rsp)
	movq	%rdi, %r11
	movq	%r12, %r10
	movq	$0, 152(%rsp)
	je	.L52
	movq	%r12, 32(%rsp)
	movq	%rdi, 24(%rsp)
	.p2align 4,,10
	.p2align 3
.L40:
	movq	152(%rsp), %rax
	shrq	$4, %rax
	imulq	%r9, %rax
	cmpq	%r9, %r15
	jnb	.L65
	addq	%r15, %rax
	movq	40(%rsp), %rdx
	movq	%r9, %r12
	vxorps	%xmm3, %xmm3, %xmm3
	movq	%rax, %rcx
	subq	%r15, %r12
	movq	64(%rsp), %r13
	movq	%r15, %rdi
	vmovaps	%ymm3, %ymm7
	salq	$6, %rcx
	vmovaps	%ymm3, %ymm6
	vmovaps	%ymm3, %ymm9
	vmovaps	%ymm3, %ymm2
	vmovaps	%ymm3, %ymm11
	vmovaps	%ymm3, %ymm1
	addq	%rdx, %rcx
	andl	$1, %r12d
	vmovaps	%ymm3, %ymm5
	je	.L44
	vmovaps	(%rcx), %ymm7
	vmovaps	32(%rcx), %ymm8
	leaq	1(%r15), %rdi
	addq	$64, %rcx
	vbroadcastss	0(%r13), %ymm1
	vbroadcastss	4(%r13), %ymm2
	leaq	64(%r13), %r13
	vbroadcastss	-56(%r13), %ymm6
	vmovaps	%ymm7, %ymm5
	vmovaps	%ymm7, %ymm11
	vmovaps	%ymm7, %ymm9
	vbroadcastss	-52(%r13), %ymm4
	vfmadd132ps	%ymm1, %ymm3, %ymm5
	vfmadd132ps	%ymm2, %ymm3, %ymm11
	vfmadd132ps	%ymm6, %ymm3, %ymm9
	vfmadd132ps	%ymm8, %ymm3, %ymm1
	vfmadd132ps	%ymm8, %ymm3, %ymm2
	vfmadd132ps	%ymm8, %ymm3, %ymm6
	vfmadd132ps	%ymm4, %ymm3, %ymm7
	vfmadd231ps	%ymm4, %ymm8, %ymm3
	cmpq	%rdi, %r9
	je	.L43
	.p2align 4,,10
	.p2align 3
.L44:
	vmovaps	(%rcx), %ymm15
	vmovaps	32(%rcx), %ymm12
	addq	$2, %rdi
	subq	$-128, %rcx
	vbroadcastss	0(%r13), %ymm13
	vbroadcastss	4(%r13), %ymm10
	subq	$-128, %r13
	vbroadcastss	-120(%r13), %ymm0
	vbroadcastss	-116(%r13), %ymm14
	vfmadd231ps	%ymm13, %ymm15, %ymm5
	vfmadd231ps	%ymm10, %ymm15, %ymm11
	vmovaps	-64(%rcx), %ymm4
	vbroadcastss	-56(%r13), %ymm8
	vfmadd132ps	%ymm12, %ymm1, %ymm13
	vfmadd132ps	%ymm12, %ymm2, %ymm10
	vbroadcastss	-64(%r13), %ymm1
	vbroadcastss	-60(%r13), %ymm2
	vfmadd231ps	%ymm0, %ymm15, %ymm9
	vfmadd231ps	%ymm0, %ymm12, %ymm6
	vfmadd231ps	%ymm14, %ymm15, %ymm7
	vfmadd231ps	%ymm14, %ymm12, %ymm3
	vmovaps	-32(%rcx), %ymm15
	vbroadcastss	-52(%r13), %ymm12
	vfmadd231ps	%ymm1, %ymm4, %ymm5
	vfmadd231ps	%ymm2, %ymm4, %ymm11
	vfmadd132ps	%ymm15, %ymm13, %ymm1
	vfmadd132ps	%ymm15, %ymm10, %ymm2
	vfmadd231ps	%ymm8, %ymm4, %ymm9
	vfmadd231ps	%ymm8, %ymm15, %ymm6
	vfmadd231ps	%ymm12, %ymm4, %ymm7
	vfmadd231ps	%ymm12, %ymm15, %ymm3
	cmpq	%rdi, %r9
	jne	.L44
.L43:
	leaq	112(%r11), %rcx
	leaq	128(%r11), %rdx
	movq	48(%rsp), %r14
	salq	$6, %rax
	movq	%rcx, 136(%rsp)
	leaq	144(%r11), %rcx
	leaq	32(%r11), %r13
	movq	%rcx, 120(%rsp)
	addq	%r14, %rax
	leaq	48(%r11), %r12
	leaq	16(%r11), %r14
	leaq	176(%r11), %rcx
	movq	%rdx, 128(%rsp)
	leaq	160(%r11), %rdx
	cmpq	$1, 144(%rsp)
	movq	%rdx, 112(%rsp)
	leaq	192(%r11), %rdx
	leaq	64(%r11), %rbx
	movq	%rcx, 104(%rsp)
	leaq	208(%r11), %rcx
	leaq	80(%r11), %rdi
	movq	%rdx, 96(%rsp)
	leaq	224(%r11), %rdx
	leaq	96(%r11), %rsi
	movq	%rcx, 88(%rsp)
	leaq	240(%r11), %rcx
	movq	%rdx, 80(%rsp)
	movq	%rcx, 72(%rsp)
	vmovaps	%ymm5, (%rax)
	vmovaps	%ymm1, 32(%rax)
	je	.L118
	cmpq	$2, 144(%rsp)
	vmovaps	%ymm11, 64(%rax)
	vmovaps	%ymm2, 96(%rax)
	je	.L119
	cmpq	$3, 144(%rsp)
	vmovaps	%ymm9, 128(%rax)
	vmovaps	%ymm6, 160(%rax)
	je	.L120
	vunpcklps	%xmm7, %xmm9, %xmm13
	vunpcklps	%xmm11, %xmm5, %xmm12
	vmovaps	%ymm7, 192(%rax)
	vshufps	$85, %xmm7, %xmm7, %xmm15
	vmovlhps	%xmm13, %xmm12, %xmm14
	vshufps	$85, %xmm5, %xmm5, %xmm12
	vshufps	$85, %xmm9, %xmm9, %xmm13
	vmovaps	%ymm3, 224(%rax)
	vunpcklps	%xmm15, %xmm13, %xmm13
	vmovaps	%xmm14, (%r10)
	vshufps	$85, %xmm11, %xmm11, %xmm14
	vunpcklps	%xmm14, %xmm12, %xmm12
	vmovlhps	%xmm13, %xmm12, %xmm14
	vunpckhps	%xmm7, %xmm7, %xmm15
	vunpckhps	%xmm5, %xmm5, %xmm12
	vshufps	$255, %xmm5, %xmm5, %xmm0
	vunpckhps	%xmm9, %xmm9, %xmm13
	vmovaps	%xmm14, 64(%r10)
	vunpckhps	%xmm11, %xmm11, %xmm14
	vshufps	$255, %xmm11, %xmm11, %xmm8
	vunpcklps	%xmm15, %xmm13, %xmm13
	vunpcklps	%xmm14, %xmm12, %xmm12
	vshufps	$255, %xmm9, %xmm9, %xmm4
	vshufps	$255, %xmm7, %xmm7, %xmm10
	vmovlhps	%xmm13, %xmm12, %xmm14
	vunpcklps	%xmm10, %xmm4, %xmm15
	vunpcklps	%xmm8, %xmm0, %xmm13
	vmovaps	%ymm5, 160(%rsp)
	vextractf128	$0x1, %ymm9, %xmm4
	vextractf128	$0x1, %ymm5, %xmm5
	vmovlhps	%xmm15, %xmm13, %xmm12
	vmovaps	%ymm11, 224(%rsp)
	vmovaps	%ymm7, 352(%rsp)
	vextractf128	$0x1, %ymm11, %xmm11
	vextractf128	$0x1, %ymm7, %xmm7
	vshufps	$85, %xmm4, %xmm4, %xmm0
	vunpcklps	%xmm7, %xmm4, %xmm10
	vunpcklps	%xmm11, %xmm5, %xmm15
	vshufps	$85, %xmm7, %xmm7, %xmm8
	vmovaps	%ymm9, 288(%rsp)
	vmovlhps	%xmm10, %xmm15, %xmm13
	vunpcklps	%xmm8, %xmm0, %xmm9
	vunpckhps	%xmm7, %xmm7, %xmm0
	vmovaps	%xmm14, 128(%r10)
	vmovaps	%xmm12, 192(%r10)
	vshufps	$85, %xmm11, %xmm11, %xmm14
	vshufps	$85, %xmm5, %xmm5, %xmm12
	vunpcklps	%xmm14, %xmm12, %xmm10
	vmovlhps	%xmm9, %xmm10, %xmm15
	vunpckhps	%xmm11, %xmm11, %xmm12
	vunpckhps	%xmm4, %xmm4, %xmm14
	vmovaps	%xmm13, 256(%r10)
	vunpckhps	%xmm5, %xmm5, %xmm13
	vshufps	$255, %xmm11, %xmm11, %xmm11
	vshufps	$255, %xmm5, %xmm5, %xmm5
	vshufps	$255, %xmm4, %xmm4, %xmm4
	vunpcklps	%xmm12, %xmm13, %xmm9
	vshufps	$255, %xmm7, %xmm7, %xmm7
	vunpcklps	%xmm11, %xmm5, %xmm13
	vunpcklps	%xmm0, %xmm14, %xmm8
	vunpcklps	%xmm3, %xmm6, %xmm11
	vmovlhps	%xmm8, %xmm9, %xmm10
	vshufps	$85, %xmm2, %xmm2, %xmm0
	vmovaps	%xmm15, 320(%r10)
	vunpcklps	%xmm7, %xmm4, %xmm15
	vshufps	$85, %xmm6, %xmm6, %xmm8
	vshufps	$85, %xmm3, %xmm3, %xmm9
	vmovaps	%xmm10, 384(%r10)
	vmovlhps	%xmm15, %xmm13, %xmm12
	vunpcklps	%xmm2, %xmm1, %xmm15
	vunpcklps	%xmm9, %xmm8, %xmm10
	vshufps	$255, %xmm1, %xmm1, %xmm14
	vmovlhps	%xmm11, %xmm15, %xmm13
	vunpckhps	%xmm3, %xmm3, %xmm8
	vshufps	$255, %xmm2, %xmm2, %xmm5
	vmovaps	%xmm12, 448(%r10)
	vshufps	$85, %xmm1, %xmm1, %xmm12
	vunpcklps	%xmm0, %xmm12, %xmm11
	vunpckhps	%xmm2, %xmm2, %xmm12
	vunpckhps	%xmm6, %xmm6, %xmm0
	vmovlhps	%xmm10, %xmm11, %xmm15
	vunpcklps	%xmm8, %xmm0, %xmm9
	vshufps	$255, %xmm6, %xmm6, %xmm4
	vmovaps	%xmm13, 512(%r10)
	vunpckhps	%xmm1, %xmm1, %xmm13
	vshufps	$255, %xmm3, %xmm3, %xmm7
	vmovaps	%ymm1, 192(%rsp)
	vextractf128	$0x1, %ymm1, %xmm1
	vmovaps	%ymm2, 256(%rsp)
	vunpcklps	%xmm12, %xmm13, %xmm10
	vextractf128	$0x1, %ymm2, %xmm2
	vunpcklps	%xmm5, %xmm14, %xmm13
	vmovlhps	%xmm9, %xmm10, %xmm11
	vunpcklps	%xmm2, %xmm1, %xmm14
	vmovaps	%ymm6, 320(%rsp)
	vextractf128	$0x1, %ymm6, %xmm6
	vmovaps	%ymm3, 384(%rsp)
	vextractf128	$0x1, %ymm3, %xmm3
	vunpckhps	%xmm1, %xmm1, %xmm9
	vunpckhps	%xmm2, %xmm2, %xmm10
	vmovaps	%xmm15, 576(%r10)
	vunpcklps	%xmm7, %xmm4, %xmm15
	vshufps	$85, %xmm6, %xmm6, %xmm4
	vshufps	$85, %xmm3, %xmm3, %xmm7
	vmovaps	%xmm11, 640(%r10)
	vunpcklps	%xmm3, %xmm6, %xmm11
	vmovlhps	%xmm15, %xmm13, %xmm12
	vshufps	$85, %xmm1, %xmm1, %xmm15
	vmovlhps	%xmm11, %xmm14, %xmm5
	vunpckhps	%xmm6, %xmm6, %xmm11
	vunpckhps	%xmm3, %xmm3, %xmm14
	vshufps	$85, %xmm2, %xmm2, %xmm13
	vshufps	$255, %xmm1, %xmm1, %xmm1
	vunpcklps	%xmm13, %xmm15, %xmm0
	vshufps	$255, %xmm2, %xmm2, %xmm2
	vmovaps	%xmm12, 704(%r10)
	vunpcklps	%xmm10, %xmm9, %xmm15
	vunpcklps	%xmm7, %xmm4, %xmm12
	vshufps	$255, %xmm6, %xmm6, %xmm6
	vmovaps	%xmm5, 768(%r10)
	vunpcklps	%xmm2, %xmm1, %xmm7
	vunpcklps	%xmm14, %xmm11, %xmm5
	vshufps	$255, %xmm3, %xmm3, %xmm3
	vunpcklps	%xmm3, %xmm6, %xmm4
	vmovlhps	%xmm12, %xmm0, %xmm8
	vmovlhps	%xmm5, %xmm15, %xmm13
	vmovlhps	%xmm4, %xmm7, %xmm12
	vmovaps	%xmm8, 832(%r10)
	vmovaps	%xmm13, 896(%r10)
	vmovaps	%xmm12, 960(%r10)
.L50:
	addq	$16, 152(%rsp)
	movq	56(%rsp), %rdx
	addq	$1024, %r10
	addq	$256, %r11
	movq	152(%rsp), %rax
	cmpq	%rdx, %rax
	jb	.L40
	movq	32(%rsp), %r12
	movq	24(%rsp), %rdi
.L52:
	addq	$4, %r15
	addq	$4, %rdi
	addq	$16, %r12
	subq	$4, 144(%rsp)
	addq	$272, 64(%rsp)
	cmpq	%r9, %r15
	jb	.L41
	movq	56(%rsp), %r13
	movq	%r8, %r14
	movq	8(%rsp), %rdx
	movq	%r9, %r15
	movq	16(%rsp), %r8
	cmpq	%r9, %r13
	jnb	.L115
	leaq	1(%r9), %r9
	addq	%r14, %r8
	xorl	%r10d, %r10d
	movq	%r9, 136(%rsp)
	movq	%r8, 152(%rsp)
	leaq	mask8_ps(%rip), %r8
.L53:
	movq	56(%rsp), %r11
	movq	%r10, %rsi
	movq	%rdx, %r12
	movq	%r13, %rdi
	movq	136(%rsp), %r9
	subq	%r13, %rsi
	movq	%rdx, 144(%rsp)
	addq	%r11, %rsi
	salq	$2, %rsi
	subq	%r13, %r9
	.p2align 4,,10
	.p2align 3
.L58:
	movq	%r15, %rbx
	movl	$8, %eax
	subq	%rdi, %rbx
	cmpq	%rax, %rbx
	cmovbe	%rbx, %rax
	cmpq	%r15, %rdi
	jnb	.L66
	leaq	-1(%r9), %r11
	movq	%r12, %rdx
	movl	$1, %ecx
	vxorps	%xmm0, %xmm0, %xmm0
	andl	$3, %r11d
	je	.L56
	cmpq	$1, %r11
	je	.L96
	cmpq	$2, %r11
	je	.L97
	cmpq	$0, %rbx
	movl	$1, %ecx
	vbroadcastss	(%rsi,%r12), %ymm10
	leaq	64(%r12), %rdx
	cmova	%rcx, %rbx
	movl	$2, %ecx
	salq	$5, %rbx
	vmovdqa	(%r8,%rbx), %ymm8
	vmaskmovps	(%r12), %ymm8, %ymm9
	vfmadd231ps	%ymm10, %ymm9, %ymm0
.L97:
	cmpq	%rcx, %rax
	movq	%rcx, %rbx
	vbroadcastss	(%rsi,%rdx), %ymm5
	cmovbe	%rax, %rbx
	addq	$1, %rcx
	addq	$64, %rdx
	salq	$5, %rbx
	vmovdqa	(%r8,%rbx), %ymm11
	vmaskmovps	-64(%rdx), %ymm11, %ymm14
	vfmadd231ps	%ymm5, %ymm14, %ymm0
.L96:
	cmpq	%rcx, %rax
	movq	%rcx, %r11
	vbroadcastss	(%rsi,%rdx), %ymm1
	cmovbe	%rax, %r11
	addq	$1, %rcx
	addq	$64, %rdx
	salq	$5, %r11
	vmovdqa	(%r8,%r11), %ymm15
	vmaskmovps	-64(%rdx), %ymm15, %ymm13
	vfmadd231ps	%ymm1, %ymm13, %ymm0
	cmpq	%r9, %rcx
	je	.L55
.L56:
	cmpq	%rcx, %rax
	movq	%rcx, %rbx
	vbroadcastss	(%rsi,%rdx), %ymm3
	leaq	1(%rcx), %r11
	cmovbe	%rax, %rbx
	vbroadcastss	64(%rsi,%rdx), %ymm12
	vbroadcastss	128(%rsi,%rdx), %ymm10
	vbroadcastss	192(%rsi,%rdx), %ymm11
	salq	$5, %rbx
	cmpq	%r11, %rax
	vmovdqa	(%r8,%rbx), %ymm2
	vmaskmovps	(%rdx), %ymm2, %ymm6
	vfmadd231ps	%ymm3, %ymm6, %ymm0
	cmovbe	%rax, %r11
	leaq	2(%rcx), %rbx
	salq	$5, %r11
	cmpq	%rbx, %rax
	vmovdqa	(%r8,%r11), %ymm4
	vmaskmovps	64(%rdx), %ymm4, %ymm7
	cmovbe	%rax, %rbx
	leaq	3(%rcx), %r11
	vfmadd231ps	%ymm12, %ymm7, %ymm0
	salq	$5, %rbx
	cmpq	%r11, %rax
	vmovdqa	(%r8,%rbx), %ymm8
	cmovbe	%rax, %r11
	addq	$4, %rcx
	vmaskmovps	128(%rdx), %ymm8, %ymm9
	addq	$256, %rdx
	salq	$5, %r11
	vfmadd132ps	%ymm10, %ymm0, %ymm9
	vmovdqa	(%r8,%r11), %ymm0
	vmaskmovps	-64(%rdx), %ymm0, %ymm0
	vfmadd132ps	%ymm11, %ymm9, %ymm0
	cmpq	%r9, %rcx
	jne	.L56
.L55:
	movq	152(%rsp), %rdx
	movq	%rax, %rcx
	xorl	%ebx, %ebx
	salq	$5, %rcx
	subq	%rsi, %rdx
	vmovdqa	(%r8,%rcx), %ymm14
	cmpq	%r13, %rdi
	sete	%bl
	vmaskmovps	%ymm0, %ymm14, (%rdx)
	vmovaps	%ymm0, 160(%rsp)
	cmpq	%rax, %rbx
	jnb	.L61
	leaq	(%rbx,%rdi), %r11
	leaq	1(%rbx), %rdx
	vmovss	160(%rsp,%rbx,4), %xmm5
	salq	$4, %r11
	addq	%r10, %r11
	vmovss	%xmm5, (%r14,%r11,4)
	cmpq	%rax, %rdx
	jnb	.L61
	leaq	(%rdx,%rdi), %rcx
	leaq	2(%rbx), %r11
	vmovss	160(%rsp,%rdx,4), %xmm15
	salq	$4, %rcx
	addq	%r10, %rcx
	vmovss	%xmm15, (%r14,%rcx,4)
	cmpq	%rax, %r11
	jnb	.L61
	vmovss	160(%rsp,%r11,4), %xmm13
	leaq	(%r11,%rdi), %rdx
	leaq	3(%rbx), %r11
	salq	$4, %rdx
	addq	%r10, %rdx
	vmovss	%xmm13, (%r14,%rdx,4)
	cmpq	%rax, %r11
	jnb	.L61
	leaq	(%r11,%rdi), %rcx
	leaq	4(%rbx), %rdx
	vmovss	160(%rsp,%r11,4), %xmm1
	salq	$4, %rcx
	addq	%r10, %rcx
	vmovss	%xmm1, (%r14,%rcx,4)
	cmpq	%rax, %rdx
	jnb	.L61
	vmovss	160(%rsp,%rdx,4), %xmm2
	leaq	(%rdx,%rdi), %r11
	leaq	5(%rbx), %rdx
	salq	$4, %r11
	addq	%r10, %r11
	vmovss	%xmm2, (%r14,%r11,4)
	cmpq	%rax, %rdx
	jnb	.L61
	leaq	(%rdx,%rdi), %rcx
	addq	$6, %rbx
	vmovss	160(%rsp,%rdx,4), %xmm6
	salq	$4, %rcx
	addq	%r10, %rcx
	vmovss	%xmm6, (%r14,%rcx,4)
	cmpq	%rax, %rbx
	jnb	.L61
	vmovss	160(%rsp,%rbx,4), %xmm3
	leaq	(%rbx,%rdi), %r11
	xorl	%ebx, %ebx
	salq	$4, %r11
	addq	%r10, %r11
	cmpq	%r13, %rdi
	sete	%bl
	vmovss	%xmm3, (%r14,%r11,4)
	addq	$7, %rbx
	cmpq	%rax, %rbx
	jnb	.L61
	vmovss	188(%rsp), %xmm4
	leaq	7(%rdi), %rax
	salq	$4, %rax
	addq	%r10, %rax
	vmovss	%xmm4, (%r14,%rax,4)
.L61:
	addq	$8, %rdi
	addq	$544, %r12
	subq	$32, %rsi
	subq	$8, %r9
	cmpq	%r15, %rdi
	jb	.L58
	movq	144(%rsp), %rdx
	addq	$1, %r13
	addq	$1, %r10
	addq	$68, 152(%rsp)
	addq	$68, %rdx
	cmpq	%r15, %r13
	jb	.L53
.L115:
	vzeroupper
.L32:
	movq	440(%rsp), %rax
	subq	%fs:40, %rax
	jne	.L121
	leaq	-40(%rbp), %rsp
	popq	%rbx
	popq	%r12
	popq	%r13
	popq	%r14
	popq	%r15
	popq	%rbp
	.cfi_remember_state
	.cfi_def_cfa 7, 8
	ret
.L118:
	.cfi_restore_state
	vmovaps	%ymm5, 160(%rsp)
	xorl	%eax, %eax
	vmovaps	%ymm1, 192(%rsp)
.L46:
	movq	%rax, %rdx
	leaq	(%r11,%rax), %rcx
	addq	%rax, %r14
	addq	%rax, %r13
	salq	$6, %rdx
	addq	%rax, %r12
	addq	%rax, %rbx
	addq	%rax, %rdi
	vmovss	160(%rsp,%rdx), %xmm8
	addq	%rax, %rsi
	vmovss	164(%rsp,%rdx), %xmm14
	vmovss	168(%rsp,%rdx), %xmm10
	vmovss	172(%rsp,%rdx), %xmm2
	vmovss	176(%rsp,%rdx), %xmm13
	vmovss	%xmm8, (%r8,%rcx,4)
	vmovss	180(%rsp,%rdx), %xmm9
	vmovss	184(%rsp,%rdx), %xmm5
	vmovss	%xmm14, (%r8,%r14,4)
	movq	136(%rsp), %r14
	vmovss	188(%rsp,%rdx), %xmm3
	vmovss	%xmm10, (%r8,%r13,4)
	movq	128(%rsp), %r13
	vmovss	%xmm2, (%r8,%r12,4)
	movq	120(%rsp), %r12
	addq	%rax, %r14
	vmovss	192(%rsp,%rdx), %xmm7
	vmovss	%xmm13, (%r8,%rbx,4)
	movq	112(%rsp), %rbx
	addq	%rax, %r13
	vmovss	196(%rsp,%rdx), %xmm12
	vmovss	%xmm9, (%r8,%rdi,4)
	movq	104(%rsp), %rdi
	addq	%rax, %r12
	vmovss	200(%rsp,%rdx), %xmm15
	vmovss	%xmm5, (%r8,%rsi,4)
	movq	96(%rsp), %rsi
	addq	%rax, %rbx
	vmovss	204(%rsp,%rdx), %xmm11
	vmovss	208(%rsp,%rdx), %xmm6
	addq	%rax, %rdi
	vmovss	%xmm3, (%r8,%r14,4)
	addq	%rax, %rsi
	vmovss	%xmm7, (%r8,%r13,4)
	vmovss	%xmm12, (%r8,%r12,4)
	vmovss	%xmm15, (%r8,%rbx,4)
	vmovss	%xmm11, (%r8,%rdi,4)
	vmovss	%xmm6, (%r8,%rsi,4)
	movq	88(%rsp), %rcx
	movq	80(%rsp), %r14
	vmovss	212(%rsp,%rdx), %xmm4
	movq	72(%rsp), %r13
	vmovss	216(%rsp,%rdx), %xmm0
	addq	%rax, %rcx
	addq	%rax, %r14
	vmovss	220(%rsp,%rdx), %xmm1
	addq	%r13, %rax
	vmovss	%xmm4, (%r8,%rcx,4)
	vmovss	%xmm0, (%r8,%r14,4)
	vmovss	%xmm1, (%r8,%rax,4)
	jmp	.L50
.L119:
	vmovaps	%ymm5, 160(%rsp)
	vmovaps	%ymm1, 192(%rsp)
	vmovaps	%ymm11, 224(%rsp)
	vmovaps	%ymm2, 256(%rsp)
.L48:
	vmovq	168(%rsp), %xmm7
	vmovq	184(%rsp), %xmm3
	leaq	0(,%r11,4), %rax
	vmovq	160(%rsp), %xmm15
	vmovq	176(%rsp), %xmm14
	vmovq	200(%rsp), %xmm6
	vmovq	192(%rsp), %xmm13
	vmovq	208(%rsp), %xmm12
	vunpcklps	%xmm7, %xmm15, %xmm0
	vunpcklps	%xmm7, %xmm15, %xmm15
	vunpcklps	%xmm3, %xmm14, %xmm7
	vunpcklps	%xmm3, %xmm14, %xmm14
	vmovq	%xmm0, %rdx
	vmovq	216(%rsp), %xmm0
	vmovq	232(%rsp), %xmm5
	vshufps	$78, %xmm14, %xmm14, %xmm3
	vunpcklps	%xmm6, %xmm13, %xmm14
	vunpcklps	%xmm6, %xmm13, %xmm13
	vmovq	216(%rsp), %xmm6
	vmovq	248(%rsp), %xmm2
	vshufps	$78, %xmm15, %xmm15, %xmm15
	vmovq	224(%rsp), %xmm11
	vshufps	$78, %xmm13, %xmm13, %xmm13
	vmovq	240(%rsp), %xmm10
	vunpcklps	%xmm6, %xmm12, %xmm6
	vunpcklps	%xmm0, %xmm12, %xmm12
	vmovq	264(%rsp), %xmm4
	vmovq	280(%rsp), %xmm1
	vshufps	$78, %xmm12, %xmm12, %xmm0
	vunpcklps	%xmm5, %xmm11, %xmm12
	vmovq	256(%rsp), %xmm9
	vmovq	272(%rsp), %xmm8
	vunpcklps	%xmm5, %xmm11, %xmm11
	vunpcklps	%xmm2, %xmm10, %xmm5
	vunpcklps	%xmm2, %xmm10, %xmm10
	vshufps	$78, %xmm10, %xmm10, %xmm2
	vmovq	%xmm0, %rcx
	vunpcklps	%xmm4, %xmm9, %xmm10
	vmovq	%rdx, %xmm0
	vunpcklps	%xmm4, %xmm9, %xmm9
	vunpcklps	%xmm1, %xmm8, %xmm4
	vunpcklps	%xmm1, %xmm8, %xmm8
	vshufps	$78, %xmm11, %xmm11, %xmm11
	vshufps	$78, %xmm8, %xmm8, %xmm1
	vunpcklps	%xmm7, %xmm0, %xmm8
	vunpcklps	%xmm7, %xmm0, %xmm7
	vshufps	$78, %xmm9, %xmm9, %xmm9
	vshufps	$78, %xmm7, %xmm7, %xmm0
	vunpcklps	%xmm6, %xmm14, %xmm7
	vunpcklps	%xmm6, %xmm14, %xmm14
	vmovq	%xmm0, %rdx
	vshufps	$78, %xmm14, %xmm14, %xmm6
	vunpcklps	%xmm5, %xmm12, %xmm14
	vunpcklps	%xmm5, %xmm12, %xmm12
	vmovq	%rcx, %xmm0
	vshufps	$78, %xmm12, %xmm12, %xmm5
	vunpcklps	%xmm4, %xmm10, %xmm12
	vunpcklps	%xmm4, %xmm10, %xmm10
	vshufps	$78, %xmm10, %xmm10, %xmm4
	vunpcklps	%xmm3, %xmm15, %xmm10
	vunpcklps	%xmm3, %xmm15, %xmm15
	vshufps	$78, %xmm15, %xmm15, %xmm3
	vunpcklps	%xmm0, %xmm13, %xmm15
	vunpcklps	%xmm0, %xmm13, %xmm13
	vshufps	$78, %xmm13, %xmm13, %xmm0
	vmovq	%xmm0, %rcx
	vunpcklps	%xmm1, %xmm9, %xmm0
	vunpcklps	%xmm1, %xmm9, %xmm9
	vshufps	$78, %xmm9, %xmm9, %xmm1
	vunpcklps	%xmm7, %xmm8, %xmm9
	vunpcklps	%xmm7, %xmm8, %xmm8
	vunpcklps	%xmm2, %xmm11, %xmm13
	vshufps	$78, %xmm8, %xmm8, %xmm7
	vunpcklps	%xmm12, %xmm14, %xmm8
	vunpcklps	%xmm12, %xmm14, %xmm14
	vunpcklps	%xmm2, %xmm11, %xmm11
	vshufps	$78, %xmm14, %xmm14, %xmm12
	vunpcklps	%xmm15, %xmm10, %xmm14
	vunpcklps	%xmm15, %xmm10, %xmm10
	vshufps	$78, %xmm11, %xmm11, %xmm2
	vshufps	$78, %xmm10, %xmm10, %xmm15
	vunpcklps	%xmm0, %xmm13, %xmm10
	vunpcklps	%xmm0, %xmm13, %xmm13
	vmovq	%rdx, %xmm0
	vshufps	$78, %xmm13, %xmm13, %xmm11
	vunpcklps	%xmm6, %xmm0, %xmm13
	vunpcklps	%xmm6, %xmm0, %xmm6
	vunpcklps	%xmm4, %xmm5, %xmm0
	vmovq	%xmm0, %rdx
	vunpcklps	%xmm4, %xmm5, %xmm5
	vmovq	%rcx, %xmm0
	vshufps	$78, %xmm6, %xmm6, %xmm6
	vshufps	$78, %xmm5, %xmm5, %xmm4
	vunpcklps	%xmm0, %xmm3, %xmm5
	vunpcklps	%xmm0, %xmm3, %xmm3
	vshufps	$78, %xmm3, %xmm3, %xmm0
	vunpcklps	%xmm1, %xmm2, %xmm3
	vunpcklps	%xmm1, %xmm2, %xmm2
	vshufps	$78, %xmm2, %xmm2, %xmm1
	vunpcklps	%xmm8, %xmm9, %xmm2
	vunpcklps	%xmm8, %xmm9, %xmm9
	vmovlps	%xmm2, (%r8,%r11,4)
	vunpcklps	%xmm10, %xmm14, %xmm2
	vunpcklps	%xmm10, %xmm14, %xmm14
	vshufps	$78, %xmm9, %xmm9, %xmm8
	vmovlps	%xmm2, 64(%r8,%rax)
	vmovq	%rdx, %xmm2
	vshufps	$78, %xmm14, %xmm14, %xmm10
	vmovlps	%xmm8, 512(%r8,%rax)
	vunpcklps	%xmm2, %xmm13, %xmm2
	vmovlps	%xmm2, 128(%r8,%rax)
	vunpcklps	%xmm3, %xmm5, %xmm2
	vunpcklps	%xmm3, %xmm5, %xmm5
	vmovlps	%xmm2, 192(%r8,%rax)
	vunpcklps	%xmm12, %xmm7, %xmm2
	vunpcklps	%xmm12, %xmm7, %xmm7
	vshufps	$78, %xmm5, %xmm5, %xmm3
	vmovlps	%xmm2, 256(%r8,%rax)
	vunpcklps	%xmm11, %xmm15, %xmm2
	vunpcklps	%xmm11, %xmm15, %xmm15
	vshufps	$78, %xmm7, %xmm7, %xmm12
	vmovlps	%xmm2, 320(%r8,%rax)
	vunpcklps	%xmm4, %xmm6, %xmm2
	vunpcklps	%xmm4, %xmm6, %xmm6
	vshufps	$78, %xmm15, %xmm15, %xmm11
	vmovlps	%xmm2, 384(%r8,%rax)
	vunpcklps	%xmm1, %xmm0, %xmm2
	vunpcklps	%xmm1, %xmm0, %xmm0
	vshufps	$78, %xmm6, %xmm6, %xmm4
	vmovlps	%xmm2, 448(%r8,%rax)
	vmovq	%rdx, %xmm2
	vshufps	$78, %xmm0, %xmm0, %xmm1
	vmovlps	%xmm10, 576(%r8,%rax)
	vunpcklps	%xmm2, %xmm13, %xmm13
	vmovlps	%xmm3, 704(%r8,%rax)
	vshufps	$78, %xmm13, %xmm13, %xmm9
	vmovlps	%xmm12, 768(%r8,%rax)
	vmovlps	%xmm9, 640(%r8,%rax)
	vmovlps	%xmm11, 832(%r8,%rax)
	vmovlps	%xmm4, 896(%r8,%rax)
	vmovlps	%xmm1, 960(%r8,%rax)
	cmpq	$2, 144(%rsp)
	je	.L50
	movl	$2, %eax
	jmp	.L46
.L66:
	vxorps	%xmm0, %xmm0, %xmm0
	jmp	.L55
.L65:
	vxorps	%xmm3, %xmm3, %xmm3
	addq	%r15, %rax
	vmovaps	%ymm3, %ymm7
	vmovaps	%ymm3, %ymm6
	vmovaps	%ymm3, %ymm9
	vmovaps	%ymm3, %ymm2
	vmovaps	%ymm3, %ymm11
	vmovaps	%ymm3, %ymm1
	vmovaps	%ymm3, %ymm5
	jmp	.L43
.L120:
	vmovaps	%ymm5, 160(%rsp)
	vmovaps	%ymm1, 192(%rsp)
	vmovaps	%ymm11, 224(%rsp)
	vmovaps	%ymm2, 256(%rsp)
	vmovaps	%ymm9, 288(%rsp)
	vmovaps	%ymm6, 320(%rsp)
	jmp	.L48
.L63:
	movq	%rdi, %r14
	movq	%rsi, %rdx
	jmp	.L34
.L121:
	call	__stack_chk_fail@PLT
	.cfi_endproc
.LFE6435:
	.size	s_spdinv_UUt_edge_th16, .-s_spdinv_UUt_edge_th16
	.p2align 4
	.globl	d_spdinv_UUt_edge_th8
	.type	d_spdinv_UUt_edge_th8, @function
d_spdinv_UUt_edge_th8:
.LFB6436:
	.cfi_startproc
	endbr64
	pushq	%rbp
	.cfi_def_cfa_offset 16
	.cfi_offset 6, -16
	movq	%rsp, %rbp
	.cfi_def_cfa_register 6
	pushq	%r15
	pushq	%r14
	pushq	%r13
	pushq	%r12
	pushq	%rbx
	andq	$-32, %rsp
	subq	$384, %rsp
	.cfi_offset 15, -24
	.cfi_offset 14, -32
	.cfi_offset 13, -40
	.cfi_offset 12, -48
	.cfi_offset 3, -56
	movq	%rdi, 56(%rsp)
	movq	%rsi, 48(%rsp)
	movq	%fs:40, %rax
	movq	%rax, 376(%rsp)
	movq	%rdx, %rax
	andl	$7, %eax
	movq	%rax, 40(%rsp)
	je	.L122
	movq	%rdx, %r15
	movq	%rsi, %rbx
	andq	$-8, %r15
	je	.L153
	xorl	%r11d, %r11d
	movq	%rdi, %r12
.L128:
	movq	%r11, %rsi
	xorl	%r10d, %r10d
	shrq	$3, %rsi
	imulq	%rdx, %rsi
	salq	$6, %rsi
	leaq	(%r12,%rsi), %rcx
	.p2align 4,,10
	.p2align 3
.L127:
	movq	%r10, %r9
	movq	%r10, %rdi
	vmovapd	(%rcx), %ymm3
	vmovapd	32(%rcx), %ymm1
	shrq	$3, %r9
	vmovapd	64(%rcx), %ymm4
	vmovapd	96(%rcx), %ymm2
	andl	$7, %edi
	imulq	%rdx, %r9
	vmovapd	128(%rcx), %ymm5
	vmovapd	160(%rcx), %ymm6
	vmovapd	192(%rcx), %ymm7
	vmovapd	224(%rcx), %ymm0
	cmpq	%rdx, %r15
	jnb	.L125
	leaq	(%r15,%r9), %r8
	negq	%r9
	leaq	(%rdi,%r8,8), %r13
	salq	$6, %r9
	negq	%rdi
	leaq	(%rbx,%r13,8), %r14
	leaq	(%r9,%rdi,8), %r9
	movq	%r15, %r13
	leaq	(%r14,%r9), %rax
	vbroadcastsd	(%r14), %ymm13
	notq	%r13
	leaq	1(%r15), %rdi
	vmovapd	(%rax,%rsi), %ymm9
	vmovapd	32(%rax,%rsi), %ymm8
	addq	%rdx, %r13
	leaq	64(%r14), %rax
	vbroadcastsd	8(%r14), %ymm12
	vbroadcastsd	16(%r14), %ymm11
	andl	$1, %r13d
	vbroadcastsd	24(%r14), %ymm10
	vfmadd231pd	%ymm13, %ymm9, %ymm3
	vfmadd231pd	%ymm13, %ymm8, %ymm1
	vfmadd231pd	%ymm12, %ymm9, %ymm4
	vfmadd231pd	%ymm12, %ymm8, %ymm2
	vfmadd231pd	%ymm11, %ymm9, %ymm5
	vfmadd231pd	%ymm11, %ymm8, %ymm6
	vfmadd231pd	%ymm10, %ymm9, %ymm7
	vfmadd231pd	%ymm10, %ymm8, %ymm0
	cmpq	%rdx, %rdi
	jnb	.L125
	testq	%r13, %r13
	je	.L126
	addq	%r9, %rax
	vbroadcastsd	64(%r14), %ymm9
	leaq	2(%r15), %rdi
	vbroadcastsd	72(%r14), %ymm8
	vmovapd	(%rax,%rsi), %ymm14
	vmovapd	32(%rax,%rsi), %ymm15
	leaq	128(%r14), %rax
	vbroadcastsd	80(%r14), %ymm13
	vbroadcastsd	88(%r14), %ymm12
	vfmadd231pd	%ymm9, %ymm14, %ymm3
	vfmadd231pd	%ymm9, %ymm15, %ymm1
	vfmadd231pd	%ymm8, %ymm14, %ymm4
	vfmadd231pd	%ymm8, %ymm15, %ymm2
	vfmadd231pd	%ymm13, %ymm14, %ymm5
	vfmadd231pd	%ymm13, %ymm15, %ymm6
	vfmadd231pd	%ymm12, %ymm14, %ymm7
	vfmadd231pd	%ymm12, %ymm15, %ymm0
	cmpq	%rdx, %rdi
	jnb	.L125
	.p2align 4,,10
	.p2align 3
.L126:
	leaq	(%rax,%r9), %r8
	vbroadcastsd	(%rax), %ymm15
	addq	$2, %rdi
	vbroadcastsd	8(%rax), %ymm8
	vmovapd	(%r8,%rsi), %ymm10
	vmovapd	32(%r8,%rsi), %ymm14
	leaq	64(%r9,%rax), %r14
	subq	$-128, %rax
	vbroadcastsd	-112(%rax), %ymm9
	vbroadcastsd	-104(%rax), %ymm11
	vfmadd231pd	%ymm15, %ymm10, %ymm3
	vfmadd231pd	%ymm8, %ymm10, %ymm4
	vmovapd	(%r14,%rsi), %ymm12
	vfmadd132pd	%ymm14, %ymm1, %ymm15
	vfmadd132pd	%ymm14, %ymm2, %ymm8
	vbroadcastsd	-64(%rax), %ymm1
	vbroadcastsd	-56(%rax), %ymm2
	vfmadd231pd	%ymm9, %ymm14, %ymm6
	vfmadd132pd	%ymm11, %ymm0, %ymm14
	vmovapd	32(%r14,%rsi), %ymm0
	vfmadd231pd	%ymm9, %ymm10, %ymm5
	vfmadd231pd	%ymm11, %ymm10, %ymm7
	vbroadcastsd	-48(%rax), %ymm10
	vfmadd231pd	%ymm1, %ymm12, %ymm3
	vfmadd231pd	%ymm2, %ymm12, %ymm4
	vfmadd132pd	%ymm0, %ymm15, %ymm1
	vfmadd132pd	%ymm0, %ymm8, %ymm2
	vmovapd	%ymm14, %ymm13
	vbroadcastsd	-40(%rax), %ymm14
	vfmadd231pd	%ymm10, %ymm0, %ymm6
	vfmadd231pd	%ymm10, %ymm12, %ymm5
	vfmadd231pd	%ymm14, %ymm12, %ymm7
	vfmadd132pd	%ymm14, %ymm13, %ymm0
	cmpq	%rdx, %rdi
	jb	.L126
.L125:
	addq	$4, %r10
	vmovapd	%ymm3, (%rcx)
	addq	$256, %rcx
	vmovapd	%ymm1, -224(%rcx)
	vmovapd	%ymm4, -192(%rcx)
	vmovapd	%ymm2, -160(%rcx)
	vmovapd	%ymm5, -128(%rcx)
	vmovapd	%ymm6, -96(%rcx)
	vmovapd	%ymm7, -64(%rcx)
	vmovapd	%ymm0, -32(%rcx)
	cmpq	%r15, %r10
	jb	.L127
	addq	$8, %r11
	cmpq	%r15, %r11
	jb	.L128
	movq	%r15, %rax
	movq	48(%rsp), %r9
	movq	56(%rsp), %r13
	shrq	$3, %rax
	imulq	%rdx, %rax
	salq	$6, %rax
	leaq	(%r9,%rax), %rbx
	addq	%r13, %rax
	cmpq	%rdx, %r15
	jnb	.L205
.L124:
	movq	%r15, %rcx
	movq	%r15, 64(%rsp)
	movq	%r15, %r14
	xorl	%esi, %esi
	salq	$6, %rcx
	leaq	(%rbx,%rcx), %rdi
	movq	%rcx, 16(%rsp)
	movq	%rdi, 24(%rsp)
	movq	%rdi, %r15
.L131:
	xorl	%r13d, %r13d
	cmpq	$0, 64(%rsp)
	movq	%rsi, %rcx
	je	.L142
	movq	%rsi, 32(%rsp)
	movq	40(%rsp), %r12
	.p2align 4,,10
	.p2align 3
.L130:
	movq	%r13, %rsi
	shrq	$3, %rsi
	imulq	%rdx, %rsi
	cmpq	%rdx, %r14
	jnb	.L155
	addq	%r14, %rsi
	movq	48(%rsp), %r10
	movq	%rdx, %r8
	vxorpd	%xmm3, %xmm3, %xmm3
	movq	%rsi, %r11
	subq	%r14, %r8
	movq	%r15, %rdi
	movq	%r14, %r9
	vmovapd	%ymm3, %ymm5
	salq	$6, %r11
	vmovapd	%ymm3, %ymm8
	vmovapd	%ymm3, %ymm2
	vmovapd	%ymm3, %ymm1
	vmovapd	%ymm3, %ymm7
	vmovapd	%ymm3, %ymm15
	addq	%r10, %r11
	andl	$1, %r8d
	vmovapd	%ymm3, %ymm9
	je	.L134
	vmovapd	(%r11), %ymm5
	vmovapd	32(%r11), %ymm4
	leaq	1(%r14), %r9
	addq	$64, %r11
	vbroadcastsd	(%r15), %ymm15
	vbroadcastsd	8(%r15), %ymm1
	leaq	64(%r15), %rdi
	vbroadcastsd	16(%r15), %ymm8
	vmovapd	%ymm5, %ymm9
	vmovapd	%ymm5, %ymm7
	vmovapd	%ymm5, %ymm2
	vbroadcastsd	24(%r15), %ymm6
	vfmadd132pd	%ymm15, %ymm3, %ymm9
	vfmadd132pd	%ymm1, %ymm3, %ymm7
	vfmadd132pd	%ymm8, %ymm3, %ymm2
	vfmadd132pd	%ymm4, %ymm3, %ymm15
	vfmadd132pd	%ymm4, %ymm3, %ymm1
	vfmadd132pd	%ymm4, %ymm3, %ymm8
	vfmadd132pd	%ymm6, %ymm3, %ymm5
	vfmadd231pd	%ymm6, %ymm4, %ymm3
	cmpq	%r9, %rdx
	je	.L133
	.p2align 4,,10
	.p2align 3
.L134:
	vmovapd	(%r11), %ymm0
	vmovapd	32(%r11), %ymm12
	addq	$2, %r9
	subq	$-128, %r11
	vbroadcastsd	(%rdi), %ymm13
	vbroadcastsd	8(%rdi), %ymm11
	subq	$-128, %rdi
	vbroadcastsd	-112(%rdi), %ymm10
	vbroadcastsd	-104(%rdi), %ymm14
	vfmadd231pd	%ymm13, %ymm0, %ymm9
	vfmadd231pd	%ymm11, %ymm0, %ymm7
	vmovapd	-64(%r11), %ymm4
	vbroadcastsd	-48(%rdi), %ymm6
	vfmadd132pd	%ymm12, %ymm15, %ymm13
	vfmadd132pd	%ymm12, %ymm1, %ymm11
	vbroadcastsd	-64(%rdi), %ymm15
	vbroadcastsd	-56(%rdi), %ymm1
	vfmadd231pd	%ymm10, %ymm0, %ymm2
	vfmadd231pd	%ymm10, %ymm12, %ymm8
	vfmadd231pd	%ymm14, %ymm0, %ymm5
	vfmadd231pd	%ymm14, %ymm12, %ymm3
	vbroadcastsd	-40(%rdi), %ymm0
	vmovapd	-32(%r11), %ymm12
	vfmadd231pd	%ymm15, %ymm4, %ymm9
	vfmadd231pd	%ymm1, %ymm4, %ymm7
	vfmadd132pd	%ymm12, %ymm13, %ymm15
	vfmadd132pd	%ymm12, %ymm11, %ymm1
	vfmadd231pd	%ymm6, %ymm4, %ymm2
	vfmadd231pd	%ymm6, %ymm12, %ymm8
	vfmadd231pd	%ymm0, %ymm4, %ymm5
	vfmadd231pd	%ymm0, %ymm12, %ymm3
	cmpq	%r9, %rdx
	jne	.L134
.L133:
	movq	56(%rsp), %rbx
	leaq	40(%rcx), %r8
	salq	$6, %rsi
	leaq	48(%rcx), %rdi
	movq	%r8, 88(%rsp)
	leaq	56(%rcx), %r8
	leaq	16(%rcx), %r11
	addq	%rbx, %rsi
	movq	%rdi, 80(%rsp)
	leaq	8(%rcx), %rbx
	leaq	24(%rcx), %r10
	movq	%r8, 72(%rsp)
	leaq	32(%rcx), %r9
	vmovapd	%ymm9, (%rsi)
	vmovapd	%ymm15, 32(%rsi)
	cmpq	$1, %r12
	je	.L208
	vmovapd	%ymm7, 64(%rsi)
	vmovapd	%ymm1, 96(%rsi)
	cmpq	$2, %r12
	je	.L209
	vmovapd	%ymm2, 128(%rsi)
	vmovapd	%ymm8, 160(%rsi)
	cmpq	$3, %r12
	je	.L210
	vunpcklpd	%xmm7, %xmm9, %xmm0
	vunpcklpd	%xmm5, %xmm2, %xmm6
	vunpckhpd	%xmm9, %xmm9, %xmm10
	vmovapd	%ymm5, 192(%rsi)
	vunpckhpd	%xmm2, %xmm2, %xmm11
	vmovsd	%xmm10, %xmm7, %xmm14
	vinsertf128	$0x1, %xmm6, %ymm0, %ymm4
	vmovapd	%ymm9, 96(%rsp)
	vmovsd	%xmm11, %xmm5, %xmm12
	vextractf128	$0x1, %ymm9, %xmm9
	vmovapd	%ymm7, 160(%rsp)
	vextractf128	$0x1, %ymm7, %xmm7
	vmovapd	%ymm2, 224(%rsp)
	vextractf128	$0x1, %ymm2, %xmm2
	vinsertf128	$0x1, %xmm12, %ymm14, %ymm13
	vunpckhpd	%xmm9, %xmm9, %xmm12
	vmovapd	%ymm5, 288(%rsp)
	vextractf128	$0x1, %ymm5, %xmm5
	vunpckhpd	%xmm2, %xmm2, %xmm14
	vmovapd	%ymm3, 224(%rsi)
	vunpcklpd	%xmm5, %xmm2, %xmm10
	vmovapd	%ymm4, (%rax,%rcx,8)
	vunpcklpd	%xmm7, %xmm9, %xmm4
	vmovsd	%xmm12, %xmm7, %xmm9
	vunpcklpd	%xmm1, %xmm15, %xmm12
	vinsertf128	$0x1, %xmm10, %ymm4, %ymm11
	vmovapd	%ymm13, 64(%rax,%rcx,8)
	vmovsd	%xmm14, %xmm5, %xmm13
	vmovapd	%ymm11, 128(%rax,%rcx,8)
	vunpcklpd	%xmm3, %xmm8, %xmm11
	vinsertf128	$0x1, %xmm13, %ymm9, %ymm7
	vunpckhpd	%xmm15, %xmm15, %xmm13
	vinsertf128	$0x1, %xmm11, %ymm12, %ymm14
	vunpckhpd	%xmm8, %xmm8, %xmm9
	vmovapd	%ymm15, 128(%rsp)
	vextractf128	$0x1, %ymm15, %xmm15
	vmovapd	%ymm8, 256(%rsp)
	vextractf128	$0x1, %ymm8, %xmm8
	vmovsd	%xmm13, %xmm1, %xmm2
	vunpckhpd	%xmm15, %xmm15, %xmm12
	vmovapd	%ymm1, 192(%rsp)
	vextractf128	$0x1, %ymm1, %xmm1
	vmovapd	%ymm3, 320(%rsp)
	vunpcklpd	%xmm1, %xmm15, %xmm4
	vmovapd	%ymm7, 192(%rax,%rcx,8)
	vmovsd	%xmm9, %xmm3, %xmm7
	vextractf128	$0x1, %ymm3, %xmm3
	vmovsd	%xmm12, %xmm1, %xmm9
	vmovapd	%ymm14, 256(%rax,%rcx,8)
	vunpckhpd	%xmm8, %xmm8, %xmm14
	vunpcklpd	%xmm3, %xmm8, %xmm5
	vinsertf128	$0x1, %xmm7, %ymm2, %ymm0
	vmovsd	%xmm14, %xmm3, %xmm13
	vinsertf128	$0x1, %xmm5, %ymm4, %ymm11
	vmovapd	%ymm0, 320(%rax,%rcx,8)
	vmovapd	%ymm11, 384(%rax,%rcx,8)
	vinsertf128	$0x1, %xmm13, %ymm9, %ymm7
	vmovapd	%ymm7, 448(%rax,%rcx,8)
.L140:
	movq	64(%rsp), %r9
	addq	$8, %r13
	addq	$64, %rcx
	cmpq	%r9, %r13
	jb	.L130
	movq	32(%rsp), %rsi
.L142:
	addq	$4, %r14
	subq	$4, 40(%rsp)
	addq	$4, %rsi
	addq	$288, %r15
	cmpq	%rdx, %r14
	jb	.L131
	movq	64(%rsp), %r15
	movq	24(%rsp), %rsi
	movq	16(%rsp), %r14
	cmpq	%rdx, %r15
	jnb	.L205
	leaq	1(%rdx), %rcx
	movq	%r15, 72(%rsp)
	addq	%rax, %r14
	leaq	mask4_pd(%rip), %r9
	movq	%rcx, 64(%rsp)
	movq	%r14, 88(%rsp)
	xorl	%r14d, %r14d
.L143:
	movq	72(%rsp), %r13
	movq	%r14, %r8
	movq	64(%rsp), %r11
	movq	%r15, %r10
	subq	%r15, %r8
	movq	%rsi, 80(%rsp)
	addq	%r13, %r8
	subq	%r15, %r11
	movq	%rsi, %r13
	salq	$3, %r8
	.p2align 4,,10
	.p2align 3
.L148:
	movq	%rdx, %r12
	movl	$4, %ecx
	subq	%r10, %r12
	cmpq	%rcx, %r12
	cmovbe	%r12, %rcx
	cmpq	%rdx, %r10
	jnb	.L156
	leaq	-1(%r11), %rbx
	movq	%r13, %rsi
	movl	$1, %edi
	vxorpd	%xmm0, %xmm0, %xmm0
	andl	$3, %ebx
	je	.L146
	cmpq	$1, %rbx
	je	.L186
	cmpq	$2, %rbx
	je	.L187
	cmpq	$0, %r12
	movl	$1, %edi
	vbroadcastsd	0(%r13,%r8), %ymm1
	leaq	64(%r13), %rsi
	cmova	%rdi, %r12
	movl	$2, %edi
	salq	$5, %r12
	vmovdqa	(%r9,%r12), %ymm2
	vmaskmovpd	0(%r13), %ymm2, %ymm15
	vfmadd231pd	%ymm1, %ymm15, %ymm0
.L187:
	cmpq	%rdi, %rcx
	movq	%rdi, %r12
	vbroadcastsd	(%rsi,%r8), %ymm3
	cmovbe	%rcx, %r12
	addq	$1, %rdi
	addq	$64, %rsi
	salq	$5, %r12
	vmovdqa	(%r9,%r12), %ymm6
	vmaskmovpd	-64(%rsi), %ymm6, %ymm8
	vfmadd231pd	%ymm3, %ymm8, %ymm0
.L186:
	cmpq	%rdi, %rcx
	movq	%rdi, %rbx
	vbroadcastsd	(%rsi,%r8), %ymm4
	cmovbe	%rcx, %rbx
	addq	$1, %rdi
	addq	$64, %rsi
	salq	$5, %rbx
	vmovdqa	(%r9,%rbx), %ymm10
	vmaskmovpd	-64(%rsi), %ymm10, %ymm5
	vfmadd231pd	%ymm4, %ymm5, %ymm0
	cmpq	%r11, %rdi
	je	.L145
.L146:
	cmpq	%rdi, %rcx
	movq	%rdi, %r12
	vbroadcastsd	(%rsi,%r8), %ymm14
	leaq	1(%rdi), %rbx
	cmovbe	%rcx, %r12
	vbroadcastsd	64(%rsi,%r8), %ymm7
	vbroadcastsd	128(%rsi,%r8), %ymm1
	vbroadcastsd	192(%rsi,%r8), %ymm6
	salq	$5, %r12
	cmpq	%rbx, %rcx
	vmovdqa	(%r9,%r12), %ymm11
	vmaskmovpd	(%rsi), %ymm11, %ymm12
	vfmadd231pd	%ymm14, %ymm12, %ymm0
	cmovbe	%rcx, %rbx
	leaq	2(%rdi), %r12
	salq	$5, %rbx
	cmpq	%r12, %rcx
	vmovdqa	(%r9,%rbx), %ymm13
	vmaskmovpd	64(%rsi), %ymm13, %ymm9
	cmovbe	%rcx, %r12
	leaq	3(%rdi), %rbx
	vfmadd231pd	%ymm7, %ymm9, %ymm0
	salq	$5, %r12
	cmpq	%rbx, %rcx
	vmovdqa	(%r9,%r12), %ymm2
	cmovbe	%rcx, %rbx
	addq	$4, %rdi
	vmaskmovpd	128(%rsi), %ymm2, %ymm15
	addq	$256, %rsi
	salq	$5, %rbx
	vfmadd132pd	%ymm1, %ymm0, %ymm15
	vmovdqa	(%r9,%rbx), %ymm0
	vmaskmovpd	-64(%rsi), %ymm0, %ymm0
	vfmadd132pd	%ymm6, %ymm15, %ymm0
	cmpq	%r11, %rdi
	jne	.L146
.L145:
	movq	88(%rsp), %rsi
	movq	%rcx, %rdi
	xorl	%r12d, %r12d
	salq	$5, %rdi
	subq	%r8, %rsi
	vmovdqa	(%r9,%rdi), %ymm8
	cmpq	%r10, %r15
	sete	%r12b
	vmaskmovpd	%ymm0, %ymm8, (%rsi)
	vmovapd	%ymm0, 96(%rsp)
	cmpq	%rcx, %r12
	jnb	.L151
	vmovsd	96(%rsp,%r12,8), %xmm3
	leaq	(%r12,%r10), %rbx
	leaq	1(%r12), %rdi
	leaq	(%r14,%rbx,8), %rsi
	vmovsd	%xmm3, (%rax,%rsi,8)
	cmpq	%rcx, %rdi
	jnb	.L151
	vmovsd	96(%rsp,%rdi,8), %xmm10
	leaq	(%rdi,%r10), %rbx
	addq	$2, %r12
	leaq	(%r14,%rbx,8), %rsi
	vmovsd	%xmm10, (%rax,%rsi,8)
	cmpq	%rcx, %r12
	jnb	.L151
	vmovsd	96(%rsp,%r12,8), %xmm5
	leaq	(%r12,%r10), %rdi
	xorl	%r12d, %r12d
	cmpq	%r10, %r15
	sete	%r12b
	leaq	(%r14,%rdi,8), %rbx
	addq	$3, %r12
	vmovsd	%xmm5, (%rax,%rbx,8)
	cmpq	%rcx, %r12
	jnb	.L151
	vmovsd	120(%rsp), %xmm4
	leaq	24(%r14,%r10,8), %rcx
	vmovsd	%xmm4, (%rax,%rcx,8)
.L151:
	addq	$4, %r10
	addq	$288, %r13
	subq	$32, %r8
	subq	$4, %r11
	cmpq	%rdx, %r10
	jb	.L148
	movq	80(%rsp), %rsi
	addq	$1, %r15
	addq	$72, 88(%rsp)
	addq	$1, %r14
	addq	$72, %rsi
	cmpq	%rdx, %r15
	jb	.L143
.L205:
	vzeroupper
.L122:
	movq	376(%rsp), %rax
	subq	%fs:40, %rax
	jne	.L211
	leaq	-40(%rbp), %rsp
	popq	%rbx
	popq	%r12
	popq	%r13
	popq	%r14
	popq	%r15
	popq	%rbp
	.cfi_remember_state
	.cfi_def_cfa 7, 8
	ret
	.p2align 4,,10
	.p2align 3
.L208:
	.cfi_restore_state
	vmovapd	%ymm9, 96(%rsp)
	xorl	%esi, %esi
	vmovapd	%ymm15, 128(%rsp)
.L136:
	movq	%rsi, %rdi
	addq	%rsi, %rbx
	addq	%rsi, %r11
	addq	%rsi, %r10
	salq	$6, %rdi
	leaq	(%rsi,%rcx), %r8
	addq	%rsi, %r9
	vmovsd	96(%rsp,%rdi), %xmm8
	vmovsd	104(%rsp,%rdi), %xmm15
	vmovsd	112(%rsp,%rdi), %xmm7
	vmovsd	120(%rsp,%rdi), %xmm5
	vmovsd	128(%rsp,%rdi), %xmm11
	vmovsd	%xmm8, (%rax,%r8,8)
	vmovsd	136(%rsp,%rdi), %xmm0
	vmovsd	144(%rsp,%rdi), %xmm3
	vmovsd	%xmm15, (%rax,%rbx,8)
	movq	88(%rsp), %rbx
	vmovsd	152(%rsp,%rdi), %xmm9
	vmovsd	%xmm7, (%rax,%r11,8)
	movq	80(%rsp), %r11
	vmovsd	%xmm5, (%rax,%r10,8)
	movq	72(%rsp), %r10
	addq	%rsi, %rbx
	addq	%rsi, %r11
	vmovsd	%xmm11, (%rax,%r9,8)
	addq	%r10, %rsi
	vmovsd	%xmm0, (%rax,%rbx,8)
	vmovsd	%xmm3, (%rax,%r11,8)
	vmovsd	%xmm9, (%rax,%rsi,8)
	jmp	.L140
	.p2align 4,,10
	.p2align 3
.L209:
	vmovapd	%ymm9, 96(%rsp)
	vmovapd	%ymm15, 128(%rsp)
	vmovapd	%ymm7, 160(%rsp)
	vmovapd	%ymm1, 192(%rsp)
.L138:
	vmovapd	128(%rsp), %xmm1
	vmovapd	96(%rsp), %xmm3
	leaq	0(,%rcx,8), %rsi
	vmovapd	144(%rsp), %xmm8
	vmovapd	112(%rsp), %xmm5
	vmovapd	160(%rsp), %xmm2
	vmovlpd	104(%rsp), %xmm5, %xmm9
	vmovhpd	144(%rsp), %xmm1, %xmm7
	vmovhpd	112(%rsp), %xmm3, %xmm15
	vmovapd	192(%rsp), %xmm4
	vunpckhpd	%xmm8, %xmm1, %xmm13
	vmovapd	176(%rsp), %xmm10
	vunpcklpd	%xmm7, %xmm15, %xmm8
	vmovlpd	168(%rsp), %xmm10, %xmm14
	vunpckhpd	%xmm13, %xmm9, %xmm0
	vunpckhpd	%xmm7, %xmm15, %xmm15
	vmovapd	208(%rsp), %xmm6
	vmovlpd	200(%rsp), %xmm6, %xmm1
	vmovhpd	176(%rsp), %xmm2, %xmm11
	vmovhpd	208(%rsp), %xmm4, %xmm12
	vunpcklpd	%xmm12, %xmm11, %xmm7
	vunpckhpd	%xmm12, %xmm11, %xmm5
	vunpcklpd	%xmm13, %xmm9, %xmm11
	vunpcklpd	%xmm1, %xmm14, %xmm3
	vunpckhpd	%xmm1, %xmm14, %xmm9
	vunpcklpd	%xmm7, %xmm8, %xmm13
	vunpcklpd	%xmm3, %xmm11, %xmm2
	vunpcklpd	%xmm5, %xmm15, %xmm10
	vunpcklpd	%xmm9, %xmm0, %xmm14
	vmovupd	%xmm13, (%rax,%rcx,8)
	vunpckhpd	%xmm7, %xmm8, %xmm4
	vunpckhpd	%xmm3, %xmm11, %xmm12
	vunpckhpd	%xmm5, %xmm15, %xmm6
	vmovupd	%xmm2, 64(%rax,%rsi)
	vmovupd	%xmm10, 128(%rax,%rsi)
	vunpckhpd	%xmm9, %xmm0, %xmm1
	vmovupd	%xmm14, 192(%rax,%rsi)
	vmovupd	%xmm4, 256(%rax,%rsi)
	vmovupd	%xmm12, 320(%rax,%rsi)
	vmovupd	%xmm6, 384(%rax,%rsi)
	vmovupd	%xmm1, 448(%rax,%rsi)
	cmpq	$2, %r12
	je	.L140
	movl	$2, %esi
	jmp	.L136
.L156:
	vxorpd	%xmm0, %xmm0, %xmm0
	jmp	.L145
.L155:
	vxorpd	%xmm3, %xmm3, %xmm3
	addq	%r14, %rsi
	vmovapd	%ymm3, %ymm5
	vmovapd	%ymm3, %ymm8
	vmovapd	%ymm3, %ymm2
	vmovapd	%ymm3, %ymm1
	vmovapd	%ymm3, %ymm7
	vmovapd	%ymm3, %ymm15
	vmovapd	%ymm3, %ymm9
	jmp	.L133
.L210:
	vmovapd	%ymm9, 96(%rsp)
	vmovapd	%ymm15, 128(%rsp)
	vmovapd	%ymm7, 160(%rsp)
	vmovapd	%ymm1, 192(%rsp)
	vmovapd	%ymm2, 224(%rsp)
	vmovapd	%ymm8, 256(%rsp)
	jmp	.L138
.L153:
	movq	%rdi, %rax
	jmp	.L124
.L211:
	call	__stack_chk_fail@PLT
	.cfi_endproc
.LFE6436:
	.size	d_spdinv_UUt_edge_th8, .-d_spdinv_UUt_edge_th8


	.section	.rodata
	.align 32
	.type	mask4_pd, @object
	.size	mask4_pd, 160
mask4_pd:
	.quad	0
	.quad	0
	.quad	0
	.quad	0
	.quad	-1
	.quad	0
	.quad	0
	.quad	0
	.quad	-1
	.quad	-1
	.quad	0
	.quad	0
	.quad	-1
	.quad	-1
	.quad	-1
	.quad	0
	.quad	-1
	.quad	-1
	.quad	-1
	.quad	-1
	.align 32
	.type	mask8_ps, @object
	.size	mask8_ps, 288
mask8_ps:
	.long	0
	.long	0
	.long	0
	.long	0
	.long	0
	.long	0
	.long	0
	.long	0
	.long	-1
	.long	0
	.long	0
	.long	0
	.long	0
	.long	0
	.long	0
	.long	0
	.long	-1
	.long	-1
	.long	0
	.long	0
	.long	0
	.long	0
	.long	0
	.long	0
	.long	-1
	.long	-1
	.long	-1
	.long	0
	.long	0
	.long	0
	.long	0
	.long	0
	.long	-1
	.long	-1
	.long	-1
	.long	-1
	.long	0
	.long	0
	.long	0
	.long	0
	.long	-1
	.long	-1
	.long	-1
	.long	-1
	.long	-1
	.long	0
	.long	0
	.long	0
	.long	-1
	.long	-1
	.long	-1
	.long	-1
	.long	-1
	.long	-1
	.long	0
	.long	0
	.long	-1
	.long	-1
	.long	-1
	.long	-1
	.long	-1
	.long	-1
	.long	-1
	.long	0
	.long	-1
	.long	-1
	.long	-1
	.long	-1
	.long	-1
	.long	-1
	.long	-1
	.long	-1


    .purgem D_UUT_8X4_KSTEP
    .purgem D_UUT_4X4_KSTEP
    .purgem D_UUT_TRANSPOSE4_REG

    .section .note.GNU-stack,"",@progbits
