.section .text


# void s_synrk_nt_16x4_th16(f32* dst, f32* B, f32* A, u64 n, u64 k)
#
# Computes: dst = B - A*A' (symmetric negative rank update)
#
# Layout assumptions:
# - TH = 16 tiled layout
# - A is n x k (tiled)
# - B and dst are n x n (tiled)
# - n multiple of 16, k multiple of 4

    .global s_synrk_nt_16x4_th16
    .type s_synrk_nt_16x4_th16, @function
    .p2align 5

s_synrk_nt_16x4_th16:
    testq %rcx, %rcx
    je .s_synrk_public_ret
    testq %r8, %r8
    je .s_synrk_generic
    testq $15, %rcx
    jne .s_synrk_generic
    testq $3, %r8
    jne .s_synrk_generic

    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    pushq %rbx
    pushq %rbp

    # Keep invariants in callee-saved GPRs
    # r12 = dst_base
    # r13 = B_base
    # r14 = A_base
    # r15 = tile_stride_C = n * 64
    # rbx = k_bytes = k * 64
    # rbp = n_bar = n / 16
    movq %rdi, %r12
    movq %rsi, %r13
    movq %rdx, %r14

    movq %rcx, %r15
    shl $6, %r15

    movq %r8, %rbx
    shl $6, %rbx

    movq %rcx, %rbp
    shrq $4, %rbp

    # Small local frame for loop counters only
    # [rsp+0]  = bi
    # [rsp+8]  = bj
    subq $16, %rsp
    movq $0, (%rsp)

.synrk_loop_bi:
    movq (%rsp), %r9               # bi
    cmpq %rbp, %r9
    jge .synrk_done

    movq $0, 8(%rsp)               # bj = 0

.synrk_loop_bj:
    movq 8(%rsp), %r10             # bj
    cmpq %r9, %r10
    jg .synrk_next_bi          # only compute lower triangle (bj <= bi)

    # r11 = Ai_base = A + bi * k_bytes
    movq %r9, %r11
    imulq %rbx, %r11
    addq %r14, %r11

    # rcx = Aj_base = A + bj * k_bytes
    movq %r10, %rcx
    imulq %rbx, %rcx
    addq %r14, %rcx

    # Compute block offset: bi*tile_stride_C + bj*1024
    movq %r9, %rax
    imulq %r15, %rax
    movq %r10, %rdx
    shl $10, %rdx
    addq %rdx, %rax

    # rdx = dst_block, r10 = B_block
    leaq (%r12, %rax), %rdx
    leaq (%r13, %rax), %r10

    # ------------------------------------------------------------------
    # Subtile 0
    # ------------------------------------------------------------------
    vmovups (%r10), %ymm0
    vmovups 32(%r10), %ymm4
    vmovups 64(%r10), %ymm1
    vmovups 96(%r10), %ymm5
    vmovups 128(%r10), %ymm2
    vmovups 160(%r10), %ymm6
    vmovups 192(%r10), %ymm3
    vmovups 224(%r10), %ymm7

    movq %r11, %rsi                 # A ptr
    movq %rcx, %rax                 # Aj ptr
    movq %rax, %r8
    addq %rbx, %r8                  # end ptr

.synrk_kloop_s0:
    vmovups (%rsi), %ymm8
    vmovups 32(%rsi), %ymm9
    vbroadcastss (%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 4(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 8(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 12(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7

    vmovups 64(%rsi), %ymm8
    vmovups 96(%rsi), %ymm9
    vbroadcastss 64(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 68(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 72(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 76(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7

    vmovups 128(%rsi), %ymm8
    vmovups 160(%rsi), %ymm9
    vbroadcastss 128(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 132(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 136(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 140(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7

    vmovups 192(%rsi), %ymm8
    vmovups 224(%rsi), %ymm9
    vbroadcastss 192(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 196(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 200(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 204(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7

    addq $256, %rsi
    addq $256, %rax
    cmpq %r8, %rax
    jb .synrk_kloop_s0

    vmovups %ymm0, (%rdx)
    vmovups %ymm4, 32(%rdx)
    vmovups %ymm1, 64(%rdx)
    vmovups %ymm5, 96(%rdx)
    vmovups %ymm2, 128(%rdx)
    vmovups %ymm6, 160(%rdx)
    vmovups %ymm3, 192(%rdx)
    vmovups %ymm7, 224(%rdx)

    # ------------------------------------------------------------------
    # Subtile 1
    # ------------------------------------------------------------------
    leaq 256(%rdx), %rsi
    vmovups 256(%r10), %ymm0
    vmovups 288(%r10), %ymm4
    vmovups 320(%r10), %ymm1
    vmovups 352(%r10), %ymm5
    vmovups 384(%r10), %ymm2
    vmovups 416(%r10), %ymm6
    vmovups 448(%r10), %ymm3
    vmovups 480(%r10), %ymm7

    movq %r11, %rdi
    leaq 16(%rcx), %rax
    movq %rax, %r8
    addq %rbx, %r8

.synrk_kloop_s1:
    vmovups (%rdi), %ymm8
    vmovups 32(%rdi), %ymm9
    vbroadcastss (%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 4(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 8(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 12(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7

    vmovups 64(%rdi), %ymm8
    vmovups 96(%rdi), %ymm9
    vbroadcastss 64(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 68(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 72(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 76(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7

    vmovups 128(%rdi), %ymm8
    vmovups 160(%rdi), %ymm9
    vbroadcastss 128(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 132(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 136(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 140(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7

    vmovups 192(%rdi), %ymm8
    vmovups 224(%rdi), %ymm9
    vbroadcastss 192(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 196(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 200(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 204(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7

    addq $256, %rdi
    addq $256, %rax
    cmpq %r8, %rax
    jb .synrk_kloop_s1

    vmovups %ymm0, (%rsi)
    vmovups %ymm4, 32(%rsi)
    vmovups %ymm1, 64(%rsi)
    vmovups %ymm5, 96(%rsi)
    vmovups %ymm2, 128(%rsi)
    vmovups %ymm6, 160(%rsi)
    vmovups %ymm3, 192(%rsi)
    vmovups %ymm7, 224(%rsi)

.synrk_after_subtile1:

    # Diagonal block fast path:
    # - skip mirrored 8x8 work in subtiles 2 and 3
    # - materialize skipped top-right 8x8 by transpose-copy from bottom-left 8x8
    movq 8(%rsp), %rax
    cmpq %r9, %rax
    je .synrk_diag_block

    # ------------------------------------------------------------------
    # Subtile 2
    # ------------------------------------------------------------------
    leaq 512(%rdx), %rsi
    vmovups 512(%r10), %ymm0
    vmovups 544(%r10), %ymm4
    vmovups 576(%r10), %ymm1
    vmovups 608(%r10), %ymm5
    vmovups 640(%r10), %ymm2
    vmovups 672(%r10), %ymm6
    vmovups 704(%r10), %ymm3
    vmovups 736(%r10), %ymm7

    movq %r11, %rdi
    leaq 32(%rcx), %rax
    movq %rax, %r8
    addq %rbx, %r8

.synrk_kloop_s2:
    vmovups (%rdi), %ymm8
    vmovups 32(%rdi), %ymm9
    vbroadcastss (%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 4(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 8(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 12(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7

    vmovups 64(%rdi), %ymm8
    vmovups 96(%rdi), %ymm9
    vbroadcastss 64(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 68(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 72(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 76(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7

    vmovups 128(%rdi), %ymm8
    vmovups 160(%rdi), %ymm9
    vbroadcastss 128(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 132(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 136(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 140(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7

    vmovups 192(%rdi), %ymm8
    vmovups 224(%rdi), %ymm9
    vbroadcastss 192(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 196(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 200(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 204(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7

    addq $256, %rdi
    addq $256, %rax
    cmpq %r8, %rax
    jb .synrk_kloop_s2

    vmovups %ymm0, (%rsi)
    vmovups %ymm4, 32(%rsi)
    vmovups %ymm1, 64(%rsi)
    vmovups %ymm5, 96(%rsi)
    vmovups %ymm2, 128(%rsi)
    vmovups %ymm6, 160(%rsi)
    vmovups %ymm3, 192(%rsi)
    vmovups %ymm7, 224(%rsi)

    # ------------------------------------------------------------------
    # Subtile 3
    # ------------------------------------------------------------------
    leaq 768(%rdx), %rsi
    vmovups 768(%r10), %ymm0
    vmovups 800(%r10), %ymm4
    vmovups 832(%r10), %ymm1
    vmovups 864(%r10), %ymm5
    vmovups 896(%r10), %ymm2
    vmovups 928(%r10), %ymm6
    vmovups 960(%r10), %ymm3
    vmovups 992(%r10), %ymm7

    movq %r11, %rdi
    leaq 48(%rcx), %rax
    movq %rax, %r8
    addq %rbx, %r8

.synrk_kloop_s3:
    vmovups (%rdi), %ymm8
    vmovups 32(%rdi), %ymm9
    vbroadcastss (%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 4(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 8(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 12(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7

    vmovups 64(%rdi), %ymm8
    vmovups 96(%rdi), %ymm9
    vbroadcastss 64(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 68(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 72(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 76(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7

    vmovups 128(%rdi), %ymm8
    vmovups 160(%rdi), %ymm9
    vbroadcastss 128(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 132(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 136(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 140(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7

    vmovups 192(%rdi), %ymm8
    vmovups 224(%rdi), %ymm9
    vbroadcastss 192(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 196(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 200(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 204(%rax), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7

    addq $256, %rdi
    addq $256, %rax
    cmpq %r8, %rax
    jb .synrk_kloop_s3

    vmovups %ymm0, (%rsi)
    vmovups %ymm4, 32(%rsi)
    vmovups %ymm1, 64(%rsi)
    vmovups %ymm5, 96(%rsi)
    vmovups %ymm2, 128(%rsi)
    vmovups %ymm6, 160(%rsi)
    vmovups %ymm3, 192(%rsi)
    vmovups %ymm7, 224(%rsi)
    jmp .synrk_after_s3

.synrk_diag_block:
    # ------------------------------------------------------------------
    # Subtile 2 (diag): compute only rows 8..15 (bottom half)
    # ------------------------------------------------------------------
    vmovups 544(%r10), %ymm4
    vmovups 608(%r10), %ymm5
    vmovups 672(%r10), %ymm6
    vmovups 736(%r10), %ymm7

    movq %r11, %rdi
    leaq 32(%rcx), %rax
    movq %rax, %r8
    addq %rbx, %r8

.synrk_kloop_s2_diag:
    vmovups 32(%rdi), %ymm9
    vbroadcastss (%rax), %ymm10
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 4(%rax), %ymm10
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 8(%rax), %ymm10
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 12(%rax), %ymm10
    vfnmadd231ps %ymm9, %ymm10, %ymm7

    vmovups 96(%rdi), %ymm9
    vbroadcastss 64(%rax), %ymm10
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 68(%rax), %ymm10
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 72(%rax), %ymm10
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 76(%rax), %ymm10
    vfnmadd231ps %ymm9, %ymm10, %ymm7

    vmovups 160(%rdi), %ymm9
    vbroadcastss 128(%rax), %ymm10
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 132(%rax), %ymm10
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 136(%rax), %ymm10
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 140(%rax), %ymm10
    vfnmadd231ps %ymm9, %ymm10, %ymm7

    vmovups 224(%rdi), %ymm9
    vbroadcastss 192(%rax), %ymm10
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 196(%rax), %ymm10
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 200(%rax), %ymm10
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 204(%rax), %ymm10
    vfnmadd231ps %ymm9, %ymm10, %ymm7

    addq $256, %rdi
    addq $256, %rax
    cmpq %r8, %rax
    jb .synrk_kloop_s2_diag

    vmovups %ymm4, 544(%rdx)
    vmovups %ymm5, 608(%rdx)
    vmovups %ymm6, 672(%rdx)
    vmovups %ymm7, 736(%rdx)

    # ------------------------------------------------------------------
    # Subtile 3 (diag): compute only rows 8..15 (bottom half)
    # ------------------------------------------------------------------
    vmovups 800(%r10), %ymm4
    vmovups 864(%r10), %ymm5
    vmovups 928(%r10), %ymm6
    vmovups 992(%r10), %ymm7

    movq %r11, %rdi
    leaq 48(%rcx), %rax
    movq %rax, %r8
    addq %rbx, %r8

.synrk_kloop_s3_diag:
    vmovups 32(%rdi), %ymm9
    vbroadcastss (%rax), %ymm10
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 4(%rax), %ymm10
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 8(%rax), %ymm10
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 12(%rax), %ymm10
    vfnmadd231ps %ymm9, %ymm10, %ymm7

    vmovups 96(%rdi), %ymm9
    vbroadcastss 64(%rax), %ymm10
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 68(%rax), %ymm10
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 72(%rax), %ymm10
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 76(%rax), %ymm10
    vfnmadd231ps %ymm9, %ymm10, %ymm7

    vmovups 160(%rdi), %ymm9
    vbroadcastss 128(%rax), %ymm10
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 132(%rax), %ymm10
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 136(%rax), %ymm10
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 140(%rax), %ymm10
    vfnmadd231ps %ymm9, %ymm10, %ymm7

    vmovups 224(%rdi), %ymm9
    vbroadcastss 192(%rax), %ymm10
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 196(%rax), %ymm10
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 200(%rax), %ymm10
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 204(%rax), %ymm10
    vfnmadd231ps %ymm9, %ymm10, %ymm7

    addq $256, %rdi
    addq $256, %rax
    cmpq %r8, %rax
    jb .synrk_kloop_s3_diag

    vmovups %ymm4, 800(%rdx)
    vmovups %ymm5, 864(%rdx)
    vmovups %ymm6, 928(%rdx)
    vmovups %ymm7, 992(%rdx)

    # B is not assumed symmetric; mirror the computed lower triangle over
    # the whole diagonal block so upper entries use the lower B values.
    movq $1, %rax
.synrk_diag_copy_i:
    cmpq $16, %rax
    jge .synrk_after_s3
    xorq %rcx, %rcx
.synrk_diag_copy_j:
    cmpq %rax, %rcx
    jae .synrk_diag_copy_next_i
    movq %rcx, %rdi
    shlq $6, %rdi
    leaq (%rdx,%rdi), %rdi
    movl (%rdi,%rax,4), %r11d
    movq %rax, %rsi
    shlq $6, %rsi
    leaq (%rdx,%rsi), %rsi
    movl %r11d, (%rsi,%rcx,4)
    incq %rcx
    jmp .synrk_diag_copy_j
.synrk_diag_copy_next_i:
    incq %rax
    jmp .synrk_diag_copy_i

.synrk_after_s3:

    # ------------------------------------------------------------------
    # Transpose-copy to upper triangle if off-diagonal
    # ------------------------------------------------------------------
    movq 8(%rsp), %r10             # bj
    cmpq %r9, %r10                 # bi vs bj
    je .synrk_next_bj

    # dst_T = dst + bj*tile_stride_C + bi*1024
    movq %r10, %r8
    imulq %r15, %r8
    movq %r9, %rax
    shl $10, %rax
    addq %rax, %r8
    addq %r12, %r8                 # r8 = dst_T block

    # source is the lower-triangular block we just computed (rdx = src block)
    # Vectorized transpose-copy in 4x4 tiles:
    # dstT(r,c) = src(c,r), with dstT in r8 and src in rdx.
    xorq %rax, %rax                      # r = 0,4,8,12

.synrk_transpose_r4:
    cmpq $16, %rax
    jge .synrk_next_bj

    # r11 = src row-base (in transposed view), rsi = dst row-offset base
    movq %rax, %r11
    shl $6, %r11
    addq %rdx, %r11                      # src + r*64
    movq %rax, %rsi
    shl $2, %rsi
    addq %r8, %rsi                       # dst + r*4

    xorq %rcx, %rcx                      # c = 0,4,8,12

.synrk_transpose_c4:
    cmpq $16, %rcx
    jge .synrk_transpose_next_r

    # Load 4x4 tile from src (rows r..r+3, cols c..c+3 in transposed view)
    movq %rcx, %r10
    shl $2, %r10
    vmovups (%r11, %r10), %xmm0
    vmovups 64(%r11, %r10), %xmm1
    vmovups 128(%r11, %r10), %xmm2
    vmovups 192(%r11, %r10), %xmm3

    # 4x4 transpose in registers
    vmovups %xmm0, %xmm4
    vunpcklps %xmm1, %xmm0, %xmm0
    vunpckhps %xmm1, %xmm4, %xmm4
    vmovups %xmm2, %xmm5
    vunpcklps %xmm3, %xmm2, %xmm2
    vunpckhps %xmm3, %xmm5, %xmm5
    vmovups %xmm0, %xmm6
    vshufps $0x44, %xmm2, %xmm6, %xmm6
    vshufps $0xEE, %xmm2, %xmm0, %xmm0
    vmovups %xmm4, %xmm7
    vshufps $0x44, %xmm5, %xmm7, %xmm7
    vshufps $0xEE, %xmm5, %xmm4, %xmm4

    # Store as 4 destination columns (col-major), rows r..r+3
    movq %rcx, %r10
    shl $6, %r10
    addq %rsi, %r10                      # dst + c*64 + r*4
    vmovups %xmm6, (%r10)
    vmovups %xmm0, 64(%r10)
    vmovups %xmm7, 128(%r10)
    vmovups %xmm4, 192(%r10)

    addq $4, %rcx
    jmp .synrk_transpose_c4

.synrk_transpose_next_r:
    addq $4, %rax
    jmp .synrk_transpose_r4

.synrk_next_bj:
    incq 8(%rsp)
    jmp .synrk_loop_bj

.synrk_next_bi:
    incq (%rsp)
    jmp .synrk_loop_bi

.synrk_done:
    addq $16, %rsp
    popq %rbp
    popq %rbx
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    vzeroupper
    ret

.s_synrk_public_ret:
    ret

    .size s_synrk_nt_16x4_th16, .-s_synrk_nt_16x4_th16



# void s_syrk_nt_16x4_th16(f32* dst, f32* B, f32* A, u64 n, u64 k)
#
# Computes: dst = B + A*A'
#
# Layout assumptions:
# - TH = 16 tiled layout
# - A is n x k (tiled)
# - B and dst are n x n (tiled)
# - n multiple of 16, k multiple of 4

    .global s_syrk_nt_16x4_th16
    .type s_syrk_nt_16x4_th16, @function
    .p2align 5

s_syrk_nt_16x4_th16:
    testq %rcx, %rcx
    je .s_syrk_public_ret
    testq %r8, %r8
    je .s_syrk_generic
    testq $15, %rcx
    jne .s_syrk_generic
    testq $3, %r8
    jne .s_syrk_generic

    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    pushq %rbx
    pushq %rbp

    # Keep invariants in callee-saved GPRs
    # r12 = dst_base
    # r13 = B_base
    # r14 = A_base
    # r15 = tile_stride_C = n * 64
    # rbx = k_bytes = k * 64
    # rbp = n_bar = n / 16
    movq %rdi, %r12
    movq %rsi, %r13
    movq %rdx, %r14

    movq %rcx, %r15
    shl $6, %r15

    movq %r8, %rbx
    shl $6, %rbx

    movq %rcx, %rbp
    shrq $4, %rbp

    # Small local frame for loop counters only
    # [rsp+0]  = bi
    # [rsp+8]  = bj
    subq $16, %rsp
    movq $0, (%rsp)

.syrk_loop_bi:
    movq (%rsp), %r9               # bi
    cmpq %rbp, %r9
    jge .syrk_done

    movq $0, 8(%rsp)               # bj = 0

.syrk_loop_bj:
    movq 8(%rsp), %r10             # bj
    cmpq %r9, %r10
    jg .syrk_next_bi          # only compute lower triangle (bj <= bi)

    # r11 = Ai_base = A + bi * k_bytes
    movq %r9, %r11
    imulq %rbx, %r11
    addq %r14, %r11

    # rcx = Aj_base = A + bj * k_bytes
    movq %r10, %rcx
    imulq %rbx, %rcx
    addq %r14, %rcx

    # Compute block offset: bi*tile_stride_C + bj*1024
    movq %r9, %rax
    imulq %r15, %rax
    movq %r10, %rdx
    shl $10, %rdx
    addq %rdx, %rax

    # rdx = dst_block, r10 = B_block
    leaq (%r12, %rax), %rdx
    leaq (%r13, %rax), %r10

    # ------------------------------------------------------------------
    # Subtile 0
    # ------------------------------------------------------------------
    vmovups (%r10), %ymm0
    vmovups 32(%r10), %ymm4
    vmovups 64(%r10), %ymm1
    vmovups 96(%r10), %ymm5
    vmovups 128(%r10), %ymm2
    vmovups 160(%r10), %ymm6
    vmovups 192(%r10), %ymm3
    vmovups 224(%r10), %ymm7

    movq %r11, %rsi                 # A ptr
    movq %rcx, %rax                 # Aj ptr
    movq %rax, %r8
    addq %rbx, %r8                  # end ptr

.syrk_kloop_s0:
    vmovups (%rsi), %ymm8
    vmovups 32(%rsi), %ymm9
    vbroadcastss (%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 4(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm1
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 8(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 12(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm3
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovups 64(%rsi), %ymm8
    vmovups 96(%rsi), %ymm9
    vbroadcastss 64(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 68(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm1
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 72(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 76(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm3
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovups 128(%rsi), %ymm8
    vmovups 160(%rsi), %ymm9
    vbroadcastss 128(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 132(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm1
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 136(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 140(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm3
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovups 192(%rsi), %ymm8
    vmovups 224(%rsi), %ymm9
    vbroadcastss 192(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 196(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm1
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 200(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 204(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm3
    vfmadd231ps %ymm9, %ymm10, %ymm7

    addq $256, %rsi
    addq $256, %rax
    cmpq %r8, %rax
    jb .syrk_kloop_s0

    vmovups %ymm0, (%rdx)
    vmovups %ymm4, 32(%rdx)
    vmovups %ymm1, 64(%rdx)
    vmovups %ymm5, 96(%rdx)
    vmovups %ymm2, 128(%rdx)
    vmovups %ymm6, 160(%rdx)
    vmovups %ymm3, 192(%rdx)
    vmovups %ymm7, 224(%rdx)

    # ------------------------------------------------------------------
    # Subtile 1
    # ------------------------------------------------------------------
    leaq 256(%rdx), %rsi
    vmovups 256(%r10), %ymm0
    vmovups 288(%r10), %ymm4
    vmovups 320(%r10), %ymm1
    vmovups 352(%r10), %ymm5
    vmovups 384(%r10), %ymm2
    vmovups 416(%r10), %ymm6
    vmovups 448(%r10), %ymm3
    vmovups 480(%r10), %ymm7

    movq %r11, %rdi
    leaq 16(%rcx), %rax
    movq %rax, %r8
    addq %rbx, %r8

.syrk_kloop_s1:
    vmovups (%rdi), %ymm8
    vmovups 32(%rdi), %ymm9
    vbroadcastss (%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 4(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm1
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 8(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 12(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm3
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovups 64(%rdi), %ymm8
    vmovups 96(%rdi), %ymm9
    vbroadcastss 64(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 68(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm1
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 72(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 76(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm3
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovups 128(%rdi), %ymm8
    vmovups 160(%rdi), %ymm9
    vbroadcastss 128(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 132(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm1
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 136(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 140(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm3
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovups 192(%rdi), %ymm8
    vmovups 224(%rdi), %ymm9
    vbroadcastss 192(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 196(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm1
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 200(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 204(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm3
    vfmadd231ps %ymm9, %ymm10, %ymm7

    addq $256, %rdi
    addq $256, %rax
    cmpq %r8, %rax
    jb .syrk_kloop_s1

    vmovups %ymm0, (%rsi)
    vmovups %ymm4, 32(%rsi)
    vmovups %ymm1, 64(%rsi)
    vmovups %ymm5, 96(%rsi)
    vmovups %ymm2, 128(%rsi)
    vmovups %ymm6, 160(%rsi)
    vmovups %ymm3, 192(%rsi)
    vmovups %ymm7, 224(%rsi)

.syrk_after_subtile1:

    # Diagonal block fast path:
    # - skip mirrored 8x8 work in subtiles 2 and 3
    # - materialize skipped top-right 8x8 by transpose-copy from bottom-left 8x8
    movq 8(%rsp), %rax
    cmpq %r9, %rax
    je .syrk_diag_block

    # ------------------------------------------------------------------
    # Subtile 2
    # ------------------------------------------------------------------
    leaq 512(%rdx), %rsi
    vmovups 512(%r10), %ymm0
    vmovups 544(%r10), %ymm4
    vmovups 576(%r10), %ymm1
    vmovups 608(%r10), %ymm5
    vmovups 640(%r10), %ymm2
    vmovups 672(%r10), %ymm6
    vmovups 704(%r10), %ymm3
    vmovups 736(%r10), %ymm7

    movq %r11, %rdi
    leaq 32(%rcx), %rax
    movq %rax, %r8
    addq %rbx, %r8

.syrk_kloop_s2:
    vmovups (%rdi), %ymm8
    vmovups 32(%rdi), %ymm9
    vbroadcastss (%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 4(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm1
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 8(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 12(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm3
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovups 64(%rdi), %ymm8
    vmovups 96(%rdi), %ymm9
    vbroadcastss 64(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 68(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm1
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 72(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 76(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm3
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovups 128(%rdi), %ymm8
    vmovups 160(%rdi), %ymm9
    vbroadcastss 128(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 132(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm1
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 136(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 140(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm3
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovups 192(%rdi), %ymm8
    vmovups 224(%rdi), %ymm9
    vbroadcastss 192(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 196(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm1
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 200(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 204(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm3
    vfmadd231ps %ymm9, %ymm10, %ymm7

    addq $256, %rdi
    addq $256, %rax
    cmpq %r8, %rax
    jb .syrk_kloop_s2

    vmovups %ymm0, (%rsi)
    vmovups %ymm4, 32(%rsi)
    vmovups %ymm1, 64(%rsi)
    vmovups %ymm5, 96(%rsi)
    vmovups %ymm2, 128(%rsi)
    vmovups %ymm6, 160(%rsi)
    vmovups %ymm3, 192(%rsi)
    vmovups %ymm7, 224(%rsi)

    # ------------------------------------------------------------------
    # Subtile 3
    # ------------------------------------------------------------------
    leaq 768(%rdx), %rsi
    vmovups 768(%r10), %ymm0
    vmovups 800(%r10), %ymm4
    vmovups 832(%r10), %ymm1
    vmovups 864(%r10), %ymm5
    vmovups 896(%r10), %ymm2
    vmovups 928(%r10), %ymm6
    vmovups 960(%r10), %ymm3
    vmovups 992(%r10), %ymm7

    movq %r11, %rdi
    leaq 48(%rcx), %rax
    movq %rax, %r8
    addq %rbx, %r8

.syrk_kloop_s3:
    vmovups (%rdi), %ymm8
    vmovups 32(%rdi), %ymm9
    vbroadcastss (%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 4(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm1
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 8(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 12(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm3
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovups 64(%rdi), %ymm8
    vmovups 96(%rdi), %ymm9
    vbroadcastss 64(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 68(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm1
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 72(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 76(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm3
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovups 128(%rdi), %ymm8
    vmovups 160(%rdi), %ymm9
    vbroadcastss 128(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 132(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm1
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 136(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 140(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm3
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovups 192(%rdi), %ymm8
    vmovups 224(%rdi), %ymm9
    vbroadcastss 192(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 196(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm1
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 200(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 204(%rax), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm3
    vfmadd231ps %ymm9, %ymm10, %ymm7

    addq $256, %rdi
    addq $256, %rax
    cmpq %r8, %rax
    jb .syrk_kloop_s3

    vmovups %ymm0, (%rsi)
    vmovups %ymm4, 32(%rsi)
    vmovups %ymm1, 64(%rsi)
    vmovups %ymm5, 96(%rsi)
    vmovups %ymm2, 128(%rsi)
    vmovups %ymm6, 160(%rsi)
    vmovups %ymm3, 192(%rsi)
    vmovups %ymm7, 224(%rsi)
    jmp .syrk_after_s3

.syrk_diag_block:
    # ------------------------------------------------------------------
    # Subtile 2 (diag): compute only rows 8..15 (bottom half)
    # ------------------------------------------------------------------
    vmovups 544(%r10), %ymm4
    vmovups 608(%r10), %ymm5
    vmovups 672(%r10), %ymm6
    vmovups 736(%r10), %ymm7

    movq %r11, %rdi
    leaq 32(%rcx), %rax
    movq %rax, %r8
    addq %rbx, %r8

.syrk_kloop_s2_diag:
    vmovups 32(%rdi), %ymm9
    vbroadcastss (%rax), %ymm10
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 4(%rax), %ymm10
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 8(%rax), %ymm10
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 12(%rax), %ymm10
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovups 96(%rdi), %ymm9
    vbroadcastss 64(%rax), %ymm10
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 68(%rax), %ymm10
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 72(%rax), %ymm10
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 76(%rax), %ymm10
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovups 160(%rdi), %ymm9
    vbroadcastss 128(%rax), %ymm10
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 132(%rax), %ymm10
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 136(%rax), %ymm10
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 140(%rax), %ymm10
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovups 224(%rdi), %ymm9
    vbroadcastss 192(%rax), %ymm10
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 196(%rax), %ymm10
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 200(%rax), %ymm10
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 204(%rax), %ymm10
    vfmadd231ps %ymm9, %ymm10, %ymm7

    addq $256, %rdi
    addq $256, %rax
    cmpq %r8, %rax
    jb .syrk_kloop_s2_diag

    vmovups %ymm4, 544(%rdx)
    vmovups %ymm5, 608(%rdx)
    vmovups %ymm6, 672(%rdx)
    vmovups %ymm7, 736(%rdx)

    # ------------------------------------------------------------------
    # Subtile 3 (diag): compute only rows 8..15 (bottom half)
    # ------------------------------------------------------------------
    vmovups 800(%r10), %ymm4
    vmovups 864(%r10), %ymm5
    vmovups 928(%r10), %ymm6
    vmovups 992(%r10), %ymm7

    movq %r11, %rdi
    leaq 48(%rcx), %rax
    movq %rax, %r8
    addq %rbx, %r8

.syrk_kloop_s3_diag:
    vmovups 32(%rdi), %ymm9
    vbroadcastss (%rax), %ymm10
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 4(%rax), %ymm10
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 8(%rax), %ymm10
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 12(%rax), %ymm10
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovups 96(%rdi), %ymm9
    vbroadcastss 64(%rax), %ymm10
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 68(%rax), %ymm10
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 72(%rax), %ymm10
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 76(%rax), %ymm10
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovups 160(%rdi), %ymm9
    vbroadcastss 128(%rax), %ymm10
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 132(%rax), %ymm10
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 136(%rax), %ymm10
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 140(%rax), %ymm10
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovups 224(%rdi), %ymm9
    vbroadcastss 192(%rax), %ymm10
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 196(%rax), %ymm10
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 200(%rax), %ymm10
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 204(%rax), %ymm10
    vfmadd231ps %ymm9, %ymm10, %ymm7

    addq $256, %rdi
    addq $256, %rax
    cmpq %r8, %rax
    jb .syrk_kloop_s3_diag

    vmovups %ymm4, 800(%rdx)
    vmovups %ymm5, 864(%rdx)
    vmovups %ymm6, 928(%rdx)
    vmovups %ymm7, 992(%rdx)

    # B is not assumed symmetric; mirror the computed lower triangle over
    # the whole diagonal block so upper entries use the lower B values.
    movq $1, %rax
.syrk_diag_copy_i:
    cmpq $16, %rax
    jge .syrk_after_s3
    xorq %rcx, %rcx
.syrk_diag_copy_j:
    cmpq %rax, %rcx
    jae .syrk_diag_copy_next_i
    movq %rcx, %rdi
    shlq $6, %rdi
    leaq (%rdx,%rdi), %rdi
    movl (%rdi,%rax,4), %r11d
    movq %rax, %rsi
    shlq $6, %rsi
    leaq (%rdx,%rsi), %rsi
    movl %r11d, (%rsi,%rcx,4)
    incq %rcx
    jmp .syrk_diag_copy_j
.syrk_diag_copy_next_i:
    incq %rax
    jmp .syrk_diag_copy_i

.syrk_after_s3:

    # ------------------------------------------------------------------
    # Transpose-copy to upper triangle if off-diagonal
    # ------------------------------------------------------------------
    movq 8(%rsp), %r10             # bj
    cmpq %r9, %r10                 # bi vs bj
    je .syrk_next_bj

    # dst_T = dst + bj*tile_stride_C + bi*1024
    movq %r10, %r8
    imulq %r15, %r8
    movq %r9, %rax
    shl $10, %rax
    addq %rax, %r8
    addq %r12, %r8                 # r8 = dst_T block

    # source is the lower-triangular block we just computed (rdx = src block)
    # Vectorized transpose-copy in 4x4 tiles:
    # dstT(r,c) = src(c,r), with dstT in r8 and src in rdx.
    xorq %rax, %rax                      # r = 0,4,8,12

.syrk_transpose_r4:
    cmpq $16, %rax
    jge .syrk_next_bj

    # r11 = src row-base (in transposed view), rsi = dst row-offset base
    movq %rax, %r11
    shl $6, %r11
    addq %rdx, %r11                      # src + r*64
    movq %rax, %rsi
    shl $2, %rsi
    addq %r8, %rsi                       # dst + r*4

    xorq %rcx, %rcx                      # c = 0,4,8,12

.syrk_transpose_c4:
    cmpq $16, %rcx
    jge .syrk_transpose_next_r

    # Load 4x4 tile from src (rows r..r+3, cols c..c+3 in transposed view)
    movq %rcx, %r10
    shl $2, %r10
    vmovups (%r11, %r10), %xmm0
    vmovups 64(%r11, %r10), %xmm1
    vmovups 128(%r11, %r10), %xmm2
    vmovups 192(%r11, %r10), %xmm3

    # 4x4 transpose in registers
    vmovups %xmm0, %xmm4
    vunpcklps %xmm1, %xmm0, %xmm0
    vunpckhps %xmm1, %xmm4, %xmm4
    vmovups %xmm2, %xmm5
    vunpcklps %xmm3, %xmm2, %xmm2
    vunpckhps %xmm3, %xmm5, %xmm5
    vmovups %xmm0, %xmm6
    vshufps $0x44, %xmm2, %xmm6, %xmm6
    vshufps $0xEE, %xmm2, %xmm0, %xmm0
    vmovups %xmm4, %xmm7
    vshufps $0x44, %xmm5, %xmm7, %xmm7
    vshufps $0xEE, %xmm5, %xmm4, %xmm4

    # Store as 4 destination columns (col-major), rows r..r+3
    movq %rcx, %r10
    shl $6, %r10
    addq %rsi, %r10                      # dst + c*64 + r*4
    vmovups %xmm6, (%r10)
    vmovups %xmm0, 64(%r10)
    vmovups %xmm7, 128(%r10)
    vmovups %xmm4, 192(%r10)

    addq $4, %rcx
    jmp .syrk_transpose_c4

.syrk_transpose_next_r:
    addq $4, %rax
    jmp .syrk_transpose_r4

.syrk_next_bj:
    incq 8(%rsp)
    jmp .syrk_loop_bj

.syrk_next_bi:
    incq (%rsp)
    jmp .syrk_loop_bi

.syrk_done:
    addq $16, %rsp
    popq %rbp
    popq %rbx
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    vzeroupper
    ret

.s_syrk_public_ret:
    ret

    .size s_syrk_nt_16x4_th16, .-s_syrk_nt_16x4_th16


# ============================================================================
# fp64 TH=8 SYRK/SYNRK kernels
# ============================================================================

    .global d_synrk_nt_8x4_th8
    .global d_syrk_nt_8x4_th8
    .type d_syrk_subtile_add_8x4_th8, @function
    .type d_syrk_subtile_sub_8x4_th8, @function
    .type d_syrk_subtile_add_hi_8x4_th8, @function
    .type d_syrk_subtile_sub_hi_8x4_th8, @function
    .type d_syrk_transpose_copy_8x8, @function
    .type d_syrk_nt_8x4_th8, @function
    .type d_synrk_nt_8x4_th8, @function

    .macro D_SYRK_SUBTILE_ADD_STEP off
    vmovupd \off(%rdx), %ymm8
    vmovupd \off+32(%rdx), %ymm9

    vbroadcastsd \off(%rcx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm0
    vfmadd231pd %ymm9, %ymm10, %ymm1

    vbroadcastsd \off+8(%rcx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm2
    vfmadd231pd %ymm9, %ymm10, %ymm3

    vbroadcastsd \off+16(%rcx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm4
    vfmadd231pd %ymm9, %ymm10, %ymm5

    vbroadcastsd \off+24(%rcx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm6
    vfmadd231pd %ymm9, %ymm10, %ymm7
    .endm

    .macro D_SYRK_SUBTILE_SUB_STEP off
    vmovupd \off(%rdx), %ymm8
    vmovupd \off+32(%rdx), %ymm9

    vbroadcastsd \off(%rcx), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm0
    vfnmadd231pd %ymm9, %ymm10, %ymm1

    vbroadcastsd \off+8(%rcx), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm2
    vfnmadd231pd %ymm9, %ymm10, %ymm3

    vbroadcastsd \off+16(%rcx), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm4
    vfnmadd231pd %ymm9, %ymm10, %ymm5

    vbroadcastsd \off+24(%rcx), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm6
    vfnmadd231pd %ymm9, %ymm10, %ymm7
    .endm

    .macro D_SYRK_SUBTILE_ADD_HI_STEP off
    vmovupd \off+32(%rdx), %ymm8

    vbroadcastsd \off(%rcx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm0

    vbroadcastsd \off+8(%rcx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm1

    vbroadcastsd \off+16(%rcx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm2

    vbroadcastsd \off+24(%rcx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm3
    .endm

    .macro D_SYRK_SUBTILE_SUB_HI_STEP off
    vmovupd \off+32(%rdx), %ymm8

    vbroadcastsd \off(%rcx), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm0

    vbroadcastsd \off+8(%rcx), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm1

    vbroadcastsd \off+16(%rcx), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm2

    vbroadcastsd \off+24(%rcx), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm3
    .endm

    .macro D_SYRK_TRANSPOSE4 src_off, dst_off
    vmovupd \src_off(%rdi), %ymm0
    vmovupd \src_off+64(%rdi), %ymm1
    vmovupd \src_off+128(%rdi), %ymm2
    vmovupd \src_off+192(%rdi), %ymm3

    vunpcklpd %ymm1, %ymm0, %ymm4
    vunpckhpd %ymm1, %ymm0, %ymm5
    vunpcklpd %ymm3, %ymm2, %ymm6
    vunpckhpd %ymm3, %ymm2, %ymm7

    vperm2f128 $0x20, %ymm6, %ymm4, %ymm0
    vperm2f128 $0x20, %ymm7, %ymm5, %ymm1
    vperm2f128 $0x31, %ymm6, %ymm4, %ymm2
    vperm2f128 $0x31, %ymm7, %ymm5, %ymm3

    vmovupd %ymm0, \dst_off(%rsi)
    vmovupd %ymm1, \dst_off+64(%rsi)
    vmovupd %ymm2, \dst_off+128(%rsi)
    vmovupd %ymm3, \dst_off+192(%rsi)
    .endm

# ---------------------------------------------------------------------------
# d_syrk_subtile_add_8x4_th8
#
# Computes one 8x4 subtile:
#   dst_sub = B_sub + Ai * Aj_sub'
#
# Entry:
#   rdi = dst subtile pointer
#   rsi = B subtile pointer
#   rdx = Ai pointer
#   rcx = Aj pointer, already offset to columns 0..3 or 4..7
#   r8  = k
# ---------------------------------------------------------------------------
    .p2align 5
d_syrk_subtile_add_8x4_th8:
    vmovupd (%rsi), %ymm0
    vmovupd 32(%rsi), %ymm1
    vmovupd 64(%rsi), %ymm2
    vmovupd 96(%rsi), %ymm3
    vmovupd 128(%rsi), %ymm4
    vmovupd 160(%rsi), %ymm5
    vmovupd 192(%rsi), %ymm6
    vmovupd 224(%rsi), %ymm7

    cmpq $8, %r8
    jb .d_syrk_sub_add_loop4_check

.d_syrk_sub_add_kloop8:
    D_SYRK_SUBTILE_ADD_STEP 0
    D_SYRK_SUBTILE_ADD_STEP 64
    D_SYRK_SUBTILE_ADD_STEP 128
    D_SYRK_SUBTILE_ADD_STEP 192
    D_SYRK_SUBTILE_ADD_STEP 256
    D_SYRK_SUBTILE_ADD_STEP 320
    D_SYRK_SUBTILE_ADD_STEP 384
    D_SYRK_SUBTILE_ADD_STEP 448

    addq $512, %rdx
    addq $512, %rcx
    subq $8, %r8
    cmpq $8, %r8
    jae .d_syrk_sub_add_kloop8

.d_syrk_sub_add_loop4_check:
    cmpq $4, %r8
    jb .d_syrk_sub_add_tail

.d_syrk_sub_add_kloop4:
    D_SYRK_SUBTILE_ADD_STEP 0
    D_SYRK_SUBTILE_ADD_STEP 64
    D_SYRK_SUBTILE_ADD_STEP 128
    D_SYRK_SUBTILE_ADD_STEP 192

    addq $256, %rdx
    addq $256, %rcx
    subq $4, %r8
    cmpq $4, %r8
    jae .d_syrk_sub_add_kloop4

.d_syrk_sub_add_tail:
    testq %r8, %r8
    je .d_syrk_sub_add_store

.d_syrk_sub_add_tail_loop:
    D_SYRK_SUBTILE_ADD_STEP 0
    addq $64, %rdx
    addq $64, %rcx
    decq %r8
    jne .d_syrk_sub_add_tail_loop

.d_syrk_sub_add_store:
    vmovupd %ymm0, (%rdi)
    vmovupd %ymm1, 32(%rdi)
    vmovupd %ymm2, 64(%rdi)
    vmovupd %ymm3, 96(%rdi)
    vmovupd %ymm4, 128(%rdi)
    vmovupd %ymm5, 160(%rdi)
    vmovupd %ymm6, 192(%rdi)
    vmovupd %ymm7, 224(%rdi)
    ret

    .size d_syrk_subtile_add_8x4_th8, .-d_syrk_subtile_add_8x4_th8

# ---------------------------------------------------------------------------
# d_syrk_subtile_sub_8x4_th8
#
# Computes one 8x4 subtile:
#   dst_sub = B_sub - Ai * Aj_sub'
# Entry is the same as d_syrk_subtile_add_8x4_th8.
# ---------------------------------------------------------------------------
    .p2align 5
d_syrk_subtile_sub_8x4_th8:
    vmovupd (%rsi), %ymm0
    vmovupd 32(%rsi), %ymm1
    vmovupd 64(%rsi), %ymm2
    vmovupd 96(%rsi), %ymm3
    vmovupd 128(%rsi), %ymm4
    vmovupd 160(%rsi), %ymm5
    vmovupd 192(%rsi), %ymm6
    vmovupd 224(%rsi), %ymm7

    cmpq $8, %r8
    jb .d_syrk_sub_sub_loop4_check

.d_syrk_sub_sub_kloop8:
    D_SYRK_SUBTILE_SUB_STEP 0
    D_SYRK_SUBTILE_SUB_STEP 64
    D_SYRK_SUBTILE_SUB_STEP 128
    D_SYRK_SUBTILE_SUB_STEP 192
    D_SYRK_SUBTILE_SUB_STEP 256
    D_SYRK_SUBTILE_SUB_STEP 320
    D_SYRK_SUBTILE_SUB_STEP 384
    D_SYRK_SUBTILE_SUB_STEP 448

    addq $512, %rdx
    addq $512, %rcx
    subq $8, %r8
    cmpq $8, %r8
    jae .d_syrk_sub_sub_kloop8

.d_syrk_sub_sub_loop4_check:
    cmpq $4, %r8
    jb .d_syrk_sub_sub_tail

.d_syrk_sub_sub_kloop4:
    D_SYRK_SUBTILE_SUB_STEP 0
    D_SYRK_SUBTILE_SUB_STEP 64
    D_SYRK_SUBTILE_SUB_STEP 128
    D_SYRK_SUBTILE_SUB_STEP 192

    addq $256, %rdx
    addq $256, %rcx
    subq $4, %r8
    cmpq $4, %r8
    jae .d_syrk_sub_sub_kloop4

.d_syrk_sub_sub_tail:
    testq %r8, %r8
    je .d_syrk_sub_sub_store

.d_syrk_sub_sub_tail_loop:
    D_SYRK_SUBTILE_SUB_STEP 0
    addq $64, %rdx
    addq $64, %rcx
    decq %r8
    jne .d_syrk_sub_sub_tail_loop

.d_syrk_sub_sub_store:
    vmovupd %ymm0, (%rdi)
    vmovupd %ymm1, 32(%rdi)
    vmovupd %ymm2, 64(%rdi)
    vmovupd %ymm3, 96(%rdi)
    vmovupd %ymm4, 128(%rdi)
    vmovupd %ymm5, 160(%rdi)
    vmovupd %ymm6, 192(%rdi)
    vmovupd %ymm7, 224(%rdi)
    ret

    .size d_syrk_subtile_sub_8x4_th8, .-d_syrk_subtile_sub_8x4_th8

# ---------------------------------------------------------------------------
# Diagonal-block high-half helpers for subtile 1.
#
# They compute only rows 4..7 for columns 4..7. The caller then mirrors the
# lower triangle into the skipped upper-right quadrant.
# ---------------------------------------------------------------------------
    .p2align 5
d_syrk_subtile_add_hi_8x4_th8:
    vmovupd 32(%rsi), %ymm0
    vmovupd 96(%rsi), %ymm1
    vmovupd 160(%rsi), %ymm2
    vmovupd 224(%rsi), %ymm3

    cmpq $8, %r8
    jb .d_syrk_sub_add_hi_loop4_check

.d_syrk_sub_add_hi_kloop8:
    D_SYRK_SUBTILE_ADD_HI_STEP 0
    D_SYRK_SUBTILE_ADD_HI_STEP 64
    D_SYRK_SUBTILE_ADD_HI_STEP 128
    D_SYRK_SUBTILE_ADD_HI_STEP 192
    D_SYRK_SUBTILE_ADD_HI_STEP 256
    D_SYRK_SUBTILE_ADD_HI_STEP 320
    D_SYRK_SUBTILE_ADD_HI_STEP 384
    D_SYRK_SUBTILE_ADD_HI_STEP 448

    addq $512, %rdx
    addq $512, %rcx
    subq $8, %r8
    cmpq $8, %r8
    jae .d_syrk_sub_add_hi_kloop8

.d_syrk_sub_add_hi_loop4_check:
    cmpq $4, %r8
    jb .d_syrk_sub_add_hi_tail

.d_syrk_sub_add_hi_kloop4:
    D_SYRK_SUBTILE_ADD_HI_STEP 0
    D_SYRK_SUBTILE_ADD_HI_STEP 64
    D_SYRK_SUBTILE_ADD_HI_STEP 128
    D_SYRK_SUBTILE_ADD_HI_STEP 192

    addq $256, %rdx
    addq $256, %rcx
    subq $4, %r8
    cmpq $4, %r8
    jae .d_syrk_sub_add_hi_kloop4

.d_syrk_sub_add_hi_tail:
    testq %r8, %r8
    je .d_syrk_sub_add_hi_store

.d_syrk_sub_add_hi_tail_loop:
    D_SYRK_SUBTILE_ADD_HI_STEP 0
    addq $64, %rdx
    addq $64, %rcx
    decq %r8
    jne .d_syrk_sub_add_hi_tail_loop

.d_syrk_sub_add_hi_store:
    vmovupd %ymm0, 32(%rdi)
    vmovupd %ymm1, 96(%rdi)
    vmovupd %ymm2, 160(%rdi)
    vmovupd %ymm3, 224(%rdi)
    ret

    .size d_syrk_subtile_add_hi_8x4_th8, .-d_syrk_subtile_add_hi_8x4_th8

    .p2align 5
d_syrk_subtile_sub_hi_8x4_th8:
    vmovupd 32(%rsi), %ymm0
    vmovupd 96(%rsi), %ymm1
    vmovupd 160(%rsi), %ymm2
    vmovupd 224(%rsi), %ymm3

    cmpq $8, %r8
    jb .d_syrk_sub_sub_hi_loop4_check

.d_syrk_sub_sub_hi_kloop8:
    D_SYRK_SUBTILE_SUB_HI_STEP 0
    D_SYRK_SUBTILE_SUB_HI_STEP 64
    D_SYRK_SUBTILE_SUB_HI_STEP 128
    D_SYRK_SUBTILE_SUB_HI_STEP 192
    D_SYRK_SUBTILE_SUB_HI_STEP 256
    D_SYRK_SUBTILE_SUB_HI_STEP 320
    D_SYRK_SUBTILE_SUB_HI_STEP 384
    D_SYRK_SUBTILE_SUB_HI_STEP 448

    addq $512, %rdx
    addq $512, %rcx
    subq $8, %r8
    cmpq $8, %r8
    jae .d_syrk_sub_sub_hi_kloop8

.d_syrk_sub_sub_hi_loop4_check:
    cmpq $4, %r8
    jb .d_syrk_sub_sub_hi_tail

.d_syrk_sub_sub_hi_kloop4:
    D_SYRK_SUBTILE_SUB_HI_STEP 0
    D_SYRK_SUBTILE_SUB_HI_STEP 64
    D_SYRK_SUBTILE_SUB_HI_STEP 128
    D_SYRK_SUBTILE_SUB_HI_STEP 192

    addq $256, %rdx
    addq $256, %rcx
    subq $4, %r8
    cmpq $4, %r8
    jae .d_syrk_sub_sub_hi_kloop4

.d_syrk_sub_sub_hi_tail:
    testq %r8, %r8
    je .d_syrk_sub_sub_hi_store

.d_syrk_sub_sub_hi_tail_loop:
    D_SYRK_SUBTILE_SUB_HI_STEP 0
    addq $64, %rdx
    addq $64, %rcx
    decq %r8
    jne .d_syrk_sub_sub_hi_tail_loop

.d_syrk_sub_sub_hi_store:
    vmovupd %ymm0, 32(%rdi)
    vmovupd %ymm1, 96(%rdi)
    vmovupd %ymm2, 160(%rdi)
    vmovupd %ymm3, 224(%rdi)
    ret

    .size d_syrk_subtile_sub_hi_8x4_th8, .-d_syrk_subtile_sub_hi_8x4_th8

# ---------------------------------------------------------------------------
# d_syrk_transpose_copy_8x8
#
# Entry:
#   rdi = source 8x8 block
#   rsi = destination 8x8 block
# Computes destination = transpose(source).
# ---------------------------------------------------------------------------
    .p2align 5
d_syrk_transpose_copy_8x8:
    D_SYRK_TRANSPOSE4 0, 0
    D_SYRK_TRANSPOSE4 256, 32
    D_SYRK_TRANSPOSE4 32, 256
    D_SYRK_TRANSPOSE4 288, 288
    ret

    .size d_syrk_transpose_copy_8x8, .-d_syrk_transpose_copy_8x8

# ---------------------------------------------------------------------------
# void d_syrk_nt_8x4_th8(f64* dst, f64* B, f64* A, u64 n, u64 k)
#
# Computes dst = B + A*A' for TH=8 tiled fp64 matrices.
# ---------------------------------------------------------------------------
    .p2align 5
d_syrk_nt_8x4_th8:
    testq %rcx, %rcx
    je .d_syrk_public_ret
    testq $7, %rcx
    jne .d_syrk_generic

    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    pushq %rbx
    pushq %rbp

    # [rsp+0]  = bi
    # [rsp+8]  = bj
    # [rsp+16] = k
    subq $24, %rsp

    movq %rdi, %r12               # dst_base
    movq %rsi, %r13               # B_base
    movq %rdx, %r14               # A_base

    movq %rcx, %r15
    shlq $6, %r15                 # tile_stride_C = n * 64

    movq %r8, %rbx
    movq %r8, 16(%rsp)            # k count
    shlq $6, %rbx                 # k_bytes = k * 64

    movq %rcx, %rbp
    shrq $3, %rbp                 # n_bar = n / 8

    movq $0, (%rsp)               # bi = 0

.d_syrk_bi_loop:
    movq (%rsp), %r9              # bi
    cmpq %rbp, %r9
    jge .d_syrk_done

    movq $0, 8(%rsp)              # bj = 0

.d_syrk_bj_loop:
    movq 8(%rsp), %r10            # bj
    cmpq %r9, %r10
    jg .d_syrk_next_bi            # lower triangle only

    # r11 = Ai_base
    movq %r9, %r11
    imulq %rbx, %r11
    addq %r14, %r11

    # rax = Aj_base
    movq %r10, %rax
    imulq %rbx, %rax
    addq %r14, %rax

    # rcx = block offset = bi*tile_stride_C + bj*512
    movq %r9, %rcx
    imulq %r15, %rcx
    movq %r10, %rdx
    shlq $9, %rdx
    addq %rdx, %rcx

    leaq (%r12, %rcx), %rdi       # dst block
    leaq (%r13, %rcx), %rsi       # B block

    # Subtile 0: columns 0..3
    movq %r11, %rdx
    movq %rax, %rcx
    movq 16(%rsp), %r8
    call d_syrk_subtile_add_8x4_th8

    cmpq %r10, %r9
    je .d_syrk_diag_subtile1

    # Subtile 1: columns 4..7
    addq $256, %rdi
    addq $256, %rsi
    movq %r11, %rdx
    leaq 32(%rax), %rcx
    movq 16(%rsp), %r8
    call d_syrk_subtile_add_8x4_th8
    subq $256, %rdi               # restore dst block base
    jmp .d_syrk_offdiag_transpose

.d_syrk_diag_subtile1:
    addq $256, %rdi
    addq $256, %rsi
    movq %r11, %rdx
    leaq 32(%rax), %rcx
    movq 16(%rsp), %r8
    call d_syrk_subtile_add_hi_8x4_th8
    subq $256, %rdi               # restore dst block base

    # Diagonal block: mirror strict lower into strict upper in-place.
    movq $1, %rax                 # i = 1
.d_syrk_diag_i:
    cmpq $8, %rax
    jge .d_syrk_next_bj

    movq %rax, %rdx
    shlq $6, %rdx
    addq %rdi, %rdx               # destination column i base
    xorq %rcx, %rcx               # j = 0

.d_syrk_diag_j:
    cmpq %rax, %rcx
    jge .d_syrk_diag_i_next

    movq %rcx, %r8
    shlq $6, %r8
    addq %rdi, %r8                # source column j base
    vmovsd (%r8, %rax, 8), %xmm0
    vmovsd %xmm0, (%rdx, %rcx, 8)

    incq %rcx
    jmp .d_syrk_diag_j

.d_syrk_diag_i_next:
    incq %rax
    jmp .d_syrk_diag_i

.d_syrk_offdiag_transpose:
    # Mirror block dst(bj,bi) = transpose(dst(bi,bj)).
    movq %r10, %r8
    imulq %r15, %r8
    movq %r9, %rdx
    shlq $9, %rdx
    addq %rdx, %r8
    addq %r12, %r8                # transposed destination block

    movq %r8, %rsi
    call d_syrk_transpose_copy_8x8

.d_syrk_next_bj:
    incq 8(%rsp)
    jmp .d_syrk_bj_loop

.d_syrk_next_bi:
    incq (%rsp)
    jmp .d_syrk_bi_loop

.d_syrk_done:
    addq $24, %rsp
    popq %rbp
    popq %rbx
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    vzeroupper
    ret

.d_syrk_public_ret:
    ret

    .size d_syrk_nt_8x4_th8, .-d_syrk_nt_8x4_th8

# ---------------------------------------------------------------------------
# void d_synrk_nt_8x4_th8(f64* dst, f64* B, f64* A, u64 n, u64 k)
#
# Computes dst = B - A*A' for TH=8 tiled fp64 matrices.
# ---------------------------------------------------------------------------
    .p2align 5
d_synrk_nt_8x4_th8:
    testq %rcx, %rcx
    je .d_synrk_public_ret
    testq $7, %rcx
    jne .d_synrk_generic

    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    pushq %rbx
    pushq %rbp

    # [rsp+0]  = bi
    # [rsp+8]  = bj
    # [rsp+16] = k
    subq $24, %rsp

    movq %rdi, %r12               # dst_base
    movq %rsi, %r13               # B_base
    movq %rdx, %r14               # A_base

    movq %rcx, %r15
    shlq $6, %r15                 # tile_stride_C = n * 64

    movq %r8, %rbx
    movq %r8, 16(%rsp)            # k count
    shlq $6, %rbx                 # k_bytes = k * 64

    movq %rcx, %rbp
    shrq $3, %rbp                 # n_bar = n / 8

    movq $0, (%rsp)               # bi = 0

.d_synrk_bi_loop:
    movq (%rsp), %r9              # bi
    cmpq %rbp, %r9
    jge .d_synrk_done

    movq $0, 8(%rsp)              # bj = 0

.d_synrk_bj_loop:
    movq 8(%rsp), %r10            # bj
    cmpq %r9, %r10
    jg .d_synrk_next_bi           # lower triangle only

    # r11 = Ai_base
    movq %r9, %r11
    imulq %rbx, %r11
    addq %r14, %r11

    # rax = Aj_base
    movq %r10, %rax
    imulq %rbx, %rax
    addq %r14, %rax

    # rcx = block offset = bi*tile_stride_C + bj*512
    movq %r9, %rcx
    imulq %r15, %rcx
    movq %r10, %rdx
    shlq $9, %rdx
    addq %rdx, %rcx

    leaq (%r12, %rcx), %rdi       # dst block
    leaq (%r13, %rcx), %rsi       # B block

    # Subtile 0: columns 0..3
    movq %r11, %rdx
    movq %rax, %rcx
    movq 16(%rsp), %r8
    call d_syrk_subtile_sub_8x4_th8

    cmpq %r10, %r9
    je .d_synrk_diag_subtile1

    # Subtile 1: columns 4..7
    addq $256, %rdi
    addq $256, %rsi
    movq %r11, %rdx
    leaq 32(%rax), %rcx
    movq 16(%rsp), %r8
    call d_syrk_subtile_sub_8x4_th8
    subq $256, %rdi               # restore dst block base
    jmp .d_synrk_offdiag_transpose

.d_synrk_diag_subtile1:
    addq $256, %rdi
    addq $256, %rsi
    movq %r11, %rdx
    leaq 32(%rax), %rcx
    movq 16(%rsp), %r8
    call d_syrk_subtile_sub_hi_8x4_th8
    subq $256, %rdi               # restore dst block base

    # Diagonal block: mirror strict lower into strict upper in-place.
    movq $1, %rax                 # i = 1
.d_synrk_diag_i:
    cmpq $8, %rax
    jge .d_synrk_next_bj

    movq %rax, %rdx
    shlq $6, %rdx
    addq %rdi, %rdx               # destination column i base
    xorq %rcx, %rcx               # j = 0

.d_synrk_diag_j:
    cmpq %rax, %rcx
    jge .d_synrk_diag_i_next

    movq %rcx, %r8
    shlq $6, %r8
    addq %rdi, %r8                # source column j base
    vmovsd (%r8, %rax, 8), %xmm0
    vmovsd %xmm0, (%rdx, %rcx, 8)

    incq %rcx
    jmp .d_synrk_diag_j

.d_synrk_diag_i_next:
    incq %rax
    jmp .d_synrk_diag_i

.d_synrk_offdiag_transpose:
    # Mirror block dst(bj,bi) = transpose(dst(bi,bj)).
    movq %r10, %r8
    imulq %r15, %r8
    movq %r9, %rdx
    shlq $9, %rdx
    addq %rdx, %r8
    addq %r12, %r8                # transposed destination block

    movq %r8, %rsi
    call d_syrk_transpose_copy_8x8

.d_synrk_next_bj:
    incq 8(%rsp)
    jmp .d_synrk_bj_loop

.d_synrk_next_bi:
    incq (%rsp)
    jmp .d_synrk_bi_loop

.d_synrk_done:
    addq $24, %rsp
    popq %rbp
    popq %rbx
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    vzeroupper
    ret

.d_synrk_public_ret:
    ret

    .size d_synrk_nt_8x4_th8, .-d_synrk_nt_8x4_th8

################################################################################
# Generic edge helpers for arbitrary n and k.
# These paths are only used when the original full-tile assumptions do not hold.
################################################################################

    .macro S_RUN_K4 loop4, tail, tail_loop, store, step_macro
    cmpq $4, %r8
    jb \tail
\loop4:
    \step_macro 0
    \step_macro 64
    \step_macro 128
    \step_macro 192
    addq $256, %rdx
    addq $256, %rcx
    subq $4, %r8
    cmpq $4, %r8
    jae \loop4
\tail:
    testq %r8, %r8
    je \store
\tail_loop:
    \step_macro 0
    addq $64, %rdx
    addq $64, %rcx
    decq %r8
    jne \tail_loop
    .endm

    .macro S_EDGE4_FULL_ADD_STEP off
    vmovups \off(%rdx), %ymm8
    vmovups \off+32(%rdx), %ymm9
    vbroadcastss \off(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss \off+4(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm1
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss \off+8(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss \off+12(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm3
    vfmadd231ps %ymm9, %ymm10, %ymm7
    .endm

    .macro S_EDGE4_FULL_SUB_STEP off
    vmovups \off(%rdx), %ymm8
    vmovups \off+32(%rdx), %ymm9
    vbroadcastss \off(%rcx), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss \off+4(%rcx), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss \off+8(%rcx), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss \off+12(%rcx), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    .endm

    .macro S_EDGE1_FULL_ADD_STEP off
    vmovups \off(%rdx), %ymm8
    vmovups \off+32(%rdx), %ymm9
    vbroadcastss \off(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm1
    .endm

    .macro S_EDGE1_FULL_SUB_STEP off
    vmovups \off(%rdx), %ymm8
    vmovups \off+32(%rdx), %ymm9
    vbroadcastss \off(%rcx), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm1
    .endm

    .macro S_EDGE4_R4_ADD_STEP off
    vmovups \off(%rdx), %xmm8
    vbroadcastss \off(%rcx), %xmm10
    vfmadd231ps %xmm8, %xmm10, %xmm0
    vbroadcastss \off+4(%rcx), %xmm10
    vfmadd231ps %xmm8, %xmm10, %xmm1
    vbroadcastss \off+8(%rcx), %xmm10
    vfmadd231ps %xmm8, %xmm10, %xmm2
    vbroadcastss \off+12(%rcx), %xmm10
    vfmadd231ps %xmm8, %xmm10, %xmm3
    .endm

    .macro S_EDGE4_R4_SUB_STEP off
    vmovups \off(%rdx), %xmm8
    vbroadcastss \off(%rcx), %xmm10
    vfnmadd231ps %xmm8, %xmm10, %xmm0
    vbroadcastss \off+4(%rcx), %xmm10
    vfnmadd231ps %xmm8, %xmm10, %xmm1
    vbroadcastss \off+8(%rcx), %xmm10
    vfnmadd231ps %xmm8, %xmm10, %xmm2
    vbroadcastss \off+12(%rcx), %xmm10
    vfnmadd231ps %xmm8, %xmm10, %xmm3
    .endm

    .macro S_EDGE1_R4_ADD_STEP off
    vmovups \off(%rdx), %xmm8
    vbroadcastss \off(%rcx), %xmm10
    vfmadd231ps %xmm8, %xmm10, %xmm0
    .endm

    .macro S_EDGE1_R4_SUB_STEP off
    vmovups \off(%rdx), %xmm8
    vbroadcastss \off(%rcx), %xmm10
    vfnmadd231ps %xmm8, %xmm10, %xmm0
    .endm

    .macro S_EDGE4_R8_ADD_STEP off
    vmovups \off(%rdx), %ymm8
    vbroadcastss \off(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vbroadcastss \off+4(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm1
    vbroadcastss \off+8(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vbroadcastss \off+12(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm3
    .endm

    .macro S_EDGE4_R8_SUB_STEP off
    vmovups \off(%rdx), %ymm8
    vbroadcastss \off(%rcx), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vbroadcastss \off+4(%rcx), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vbroadcastss \off+8(%rcx), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vbroadcastss \off+12(%rcx), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    .endm

    .macro S_EDGE1_R8_ADD_STEP off
    vmovups \off(%rdx), %ymm8
    vbroadcastss \off(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    .endm

    .macro S_EDGE1_R8_SUB_STEP off
    vmovups \off(%rdx), %ymm8
    vbroadcastss \off(%rcx), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    .endm

    .macro S_EDGE4_R12_ADD_STEP off
    vmovups \off(%rdx), %ymm8
    vmovups \off+32(%rdx), %xmm9
    vbroadcastss \off(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %xmm9, %xmm10, %xmm1
    vbroadcastss \off+4(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %xmm9, %xmm10, %xmm3
    vbroadcastss \off+8(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm4
    vfmadd231ps %xmm9, %xmm10, %xmm5
    vbroadcastss \off+12(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm6
    vfmadd231ps %xmm9, %xmm10, %xmm7
    .endm

    .macro S_EDGE4_R12_SUB_STEP off
    vmovups \off(%rdx), %ymm8
    vmovups \off+32(%rdx), %xmm9
    vbroadcastss \off(%rcx), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %xmm9, %xmm10, %xmm1
    vbroadcastss \off+4(%rcx), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %xmm9, %xmm10, %xmm3
    vbroadcastss \off+8(%rcx), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm4
    vfnmadd231ps %xmm9, %xmm10, %xmm5
    vbroadcastss \off+12(%rcx), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm6
    vfnmadd231ps %xmm9, %xmm10, %xmm7
    .endm

    .macro S_EDGE1_R12_ADD_STEP off
    vmovups \off(%rdx), %ymm8
    vmovups \off+32(%rdx), %xmm9
    vbroadcastss \off(%rcx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %xmm9, %xmm10, %xmm1
    .endm

    .macro S_EDGE1_R12_SUB_STEP off
    vmovups \off(%rdx), %ymm8
    vmovups \off+32(%rdx), %xmm9
    vbroadcastss \off(%rcx), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %xmm9, %xmm10, %xmm1
    .endm

# rdi=dst_sub, rsi=B_sub, rdx=Ai, rcx=Aj_col, r8=k
    .p2align 5
.s_edge4_add:
    vmovups (%rsi), %ymm0
    vmovups 32(%rsi), %ymm4
    vmovups 64(%rsi), %ymm1
    vmovups 96(%rsi), %ymm5
    vmovups 128(%rsi), %ymm2
    vmovups 160(%rsi), %ymm6
    vmovups 192(%rsi), %ymm3
    vmovups 224(%rsi), %ymm7
    S_RUN_K4 .s_edge4_add_k4, .s_edge4_add_tail, .s_edge4_add_tail_k, .s_edge4_add_store, S_EDGE4_FULL_ADD_STEP
.s_edge4_add_store:
    vmovups %ymm0, (%rdi)
    vmovups %ymm4, 32(%rdi)
    vmovups %ymm1, 64(%rdi)
    vmovups %ymm5, 96(%rdi)
    vmovups %ymm2, 128(%rdi)
    vmovups %ymm6, 160(%rdi)
    vmovups %ymm3, 192(%rdi)
    vmovups %ymm7, 224(%rdi)
    ret

    .p2align 5
.s_edge4_sub:
    vmovups (%rsi), %ymm0
    vmovups 32(%rsi), %ymm4
    vmovups 64(%rsi), %ymm1
    vmovups 96(%rsi), %ymm5
    vmovups 128(%rsi), %ymm2
    vmovups 160(%rsi), %ymm6
    vmovups 192(%rsi), %ymm3
    vmovups 224(%rsi), %ymm7
    S_RUN_K4 .s_edge4_sub_k4, .s_edge4_sub_tail, .s_edge4_sub_tail_k, .s_edge4_sub_store, S_EDGE4_FULL_SUB_STEP
.s_edge4_sub_store:
    vmovups %ymm0, (%rdi)
    vmovups %ymm4, 32(%rdi)
    vmovups %ymm1, 64(%rdi)
    vmovups %ymm5, 96(%rdi)
    vmovups %ymm2, 128(%rdi)
    vmovups %ymm6, 160(%rdi)
    vmovups %ymm3, 192(%rdi)
    vmovups %ymm7, 224(%rdi)
    ret

    .p2align 5
.s_edge1_add:
    vmovups (%rsi), %ymm0
    vmovups 32(%rsi), %ymm1
    S_RUN_K4 .s_edge1_add_k4, .s_edge1_add_tail, .s_edge1_add_tail_k, .s_edge1_add_store, S_EDGE1_FULL_ADD_STEP
.s_edge1_add_store:
    vmovups %ymm0, (%rdi)
    vmovups %ymm1, 32(%rdi)
    ret

    .p2align 5
.s_edge1_sub:
    vmovups (%rsi), %ymm0
    vmovups 32(%rsi), %ymm1
    S_RUN_K4 .s_edge1_sub_k4, .s_edge1_sub_tail, .s_edge1_sub_tail_k, .s_edge1_sub_store, S_EDGE1_FULL_SUB_STEP
.s_edge1_sub_store:
    vmovups %ymm0, (%rdi)
    vmovups %ymm1, 32(%rdi)
    ret

    .p2align 5
.s_edge4_r4_add:
    vmovups (%rsi), %xmm0
    vmovups 64(%rsi), %xmm1
    vmovups 128(%rsi), %xmm2
    vmovups 192(%rsi), %xmm3
    S_RUN_K4 .s_edge4_r4_add_k4, .s_edge4_r4_add_tail, .s_edge4_r4_add_tail_k, .s_edge4_r4_add_store, S_EDGE4_R4_ADD_STEP
.s_edge4_r4_add_store:
    vmovups %xmm0, (%rdi)
    vmovups %xmm1, 64(%rdi)
    vmovups %xmm2, 128(%rdi)
    vmovups %xmm3, 192(%rdi)
    ret

    .p2align 5
.s_edge4_r4_sub:
    vmovups (%rsi), %xmm0
    vmovups 64(%rsi), %xmm1
    vmovups 128(%rsi), %xmm2
    vmovups 192(%rsi), %xmm3
    S_RUN_K4 .s_edge4_r4_sub_k4, .s_edge4_r4_sub_tail, .s_edge4_r4_sub_tail_k, .s_edge4_r4_sub_store, S_EDGE4_R4_SUB_STEP
.s_edge4_r4_sub_store:
    vmovups %xmm0, (%rdi)
    vmovups %xmm1, 64(%rdi)
    vmovups %xmm2, 128(%rdi)
    vmovups %xmm3, 192(%rdi)
    ret

    .p2align 5
.s_edge1_r4_add:
    vmovups (%rsi), %xmm0
    S_RUN_K4 .s_edge1_r4_add_k4, .s_edge1_r4_add_tail, .s_edge1_r4_add_tail_k, .s_edge1_r4_add_store, S_EDGE1_R4_ADD_STEP
.s_edge1_r4_add_store:
    vmovups %xmm0, (%rdi)
    ret

    .p2align 5
.s_edge1_r4_sub:
    vmovups (%rsi), %xmm0
    S_RUN_K4 .s_edge1_r4_sub_k4, .s_edge1_r4_sub_tail, .s_edge1_r4_sub_tail_k, .s_edge1_r4_sub_store, S_EDGE1_R4_SUB_STEP
.s_edge1_r4_sub_store:
    vmovups %xmm0, (%rdi)
    ret

    .p2align 5
.s_edge4_r8_add:
    vmovups (%rsi), %ymm0
    vmovups 64(%rsi), %ymm1
    vmovups 128(%rsi), %ymm2
    vmovups 192(%rsi), %ymm3
    S_RUN_K4 .s_edge4_r8_add_k4, .s_edge4_r8_add_tail, .s_edge4_r8_add_tail_k, .s_edge4_r8_add_store, S_EDGE4_R8_ADD_STEP
.s_edge4_r8_add_store:
    vmovups %ymm0, (%rdi)
    vmovups %ymm1, 64(%rdi)
    vmovups %ymm2, 128(%rdi)
    vmovups %ymm3, 192(%rdi)
    ret

    .p2align 5
.s_edge4_r8_sub:
    vmovups (%rsi), %ymm0
    vmovups 64(%rsi), %ymm1
    vmovups 128(%rsi), %ymm2
    vmovups 192(%rsi), %ymm3
    S_RUN_K4 .s_edge4_r8_sub_k4, .s_edge4_r8_sub_tail, .s_edge4_r8_sub_tail_k, .s_edge4_r8_sub_store, S_EDGE4_R8_SUB_STEP
.s_edge4_r8_sub_store:
    vmovups %ymm0, (%rdi)
    vmovups %ymm1, 64(%rdi)
    vmovups %ymm2, 128(%rdi)
    vmovups %ymm3, 192(%rdi)
    ret

    .p2align 5
.s_edge1_r8_add:
    vmovups (%rsi), %ymm0
    S_RUN_K4 .s_edge1_r8_add_k4, .s_edge1_r8_add_tail, .s_edge1_r8_add_tail_k, .s_edge1_r8_add_store, S_EDGE1_R8_ADD_STEP
.s_edge1_r8_add_store:
    vmovups %ymm0, (%rdi)
    ret

    .p2align 5
.s_edge1_r8_sub:
    vmovups (%rsi), %ymm0
    S_RUN_K4 .s_edge1_r8_sub_k4, .s_edge1_r8_sub_tail, .s_edge1_r8_sub_tail_k, .s_edge1_r8_sub_store, S_EDGE1_R8_SUB_STEP
.s_edge1_r8_sub_store:
    vmovups %ymm0, (%rdi)
    ret

    .p2align 5
.s_edge4_r12_add:
    vmovups (%rsi), %ymm0
    vmovups 32(%rsi), %xmm1
    vmovups 64(%rsi), %ymm2
    vmovups 96(%rsi), %xmm3
    vmovups 128(%rsi), %ymm4
    vmovups 160(%rsi), %xmm5
    vmovups 192(%rsi), %ymm6
    vmovups 224(%rsi), %xmm7
    S_RUN_K4 .s_edge4_r12_add_k4, .s_edge4_r12_add_tail, .s_edge4_r12_add_tail_k, .s_edge4_r12_add_store, S_EDGE4_R12_ADD_STEP
.s_edge4_r12_add_store:
    vmovups %ymm0, (%rdi)
    vmovups %xmm1, 32(%rdi)
    vmovups %ymm2, 64(%rdi)
    vmovups %xmm3, 96(%rdi)
    vmovups %ymm4, 128(%rdi)
    vmovups %xmm5, 160(%rdi)
    vmovups %ymm6, 192(%rdi)
    vmovups %xmm7, 224(%rdi)
    ret

    .p2align 5
.s_edge4_r12_sub:
    vmovups (%rsi), %ymm0
    vmovups 32(%rsi), %xmm1
    vmovups 64(%rsi), %ymm2
    vmovups 96(%rsi), %xmm3
    vmovups 128(%rsi), %ymm4
    vmovups 160(%rsi), %xmm5
    vmovups 192(%rsi), %ymm6
    vmovups 224(%rsi), %xmm7
    S_RUN_K4 .s_edge4_r12_sub_k4, .s_edge4_r12_sub_tail, .s_edge4_r12_sub_tail_k, .s_edge4_r12_sub_store, S_EDGE4_R12_SUB_STEP
.s_edge4_r12_sub_store:
    vmovups %ymm0, (%rdi)
    vmovups %xmm1, 32(%rdi)
    vmovups %ymm2, 64(%rdi)
    vmovups %xmm3, 96(%rdi)
    vmovups %ymm4, 128(%rdi)
    vmovups %xmm5, 160(%rdi)
    vmovups %ymm6, 192(%rdi)
    vmovups %xmm7, 224(%rdi)
    ret

    .p2align 5
.s_edge1_r12_add:
    vmovups (%rsi), %ymm0
    vmovups 32(%rsi), %xmm1
    S_RUN_K4 .s_edge1_r12_add_k4, .s_edge1_r12_add_tail, .s_edge1_r12_add_tail_k, .s_edge1_r12_add_store, S_EDGE1_R12_ADD_STEP
.s_edge1_r12_add_store:
    vmovups %ymm0, (%rdi)
    vmovups %xmm1, 32(%rdi)
    ret

    .p2align 5
.s_edge1_r12_sub:
    vmovups (%rsi), %ymm0
    vmovups 32(%rsi), %xmm1
    S_RUN_K4 .s_edge1_r12_sub_k4, .s_edge1_r12_sub_tail, .s_edge1_r12_sub_tail_k, .s_edge1_r12_sub_store, S_EDGE1_R12_SUB_STEP
.s_edge1_r12_sub_store:
    vmovups %ymm0, (%rdi)
    vmovups %xmm1, 32(%rdi)
    ret

# rdi=dst, rsi=B, rdx=A, rcx=n, r8=k, r9=0 add / nonzero subtract
    .p2align 5
.s_generic_driver:
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    pushq %rbx
    pushq %rbp
    subq $56, %rsp

    movq %rdi, %r12
    movq %rsi, %r13
    movq %rdx, %r14
    movq %rcx, 24(%rsp)
    movq %r8, 16(%rsp)
    movq %r9, 32(%rsp)
    movq %rcx, %r15
    shlq $6, %r15
    movq %r8, %rbx
    shlq $6, %rbx
    leaq 15(%rcx), %rbp
    shrq $4, %rbp
    movq $0, (%rsp)
.s_generic_bi:
    movq (%rsp), %r9
    cmpq %rbp, %r9
    jge .s_generic_done
    movq $0, 8(%rsp)
.s_generic_bj:
    movq 8(%rsp), %r10
    cmpq %r9, %r10
    jg .s_generic_next_bi
    movq $0, 40(%rsp)
    cmpq %r10, %r9
    je .s_generic_diag_col
.s_generic_col:
    movq 24(%rsp), %rax
    movq 8(%rsp), %r10
    shlq $4, %r10
    subq %r10, %rax
    movq $16, %r11
    cmpq $16, %rax
    cmovaq %r11, %rax
    subq 40(%rsp), %rax
    jbe .s_generic_after_block
    cmpq $4, %rax
    jb .s_generic_one_col

    call .s_generic_row_count
    cmpq $16, %rax
    jb .s_generic_partial_col4

    call .s_generic_make_args
    cmpq $0, 32(%rsp)
    jne .s_generic_call_sub4
    call .s_edge4_add
    jmp .s_generic_after_col4
.s_generic_call_sub4:
    call .s_edge4_sub
.s_generic_after_col4:
    addq $4, 40(%rsp)
    jmp .s_generic_col

.s_generic_partial_col4:
    movq $0, 48(%rsp)
.s_generic_partial_col4_row:
    movq 48(%rsp), %r11
    call .s_generic_row_count
    cmpq %rax, %r11
    jae .s_generic_after_col4
    subq %r11, %rax
    movq %rax, %r10
    call .s_generic_make_args_row
    cmpq $12, %r10
    ja .s_generic_partial_col4_full
    cmpq $8, %r10
    ja .s_generic_partial_col4_r12
    cmpq $4, %r10
    ja .s_generic_partial_col4_r8
    cmpq $0, 32(%rsp)
    jne .s_generic_partial_call_sub4_r4
    call .s_edge4_r4_add
    movq $4, %r10
    jmp .s_generic_partial_after_row4
.s_generic_partial_call_sub4_r4:
    call .s_edge4_r4_sub
    movq $4, %r10
    jmp .s_generic_partial_after_row4
.s_generic_partial_col4_r8:
    cmpq $0, 32(%rsp)
    jne .s_generic_partial_call_sub4_r8
    call .s_edge4_r8_add
    movq $8, %r10
    jmp .s_generic_partial_after_row4
.s_generic_partial_call_sub4_r8:
    call .s_edge4_r8_sub
    movq $8, %r10
    jmp .s_generic_partial_after_row4
.s_generic_partial_col4_r12:
    cmpq $0, 32(%rsp)
    jne .s_generic_partial_call_sub4_r12
    call .s_edge4_r12_add
    movq $12, %r10
    jmp .s_generic_partial_after_row4
.s_generic_partial_call_sub4_r12:
    call .s_edge4_r12_sub
    movq $12, %r10
    jmp .s_generic_partial_after_row4
.s_generic_partial_col4_full:
    cmpq $0, 32(%rsp)
    jne .s_generic_partial_call_sub4_full
    call .s_edge4_add
    movq $16, %r10
    jmp .s_generic_partial_after_row4
.s_generic_partial_call_sub4_full:
    call .s_edge4_sub
    movq $16, %r10
.s_generic_partial_after_row4:
    addq %r10, 48(%rsp)
    jmp .s_generic_partial_col4_row

.s_generic_one_col:
    call .s_generic_row_count
    cmpq $16, %rax
    jb .s_generic_partial_col1

    call .s_generic_make_args
    cmpq $0, 32(%rsp)
    jne .s_generic_call_sub1
    call .s_edge1_add
    jmp .s_generic_after_col1
.s_generic_call_sub1:
    call .s_edge1_sub
.s_generic_after_col1:
    incq 40(%rsp)
    jmp .s_generic_col

.s_generic_partial_col1:
    movq $0, 48(%rsp)
.s_generic_partial_col1_row:
    movq 48(%rsp), %r11
    call .s_generic_row_count
    cmpq %rax, %r11
    jae .s_generic_after_col1
    subq %r11, %rax
    movq %rax, %r10
    call .s_generic_make_args_row
    cmpq $12, %r10
    ja .s_generic_partial_col1_full
    cmpq $8, %r10
    ja .s_generic_partial_col1_r12
    cmpq $4, %r10
    ja .s_generic_partial_col1_r8
    cmpq $0, 32(%rsp)
    jne .s_generic_partial_call_sub1_r4
    call .s_edge1_r4_add
    movq $4, %r10
    jmp .s_generic_partial_after_row1
.s_generic_partial_call_sub1_r4:
    call .s_edge1_r4_sub
    movq $4, %r10
    jmp .s_generic_partial_after_row1
.s_generic_partial_col1_r8:
    cmpq $0, 32(%rsp)
    jne .s_generic_partial_call_sub1_r8
    call .s_edge1_r8_add
    movq $8, %r10
    jmp .s_generic_partial_after_row1
.s_generic_partial_call_sub1_r8:
    call .s_edge1_r8_sub
    movq $8, %r10
    jmp .s_generic_partial_after_row1
.s_generic_partial_col1_r12:
    cmpq $0, 32(%rsp)
    jne .s_generic_partial_call_sub1_r12
    call .s_edge1_r12_add
    movq $12, %r10
    jmp .s_generic_partial_after_row1
.s_generic_partial_call_sub1_r12:
    call .s_edge1_r12_sub
    movq $12, %r10
    jmp .s_generic_partial_after_row1
.s_generic_partial_col1_full:
    cmpq $0, 32(%rsp)
    jne .s_generic_partial_call_sub1_full
    call .s_edge1_add
    movq $16, %r10
    jmp .s_generic_partial_after_row1
.s_generic_partial_call_sub1_full:
    call .s_edge1_sub
    movq $16, %r10
.s_generic_partial_after_row1:
    addq %r10, 48(%rsp)
    jmp .s_generic_partial_col1_row

.s_generic_diag_col:
    movq 24(%rsp), %rax
    movq 8(%rsp), %r10
    shlq $4, %r10
    subq %r10, %rax
    movq $16, %r11
    cmpq $16, %rax
    cmovaq %r11, %rax
    subq 40(%rsp), %rax
    jbe .s_generic_diag_mirror
    cmpq $4, %rax
    jb .s_generic_diag_one_col

    movq 40(%rsp), %rax
    movq %rax, 48(%rsp)
.s_generic_diag_col4_row:
    movq 48(%rsp), %r11
    call .s_generic_row_count
    cmpq %rax, %r11
    jae .s_generic_diag_after_col4
    subq %r11, %rax
    movq %rax, %r10
    call .s_generic_make_args_row
    cmpq $12, %r10
    ja .s_generic_diag_col4_full
    cmpq $8, %r10
    ja .s_generic_diag_col4_r12
    cmpq $4, %r10
    ja .s_generic_diag_col4_r8
    cmpq $0, 32(%rsp)
    jne .s_generic_diag_call_sub4_r4
    call .s_edge4_r4_add
    movq $4, %r10
    jmp .s_generic_diag_after_row4
.s_generic_diag_call_sub4_r4:
    call .s_edge4_r4_sub
    movq $4, %r10
    jmp .s_generic_diag_after_row4
.s_generic_diag_col4_r8:
    cmpq $0, 32(%rsp)
    jne .s_generic_diag_call_sub4_r8
    call .s_edge4_r8_add
    movq $8, %r10
    jmp .s_generic_diag_after_row4
.s_generic_diag_call_sub4_r8:
    call .s_edge4_r8_sub
    movq $8, %r10
    jmp .s_generic_diag_after_row4
.s_generic_diag_col4_r12:
    cmpq $0, 32(%rsp)
    jne .s_generic_diag_call_sub4_r12
    call .s_edge4_r12_add
    movq $12, %r10
    jmp .s_generic_diag_after_row4
.s_generic_diag_call_sub4_r12:
    call .s_edge4_r12_sub
    movq $12, %r10
    jmp .s_generic_diag_after_row4
.s_generic_diag_col4_full:
    cmpq $0, 32(%rsp)
    jne .s_generic_diag_call_sub4_full
    call .s_edge4_add
    movq $16, %r10
    jmp .s_generic_diag_after_row4
.s_generic_diag_call_sub4_full:
    call .s_edge4_sub
    movq $16, %r10
.s_generic_diag_after_row4:
    addq %r10, 48(%rsp)
    jmp .s_generic_diag_col4_row
.s_generic_diag_after_col4:
    addq $4, 40(%rsp)
    jmp .s_generic_diag_col

.s_generic_diag_one_col:
    movq 40(%rsp), %rax
    movq %rax, 48(%rsp)
.s_generic_diag_col1_row:
    movq 48(%rsp), %r11
    call .s_generic_row_count
    cmpq %rax, %r11
    jae .s_generic_diag_after_col1
    subq %r11, %rax
    movq %rax, %r10
    call .s_generic_make_args_row
    # The last 1-3 diagonal columns can start at an unaligned row within
    # the tile. Rounding their row count to four can cross the tile end.
    cmpq $4, %r10
    jb .s_generic_diag_col1_masked
    cmpq $12, %r10
    ja .s_generic_diag_col1_full
    cmpq $8, %r10
    ja .s_generic_diag_col1_r12
    cmpq $4, %r10
    ja .s_generic_diag_col1_r8
    cmpq $0, 32(%rsp)
    jne .s_generic_diag_call_sub1_r4
    call .s_edge1_r4_add
    movq $4, %r10
    jmp .s_generic_diag_after_row1
.s_generic_diag_call_sub1_r4:
    call .s_edge1_r4_sub
    movq $4, %r10
    jmp .s_generic_diag_after_row1
.s_generic_diag_col1_r8:
    cmpq $0, 32(%rsp)
    jne .s_generic_diag_call_sub1_r8
    call .s_edge1_r8_add
    movq $8, %r10
    jmp .s_generic_diag_after_row1
.s_generic_diag_call_sub1_r8:
    call .s_edge1_r8_sub
    movq $8, %r10
    jmp .s_generic_diag_after_row1
.s_generic_diag_col1_r12:
    cmpq $0, 32(%rsp)
    jne .s_generic_diag_call_sub1_r12
    call .s_edge1_r12_add
    movq $12, %r10
    jmp .s_generic_diag_after_row1
.s_generic_diag_call_sub1_r12:
    call .s_edge1_r12_sub
    movq $12, %r10
    jmp .s_generic_diag_after_row1
.s_generic_diag_col1_full:
    cmpq $0, 32(%rsp)
    jne .s_generic_diag_call_sub1_full
    call .s_edge1_add
    movq $16, %r10
    jmp .s_generic_diag_after_row1
.s_generic_diag_call_sub1_full:
    call .s_edge1_sub
    movq $16, %r10
.s_generic_diag_after_row1:
    addq %r10, 48(%rsp)
    jmp .s_generic_diag_col1_row
.s_generic_diag_after_col1:
    incq 40(%rsp)
    jmp .s_generic_diag_col

.s_generic_diag_col1_masked:
    cmpq $0, 32(%rsp)
    jne .s_generic_diag_col1_masked_sub
    call .s_edge1_masked_add
    jmp .s_generic_diag_after_col1
.s_generic_diag_col1_masked_sub:
    call .s_edge1_masked_sub
    jmp .s_generic_diag_after_col1

.s_generic_after_block:
    movq (%rsp), %r9
    movq 8(%rsp), %r10
    cmpq %r10, %r9
    je .s_generic_diag_mirror
    jmp .s_generic_offdiag_mirror
.s_generic_after_mirror:
    incq 8(%rsp)
    jmp .s_generic_bj
.s_generic_next_bi:
    incq (%rsp)
    jmp .s_generic_bi

.s_generic_done:
    addq $56, %rsp
    popq %rbp
    popq %rbx
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    vzeroupper
    ret

.s_generic_make_args:
    movq 8(%rsp), %rax
    imulq %r15, %rax
    movq 16(%rsp), %r10
    shlq $10, %r10
    addq %r10, %rax
    movq 48(%rsp), %r10
    shlq $6, %r10
    addq %r10, %rax
    leaq (%r12, %rax), %rdi
    leaq (%r13, %rax), %rsi

    movq 8(%rsp), %rdx
    imulq %rbx, %rdx
    addq %r14, %rdx

    movq 16(%rsp), %rcx
    imulq %rbx, %rcx
    addq %r14, %rcx
    movq 48(%rsp), %r10
    leaq (%rcx, %r10, 4), %rcx
    movq 24(%rsp), %r8
    ret

.s_generic_make_args_row:
    movq 8(%rsp), %rax
    imulq %r15, %rax
    movq 16(%rsp), %r11
    shlq $10, %r11
    addq %r11, %rax
    movq 48(%rsp), %r11
    shlq $6, %r11
    addq %r11, %rax
    movq 56(%rsp), %r11
    leaq (%r12, %rax), %rdi
    leaq (%r13, %rax), %rsi
    leaq (%rdi, %r11, 4), %rdi
    leaq (%rsi, %r11, 4), %rsi

    movq 8(%rsp), %rdx
    imulq %rbx, %rdx
    addq %r14, %rdx
    leaq (%rdx, %r11, 4), %rdx

    movq 16(%rsp), %rcx
    imulq %rbx, %rcx
    addq %r14, %rcx
    movq 48(%rsp), %r11
    leaq (%rcx, %r11, 4), %rcx
    movq 24(%rsp), %r8
    ret

.s_generic_row_count:
    movq 32(%rsp), %rax
    movq 8(%rsp), %r10
    shlq $4, %r10
    subq %r10, %rax
    movq $16, %r10
    cmpq $16, %rax
    cmovaq %r10, %rax
    ret

.s_generic_offdiag_mirror:
    movq 24(%rsp), %r8
    movq (%rsp), %rax
    shlq $4, %rax
    subq %rax, %r8
    movq $16, %r11
    cmpq $16, %r8
    cmovaq %r11, %r8
    movq 24(%rsp), %r9
    movq 8(%rsp), %rax
    shlq $4, %rax
    subq %rax, %r9
    cmpq $16, %r9
    cmovaq %r11, %r9

    movq (%rsp), %r10
    imulq %r15, %r10
    movq 8(%rsp), %r11
    shlq $10, %r11
    addq %r11, %r10
    addq %r12, %r10

    movq 8(%rsp), %r11
    imulq %r15, %r11
    movq (%rsp), %rax
    shlq $10, %rax
    addq %rax, %r11
    addq %r12, %r11

    cmpq $16, %r8
    jne .s_generic_offdiag_scalar
    cmpq $16, %r9
    jne .s_generic_offdiag_scalar

    xorq %rax, %rax
.s_generic_offdiag_mirror16_r4:
    cmpq $16, %rax
    jae .s_generic_after_mirror

    movq %rax, %rdx
    shlq $6, %rdx
    addq %r10, %rdx
    movq %rax, %rsi
    shlq $2, %rsi
    addq %r11, %rsi

    xorq %rcx, %rcx
.s_generic_offdiag_mirror16_c4:
    cmpq $16, %rcx
    jae .s_generic_offdiag_mirror16_next_r4

    movq %rcx, %rdi
    shlq $2, %rdi
    vmovups (%rdx, %rdi), %xmm0
    vmovups 64(%rdx, %rdi), %xmm1
    vmovups 128(%rdx, %rdi), %xmm2
    vmovups 192(%rdx, %rdi), %xmm3

    vmovups %xmm0, %xmm4
    vunpcklps %xmm1, %xmm0, %xmm0
    vunpckhps %xmm1, %xmm4, %xmm4
    vmovups %xmm2, %xmm5
    vunpcklps %xmm3, %xmm2, %xmm2
    vunpckhps %xmm3, %xmm5, %xmm5
    vmovups %xmm0, %xmm6
    vshufps $0x44, %xmm2, %xmm6, %xmm6
    vshufps $0xEE, %xmm2, %xmm0, %xmm0
    vmovups %xmm4, %xmm7
    vshufps $0x44, %xmm5, %xmm7, %xmm7
    vshufps $0xEE, %xmm5, %xmm4, %xmm4

    movq %rcx, %rdi
    shlq $6, %rdi
    addq %rsi, %rdi
    vmovups %xmm6, (%rdi)
    vmovups %xmm0, 64(%rdi)
    vmovups %xmm7, 128(%rdi)
    vmovups %xmm4, 192(%rdi)

    addq $4, %rcx
    jmp .s_generic_offdiag_mirror16_c4
.s_generic_offdiag_mirror16_next_r4:
    addq $4, %rax
    jmp .s_generic_offdiag_mirror16_r4

.s_generic_offdiag_scalar:
    xorq %rax, %rax
.s_generic_offdiag_row:
    cmpq %r8, %rax
    jae .s_generic_after_mirror
    leaq (%r10, %rax, 4), %rdx
    movq %rax, %rdi
    shlq $6, %rdi
    addq %r11, %rdi
    xorq %rcx, %rcx
.s_generic_offdiag_col:
    cmpq %r9, %rcx
    jae .s_generic_offdiag_next_row
    vmovss (%rdx), %xmm0
    vmovss %xmm0, (%rdi, %rcx, 4)
    addq $64, %rdx
    incq %rcx
    jmp .s_generic_offdiag_col
.s_generic_offdiag_next_row:
    incq %rax
    jmp .s_generic_offdiag_row

.s_generic_diag_mirror:
    movq 24(%rsp), %r8
    movq 8(%rsp), %rax
    shlq $4, %rax
    subq %rax, %r8
    movq $16, %r11
    cmpq $16, %r8
    cmovaq %r11, %r8
    movq (%rsp), %r10
    imulq %r15, %r10
    movq 8(%rsp), %r11
    shlq $10, %r11
    addq %r11, %r10
    addq %r12, %r10
    cmpq $16, %r8
    je .s_generic_diag_mirror_16
    movq $1, %rax
.s_generic_diag_i:
    cmpq %r8, %rax
    jae .s_generic_after_mirror
    movq %rax, %rdx
    shlq $6, %rdx
    addq %r10, %rdx
    xorq %rcx, %rcx
.s_generic_diag_j:
    cmpq %rax, %rcx
    jae .s_generic_diag_next_i
    movq %rcx, %rsi
    shlq $6, %rsi
    addq %r10, %rsi
    vmovss (%rsi, %rax, 4), %xmm0
    vmovss %xmm0, (%rdx, %rcx, 4)
    incq %rcx
    jmp .s_generic_diag_j
.s_generic_diag_next_i:
    incq %rax
    jmp .s_generic_diag_i

.s_generic_diag_mirror_16:
    vmovups 16(%r10), %xmm0
    vmovups 80(%r10), %xmm1
    vmovups 144(%r10), %xmm2
    vmovups 208(%r10), %xmm3
    vmovups %xmm0, %xmm4
    vunpcklps %xmm1, %xmm0, %xmm0
    vunpckhps %xmm1, %xmm4, %xmm4
    vmovups %xmm2, %xmm5
    vunpcklps %xmm3, %xmm2, %xmm2
    vunpckhps %xmm3, %xmm5, %xmm5
    vmovups %xmm0, %xmm6
    vshufps $0x44, %xmm2, %xmm6, %xmm6
    vshufps $0xEE, %xmm2, %xmm0, %xmm0
    vmovups %xmm4, %xmm7
    vshufps $0x44, %xmm5, %xmm7, %xmm7
    vshufps $0xEE, %xmm5, %xmm4, %xmm4
    vmovups %xmm6, 256(%r10)
    vmovups %xmm0, 320(%r10)
    vmovups %xmm7, 384(%r10)
    vmovups %xmm4, 448(%r10)

    vmovups 32(%r10), %xmm0
    vmovups 96(%r10), %xmm1
    vmovups 160(%r10), %xmm2
    vmovups 224(%r10), %xmm3
    vmovups %xmm0, %xmm4
    vunpcklps %xmm1, %xmm0, %xmm0
    vunpckhps %xmm1, %xmm4, %xmm4
    vmovups %xmm2, %xmm5
    vunpcklps %xmm3, %xmm2, %xmm2
    vunpckhps %xmm3, %xmm5, %xmm5
    vmovups %xmm0, %xmm6
    vshufps $0x44, %xmm2, %xmm6, %xmm6
    vshufps $0xEE, %xmm2, %xmm0, %xmm0
    vmovups %xmm4, %xmm7
    vshufps $0x44, %xmm5, %xmm7, %xmm7
    vshufps $0xEE, %xmm5, %xmm4, %xmm4
    vmovups %xmm6, 512(%r10)
    vmovups %xmm0, 576(%r10)
    vmovups %xmm7, 640(%r10)
    vmovups %xmm4, 704(%r10)

    vmovups 48(%r10), %xmm0
    vmovups 112(%r10), %xmm1
    vmovups 176(%r10), %xmm2
    vmovups 240(%r10), %xmm3
    vmovups %xmm0, %xmm4
    vunpcklps %xmm1, %xmm0, %xmm0
    vunpckhps %xmm1, %xmm4, %xmm4
    vmovups %xmm2, %xmm5
    vunpcklps %xmm3, %xmm2, %xmm2
    vunpckhps %xmm3, %xmm5, %xmm5
    vmovups %xmm0, %xmm6
    vshufps $0x44, %xmm2, %xmm6, %xmm6
    vshufps $0xEE, %xmm2, %xmm0, %xmm0
    vmovups %xmm4, %xmm7
    vshufps $0x44, %xmm5, %xmm7, %xmm7
    vshufps $0xEE, %xmm5, %xmm4, %xmm4
    vmovups %xmm6, 768(%r10)
    vmovups %xmm0, 832(%r10)
    vmovups %xmm7, 896(%r10)
    vmovups %xmm4, 960(%r10)

    vmovups 288(%r10), %xmm0
    vmovups 352(%r10), %xmm1
    vmovups 416(%r10), %xmm2
    vmovups 480(%r10), %xmm3
    vmovups %xmm0, %xmm4
    vunpcklps %xmm1, %xmm0, %xmm0
    vunpckhps %xmm1, %xmm4, %xmm4
    vmovups %xmm2, %xmm5
    vunpcklps %xmm3, %xmm2, %xmm2
    vunpckhps %xmm3, %xmm5, %xmm5
    vmovups %xmm0, %xmm6
    vshufps $0x44, %xmm2, %xmm6, %xmm6
    vshufps $0xEE, %xmm2, %xmm0, %xmm0
    vmovups %xmm4, %xmm7
    vshufps $0x44, %xmm5, %xmm7, %xmm7
    vshufps $0xEE, %xmm5, %xmm4, %xmm4
    vmovups %xmm6, 528(%r10)
    vmovups %xmm0, 592(%r10)
    vmovups %xmm7, 656(%r10)
    vmovups %xmm4, 720(%r10)

    vmovups 304(%r10), %xmm0
    vmovups 368(%r10), %xmm1
    vmovups 432(%r10), %xmm2
    vmovups 496(%r10), %xmm3
    vmovups %xmm0, %xmm4
    vunpcklps %xmm1, %xmm0, %xmm0
    vunpckhps %xmm1, %xmm4, %xmm4
    vmovups %xmm2, %xmm5
    vunpcklps %xmm3, %xmm2, %xmm2
    vunpckhps %xmm3, %xmm5, %xmm5
    vmovups %xmm0, %xmm6
    vshufps $0x44, %xmm2, %xmm6, %xmm6
    vshufps $0xEE, %xmm2, %xmm0, %xmm0
    vmovups %xmm4, %xmm7
    vshufps $0x44, %xmm5, %xmm7, %xmm7
    vshufps $0xEE, %xmm5, %xmm4, %xmm4
    vmovups %xmm6, 784(%r10)
    vmovups %xmm0, 848(%r10)
    vmovups %xmm7, 912(%r10)
    vmovups %xmm4, 976(%r10)

    vmovups 560(%r10), %xmm0
    vmovups 624(%r10), %xmm1
    vmovups 688(%r10), %xmm2
    vmovups 752(%r10), %xmm3
    vmovups %xmm0, %xmm4
    vunpcklps %xmm1, %xmm0, %xmm0
    vunpckhps %xmm1, %xmm4, %xmm4
    vmovups %xmm2, %xmm5
    vunpcklps %xmm3, %xmm2, %xmm2
    vunpckhps %xmm3, %xmm5, %xmm5
    vmovups %xmm0, %xmm6
    vshufps $0x44, %xmm2, %xmm6, %xmm6
    vshufps $0xEE, %xmm2, %xmm0, %xmm0
    vmovups %xmm4, %xmm7
    vshufps $0x44, %xmm5, %xmm7, %xmm7
    vshufps $0xEE, %xmm5, %xmm4, %xmm4
    vmovups %xmm6, 800(%r10)
    vmovups %xmm0, 864(%r10)
    vmovups %xmm7, 928(%r10)
    vmovups %xmm4, 992(%r10)
    jmp .s_generic_after_mirror

.s_syrk_generic:
    xorq %r9, %r9
    jmp .s_generic_driver

.s_synrk_generic:
    movq $1, %r9
    jmp .s_generic_driver

# Correct scalar fallback for arbitrary n and k.
# rdi=dst, rsi=B, rdx=A, rcx=n, r8=k, r9=0 add / nonzero subtract
    .p2align 5
.s_scalar_generic_driver:
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    pushq %rbx
    pushq %rbp
    subq $24, %rsp

    movq %rdi, %r12
    movq %rsi, %r13
    movq %rdx, %r14
    movq %rcx, %r15
    movq %r8, %rbx
    movq %r9, (%rsp)

    xorq %rbp, %rbp
.s_scalar_i_loop:
    cmpq %r15, %rbp
    jae .s_scalar_done
    xorq %r11, %r11
.s_scalar_j_loop:
    cmpq %rbp, %r11
    ja .s_scalar_next_i

    # lower C/B offset: to_tiled_idx(16, n, i, j) * sizeof(f32)
    movq %rbp, %rax
    movq %rax, %r8
    andq $15, %r8
    shrq $4, %rax
    imulq %r15, %rax
    shlq $4, %rax
    movq %r11, %r9
    shlq $4, %r9
    addq %r9, %rax
    addq %r8, %rax
    shlq $2, %rax
    movq %rax, 8(%rsp)
    vmovss (%r13,%rax), %xmm0

    # Ai row pointer at col 0
    movq %rbp, %rax
    movq %rax, %r8
    andq $15, %r8
    shrq $4, %rax
    imulq %rbx, %rax
    shlq $4, %rax
    addq %r8, %rax
    shlq $2, %rax
    leaq (%r14,%rax), %rsi

    # Aj row pointer at col 0
    movq %r11, %rax
    movq %rax, %r8
    andq $15, %r8
    shrq $4, %rax
    imulq %rbx, %rax
    shlq $4, %rax
    addq %r8, %rax
    shlq $2, %rax
    leaq (%r14,%rax), %rdx

    movq %rbx, %r10
    testq %r10, %r10
    je .s_scalar_store_lower
    cmpq $0, (%rsp)
    jne .s_scalar_k_sub
.s_scalar_k_add:
    vmovss (%rsi), %xmm1
    vmulss (%rdx), %xmm1, %xmm1
    vaddss %xmm1, %xmm0, %xmm0
    addq $64, %rsi
    addq $64, %rdx
    decq %r10
    jne .s_scalar_k_add
    jmp .s_scalar_store_lower
.s_scalar_k_sub:
    vmovss (%rsi), %xmm1
    vmulss (%rdx), %xmm1, %xmm1
    vsubss %xmm1, %xmm0, %xmm0
    addq $64, %rsi
    addq $64, %rdx
    decq %r10
    jne .s_scalar_k_sub

.s_scalar_store_lower:
    movq 8(%rsp), %rax
    vmovss %xmm0, (%r12,%rax)
    cmpq %rbp, %r11
    je .s_scalar_next_j

    # upper C offset: to_tiled_idx(16, n, j, i) * sizeof(f32)
    movq %r11, %rax
    movq %rax, %r8
    andq $15, %r8
    shrq $4, %rax
    imulq %r15, %rax
    shlq $4, %rax
    movq %rbp, %r9
    shlq $4, %r9
    addq %r9, %rax
    addq %r8, %rax
    shlq $2, %rax
    vmovss %xmm0, (%r12,%rax)

.s_scalar_next_j:
    incq %r11
    jmp .s_scalar_j_loop
.s_scalar_next_i:
    incq %rbp
    jmp .s_scalar_i_loop
.s_scalar_done:
    addq $24, %rsp
    popq %rbp
    popq %rbx
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    vzeroupper
    ret

# rdi=dst_sub, rsi=B_sub, rdx=Ai, rcx=Aj_col, r8=k
    .p2align 5
.d_edge1_add:
    vmovupd (%rsi), %ymm0
    vmovupd 32(%rsi), %ymm1
    testq %r8, %r8
    je .d_edge1_add_store
.d_edge1_add_k:
    vmovupd (%rdx), %ymm8
    vmovupd 32(%rdx), %ymm9
    vbroadcastsd (%rcx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm0
    vfmadd231pd %ymm9, %ymm10, %ymm1
    addq $64, %rdx
    addq $64, %rcx
    decq %r8
    jne .d_edge1_add_k
.d_edge1_add_store:
    vmovupd %ymm0, (%rdi)
    vmovupd %ymm1, 32(%rdi)
    ret

    .p2align 5
.d_edge1_sub:
    vmovupd (%rsi), %ymm0
    vmovupd 32(%rsi), %ymm1
    testq %r8, %r8
    je .d_edge1_sub_store
.d_edge1_sub_k:
    vmovupd (%rdx), %ymm8
    vmovupd 32(%rdx), %ymm9
    vbroadcastsd (%rcx), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm0
    vfnmadd231pd %ymm9, %ymm10, %ymm1
    addq $64, %rdx
    addq $64, %rcx
    decq %r8
    jne .d_edge1_sub_k
.d_edge1_sub_store:
    vmovupd %ymm0, (%rdi)
    vmovupd %ymm1, 32(%rdi)
    ret

    .p2align 5
.d_edge4_r2_add:
    vmovupd (%rsi), %xmm0
    vmovupd 64(%rsi), %xmm1
    vmovupd 128(%rsi), %xmm2
    vmovupd 192(%rsi), %xmm3
    testq %r8, %r8
    je .d_edge4_r2_add_store
.d_edge4_r2_add_k:
    vmovupd (%rdx), %xmm8
    vbroadcastsd (%rcx), %ymm10
    vfmadd231pd %xmm8, %xmm10, %xmm0
    vbroadcastsd 8(%rcx), %ymm10
    vfmadd231pd %xmm8, %xmm10, %xmm1
    vbroadcastsd 16(%rcx), %ymm10
    vfmadd231pd %xmm8, %xmm10, %xmm2
    vbroadcastsd 24(%rcx), %ymm10
    vfmadd231pd %xmm8, %xmm10, %xmm3
    addq $64, %rdx
    addq $64, %rcx
    decq %r8
    jne .d_edge4_r2_add_k
.d_edge4_r2_add_store:
    vmovupd %xmm0, (%rdi)
    vmovupd %xmm1, 64(%rdi)
    vmovupd %xmm2, 128(%rdi)
    vmovupd %xmm3, 192(%rdi)
    ret

    .p2align 5
.d_edge4_r2_sub:
    vmovupd (%rsi), %xmm0
    vmovupd 64(%rsi), %xmm1
    vmovupd 128(%rsi), %xmm2
    vmovupd 192(%rsi), %xmm3
    testq %r8, %r8
    je .d_edge4_r2_sub_store
.d_edge4_r2_sub_k:
    vmovupd (%rdx), %xmm8
    vbroadcastsd (%rcx), %ymm10
    vfnmadd231pd %xmm8, %xmm10, %xmm0
    vbroadcastsd 8(%rcx), %ymm10
    vfnmadd231pd %xmm8, %xmm10, %xmm1
    vbroadcastsd 16(%rcx), %ymm10
    vfnmadd231pd %xmm8, %xmm10, %xmm2
    vbroadcastsd 24(%rcx), %ymm10
    vfnmadd231pd %xmm8, %xmm10, %xmm3
    addq $64, %rdx
    addq $64, %rcx
    decq %r8
    jne .d_edge4_r2_sub_k
.d_edge4_r2_sub_store:
    vmovupd %xmm0, (%rdi)
    vmovupd %xmm1, 64(%rdi)
    vmovupd %xmm2, 128(%rdi)
    vmovupd %xmm3, 192(%rdi)
    ret

    .p2align 5
.d_edge1_r2_add:
    vmovupd (%rsi), %xmm0
    testq %r8, %r8
    je .d_edge1_r2_add_store
.d_edge1_r2_add_k:
    vmovupd (%rdx), %xmm8
    vbroadcastsd (%rcx), %ymm10
    vfmadd231pd %xmm8, %xmm10, %xmm0
    addq $64, %rdx
    addq $64, %rcx
    decq %r8
    jne .d_edge1_r2_add_k
.d_edge1_r2_add_store:
    vmovupd %xmm0, (%rdi)
    ret

    .p2align 5
.d_edge1_r2_sub:
    vmovupd (%rsi), %xmm0
    testq %r8, %r8
    je .d_edge1_r2_sub_store
.d_edge1_r2_sub_k:
    vmovupd (%rdx), %xmm8
    vbroadcastsd (%rcx), %ymm10
    vfnmadd231pd %xmm8, %xmm10, %xmm0
    addq $64, %rdx
    addq $64, %rcx
    decq %r8
    jne .d_edge1_r2_sub_k
.d_edge1_r2_sub_store:
    vmovupd %xmm0, (%rdi)
    ret

    .p2align 5
.d_edge4_r4_add:
    vmovupd (%rsi), %ymm0
    vmovupd 64(%rsi), %ymm1
    vmovupd 128(%rsi), %ymm2
    vmovupd 192(%rsi), %ymm3
    testq %r8, %r8
    je .d_edge4_r4_add_store
.d_edge4_r4_add_k:
    vmovupd (%rdx), %ymm8
    vbroadcastsd (%rcx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm0
    vbroadcastsd 8(%rcx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm1
    vbroadcastsd 16(%rcx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm2
    vbroadcastsd 24(%rcx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm3
    addq $64, %rdx
    addq $64, %rcx
    decq %r8
    jne .d_edge4_r4_add_k
.d_edge4_r4_add_store:
    vmovupd %ymm0, (%rdi)
    vmovupd %ymm1, 64(%rdi)
    vmovupd %ymm2, 128(%rdi)
    vmovupd %ymm3, 192(%rdi)
    ret

    .p2align 5
.d_edge4_r4_sub:
    vmovupd (%rsi), %ymm0
    vmovupd 64(%rsi), %ymm1
    vmovupd 128(%rsi), %ymm2
    vmovupd 192(%rsi), %ymm3
    testq %r8, %r8
    je .d_edge4_r4_sub_store
.d_edge4_r4_sub_k:
    vmovupd (%rdx), %ymm8
    vbroadcastsd (%rcx), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm0
    vbroadcastsd 8(%rcx), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm1
    vbroadcastsd 16(%rcx), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm2
    vbroadcastsd 24(%rcx), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm3
    addq $64, %rdx
    addq $64, %rcx
    decq %r8
    jne .d_edge4_r4_sub_k
.d_edge4_r4_sub_store:
    vmovupd %ymm0, (%rdi)
    vmovupd %ymm1, 64(%rdi)
    vmovupd %ymm2, 128(%rdi)
    vmovupd %ymm3, 192(%rdi)
    ret

    .p2align 5
.d_edge1_r4_add:
    vmovupd (%rsi), %ymm0
    testq %r8, %r8
    je .d_edge1_r4_add_store
.d_edge1_r4_add_k:
    vmovupd (%rdx), %ymm8
    vbroadcastsd (%rcx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm0
    addq $64, %rdx
    addq $64, %rcx
    decq %r8
    jne .d_edge1_r4_add_k
.d_edge1_r4_add_store:
    vmovupd %ymm0, (%rdi)
    ret

    .p2align 5
.d_edge1_r4_sub:
    vmovupd (%rsi), %ymm0
    testq %r8, %r8
    je .d_edge1_r4_sub_store
.d_edge1_r4_sub_k:
    vmovupd (%rdx), %ymm8
    vbroadcastsd (%rcx), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm0
    addq $64, %rdx
    addq $64, %rcx
    decq %r8
    jne .d_edge1_r4_sub_k
.d_edge1_r4_sub_store:
    vmovupd %ymm0, (%rdi)
    ret

    .p2align 5
.d_edge4_r6_add:
    vmovupd (%rsi), %ymm0
    vmovupd 32(%rsi), %xmm1
    vmovupd 64(%rsi), %ymm2
    vmovupd 96(%rsi), %xmm3
    vmovupd 128(%rsi), %ymm4
    vmovupd 160(%rsi), %xmm5
    vmovupd 192(%rsi), %ymm6
    vmovupd 224(%rsi), %xmm7
    testq %r8, %r8
    je .d_edge4_r6_add_store
.d_edge4_r6_add_k:
    vmovupd (%rdx), %ymm8
    vmovupd 32(%rdx), %xmm9
    vbroadcastsd (%rcx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm0
    vfmadd231pd %xmm9, %xmm10, %xmm1
    vbroadcastsd 8(%rcx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm2
    vfmadd231pd %xmm9, %xmm10, %xmm3
    vbroadcastsd 16(%rcx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm4
    vfmadd231pd %xmm9, %xmm10, %xmm5
    vbroadcastsd 24(%rcx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm6
    vfmadd231pd %xmm9, %xmm10, %xmm7
    addq $64, %rdx
    addq $64, %rcx
    decq %r8
    jne .d_edge4_r6_add_k
.d_edge4_r6_add_store:
    vmovupd %ymm0, (%rdi)
    vmovupd %xmm1, 32(%rdi)
    vmovupd %ymm2, 64(%rdi)
    vmovupd %xmm3, 96(%rdi)
    vmovupd %ymm4, 128(%rdi)
    vmovupd %xmm5, 160(%rdi)
    vmovupd %ymm6, 192(%rdi)
    vmovupd %xmm7, 224(%rdi)
    ret

    .p2align 5
.d_edge4_r6_sub:
    vmovupd (%rsi), %ymm0
    vmovupd 32(%rsi), %xmm1
    vmovupd 64(%rsi), %ymm2
    vmovupd 96(%rsi), %xmm3
    vmovupd 128(%rsi), %ymm4
    vmovupd 160(%rsi), %xmm5
    vmovupd 192(%rsi), %ymm6
    vmovupd 224(%rsi), %xmm7
    testq %r8, %r8
    je .d_edge4_r6_sub_store
.d_edge4_r6_sub_k:
    vmovupd (%rdx), %ymm8
    vmovupd 32(%rdx), %xmm9
    vbroadcastsd (%rcx), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm0
    vfnmadd231pd %xmm9, %xmm10, %xmm1
    vbroadcastsd 8(%rcx), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm2
    vfnmadd231pd %xmm9, %xmm10, %xmm3
    vbroadcastsd 16(%rcx), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm4
    vfnmadd231pd %xmm9, %xmm10, %xmm5
    vbroadcastsd 24(%rcx), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm6
    vfnmadd231pd %xmm9, %xmm10, %xmm7
    addq $64, %rdx
    addq $64, %rcx
    decq %r8
    jne .d_edge4_r6_sub_k
.d_edge4_r6_sub_store:
    vmovupd %ymm0, (%rdi)
    vmovupd %xmm1, 32(%rdi)
    vmovupd %ymm2, 64(%rdi)
    vmovupd %xmm3, 96(%rdi)
    vmovupd %ymm4, 128(%rdi)
    vmovupd %xmm5, 160(%rdi)
    vmovupd %ymm6, 192(%rdi)
    vmovupd %xmm7, 224(%rdi)
    ret

    .p2align 5
.d_edge1_r6_add:
    vmovupd (%rsi), %ymm0
    vmovupd 32(%rsi), %xmm1
    testq %r8, %r8
    je .d_edge1_r6_add_store
.d_edge1_r6_add_k:
    vmovupd (%rdx), %ymm8
    vmovupd 32(%rdx), %xmm9
    vbroadcastsd (%rcx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm0
    vfmadd231pd %xmm9, %xmm10, %xmm1
    addq $64, %rdx
    addq $64, %rcx
    decq %r8
    jne .d_edge1_r6_add_k
.d_edge1_r6_add_store:
    vmovupd %ymm0, (%rdi)
    vmovupd %xmm1, 32(%rdi)
    ret

    .p2align 5
.d_edge1_r6_sub:
    vmovupd (%rsi), %ymm0
    vmovupd 32(%rsi), %xmm1
    testq %r8, %r8
    je .d_edge1_r6_sub_store
.d_edge1_r6_sub_k:
    vmovupd (%rdx), %ymm8
    vmovupd 32(%rdx), %xmm9
    vbroadcastsd (%rcx), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm0
    vfnmadd231pd %xmm9, %xmm10, %xmm1
    addq $64, %rdx
    addq $64, %rcx
    decq %r8
    jne .d_edge1_r6_sub_k
.d_edge1_r6_sub_store:
    vmovupd %ymm0, (%rdi)
    vmovupd %xmm1, 32(%rdi)
    ret

# rdi=dst, rsi=B, rdx=A, rcx=n, r8=k, r9=0 add / nonzero subtract
    .p2align 5
.d_generic_driver:
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    pushq %rbx
    pushq %rbp
    subq $56, %rsp

    movq %rdi, %r12
    movq %rsi, %r13
    movq %rdx, %r14
    movq %rcx, 24(%rsp)
    movq %r8, 16(%rsp)
    movq %r9, 32(%rsp)
    movq %rcx, %r15
    shlq $6, %r15
    movq %r8, %rbx
    shlq $6, %rbx
    leaq 7(%rcx), %rbp
    shrq $3, %rbp
    movq $0, (%rsp)
.d_generic_bi:
    movq (%rsp), %r9
    cmpq %rbp, %r9
    jge .d_generic_done
    movq $0, 8(%rsp)
.d_generic_bj:
    movq (%rsp), %r9             # restore bi after off-diagonal mirroring
    movq 8(%rsp), %r10
    cmpq %r9, %r10
    jg .d_generic_next_bi
    movq $0, 40(%rsp)
    cmpq %r10, %r9
    je .d_generic_diag_col
.d_generic_col:
    movq 24(%rsp), %rax
    movq 8(%rsp), %r10
    shlq $3, %r10
    subq %r10, %rax
    movq $8, %r11
    cmpq $8, %rax
    cmovaq %r11, %rax
    subq 40(%rsp), %rax
    jbe .d_generic_after_block
    cmpq $4, %rax
    jb .d_generic_one_col

    call .d_generic_row_count
    cmpq $8, %rax
    jb .d_generic_partial_col4

    call .d_generic_make_args
    cmpq $0, 32(%rsp)
    jne .d_generic_call_sub4
    call d_syrk_subtile_add_8x4_th8
    jmp .d_generic_after_col4
.d_generic_call_sub4:
    call d_syrk_subtile_sub_8x4_th8
.d_generic_after_col4:
    addq $4, 40(%rsp)
    jmp .d_generic_col

.d_generic_partial_col4:
    movq $0, 48(%rsp)
.d_generic_partial_col4_row:
    movq 48(%rsp), %r11
    call .d_generic_row_count
    cmpq %rax, %r11
    jae .d_generic_after_col4
    subq %r11, %rax
    movq %rax, %r10
    call .d_generic_make_args_row
    cmpq $6, %r10
    ja .d_generic_partial_col4_full
    cmpq $4, %r10
    ja .d_generic_partial_col4_r6
    cmpq $2, %r10
    ja .d_generic_partial_col4_r4
    cmpq $0, 32(%rsp)
    jne .d_generic_partial_call_sub4_r2
    call .d_edge4_r2_add
    movq $2, %r10
    jmp .d_generic_partial_after_row4
.d_generic_partial_call_sub4_r2:
    call .d_edge4_r2_sub
    movq $2, %r10
    jmp .d_generic_partial_after_row4
.d_generic_partial_col4_r4:
    cmpq $0, 32(%rsp)
    jne .d_generic_partial_call_sub4_r4
    call .d_edge4_r4_add
    movq $4, %r10
    jmp .d_generic_partial_after_row4
.d_generic_partial_call_sub4_r4:
    call .d_edge4_r4_sub
    movq $4, %r10
    jmp .d_generic_partial_after_row4
.d_generic_partial_col4_r6:
    cmpq $0, 32(%rsp)
    jne .d_generic_partial_call_sub4_r6
    call .d_edge4_r6_add
    movq $6, %r10
    jmp .d_generic_partial_after_row4
.d_generic_partial_call_sub4_r6:
    call .d_edge4_r6_sub
    movq $6, %r10
    jmp .d_generic_partial_after_row4
.d_generic_partial_col4_full:
    cmpq $0, 32(%rsp)
    jne .d_generic_partial_call_sub4_full
    call d_syrk_subtile_add_8x4_th8
    movq $8, %r10
    jmp .d_generic_partial_after_row4
.d_generic_partial_call_sub4_full:
    call d_syrk_subtile_sub_8x4_th8
    movq $8, %r10
.d_generic_partial_after_row4:
    addq %r10, 48(%rsp)
    jmp .d_generic_partial_col4_row

.d_generic_one_col:
    call .d_generic_row_count
    cmpq $8, %rax
    jb .d_generic_partial_col1

    call .d_generic_make_args
    cmpq $0, 32(%rsp)
    jne .d_generic_call_sub1
    call .d_edge1_add
    jmp .d_generic_after_col1
.d_generic_call_sub1:
    call .d_edge1_sub
.d_generic_after_col1:
    incq 40(%rsp)
    jmp .d_generic_col

.d_generic_partial_col1:
    movq $0, 48(%rsp)
.d_generic_partial_col1_row:
    movq 48(%rsp), %r11
    call .d_generic_row_count
    cmpq %rax, %r11
    jae .d_generic_after_col1
    subq %r11, %rax
    movq %rax, %r10
    call .d_generic_make_args_row
    cmpq $6, %r10
    ja .d_generic_partial_col1_full
    cmpq $4, %r10
    ja .d_generic_partial_col1_r6
    cmpq $2, %r10
    ja .d_generic_partial_col1_r4
    cmpq $0, 32(%rsp)
    jne .d_generic_partial_call_sub1_r2
    call .d_edge1_r2_add
    movq $2, %r10
    jmp .d_generic_partial_after_row1
.d_generic_partial_call_sub1_r2:
    call .d_edge1_r2_sub
    movq $2, %r10
    jmp .d_generic_partial_after_row1
.d_generic_partial_col1_r4:
    cmpq $0, 32(%rsp)
    jne .d_generic_partial_call_sub1_r4
    call .d_edge1_r4_add
    movq $4, %r10
    jmp .d_generic_partial_after_row1
.d_generic_partial_call_sub1_r4:
    call .d_edge1_r4_sub
    movq $4, %r10
    jmp .d_generic_partial_after_row1
.d_generic_partial_col1_r6:
    cmpq $0, 32(%rsp)
    jne .d_generic_partial_call_sub1_r6
    call .d_edge1_r6_add
    movq $6, %r10
    jmp .d_generic_partial_after_row1
.d_generic_partial_call_sub1_r6:
    call .d_edge1_r6_sub
    movq $6, %r10
    jmp .d_generic_partial_after_row1
.d_generic_partial_col1_full:
    cmpq $0, 32(%rsp)
    jne .d_generic_partial_call_sub1_full
    call .d_edge1_add
    movq $8, %r10
    jmp .d_generic_partial_after_row1
.d_generic_partial_call_sub1_full:
    call .d_edge1_sub
    movq $8, %r10
.d_generic_partial_after_row1:
    addq %r10, 48(%rsp)
    jmp .d_generic_partial_col1_row

.d_generic_diag_col:
    movq 24(%rsp), %rax
    movq 8(%rsp), %r10
    shlq $3, %r10
    subq %r10, %rax
    movq $8, %r11
    cmpq $8, %rax
    cmovaq %r11, %rax
    subq 40(%rsp), %rax
    jbe .d_generic_diag_mirror
    cmpq $4, %rax
    jb .d_generic_diag_one_col

    movq 40(%rsp), %rax
    movq %rax, 48(%rsp)
.d_generic_diag_col4_row:
    movq 48(%rsp), %r11
    call .d_generic_row_count
    cmpq %rax, %r11
    jae .d_generic_diag_after_col4
    subq %r11, %rax
    movq %rax, %r10
    call .d_generic_make_args_row
    cmpq $6, %r10
    ja .d_generic_diag_col4_full
    cmpq $4, %r10
    ja .d_generic_diag_col4_r6
    cmpq $2, %r10
    ja .d_generic_diag_col4_r4
    cmpq $0, 32(%rsp)
    jne .d_generic_diag_call_sub4_r2
    call .d_edge4_r2_add
    movq $2, %r10
    jmp .d_generic_diag_after_row4
.d_generic_diag_call_sub4_r2:
    call .d_edge4_r2_sub
    movq $2, %r10
    jmp .d_generic_diag_after_row4
.d_generic_diag_col4_r4:
    cmpq $0, 32(%rsp)
    jne .d_generic_diag_call_sub4_r4
    call .d_edge4_r4_add
    movq $4, %r10
    jmp .d_generic_diag_after_row4
.d_generic_diag_call_sub4_r4:
    call .d_edge4_r4_sub
    movq $4, %r10
    jmp .d_generic_diag_after_row4
.d_generic_diag_col4_r6:
    cmpq $0, 32(%rsp)
    jne .d_generic_diag_call_sub4_r6
    call .d_edge4_r6_add
    movq $6, %r10
    jmp .d_generic_diag_after_row4
.d_generic_diag_call_sub4_r6:
    call .d_edge4_r6_sub
    movq $6, %r10
    jmp .d_generic_diag_after_row4
.d_generic_diag_col4_full:
    cmpq $0, 32(%rsp)
    jne .d_generic_diag_call_sub4_full
    call d_syrk_subtile_add_8x4_th8
    movq $8, %r10
    jmp .d_generic_diag_after_row4
.d_generic_diag_call_sub4_full:
    call d_syrk_subtile_sub_8x4_th8
    movq $8, %r10
.d_generic_diag_after_row4:
    addq %r10, 48(%rsp)
    jmp .d_generic_diag_col4_row
.d_generic_diag_after_col4:
    addq $4, 40(%rsp)
    jmp .d_generic_diag_col

.d_generic_diag_one_col:
    movq 40(%rsp), %rax
    movq %rax, 48(%rsp)
.d_generic_diag_col1_row:
    movq 48(%rsp), %r11
    call .d_generic_row_count
    cmpq %rax, %r11
    jae .d_generic_diag_after_col1
    subq %r11, %rax
    movq %rax, %r10
    call .d_generic_make_args_row
    cmpq $6, %r10
    ja .d_generic_diag_col1_full
    cmpq $4, %r10
    ja .d_generic_diag_col1_r6
    cmpq $2, %r10
    ja .d_generic_diag_col1_r4
    cmpq $0, 32(%rsp)
    jne .d_generic_diag_call_sub1_r2
    call .d_edge1_r2_add
    movq $2, %r10
    jmp .d_generic_diag_after_row1
.d_generic_diag_call_sub1_r2:
    call .d_edge1_r2_sub
    movq $2, %r10
    jmp .d_generic_diag_after_row1
.d_generic_diag_col1_r4:
    cmpq $0, 32(%rsp)
    jne .d_generic_diag_call_sub1_r4
    call .d_edge1_r4_add
    movq $4, %r10
    jmp .d_generic_diag_after_row1
.d_generic_diag_call_sub1_r4:
    call .d_edge1_r4_sub
    movq $4, %r10
    jmp .d_generic_diag_after_row1
.d_generic_diag_col1_r6:
    cmpq $0, 32(%rsp)
    jne .d_generic_diag_call_sub1_r6
    call .d_edge1_r6_add
    movq $6, %r10
    jmp .d_generic_diag_after_row1
.d_generic_diag_call_sub1_r6:
    call .d_edge1_r6_sub
    movq $6, %r10
    jmp .d_generic_diag_after_row1
.d_generic_diag_col1_full:
    cmpq $0, 32(%rsp)
    jne .d_generic_diag_call_sub1_full
    call .d_edge1_add
    movq $8, %r10
    jmp .d_generic_diag_after_row1
.d_generic_diag_call_sub1_full:
    call .d_edge1_sub
    movq $8, %r10
.d_generic_diag_after_row1:
    addq %r10, 48(%rsp)
    jmp .d_generic_diag_col1_row
.d_generic_diag_after_col1:
    incq 40(%rsp)
    jmp .d_generic_diag_col

.d_generic_after_block:
    movq (%rsp), %r9
    movq 8(%rsp), %r10
    cmpq %r10, %r9
    je .d_generic_diag_mirror
    jmp .d_generic_offdiag_mirror
.d_generic_after_mirror:
    incq 8(%rsp)
    jmp .d_generic_bj
.d_generic_next_bi:
    incq (%rsp)
    jmp .d_generic_bi

.d_generic_done:
    addq $56, %rsp
    popq %rbp
    popq %rbx
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    vzeroupper
    ret

.d_generic_make_args:
    movq 8(%rsp), %rax
    imulq %r15, %rax
    movq 16(%rsp), %r10
    shlq $9, %r10
    addq %r10, %rax
    movq 48(%rsp), %r10
    shlq $6, %r10
    addq %r10, %rax
    leaq (%r12, %rax), %rdi
    leaq (%r13, %rax), %rsi

    movq 8(%rsp), %rdx
    imulq %rbx, %rdx
    addq %r14, %rdx

    movq 16(%rsp), %rcx
    imulq %rbx, %rcx
    addq %r14, %rcx
    movq 48(%rsp), %r10
    leaq (%rcx, %r10, 8), %rcx
    movq 24(%rsp), %r8
    ret

.d_generic_make_args_row:
    movq 8(%rsp), %rax
    imulq %r15, %rax
    movq 16(%rsp), %r11
    shlq $9, %r11
    addq %r11, %rax
    movq 48(%rsp), %r11
    shlq $6, %r11
    addq %r11, %rax
    movq 56(%rsp), %r11
    leaq (%r12, %rax), %rdi
    leaq (%r13, %rax), %rsi
    leaq (%rdi, %r11, 8), %rdi
    leaq (%rsi, %r11, 8), %rsi

    movq 8(%rsp), %rdx
    imulq %rbx, %rdx
    addq %r14, %rdx
    leaq (%rdx, %r11, 8), %rdx

    movq 16(%rsp), %rcx
    imulq %rbx, %rcx
    addq %r14, %rcx
    movq 48(%rsp), %r11
    leaq (%rcx, %r11, 8), %rcx
    movq 24(%rsp), %r8
    ret

.d_generic_row_count:
    movq 32(%rsp), %rax
    movq 8(%rsp), %r10
    shlq $3, %r10
    subq %r10, %rax
    movq $8, %r10
    cmpq $8, %rax
    cmovaq %r10, %rax
    ret

.d_generic_offdiag_mirror:
    movq 24(%rsp), %r8
    movq (%rsp), %rax
    shlq $3, %rax
    subq %rax, %r8
    movq $8, %r11
    cmpq $8, %r8
    cmovaq %r11, %r8
    movq 24(%rsp), %r9
    movq 8(%rsp), %rax
    shlq $3, %rax
    subq %rax, %r9
    cmpq $8, %r9
    cmovaq %r11, %r9

    movq (%rsp), %r10
    imulq %r15, %r10
    movq 8(%rsp), %r11
    shlq $9, %r11
    addq %r11, %r10
    addq %r12, %r10

    movq 8(%rsp), %r11
    imulq %r15, %r11
    movq (%rsp), %rax
    shlq $9, %rax
    addq %rax, %r11
    addq %r12, %r11

    cmpq $8, %r8
    jne .d_generic_offdiag_scalar
    cmpq $8, %r9
    jne .d_generic_offdiag_scalar
    movq %r10, %rdi
    movq %r11, %rsi
    call d_syrk_transpose_copy_8x8
    jmp .d_generic_after_mirror

.d_generic_offdiag_scalar:
    xorq %rax, %rax
.d_generic_offdiag_row:
    cmpq %r8, %rax
    jae .d_generic_after_mirror
    leaq (%r10, %rax, 8), %rdx
    movq %rax, %rdi
    shlq $6, %rdi
    addq %r11, %rdi
    xorq %rcx, %rcx
.d_generic_offdiag_col:
    cmpq %r9, %rcx
    jae .d_generic_offdiag_next_row
    vmovsd (%rdx), %xmm0
    vmovsd %xmm0, (%rdi, %rcx, 8)
    addq $64, %rdx
    incq %rcx
    jmp .d_generic_offdiag_col
.d_generic_offdiag_next_row:
    incq %rax
    jmp .d_generic_offdiag_row

.d_generic_diag_mirror:
    movq 24(%rsp), %r8
    movq 8(%rsp), %rax
    shlq $3, %rax
    subq %rax, %r8
    movq $8, %r11
    cmpq $8, %r8
    cmovaq %r11, %r8
    movq (%rsp), %r10
    imulq %r15, %r10
    movq 8(%rsp), %r11
    shlq $9, %r11
    addq %r11, %r10
    addq %r12, %r10
    movq $1, %rax
.d_generic_diag_i:
    cmpq %r8, %rax
    jae .d_generic_after_mirror
    movq %rax, %rdx
    shlq $6, %rdx
    addq %r10, %rdx
    xorq %rcx, %rcx
.d_generic_diag_j:
    cmpq %rax, %rcx
    jae .d_generic_diag_next_i
    movq %rcx, %rsi
    shlq $6, %rsi
    addq %r10, %rsi
    vmovsd (%rsi, %rax, 8), %xmm0
    vmovsd %xmm0, (%rdx, %rcx, 8)
    incq %rcx
    jmp .d_generic_diag_j
.d_generic_diag_next_i:
    incq %rax
    jmp .d_generic_diag_i

.d_syrk_generic:
    xorq %r9, %r9
    jmp .d_generic_driver

.d_synrk_generic:
    movq $1, %r9
    jmp .d_generic_driver

# Correct scalar fallback for arbitrary n and k.
# rdi=dst, rsi=B, rdx=A, rcx=n, r8=k, r9=0 add / nonzero subtract
    .p2align 5
.d_scalar_generic_driver:
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    pushq %rbx
    pushq %rbp
    subq $24, %rsp

    movq %rdi, %r12
    movq %rsi, %r13
    movq %rdx, %r14
    movq %rcx, %r15
    movq %r8, %rbx
    movq %r9, (%rsp)

    xorq %rbp, %rbp
.d_scalar_i_loop:
    cmpq %r15, %rbp
    jae .d_scalar_done
    xorq %r11, %r11
.d_scalar_j_loop:
    cmpq %rbp, %r11
    ja .d_scalar_next_i

    # lower C/B offset: to_tiled_idx(8, n, i, j) * sizeof(f64)
    movq %rbp, %rax
    movq %rax, %r8
    andq $7, %r8
    shrq $3, %rax
    imulq %r15, %rax
    shlq $3, %rax
    movq %r11, %r9
    shlq $3, %r9
    addq %r9, %rax
    addq %r8, %rax
    shlq $3, %rax
    movq %rax, 8(%rsp)
    vmovsd (%r13,%rax), %xmm0

    # Ai row pointer at col 0
    movq %rbp, %rax
    movq %rax, %r8
    andq $7, %r8
    shrq $3, %rax
    imulq %rbx, %rax
    shlq $3, %rax
    addq %r8, %rax
    shlq $3, %rax
    leaq (%r14,%rax), %rsi

    # Aj row pointer at col 0
    movq %r11, %rax
    movq %rax, %r8
    andq $7, %r8
    shrq $3, %rax
    imulq %rbx, %rax
    shlq $3, %rax
    addq %r8, %rax
    shlq $3, %rax
    leaq (%r14,%rax), %rdx

    movq %rbx, %r10
    testq %r10, %r10
    je .d_scalar_store_lower
    cmpq $0, (%rsp)
    jne .d_scalar_k_sub
.d_scalar_k_add:
    vmovsd (%rsi), %xmm1
    vmulsd (%rdx), %xmm1, %xmm1
    vaddsd %xmm1, %xmm0, %xmm0
    addq $64, %rsi
    addq $64, %rdx
    decq %r10
    jne .d_scalar_k_add
    jmp .d_scalar_store_lower
.d_scalar_k_sub:
    vmovsd (%rsi), %xmm1
    vmulsd (%rdx), %xmm1, %xmm1
    vsubsd %xmm1, %xmm0, %xmm0
    addq $64, %rsi
    addq $64, %rdx
    decq %r10
    jne .d_scalar_k_sub

.d_scalar_store_lower:
    movq 8(%rsp), %rax
    vmovsd %xmm0, (%r12,%rax)
    cmpq %rbp, %r11
    je .d_scalar_next_j

    # upper C offset: to_tiled_idx(8, n, j, i) * sizeof(f64)
    movq %r11, %rax
    movq %rax, %r8
    andq $7, %r8
    shrq $3, %rax
    imulq %r15, %rax
    shlq $3, %rax
    movq %rbp, %r9
    shlq $3, %r9
    addq %r9, %rax
    addq %r8, %rax
    shlq $3, %rax
    vmovsd %xmm0, (%r12,%rax)

.d_scalar_next_j:
    incq %r11
    jmp .d_scalar_j_loop
.d_scalar_next_i:
    incq %rbp
    jmp .d_scalar_i_loop
.d_scalar_done:
    addq $24, %rsp
    popq %rbp
    popq %rbx
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    vzeroupper
    ret

# Only the final 1-3 rows use masked accesses. Keep both the full-tile
# kernels and the existing four-way unrolling over k unchanged.
    .macro S_EDGE1_MASKED_ADD_STEP off
    vmaskmovps \off(%rdx), %xmm15, %xmm8
    vbroadcastss \off(%rcx), %xmm10
    vfmadd231ps %xmm8, %xmm10, %xmm0
    .endm

    .macro S_EDGE1_MASKED_SUB_STEP off
    vmaskmovps \off(%rdx), %xmm15, %xmm8
    vbroadcastss \off(%rcx), %xmm10
    vfnmadd231ps %xmm8, %xmm10, %xmm0
    .endm

# rdi=dst, rsi=B, rdx=Ai, rcx=Aj, r8=k, r10=remaining rows (1-3).
    .p2align 5
.s_edge1_masked_add:
    vmovd %r10d, %xmm15
    vpshufd $0, %xmm15, %xmm15
    vpcmpgtd .s_tail_lanes(%rip), %xmm15, %xmm15
    vmaskmovps (%rsi), %xmm15, %xmm0
    S_RUN_K4 .s_masked_add_k4, .s_masked_add_tail, .s_masked_add_tail_k, .s_masked_add_store, S_EDGE1_MASKED_ADD_STEP
.s_masked_add_store:
    vmaskmovps %xmm0, %xmm15, (%rdi)
    ret

    .p2align 5
.s_edge1_masked_sub:
    vmovd %r10d, %xmm15
    vpshufd $0, %xmm15, %xmm15
    vpcmpgtd .s_tail_lanes(%rip), %xmm15, %xmm15
    vmaskmovps (%rsi), %xmm15, %xmm0
    S_RUN_K4 .s_masked_sub_k4, .s_masked_sub_tail, .s_masked_sub_tail_k, .s_masked_sub_store, S_EDGE1_MASKED_SUB_STEP
.s_masked_sub_store:
    vmaskmovps %xmm0, %xmm15, (%rdi)
    ret

    .section .rodata
    .p2align 4
.s_tail_lanes:
    .long 0, 1, 2, 3

    .section .note.GNU-stack,"",@progbits
