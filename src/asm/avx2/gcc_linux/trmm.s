.section .text

# void s_trmm_right_lower_16x4_th16(f32* dst, f32* A, f32* L, u64 n, u64 k)
#
# Computes dst = A * L, where:
# - A is n x k (dense)
# - L is k x k (lower triangular)
# - TH=16 tiled storage for all matrices
# - n and k are multiples of 16
#
# Microkernel: 16x4 block of dst.
# For each block-column j (in 4-column units), we accumulate:
#   dst_ij = sum_{l=j..k_bar-1} A_il * L_lj
#
# Register map:
#   rdi = dst (arg)
#   rsi = A   (arg)
#   rdx = L   (arg)
#   rcx = n   (arg)
#   r8  = k   (arg)
#
# Callee-saved:
#   r12 = A base
#   r13 = L base
#   r14 = dst base
#   r15 = stride_bytes = k * 64
#   rbx = stride_minus48 = stride_bytes - 48
#
# Stack locals:
#   [rsp+0] = k_bar = k / 4
#   [rsp+8] = n_bar = n / 16

    .global s_trmm_right_lower_16x4_th16
    .type s_trmm_right_lower_16x4_th16, @function
    .p2align 5

s_trmm_right_lower_16x4_th16:
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    pushq %rbx
    pushq %rbp
    subq $16, %rsp

    movq %rsi, %r12                  # A base
    movq %rdx, %r13                  # L base
    movq %rdi, %r14                  # dst base

    movq %r8, %r15
    shlq $6, %r15                    # stride_bytes = k * 64

    movq %r15, %rbx
    subq $48, %rbx                   # stride_minus48

    movq %r8, %rax
    shrq $2, %rax
    movq %rax, (%rsp)                # k_bar

    movq %rcx, %rax
    shrq $4, %rax
    movq %rax, 8(%rsp)               # n_bar

    xorq %rbp, %rbp                  # bi = 0

.Ltrmm_bi_loop:
    cmpq 8(%rsp), %rbp
    jge .Ltrmm_done

    # A_row_base = A + bi * stride_bytes
    movq %rbp, %rax
    imulq %r15, %rax
    leaq (%r12, %rax), %r10          # r10 = A_row_base

    # dst_row_base = dst + bi * stride_bytes
    leaq (%r14, %rax), %r11          # r11 = dst_row_base

    xorq %rcx, %rcx                  # j = 0 (4-column blocks)

.Ltrmm_j_loop:
    cmpq (%rsp), %rcx
    jge .Ltrmm_next_bi

    # dst_ptr = dst_row_base + j * 256
    movq %rcx, %rax
    shlq $8, %rax
    leaq (%r11, %rax), %rdi

    # A_ptr starts at A_row_base + j * 256
    leaq (%r10, %rax), %rsi

    # s_zero accumulators (v0..v7)
    vxorps %ymm0, %ymm0, %ymm0
    vxorps %ymm1, %ymm1, %ymm1
    vxorps %ymm2, %ymm2, %ymm2
    vxorps %ymm3, %ymm3, %ymm3
    vxorps %ymm4, %ymm4, %ymm4
    vxorps %ymm5, %ymm5, %ymm5
    vxorps %ymm6, %ymm6, %ymm6
    vxorps %ymm7, %ymm7, %ymm7

    # L_diag_ptr for l=j: L + (j>>2)*stride + j*256 + (j&3)*16
    movq %rcx, %rax
    shrq $2, %rax
    imulq %r15, %rax
    leaq (%r13, %rax), %rdx

    movq %rcx, %rax
    shlq $8, %rax
    addq %rax, %rdx

    movq %rcx, %rax
    andq $3, %rax
    shlq $4, %rax
    addq %rax, %rdx                  # rdx = L_jj (4x4) top-left element

    # ------------------------------------------------------------
    # Diagonal 4x4 lower-triangular block processing
    # ------------------------------------------------------------

    # row 0 of A block
    vmovaps   0(%rsi), %ymm8
    vmovaps  32(%rsi), %ymm9
    vbroadcastss   0(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm1

    # row 1 of A block
    vmovaps  64(%rsi), %ymm8
    vmovaps  96(%rsi), %ymm9
    vbroadcastss   4(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm1
    vbroadcastss  68(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm3

    # row 2 of A block
    vmovaps 128(%rsi), %ymm8
    vmovaps 160(%rsi), %ymm9
    vbroadcastss   8(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm1
    vbroadcastss  72(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm3
    vbroadcastss 136(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm4
    vfmadd231ps %ymm9, %ymm10, %ymm5

    # row 3 of A block
    vmovaps 192(%rsi), %ymm8
    vmovaps 224(%rsi), %ymm9
    vbroadcastss  12(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm1
    vbroadcastss  76(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm3
    vbroadcastss 140(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm4
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 204(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm6
    vfmadd231ps %ymm9, %ymm10, %ymm7

    # rem = k_bar - (j + 1)
    movq (%rsp), %r8
    subq %rcx, %r8
    decq %r8
    jle .Ltrmm_store_block

    # Advance A ptr to l = j+1
    addq $256, %rsi

    # rowgrp = (j+1) & 3
    movq %rcx, %rax
    incq %rax
    andq $3, %rax                    # rax = rowgrp

    # Advance L ptr to l = j+1 (same column block j)
    testq %rax, %rax
    jne .Ltrmm_lptr_init_nowrap
    addq %rbx, %rdx                  # wrapped rowgrp: +stride-48
    jmp .Ltrmm_lptr_init_done
.Ltrmm_lptr_init_nowrap:
    addq $16, %rdx
.Ltrmm_lptr_init_done:

    # q = rem / 4
    movq %r8, %r9
    shrq $2, %r9
    jz .Ltrmm_tail_loop

.Ltrmm_unroll4_loop:
    # ===== Dense block step #0 =====
    vmovaps   0(%rsi), %ymm8
    vmovaps  32(%rsi), %ymm9
    vbroadcastss   0(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm1
    vbroadcastss  64(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm3
    vbroadcastss 128(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm4
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 192(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm6
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovaps  64(%rsi), %ymm8
    vmovaps  96(%rsi), %ymm9
    vbroadcastss   4(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm1
    vbroadcastss  68(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm3
    vbroadcastss 132(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm4
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 196(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm6
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovaps 128(%rsi), %ymm8
    vmovaps 160(%rsi), %ymm9
    vbroadcastss   8(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm1
    vbroadcastss  72(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm3
    vbroadcastss 136(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm4
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 200(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm6
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovaps 192(%rsi), %ymm8
    vmovaps 224(%rsi), %ymm9
    vbroadcastss  12(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm1
    vbroadcastss  76(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm3
    vbroadcastss 140(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm4
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 204(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm6
    vfmadd231ps %ymm9, %ymm10, %ymm7

    addq $256, %rsi
    incq %rax
    cmpq $4, %rax
    jne .Ltrmm_adv0_nowrap
    xorq %rax, %rax
    addq %rbx, %rdx
    jmp .Ltrmm_adv0_done
.Ltrmm_adv0_nowrap:
    addq $16, %rdx
.Ltrmm_adv0_done:

    # ===== Dense block step #1 =====
    vmovaps   0(%rsi), %ymm8
    vmovaps  32(%rsi), %ymm9
    vbroadcastss   0(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm1
    vbroadcastss  64(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm3
    vbroadcastss 128(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm4
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 192(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm6
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovaps  64(%rsi), %ymm8
    vmovaps  96(%rsi), %ymm9
    vbroadcastss   4(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm1
    vbroadcastss  68(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm3
    vbroadcastss 132(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm4
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 196(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm6
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovaps 128(%rsi), %ymm8
    vmovaps 160(%rsi), %ymm9
    vbroadcastss   8(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm1
    vbroadcastss  72(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm3
    vbroadcastss 136(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm4
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 200(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm6
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovaps 192(%rsi), %ymm8
    vmovaps 224(%rsi), %ymm9
    vbroadcastss  12(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm1
    vbroadcastss  76(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm3
    vbroadcastss 140(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm4
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 204(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm6
    vfmadd231ps %ymm9, %ymm10, %ymm7

    addq $256, %rsi
    incq %rax
    cmpq $4, %rax
    jne .Ltrmm_adv1_nowrap
    xorq %rax, %rax
    addq %rbx, %rdx
    jmp .Ltrmm_adv1_done
.Ltrmm_adv1_nowrap:
    addq $16, %rdx
.Ltrmm_adv1_done:

    # ===== Dense block step #2 =====
    vmovaps   0(%rsi), %ymm8
    vmovaps  32(%rsi), %ymm9
    vbroadcastss   0(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm1
    vbroadcastss  64(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm3
    vbroadcastss 128(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm4
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 192(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm6
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovaps  64(%rsi), %ymm8
    vmovaps  96(%rsi), %ymm9
    vbroadcastss   4(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm1
    vbroadcastss  68(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm3
    vbroadcastss 132(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm4
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 196(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm6
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovaps 128(%rsi), %ymm8
    vmovaps 160(%rsi), %ymm9
    vbroadcastss   8(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm1
    vbroadcastss  72(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm3
    vbroadcastss 136(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm4
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 200(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm6
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovaps 192(%rsi), %ymm8
    vmovaps 224(%rsi), %ymm9
    vbroadcastss  12(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm1
    vbroadcastss  76(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm3
    vbroadcastss 140(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm4
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 204(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm6
    vfmadd231ps %ymm9, %ymm10, %ymm7

    addq $256, %rsi
    incq %rax
    cmpq $4, %rax
    jne .Ltrmm_adv2_nowrap
    xorq %rax, %rax
    addq %rbx, %rdx
    jmp .Ltrmm_adv2_done
.Ltrmm_adv2_nowrap:
    addq $16, %rdx
.Ltrmm_adv2_done:

    # ===== Dense block step #3 =====
    vmovaps   0(%rsi), %ymm8
    vmovaps  32(%rsi), %ymm9
    vbroadcastss   0(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm1
    vbroadcastss  64(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm3
    vbroadcastss 128(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm4
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 192(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm6
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovaps  64(%rsi), %ymm8
    vmovaps  96(%rsi), %ymm9
    vbroadcastss   4(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm1
    vbroadcastss  68(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm3
    vbroadcastss 132(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm4
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 196(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm6
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovaps 128(%rsi), %ymm8
    vmovaps 160(%rsi), %ymm9
    vbroadcastss   8(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm1
    vbroadcastss  72(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm3
    vbroadcastss 136(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm4
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 200(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm6
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovaps 192(%rsi), %ymm8
    vmovaps 224(%rsi), %ymm9
    vbroadcastss  12(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm1
    vbroadcastss  76(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm3
    vbroadcastss 140(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm4
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 204(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm6
    vfmadd231ps %ymm9, %ymm10, %ymm7

    addq $256, %rsi
    incq %rax
    cmpq $4, %rax
    jne .Ltrmm_adv3_nowrap
    xorq %rax, %rax
    addq %rbx, %rdx
    jmp .Ltrmm_adv3_done
.Ltrmm_adv3_nowrap:
    addq $16, %rdx
.Ltrmm_adv3_done:

    decq %r9
    jne .Ltrmm_unroll4_loop

.Ltrmm_tail_loop:
    andq $3, %r8
    jz .Ltrmm_store_block

.Ltrmm_tail_iter:
    # one dense block
    vmovaps   0(%rsi), %ymm8
    vmovaps  32(%rsi), %ymm9
    vbroadcastss   0(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm1
    vbroadcastss  64(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm3
    vbroadcastss 128(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm4
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 192(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm6
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovaps  64(%rsi), %ymm8
    vmovaps  96(%rsi), %ymm9
    vbroadcastss   4(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm1
    vbroadcastss  68(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm3
    vbroadcastss 132(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm4
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 196(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm6
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovaps 128(%rsi), %ymm8
    vmovaps 160(%rsi), %ymm9
    vbroadcastss   8(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm1
    vbroadcastss  72(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm3
    vbroadcastss 136(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm4
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 200(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm6
    vfmadd231ps %ymm9, %ymm10, %ymm7

    vmovaps 192(%rsi), %ymm8
    vmovaps 224(%rsi), %ymm9
    vbroadcastss  12(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm1
    vbroadcastss  76(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm3
    vbroadcastss 140(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm4
    vfmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 204(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm6
    vfmadd231ps %ymm9, %ymm10, %ymm7

    addq $256, %rsi
    incq %rax
    cmpq $4, %rax
    jne .Ltrmm_tail_adv_nowrap
    xorq %rax, %rax
    addq %rbx, %rdx
    jmp .Ltrmm_tail_adv_done
.Ltrmm_tail_adv_nowrap:
    addq $16, %rdx
.Ltrmm_tail_adv_done:

    decq %r8
    jne .Ltrmm_tail_iter

.Ltrmm_store_block:
    vmovaps %ymm0,   0(%rdi)
    vmovaps %ymm1,  32(%rdi)
    vmovaps %ymm2,  64(%rdi)
    vmovaps %ymm3,  96(%rdi)
    vmovaps %ymm4, 128(%rdi)
    vmovaps %ymm5, 160(%rdi)
    vmovaps %ymm6, 192(%rdi)
    vmovaps %ymm7, 224(%rdi)

    incq %rcx
    jmp .Ltrmm_j_loop

.Ltrmm_next_bi:
    incq %rbp
    jmp .Ltrmm_bi_loop

.Ltrmm_done:
    addq $16, %rsp
    popq %rbp
    popq %rbx
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    vzeroupper
    ret

    .size s_trmm_right_lower_16x4_th16, .-s_trmm_right_lower_16x4_th16

    .section .note.GNU-stack,"",@progbits
