.section .text

# void s_trmm_rl_16x4_th16(f32* dst, f32* A, f32* L, u64 n, u64 k)
#
# Computes dst = A * L, where:
# - A is n x k (dense)
# - L is k x k (lower triangular)
# - TH=16 tiled storage for all matrices
# - n and k may be arbitrary positive dimensions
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
#   [rsp+0]  = k_bar = floor(k / 4)
#   [rsp+8]  = n_bar = ceil(n / 16)
#   [rsp+16] = k_tail = k % 4

    .global s_trmm_rl_16x4_th16
    .type s_trmm_rl_16x4_th16, @function
    .p2align 5

s_trmm_rl_16x4_th16:
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    pushq %rbx
    pushq %rbp
    subq $32, %rsp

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

    movq %r8, %rax
    andq $3, %rax
    movq %rax, 16(%rsp)              # k_tail

    movq %rcx, %rax
    addq $15, %rax
    shrq $4, %rax
    movq %rax, 8(%rsp)               # n_bar

    movq (%rsp), %rax
    orq 16(%rsp), %rax
    jz .Ltrmm_done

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
    jge .Ltrmm_after_full_j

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
    jle .Ltrmm_after_dense_full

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
    jz .Ltrmm_after_dense_full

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

.Ltrmm_after_dense_full:
    cmpq $0, 16(%rsp)
    je .Ltrmm_store_block

    # Add dense contribution from l = 4*k_bar .. k-1.
    movq (%rsp), %rax
    shlq $8, %rax
    leaq (%r10, %rax), %rsi          # A tail block

    movq (%rsp), %rax
    shrq $2, %rax
    imulq %r15, %rax
    leaq (%r13, %rax), %rdx

    movq %rcx, %rax
    shlq $8, %rax
    addq %rax, %rdx

    movq (%rsp), %rax
    andq $3, %rax
    shlq $4, %rax
    addq %rax, %rdx                  # L tail block, column block j

    movq 16(%rsp), %r9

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
    cmpq $1, %r9
    je .Ltrmm_store_block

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
    cmpq $2, %r9
    je .Ltrmm_store_block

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

.Ltrmm_after_full_j:
    cmpq $0, 16(%rsp)
    je .Ltrmm_next_bi

    # Final partial output block starts at column 4*k_bar.
    movq (%rsp), %rax
    shlq $8, %rax
    leaq (%r11, %rax), %rdi
    leaq (%r10, %rax), %rsi

    vxorps %ymm0, %ymm0, %ymm0
    vxorps %ymm1, %ymm1, %ymm1
    vxorps %ymm2, %ymm2, %ymm2
    vxorps %ymm3, %ymm3, %ymm3
    vxorps %ymm4, %ymm4, %ymm4
    vxorps %ymm5, %ymm5, %ymm5

    movq (%rsp), %rax
    shrq $2, %rax
    imulq %r15, %rax
    leaq (%r13, %rax), %rdx

    movq (%rsp), %rax
    shlq $8, %rax
    addq %rax, %rdx

    movq (%rsp), %rax
    andq $3, %rax
    shlq $4, %rax
    addq %rax, %rdx                  # L diagonal block for final tail

    movq 16(%rsp), %r9

    vmovaps   0(%rsi), %ymm8
    vmovaps  32(%rsi), %ymm9
    vbroadcastss   0(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm1
    cmpq $1, %r9
    je .Ltrmm_store_final_tail1

    vmovaps  64(%rsi), %ymm8
    vmovaps  96(%rsi), %ymm9
    vbroadcastss   4(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm1
    vbroadcastss  68(%rdx), %ymm10
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm3
    cmpq $2, %r9
    je .Ltrmm_store_final_tail2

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

.Ltrmm_store_final_tail3:
    vmovaps %ymm4, 128(%rdi)
    vmovaps %ymm5, 160(%rdi)
.Ltrmm_store_final_tail2:
    vmovaps %ymm2,  64(%rdi)
    vmovaps %ymm3,  96(%rdi)
.Ltrmm_store_final_tail1:
    vmovaps %ymm0,   0(%rdi)
    vmovaps %ymm1,  32(%rdi)

.Ltrmm_next_bi:
    incq %rbp
    jmp .Ltrmm_bi_loop

.Ltrmm_done:
    addq $32, %rsp
    popq %rbp
    popq %rbx
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    vzeroupper
    ret

    .size s_trmm_rl_16x4_th16, .-s_trmm_rl_16x4_th16

# void d_trmm_rl_8x4_th8(f64* dst, f64* A, f64* L, u64 n, u64 k)
#
# Computes dst = A * L, where:
# - A is n x k (dense)
# - L is k x k (lower triangular)
# - TH=8 tiled storage for all matrices
# - n and k may be arbitrary positive dimensions
#
# Microkernel: 8x4 block of dst.
# Accumulator register map:
#   ymm0/ymm1 = output column 0, rows 0:4 / 4:8
#   ymm2/ymm3 = output column 1, rows 0:4 / 4:8
#   ymm4/ymm5 = output column 2, rows 0:4 / 4:8
#   ymm6/ymm7 = output column 3, rows 0:4 / 4:8
#
# Register map follows the f32 kernel above:
#   rdi = dst_ptr within the current output block
#   rsi = A_ptr   within the current k-block
#   rdx = L_ptr   within the current k-block/output-column block
#   rcx = j       output 4-column block index
#   r8  = rem/tail counter
#   r9  = unroll counter
#   r10 = A row-tile base
#   r11 = dst row-tile base
#
# Callee-saved:
#   r12 = A base
#   r13 = L base
#   r14 = dst base
#   r15 = stride_bytes = k * 64
#   rbx = stride_minus32 = stride_bytes - 32
#
# Stack locals:
#   [rsp+0]  = k_bar = floor(k / 4)
#   [rsp+8]  = n_bar = ceil(n / 8)
#   [rsp+16] = k_tail = k % 4

    .macro DTRMM_8X4_DENSE_BODY
    vmovapd   0(%rsi), %ymm8
    vmovapd  32(%rsi), %ymm9
    vbroadcastsd   0(%rdx), %ymm10
    vbroadcastsd  64(%rdx), %ymm11
    vbroadcastsd 128(%rdx), %ymm12
    vbroadcastsd 192(%rdx), %ymm13
    vfmadd231pd %ymm8, %ymm10, %ymm0
    vfmadd231pd %ymm9, %ymm10, %ymm1
    vfmadd231pd %ymm8, %ymm11, %ymm2
    vfmadd231pd %ymm9, %ymm11, %ymm3
    vfmadd231pd %ymm8, %ymm12, %ymm4
    vfmadd231pd %ymm9, %ymm12, %ymm5
    vfmadd231pd %ymm8, %ymm13, %ymm6
    vfmadd231pd %ymm9, %ymm13, %ymm7

    vmovapd  64(%rsi), %ymm8
    vmovapd  96(%rsi), %ymm9
    vbroadcastsd   8(%rdx), %ymm10
    vbroadcastsd  72(%rdx), %ymm11
    vbroadcastsd 136(%rdx), %ymm12
    vbroadcastsd 200(%rdx), %ymm13
    vfmadd231pd %ymm8, %ymm10, %ymm0
    vfmadd231pd %ymm9, %ymm10, %ymm1
    vfmadd231pd %ymm8, %ymm11, %ymm2
    vfmadd231pd %ymm9, %ymm11, %ymm3
    vfmadd231pd %ymm8, %ymm12, %ymm4
    vfmadd231pd %ymm9, %ymm12, %ymm5
    vfmadd231pd %ymm8, %ymm13, %ymm6
    vfmadd231pd %ymm9, %ymm13, %ymm7

    vmovapd 128(%rsi), %ymm8
    vmovapd 160(%rsi), %ymm9
    vbroadcastsd  16(%rdx), %ymm10
    vbroadcastsd  80(%rdx), %ymm11
    vbroadcastsd 144(%rdx), %ymm12
    vbroadcastsd 208(%rdx), %ymm13
    vfmadd231pd %ymm8, %ymm10, %ymm0
    vfmadd231pd %ymm9, %ymm10, %ymm1
    vfmadd231pd %ymm8, %ymm11, %ymm2
    vfmadd231pd %ymm9, %ymm11, %ymm3
    vfmadd231pd %ymm8, %ymm12, %ymm4
    vfmadd231pd %ymm9, %ymm12, %ymm5
    vfmadd231pd %ymm8, %ymm13, %ymm6
    vfmadd231pd %ymm9, %ymm13, %ymm7

    vmovapd 192(%rsi), %ymm8
    vmovapd 224(%rsi), %ymm9
    vbroadcastsd  24(%rdx), %ymm10
    vbroadcastsd  88(%rdx), %ymm11
    vbroadcastsd 152(%rdx), %ymm12
    vbroadcastsd 216(%rdx), %ymm13
    vfmadd231pd %ymm8, %ymm10, %ymm0
    vfmadd231pd %ymm9, %ymm10, %ymm1
    vfmadd231pd %ymm8, %ymm11, %ymm2
    vfmadd231pd %ymm9, %ymm11, %ymm3
    vfmadd231pd %ymm8, %ymm12, %ymm4
    vfmadd231pd %ymm9, %ymm12, %ymm5
    vfmadd231pd %ymm8, %ymm13, %ymm6
    vfmadd231pd %ymm9, %ymm13, %ymm7
    .endm

    .macro DTRMM_8X4_DENSE_STEP
    DTRMM_8X4_DENSE_BODY
    addq $256, %rsi
    incq %rax
    cmpq $2, %rax
    jne 1f
    xorq %rax, %rax
    addq %rbx, %rdx
    jmp 2f
1:
    addq $32, %rdx
2:
    .endm

    .global d_trmm_rl_8x4_th8
    .type d_trmm_rl_8x4_th8, @function
    .p2align 5

d_trmm_rl_8x4_th8:
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    pushq %rbx
    pushq %rbp
    subq $32, %rsp

    movq %rsi, %r12                  # A base
    movq %rdx, %r13                  # L base
    movq %rdi, %r14                  # dst base

    movq %r8, %r15
    shlq $6, %r15                    # stride_bytes = k * 64

    movq %r15, %rbx
    subq $32, %rbx                   # stride_minus32

    movq %r8, %rax
    shrq $2, %rax
    movq %rax, (%rsp)                # k_bar

    movq %r8, %rax
    andq $3, %rax
    movq %rax, 16(%rsp)              # k_tail

    movq %rcx, %rax
    addq $7, %rax
    shrq $3, %rax
    movq %rax, 8(%rsp)               # n_bar

    movq (%rsp), %rax
    orq 16(%rsp), %rax
    jz .Ldtrmm_done

    xorq %rbp, %rbp                  # bi = 0

.Ldtrmm_bi_loop:
    cmpq 8(%rsp), %rbp
    jge .Ldtrmm_done

    # A_row_base = A + bi * stride_bytes
    movq %rbp, %rax
    imulq %r15, %rax
    leaq (%r12, %rax), %r10          # r10 = A_row_base

    # dst_row_base = dst + bi * stride_bytes
    leaq (%r14, %rax), %r11          # r11 = dst_row_base

    xorq %rcx, %rcx                  # j = 0 (4-column blocks)

.Ldtrmm_j_loop:
    cmpq (%rsp), %rcx
    jge .Ldtrmm_after_full_j

    # dst_ptr = dst_row_base + j * 256
    movq %rcx, %rax
    shlq $8, %rax
    leaq (%r11, %rax), %rdi

    # A_ptr starts at A_row_base + j * 256
    leaq (%r10, %rax), %rsi

    vxorpd %ymm0, %ymm0, %ymm0
    vxorpd %ymm1, %ymm1, %ymm1
    vxorpd %ymm2, %ymm2, %ymm2
    vxorpd %ymm3, %ymm3, %ymm3
    vxorpd %ymm4, %ymm4, %ymm4
    vxorpd %ymm5, %ymm5, %ymm5
    vxorpd %ymm6, %ymm6, %ymm6
    vxorpd %ymm7, %ymm7, %ymm7

    # L_diag_ptr for l=j:
    # L + (j>>1)*stride + j*256 + (j&1)*32
    movq %rcx, %rax
    shrq $1, %rax
    imulq %r15, %rax
    leaq (%r13, %rax), %rdx

    movq %rcx, %rax
    shlq $8, %rax
    addq %rax, %rdx

    movq %rcx, %rax
    andq $1, %rax
    shlq $5, %rax
    addq %rax, %rdx                  # rdx = L_jj (4x4) top-left element

    # ------------------------------------------------------------
    # Diagonal 4x4 lower-triangular block processing
    # ------------------------------------------------------------

    # row 0 of A block
    vmovapd   0(%rsi), %ymm8
    vmovapd  32(%rsi), %ymm9
    vbroadcastsd   0(%rdx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm0
    vfmadd231pd %ymm9, %ymm10, %ymm1

    # row 1 of A block
    vmovapd  64(%rsi), %ymm8
    vmovapd  96(%rsi), %ymm9
    vbroadcastsd   8(%rdx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm0
    vfmadd231pd %ymm9, %ymm10, %ymm1
    vbroadcastsd  72(%rdx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm2
    vfmadd231pd %ymm9, %ymm10, %ymm3

    # row 2 of A block
    vmovapd 128(%rsi), %ymm8
    vmovapd 160(%rsi), %ymm9
    vbroadcastsd  16(%rdx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm0
    vfmadd231pd %ymm9, %ymm10, %ymm1
    vbroadcastsd  80(%rdx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm2
    vfmadd231pd %ymm9, %ymm10, %ymm3
    vbroadcastsd 144(%rdx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm4
    vfmadd231pd %ymm9, %ymm10, %ymm5

    # row 3 of A block
    vmovapd 192(%rsi), %ymm8
    vmovapd 224(%rsi), %ymm9
    vbroadcastsd  24(%rdx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm0
    vfmadd231pd %ymm9, %ymm10, %ymm1
    vbroadcastsd  88(%rdx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm2
    vfmadd231pd %ymm9, %ymm10, %ymm3
    vbroadcastsd 152(%rdx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm4
    vfmadd231pd %ymm9, %ymm10, %ymm5
    vbroadcastsd 216(%rdx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm6
    vfmadd231pd %ymm9, %ymm10, %ymm7

    # rem = k_bar - (j + 1)
    movq (%rsp), %r8
    subq %rcx, %r8
    decq %r8
    jle .Ldtrmm_after_dense_full

    # Advance A ptr to l = j+1
    addq $256, %rsi

    # rowgrp = (j+1) & 1
    movq %rcx, %rax
    incq %rax
    andq $1, %rax                    # rax = rowgrp

    # Advance L ptr to l = j+1 (same column block j)
    testq %rax, %rax
    jne .Ldtrmm_lptr_init_nowrap
    addq %rbx, %rdx                  # wrapped rowgrp: +stride-32
    jmp .Ldtrmm_lptr_init_done
.Ldtrmm_lptr_init_nowrap:
    addq $32, %rdx
.Ldtrmm_lptr_init_done:

    # q = rem / 4
    movq %r8, %r9
    shrq $2, %r9
    jz .Ldtrmm_tail_loop

.Ldtrmm_unroll4_loop:
    testq %rax, %rax
    jne .Ldtrmm_unroll4_start1

.Ldtrmm_unroll4_start0:
    DTRMM_8X4_DENSE_BODY
    addq $256, %rsi
    addq $32, %rdx

    DTRMM_8X4_DENSE_BODY
    addq $256, %rsi
    addq %rbx, %rdx

    DTRMM_8X4_DENSE_BODY
    addq $256, %rsi
    addq $32, %rdx

    DTRMM_8X4_DENSE_BODY
    addq $256, %rsi
    addq %rbx, %rdx

    decq %r9
    jne .Ldtrmm_unroll4_start0
    jmp .Ldtrmm_tail_loop

.Ldtrmm_unroll4_start1:
    DTRMM_8X4_DENSE_BODY
    addq $256, %rsi
    addq %rbx, %rdx

    DTRMM_8X4_DENSE_BODY
    addq $256, %rsi
    addq $32, %rdx

    DTRMM_8X4_DENSE_BODY
    addq $256, %rsi
    addq %rbx, %rdx

    DTRMM_8X4_DENSE_BODY
    addq $256, %rsi
    addq $32, %rdx

    decq %r9
    jne .Ldtrmm_unroll4_start1

.Ldtrmm_tail_loop:
    andq $3, %r8
    jz .Ldtrmm_after_dense_full

.Ldtrmm_tail_iter:
    DTRMM_8X4_DENSE_STEP

    decq %r8
    jne .Ldtrmm_tail_iter

.Ldtrmm_after_dense_full:
    cmpq $0, 16(%rsp)
    je .Ldtrmm_store_block

    # Add dense contribution from l = 4*k_bar .. k-1.
    movq (%rsp), %rax
    shlq $8, %rax
    leaq (%r10, %rax), %rsi          # A tail block

    movq (%rsp), %rax
    shrq $1, %rax
    imulq %r15, %rax
    leaq (%r13, %rax), %rdx

    movq %rcx, %rax
    shlq $8, %rax
    addq %rax, %rdx

    movq (%rsp), %rax
    andq $1, %rax
    shlq $5, %rax
    addq %rax, %rdx                  # L tail block, column block j

    movq 16(%rsp), %r9

    vmovapd   0(%rsi), %ymm8
    vmovapd  32(%rsi), %ymm9
    vbroadcastsd   0(%rdx), %ymm10
    vbroadcastsd  64(%rdx), %ymm11
    vbroadcastsd 128(%rdx), %ymm12
    vbroadcastsd 192(%rdx), %ymm13
    vfmadd231pd %ymm8, %ymm10, %ymm0
    vfmadd231pd %ymm9, %ymm10, %ymm1
    vfmadd231pd %ymm8, %ymm11, %ymm2
    vfmadd231pd %ymm9, %ymm11, %ymm3
    vfmadd231pd %ymm8, %ymm12, %ymm4
    vfmadd231pd %ymm9, %ymm12, %ymm5
    vfmadd231pd %ymm8, %ymm13, %ymm6
    vfmadd231pd %ymm9, %ymm13, %ymm7
    cmpq $1, %r9
    je .Ldtrmm_store_block

    vmovapd  64(%rsi), %ymm8
    vmovapd  96(%rsi), %ymm9
    vbroadcastsd   8(%rdx), %ymm10
    vbroadcastsd  72(%rdx), %ymm11
    vbroadcastsd 136(%rdx), %ymm12
    vbroadcastsd 200(%rdx), %ymm13
    vfmadd231pd %ymm8, %ymm10, %ymm0
    vfmadd231pd %ymm9, %ymm10, %ymm1
    vfmadd231pd %ymm8, %ymm11, %ymm2
    vfmadd231pd %ymm9, %ymm11, %ymm3
    vfmadd231pd %ymm8, %ymm12, %ymm4
    vfmadd231pd %ymm9, %ymm12, %ymm5
    vfmadd231pd %ymm8, %ymm13, %ymm6
    vfmadd231pd %ymm9, %ymm13, %ymm7
    cmpq $2, %r9
    je .Ldtrmm_store_block

    vmovapd 128(%rsi), %ymm8
    vmovapd 160(%rsi), %ymm9
    vbroadcastsd  16(%rdx), %ymm10
    vbroadcastsd  80(%rdx), %ymm11
    vbroadcastsd 144(%rdx), %ymm12
    vbroadcastsd 208(%rdx), %ymm13
    vfmadd231pd %ymm8, %ymm10, %ymm0
    vfmadd231pd %ymm9, %ymm10, %ymm1
    vfmadd231pd %ymm8, %ymm11, %ymm2
    vfmadd231pd %ymm9, %ymm11, %ymm3
    vfmadd231pd %ymm8, %ymm12, %ymm4
    vfmadd231pd %ymm9, %ymm12, %ymm5
    vfmadd231pd %ymm8, %ymm13, %ymm6
    vfmadd231pd %ymm9, %ymm13, %ymm7

.Ldtrmm_store_block:
    vmovapd %ymm0,   0(%rdi)
    vmovapd %ymm1,  32(%rdi)
    vmovapd %ymm2,  64(%rdi)
    vmovapd %ymm3,  96(%rdi)
    vmovapd %ymm4, 128(%rdi)
    vmovapd %ymm5, 160(%rdi)
    vmovapd %ymm6, 192(%rdi)
    vmovapd %ymm7, 224(%rdi)

    incq %rcx
    jmp .Ldtrmm_j_loop

.Ldtrmm_after_full_j:
    cmpq $0, 16(%rsp)
    je .Ldtrmm_next_bi

    # Final partial output block starts at column 4*k_bar.
    movq (%rsp), %rax
    shlq $8, %rax
    leaq (%r11, %rax), %rdi
    leaq (%r10, %rax), %rsi

    vxorpd %ymm0, %ymm0, %ymm0
    vxorpd %ymm1, %ymm1, %ymm1
    vxorpd %ymm2, %ymm2, %ymm2
    vxorpd %ymm3, %ymm3, %ymm3
    vxorpd %ymm4, %ymm4, %ymm4
    vxorpd %ymm5, %ymm5, %ymm5

    movq (%rsp), %rax
    shrq $1, %rax
    imulq %r15, %rax
    leaq (%r13, %rax), %rdx

    movq (%rsp), %rax
    shlq $8, %rax
    addq %rax, %rdx

    movq (%rsp), %rax
    andq $1, %rax
    shlq $5, %rax
    addq %rax, %rdx                  # L diagonal block for final tail

    movq 16(%rsp), %r9

    vmovapd   0(%rsi), %ymm8
    vmovapd  32(%rsi), %ymm9
    vbroadcastsd   0(%rdx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm0
    vfmadd231pd %ymm9, %ymm10, %ymm1
    cmpq $1, %r9
    je .Ldtrmm_store_final_tail1

    vmovapd  64(%rsi), %ymm8
    vmovapd  96(%rsi), %ymm9
    vbroadcastsd   8(%rdx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm0
    vfmadd231pd %ymm9, %ymm10, %ymm1
    vbroadcastsd  72(%rdx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm2
    vfmadd231pd %ymm9, %ymm10, %ymm3
    cmpq $2, %r9
    je .Ldtrmm_store_final_tail2

    vmovapd 128(%rsi), %ymm8
    vmovapd 160(%rsi), %ymm9
    vbroadcastsd  16(%rdx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm0
    vfmadd231pd %ymm9, %ymm10, %ymm1
    vbroadcastsd  80(%rdx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm2
    vfmadd231pd %ymm9, %ymm10, %ymm3
    vbroadcastsd 144(%rdx), %ymm10
    vfmadd231pd %ymm8, %ymm10, %ymm4
    vfmadd231pd %ymm9, %ymm10, %ymm5

.Ldtrmm_store_final_tail3:
    vmovapd %ymm4, 128(%rdi)
    vmovapd %ymm5, 160(%rdi)
.Ldtrmm_store_final_tail2:
    vmovapd %ymm2,  64(%rdi)
    vmovapd %ymm3,  96(%rdi)
.Ldtrmm_store_final_tail1:
    vmovapd %ymm0,   0(%rdi)
    vmovapd %ymm1,  32(%rdi)

.Ldtrmm_next_bi:
    incq %rbp
    jmp .Ldtrmm_bi_loop

.Ldtrmm_done:
    addq $32, %rsp
    popq %rbp
    popq %rbx
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    vzeroupper
    ret

    .size d_trmm_rl_8x4_th8, .-d_trmm_rl_8x4_th8
    .purgem DTRMM_8X4_DENSE_STEP
    .purgem DTRMM_8X4_DENSE_BODY

    .section .note.GNU-stack,"",@progbits
