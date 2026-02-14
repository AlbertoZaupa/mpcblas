.section .text

# ============================================================================
# trsv_lower_t_th16(y, x, L, n)
# Solves L^T x = y for TH=16.
#
# Inputs:
#   rdi = y (updated in place)
#   rsi = x (output)
#   rdx = L (lower triangular matrix, tiled format with TH=16)
#   rcx = n (multiple of 16)
# ============================================================================
    .global trsv_lower_t_th16
    .type trsv_lower_t_th16, @function

    .macro TRSV16_DIAG_STEP_16 k
        vmovss ((\k)*4)(%rcx), %xmm0
        vmulss .Lminus_one(%rip), %xmm0, %xmm0
        .set __j, (\k)+1
        .rept 16-((\k)+1)
            vmovss ((\k)*64 + (__j)*4)(%r11), %xmm1
            vmovss ((__j)*4)(%rdx), %xmm2
            vfnmadd231ss %xmm1, %xmm2, %xmm0
            .set __j, __j+1
        .endr
        vmovss ((\k)*64 + (\k)*4)(%r11), %xmm1
        vmulss %xmm1, %xmm0, %xmm0
        vmovss %xmm0, ((\k)*4)(%rdx)
    .endm

    .macro TRSV16_DIAG_STEP_8_FROM_Z k
        vmovss ((\k)*4)(%rdx), %xmm0
        .set __j, (\k)+1
        .rept 8-((\k)+1)
            vmovss ((\k)*64 + (__j)*4)(%r11), %xmm1
            vmovss ((__j)*4)(%rdx), %xmm2
            vfnmadd231ss %xmm1, %xmm2, %xmm0
            .set __j, __j+1
        .endr
        vmovss ((\k)*64 + (\k)*4)(%r11), %xmm1
        vmulss %xmm1, %xmm0, %xmm0
        vmovss %xmm0, ((\k)*4)(%rdx)
    .endm

trsv_lower_t_th16:
    pushq %rbx
    pushq %rbp
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    subq $8, %rsp

    movq %rcx, %r12
    movq %rdi, %r13
    movq %rsi, %r14
    movq %rdx, %r15

    testq %r12, %r12
    je .Ltrsv16_done

    movq %r12, %rbp
    shrq $4, %rbp
    jz .Ltrsv16_done
    decq %rbp

.Ltrsv16_block_loop:
    movq %rbp, %r8
    shlq $4, %r8

    movq %r12, %r9
    shlq $6, %r9

    movq %rbp, %rax
    imulq %r9, %rax
    leaq (%r15, %rax), %r10

    movq %r8, %rax
    shlq $6, %rax
    leaq (%r10, %rax), %r11

    leaq (%r14, %r8, 4), %rdx
    leaq (%r13, %r8, 4), %rcx

    TRSV16_DIAG_STEP_16 15
    TRSV16_DIAG_STEP_16 14
    TRSV16_DIAG_STEP_16 13
    TRSV16_DIAG_STEP_16 12
    TRSV16_DIAG_STEP_16 11
    TRSV16_DIAG_STEP_16 10
    TRSV16_DIAG_STEP_16 9
    TRSV16_DIAG_STEP_16 8

    vmovups 32(%rdx), %ymm8

    vmovups 32(%r11), %ymm9
    vmulps %ymm8, %ymm9, %ymm10
    vhaddps %ymm10, %ymm10, %ymm10
    vhaddps %ymm10, %ymm10, %ymm10
    vextractf128 $1, %ymm10, %xmm11
    vaddss %xmm11, %xmm10, %xmm10
    vmovss 0(%rcx), %xmm0
    vmulss .Lminus_one(%rip), %xmm0, %xmm0
    vsubss %xmm10, %xmm0, %xmm0
    vmovss %xmm0, 0(%rdx)

    vmovups 96(%r11), %ymm9
    vmulps %ymm8, %ymm9, %ymm10
    vhaddps %ymm10, %ymm10, %ymm10
    vhaddps %ymm10, %ymm10, %ymm10
    vextractf128 $1, %ymm10, %xmm11
    vaddss %xmm11, %xmm10, %xmm10
    vmovss 4(%rcx), %xmm0
    vmulss .Lminus_one(%rip), %xmm0, %xmm0
    vsubss %xmm10, %xmm0, %xmm0
    vmovss %xmm0, 4(%rdx)

    vmovups 160(%r11), %ymm9
    vmulps %ymm8, %ymm9, %ymm10
    vhaddps %ymm10, %ymm10, %ymm10
    vhaddps %ymm10, %ymm10, %ymm10
    vextractf128 $1, %ymm10, %xmm11
    vaddss %xmm11, %xmm10, %xmm10
    vmovss 8(%rcx), %xmm0
    vmulss .Lminus_one(%rip), %xmm0, %xmm0
    vsubss %xmm10, %xmm0, %xmm0
    vmovss %xmm0, 8(%rdx)

    vmovups 224(%r11), %ymm9
    vmulps %ymm8, %ymm9, %ymm10
    vhaddps %ymm10, %ymm10, %ymm10
    vhaddps %ymm10, %ymm10, %ymm10
    vextractf128 $1, %ymm10, %xmm11
    vaddss %xmm11, %xmm10, %xmm10
    vmovss 12(%rcx), %xmm0
    vmulss .Lminus_one(%rip), %xmm0, %xmm0
    vsubss %xmm10, %xmm0, %xmm0
    vmovss %xmm0, 12(%rdx)

    vmovups 288(%r11), %ymm9
    vmulps %ymm8, %ymm9, %ymm10
    vhaddps %ymm10, %ymm10, %ymm10
    vhaddps %ymm10, %ymm10, %ymm10
    vextractf128 $1, %ymm10, %xmm11
    vaddss %xmm11, %xmm10, %xmm10
    vmovss 16(%rcx), %xmm0
    vmulss .Lminus_one(%rip), %xmm0, %xmm0
    vsubss %xmm10, %xmm0, %xmm0
    vmovss %xmm0, 16(%rdx)

    vmovups 352(%r11), %ymm9
    vmulps %ymm8, %ymm9, %ymm10
    vhaddps %ymm10, %ymm10, %ymm10
    vhaddps %ymm10, %ymm10, %ymm10
    vextractf128 $1, %ymm10, %xmm11
    vaddss %xmm11, %xmm10, %xmm10
    vmovss 20(%rcx), %xmm0
    vmulss .Lminus_one(%rip), %xmm0, %xmm0
    vsubss %xmm10, %xmm0, %xmm0
    vmovss %xmm0, 20(%rdx)

    vmovups 416(%r11), %ymm9
    vmulps %ymm8, %ymm9, %ymm10
    vhaddps %ymm10, %ymm10, %ymm10
    vhaddps %ymm10, %ymm10, %ymm10
    vextractf128 $1, %ymm10, %xmm11
    vaddss %xmm11, %xmm10, %xmm10
    vmovss 24(%rcx), %xmm0
    vmulss .Lminus_one(%rip), %xmm0, %xmm0
    vsubss %xmm10, %xmm0, %xmm0
    vmovss %xmm0, 24(%rdx)

    vmovups 480(%r11), %ymm9
    vmulps %ymm8, %ymm9, %ymm10
    vhaddps %ymm10, %ymm10, %ymm10
    vhaddps %ymm10, %ymm10, %ymm10
    vextractf128 $1, %ymm10, %xmm11
    vaddss %xmm11, %xmm10, %xmm10
    vmovss 28(%rcx), %xmm0
    vmulss .Lminus_one(%rip), %xmm0, %xmm0
    vsubss %xmm10, %xmm0, %xmm0
    vmovss %xmm0, 28(%rdx)

    TRSV16_DIAG_STEP_8_FROM_Z 7
    TRSV16_DIAG_STEP_8_FROM_Z 6
    TRSV16_DIAG_STEP_8_FROM_Z 5
    TRSV16_DIAG_STEP_8_FROM_Z 4
    TRSV16_DIAG_STEP_8_FROM_Z 3
    TRSV16_DIAG_STEP_8_FROM_Z 2
    TRSV16_DIAG_STEP_8_FROM_Z 1
    TRSV16_DIAG_STEP_8_FROM_Z 0

    testq %r8, %r8
    jz .Ltrsv16_end_block

    movq %r10, %rdx
    movq %r13, %rdi
    movq %r8, %r9

    leaq (%r14, %r8, 4), %rcx
    vmovups (%rcx), %ymm8
    vmovups 32(%rcx), %ymm9

.Ltrsv16_update_top_loop:
    vmovups (%rdx), %ymm0
    vmovups 32(%rdx), %ymm1
    vmulps %ymm8, %ymm0, %ymm2
    vfmadd231ps %ymm9, %ymm1, %ymm2

    vhaddps %ymm2, %ymm2, %ymm2
    vhaddps %ymm2, %ymm2, %ymm2
    vextractf128 $1, %ymm2, %xmm3
    vaddss %xmm3, %xmm2, %xmm2

    vmovss (%rdi), %xmm3
    vaddss %xmm2, %xmm3, %xmm3
    vmovss %xmm3, (%rdi)

    addq $64, %rdx
    addq $4, %rdi
    decq %r9
    jnz .Ltrsv16_update_top_loop

.Ltrsv16_end_block:
    decq %rbp
    jns .Ltrsv16_block_loop

    vbroadcastss .Lminus_one(%rip), %ymm12
    xorq %rbx, %rbx

.Ltrsv16_neg_loop:
    cmpq %r12, %rbx
    jge .Ltrsv16_done

    vmovups (%r14, %rbx, 4), %ymm0
    vmovups 32(%r14, %rbx, 4), %ymm1
    vmulps %ymm12, %ymm0, %ymm0
    vmulps %ymm12, %ymm1, %ymm1
    vmovups %ymm0, (%r14, %rbx, 4)
    vmovups %ymm1, 32(%r14, %rbx, 4)

    addq $16, %rbx
    jmp .Ltrsv16_neg_loop

.Ltrsv16_done:
    vzeroupper
    addq $8, %rsp
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbp
    popq %rbx
    ret

    .size trsv_lower_t_th16, .-trsv_lower_t_th16

# ============================================================================
# trsv_lower_n_th16(y, x, L, n)
# Solves L x = y for TH=16.
# ============================================================================
    .global trsv_lower_n_th16
    .type trsv_lower_n_th16, @function
trsv_lower_n_th16:
    pushq %rbx
    pushq %rbp
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15

    movq %rcx, %r12              # n
    movq %rdi, %r13              # y
    movq %rsi, %r14              # x
    movq %rdx, %r15              # L

    testq %r12, %r12
    je .Ltrsvn16_done

    movq %r12, %rbp
    shrq $4, %rbp                # ntiles
    jz .Ltrsvn16_done

    movq %r12, %r9
    shlq $6, %r9                 # row-strip stride bytes = n*64

    xorq %rbx, %rbx              # b = 0
.Ltrsvn16_block_loop:
    cmpq %rbp, %rbx
    jge .Ltrsvn16_done

    movq %rbx, %r8
    shlq $4, %r8                 # start = b*16

    leaq (%r14, %r8, 4), %rdx    # x_local
    leaq (%r13, %r8, 4), %rcx    # y_local

    vmovups (%rcx), %ymm0
    vmovups 32(%rcx), %ymm1

    testq %r8, %r8
    jz .Ltrsvn16_skip_prev

    movq %rbx, %rax
    imulq %r9, %rax
    leaq (%r15, %rax), %r10      # block-row base (16 x n view)

    xorq %r11, %r11              # c = 0
.Ltrsvn16_prev_loop:
    cmpq %r8, %r11
    jge .Ltrsvn16_skip_prev

    vbroadcastss (%r14, %r11, 4), %ymm2
    movq %r11, %rax
    shlq $6, %rax
    vmovups (%r10, %rax), %ymm3
    vmovups 32(%r10, %rax), %ymm4
    vfnmadd231ps %ymm3, %ymm2, %ymm0
    vfnmadd231ps %ymm4, %ymm2, %ymm1

    incq %r11
    jmp .Ltrsvn16_prev_loop

.Ltrsvn16_skip_prev:
    vmovups %ymm0, (%rdx)
    vmovups %ymm1, 32(%rdx)

    # Diagonal block pointer
    movq %rbx, %rax
    imulq %r9, %rax
    leaq (%r15, %rax), %r10
    movq %r8, %rax
    shlq $6, %rax
    addq %rax, %r10

    # --------------------------------------------------------------------
    # Diagonal 16x16 solve split in 8x8 + vector update + 8x8
    # --------------------------------------------------------------------

    # Step 1: solve upper-left 8x8 (k=0..7)
    xorq %r11, %r11
.Ltrsvn16_diag_top_k_loop:
    cmpq $8, %r11
    jge .Ltrsvn16_diag_mid_update

    vmovss (%rdx, %r11, 4), %xmm0
    xorq %rax, %rax
.Ltrsvn16_diag_top_j_loop:
    cmpq %r11, %rax
    jge .Ltrsvn16_diag_top_apply

    movq %rax, %rcx
    shlq $6, %rcx
    leaq (%r10, %rcx), %rcx
    vmovss (%rcx, %r11, 4), %xmm1
    vmovss (%rdx, %rax, 4), %xmm2
    vfnmadd231ss %xmm1, %xmm2, %xmm0

    incq %rax
    jmp .Ltrsvn16_diag_top_j_loop

.Ltrsvn16_diag_top_apply:
    movq %r11, %rcx
    shlq $6, %rcx
    leaq (%r10, %rcx), %rcx
    vmovss (%rcx, %r11, 4), %xmm1
    vmulss %xmm1, %xmm0, %xmm0
    vmovss %xmm0, (%rdx, %r11, 4)

    incq %r11
    jmp .Ltrsvn16_diag_top_k_loop

    # Step 2: vectorized update of lower half (rows 8..15) with cols 0..7
.Ltrsvn16_diag_mid_update:
    vmovups 32(%rdx), %ymm0
    xorq %r11, %r11
.Ltrsvn16_diag_mid_j_loop:
    cmpq $8, %r11
    jge .Ltrsvn16_diag_mid_store

    vbroadcastss (%rdx, %r11, 4), %ymm1
    movq %r11, %rax
    shlq $6, %rax
    vmovups 32(%r10, %rax), %ymm2
    vfnmadd231ps %ymm2, %ymm1, %ymm0

    incq %r11
    jmp .Ltrsvn16_diag_mid_j_loop

.Ltrsvn16_diag_mid_store:
    vmovups %ymm0, 32(%rdx)

    # Step 3: solve lower-right 8x8 (k=8..15)
    movq $8, %r11
.Ltrsvn16_diag_bot_k_loop:
    cmpq $16, %r11
    jge .Ltrsvn16_next_block

    vmovss (%rdx, %r11, 4), %xmm0
    movq $8, %rax
.Ltrsvn16_diag_bot_j_loop:
    cmpq %r11, %rax
    jge .Ltrsvn16_diag_bot_apply

    movq %rax, %rcx
    shlq $6, %rcx
    leaq (%r10, %rcx), %rcx
    vmovss (%rcx, %r11, 4), %xmm1
    vmovss (%rdx, %rax, 4), %xmm2
    vfnmadd231ss %xmm1, %xmm2, %xmm0

    incq %rax
    jmp .Ltrsvn16_diag_bot_j_loop

.Ltrsvn16_diag_bot_apply:
    movq %r11, %rcx
    shlq $6, %rcx
    leaq (%r10, %rcx), %rcx
    vmovss (%rcx, %r11, 4), %xmm1
    vmulss %xmm1, %xmm0, %xmm0
    vmovss %xmm0, (%rdx, %r11, 4)

    incq %r11
    jmp .Ltrsvn16_diag_bot_k_loop

.Ltrsvn16_next_block:
    incq %rbx
    jmp .Ltrsvn16_block_loop

.Ltrsvn16_done:
    vzeroupper
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbp
    popq %rbx
    ret
    .size trsv_lower_n_th16, .-trsv_lower_n_th16

# ============================================================================
# trsv_lower_t_th8(y, x, L, n)
# Solves L^T x = y for TH=8.
# ============================================================================
    .global trsv_lower_t_th8
    .type trsv_lower_t_th8, @function
trsv_lower_t_th8:
    pushq %rbx
    pushq %rbp
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15

    movq %rcx, %r12              # n
    movq %rdi, %r13              # y (updated)
    movq %rsi, %r14              # x
    movq %rdx, %r15              # L

    testq %r12, %r12
    je .Ltrsvt8_done

    movq %r12, %rbp
    shrq $3, %rbp
    jz .Ltrsvt8_done
    decq %rbp                    # b = ntiles-1

    movq %r12, %r9
    shlq $5, %r9                 # strip stride bytes = n*32

.Ltrsvt8_block_loop:
    movq %rbp, %r8
    shlq $3, %r8                 # start = b*8

    movq %rbp, %rax
    imulq %r9, %rax
    leaq (%r15, %rax), %r10      # strip base (n x 8, row-major view)

    movq %r8, %rax
    shlq $5, %rax
    leaq (%r10, %rax), %rsi      # diagonal 8x8 base

    leaq (%r14, %r8, 4), %rdx    # x_local
    leaq (%r13, %r8, 4), %rcx    # y_local
    vmovups (%rcx), %ymm0
    vmovups %ymm0, (%rdx)

    movq $7, %r11
.Ltrsvt8_diag_k_loop:
    vmovss (%rdx, %r11, 4), %xmm0

    movq %r11, %rax
    incq %rax
.Ltrsvt8_diag_j_loop:
    cmpq $8, %rax
    jge .Ltrsvt8_apply_diag

    movq %r11, %rcx
    shlq $5, %rcx
    leaq (%rcx, %rax, 4), %rcx
    vmovss (%rsi, %rcx), %xmm1
    vmovss (%rdx, %rax, 4), %xmm2
    vfnmadd231ss %xmm1, %xmm2, %xmm0

    incq %rax
    jmp .Ltrsvt8_diag_j_loop

.Ltrsvt8_apply_diag:
    movq %r11, %rcx
    shlq $5, %rcx
    leaq (%rcx, %r11, 4), %rcx
    vmovss (%rsi, %rcx), %xmm1
    vmulss %xmm1, %xmm0, %xmm0
    vmovss %xmm0, (%rdx, %r11, 4)

    decq %r11
    jns .Ltrsvt8_diag_k_loop

    testq %r8, %r8
    jz .Ltrsvt8_next_block

    vmovups (%rdx), %ymm8
    movq %r10, %rax
    movq %r13, %rdi
    movq %r8, %r11

.Ltrsvt8_update_top_loop:
    vmovups (%rax), %ymm0
    vmulps %ymm8, %ymm0, %ymm1
    vhaddps %ymm1, %ymm1, %ymm1
    vhaddps %ymm1, %ymm1, %ymm1
    vextractf128 $1, %ymm1, %xmm2
    vaddss %xmm2, %xmm1, %xmm1

    vmovss (%rdi), %xmm2
    vsubss %xmm1, %xmm2, %xmm2
    vmovss %xmm2, (%rdi)

    addq $32, %rax
    addq $4, %rdi
    decq %r11
    jnz .Ltrsvt8_update_top_loop

.Ltrsvt8_next_block:
    decq %rbp
    jns .Ltrsvt8_block_loop

.Ltrsvt8_done:
    vzeroupper
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbp
    popq %rbx
    ret
    .size trsv_lower_t_th8, .-trsv_lower_t_th8

# ============================================================================
# trsv_lower_n_th8(y, x, L, n)
# Solves L x = y for TH=8.
# ============================================================================
    .global trsv_lower_n_th8
    .type trsv_lower_n_th8, @function
trsv_lower_n_th8:
    pushq %rbx
    pushq %rbp
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15

    movq %rcx, %r12              # n
    movq %rdi, %r13              # y
    movq %rsi, %r14              # x
    movq %rdx, %r15              # L

    testq %r12, %r12
    je .Ltrsvn8_done

    movq %r12, %rbp
    shrq $3, %rbp                # ntiles
    jz .Ltrsvn8_done

    movq %r12, %r9
    shlq $5, %r9                 # row-strip stride bytes = n*32

    xorq %rbx, %rbx              # b = 0
.Ltrsvn8_block_loop:
    cmpq %rbp, %rbx
    jge .Ltrsvn8_done

    movq %rbx, %r8
    shlq $3, %r8                 # start = b*8

    leaq (%r14, %r8, 4), %rdx    # x_local
    leaq (%r13, %r8, 4), %rcx    # y_local
    vmovups (%rcx), %ymm0

    testq %r8, %r8
    jz .Ltrsvn8_skip_prev

    movq %rbx, %rax
    imulq %r9, %rax
    leaq (%r15, %rax), %r10      # block-row base (8 x n view)

    xorq %r11, %r11              # c = 0
.Ltrsvn8_prev_loop:
    cmpq %r8, %r11
    jge .Ltrsvn8_skip_prev

    vbroadcastss (%r14, %r11, 4), %ymm2
    movq %r11, %rax
    shlq $5, %rax
    vmovups (%r10, %rax), %ymm3
    vfnmadd231ps %ymm3, %ymm2, %ymm0

    incq %r11
    jmp .Ltrsvn8_prev_loop

.Ltrsvn8_skip_prev:
    vmovups %ymm0, (%rdx)

    # Diagonal block pointer
    movq %rbx, %rax
    imulq %r9, %rax
    leaq (%r15, %rax), %r10
    movq %r8, %rax
    shlq $5, %rax
    addq %rax, %r10

    xorq %r11, %r11              # k = 0..7
.Ltrsvn8_diag_k_loop:
    cmpq $8, %r11
    jge .Ltrsvn8_next_block

    vmovss (%rdx, %r11, 4), %xmm0

    xorq %rax, %rax              # j = 0..k-1
.Ltrsvn8_diag_j_loop:
    cmpq %r11, %rax
    jge .Ltrsvn8_apply_diag

    movq %rax, %rcx
    shlq $3, %rcx
    addq %r11, %rcx
    vmovss (%r10, %rcx, 4), %xmm1
    vmovss (%rdx, %rax, 4), %xmm2
    vfnmadd231ss %xmm1, %xmm2, %xmm0

    incq %rax
    jmp .Ltrsvn8_diag_j_loop

.Ltrsvn8_apply_diag:
    movq %r11, %rcx
    shlq $3, %rcx
    addq %r11, %rcx
    vmovss (%r10, %rcx, 4), %xmm1
    vmulss %xmm1, %xmm0, %xmm0
    vmovss %xmm0, (%rdx, %r11, 4)

    incq %r11
    jmp .Ltrsvn8_diag_k_loop

.Ltrsvn8_next_block:
    incq %rbx
    jmp .Ltrsvn8_block_loop

.Ltrsvn8_done:
    vzeroupper
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbp
    popq %rbx
    ret
    .size trsv_lower_n_th8, .-trsv_lower_n_th8

.section .rodata
.align 4
.Lminus_one:
    .long 0xbf800000

.section .note.GNU-stack,"",@progbits
