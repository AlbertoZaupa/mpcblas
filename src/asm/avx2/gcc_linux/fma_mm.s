.section .text
    .global s_fma_mm_nt_8x8_th8
    .type s_fma_mm_nt_8x8_th8, @function

s_fma_mm_nt_8x8_th8:
    testq %r8, %r8
    je .L_s8_avx_ret
    testq %r9, %r9
    je .L_s8_avx_ret
    movq 8(%rsp), %rax
    testq %rax, %rax
    je .L_s8_avx_hybrid
    movq %r8, %r10
    orq %r9, %r10
    testq $7, %r10
    jne .L_s8_avx_hybrid
    jmp s_fma_mm_nt_8x8_th8_core

.L_s8_avx_ret:
    ret

.L_s8_avx_hybrid:
    pushq %rbx
    pushq %rbp
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15

    movq %rdi, %r12        # dst row-tile pointer
    movq %rsi, %r13        # C row-tile pointer
    movq %rdx, %r14        # A row-tile pointer
    movq %rcx, %r15        # B base pointer
    movq %r8, %rbx         # rows remaining
    movq %r9, %rbp         # m

.L_s8_h_row:
    cmpq $8, %rbx
    jb .L_s8_h_tail_row

    movq %rbp, %r10
    andq $-8, %r10         # full_m
    movq 56(%rsp), %r11    # k
    testq %r11, %r11
    je .L_s8_h_full_row_edge_all
    testq %r10, %r10
    je .L_s8_h_full_row_edge_all

    movq %r12, %rdi
    movq %r13, %rsi
    movq %r14, %rdx
    movq %r15, %rcx
    movq $8, %r8
    movq %r10, %r9
    pushq %r11
    call s_fma_mm_nt_8x8_th8_core
    addq $8, %rsp

    movq %rbp, %r10
    andq $-8, %r10
    movq 56(%rsp), %r11
    cmpq %rbp, %r10
    je .L_s8_h_row_done

    movq %r10, %rax
    shlq $5, %rax
    leaq (%r12, %rax), %rdi
    leaq (%r13, %rax), %rsi
    movq %r10, %rax
    imulq %r11, %rax
    shlq $2, %rax
    leaq (%r15, %rax), %rcx
    movq %r14, %rdx
    movq $8, %r8
    movq %rbp, %r9
    subq %r10, %r9
    pushq %r11
    call .L_s_fma_mm_nt_edge_th8_avx
    addq $8, %rsp
    jmp .L_s8_h_row_done

.L_s8_h_full_row_edge_all:
    movq %r12, %rdi
    movq %r13, %rsi
    movq %r14, %rdx
    movq %r15, %rcx
    movq $8, %r8
    movq %rbp, %r9
    pushq %r11
    call .L_s_fma_mm_nt_edge_th8_avx
    addq $8, %rsp

.L_s8_h_row_done:
    movq %rbp, %rax
    shlq $5, %rax
    addq %rax, %r12
    addq %rax, %r13
    movq 56(%rsp), %rax
    shlq $5, %rax
    addq %rax, %r14
    subq $8, %rbx
    ja .L_s8_h_row
    jmp .L_s8_h_done

.L_s8_h_tail_row:
    testq %rbx, %rbx
    je .L_s8_h_done
    movq %rbp, %r10
    andq $-8, %r10
    movq 56(%rsp), %r11
    testq %r11, %r11
    je .L_s8_h_tail_row_edge_all
    testq %r10, %r10
    je .L_s8_h_tail_row_edge_all

    movq %r12, %rdi
    movq %r13, %rsi
    movq %r14, %rdx
    movq %r15, %rcx
    movq $8, %r8
    movq %r10, %r9
    pushq %r11
    call s_fma_mm_nt_8x8_th8_core
    addq $8, %rsp

    movq %rbp, %r10
    andq $-8, %r10
    movq 56(%rsp), %r11
    cmpq %rbp, %r10
    je .L_s8_h_done

    movq %r10, %rax
    shlq $5, %rax
    leaq (%r12, %rax), %rdi
    leaq (%r13, %rax), %rsi
    movq %r10, %rax
    imulq %r11, %rax
    shlq $2, %rax
    leaq (%r15, %rax), %rcx
    movq %r14, %rdx
    movq %rbx, %r8
    movq %rbp, %r9
    subq %r10, %r9
    pushq %r11
    call .L_s_fma_mm_nt_edge_th8_avx
    addq $8, %rsp
    jmp .L_s8_h_done

.L_s8_h_tail_row_edge_all:
    movq %r12, %rdi
    movq %r13, %rsi
    movq %r14, %rdx
    movq %r15, %rcx
    movq %rbx, %r8
    movq %rbp, %r9
    pushq %r11
    call .L_s_fma_mm_nt_edge_th8_avx
    addq $8, %rsp

.L_s8_h_done:
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbp
    popq %rbx
    vzeroupper
    ret

s_fma_mm_nt_8x8_th8_core:
    # rdi = dst
    # rsi = C (additive input)
    # rdx = A
    # rcx = B (to be transposed during operation)
    # r8 = n 
    # r9 = m
    # [rsp+8] = k

    pushq %r12
    pushq %r13
    pushq %r14

    # Remap args to legacy register roles; keep additive input pointer in r12
    movq %rsi, %r12
    movq %rdx, %rsi
    movq %rcx, %rdx
    movq %r8, %rcx
    movq %r9, %r8
    movq 32(%rsp), %r9
    
    # We will store in rcx the "barrier" pointer
    # for C, and in r8 the barrier pointer for B.
    imulq %r8, %rcx
    shl $2, %rcx
    addq %rdi, %rcx

    imulq %r9, %r8
    shl $2, %r8
    addq %rdx, %r8

    # r13 = full A/B tile stride, r14 = tail k count, r9 = unrolled k bytes.
    movq %r9, %r13
    shl $5, %r13
    movq %r9, %r14
    andq $3, %r14
    andq $-4, %r9
    shl $2, %r9

    # Loop over rows of C and A.
.RowloopA:
    # Store in r10 the pointer to B.
    movq %rdx, %r10

    # Now we start looping over the block-row of C,
    # or in other words over tiles of B.
.RowloopB:
    # Load 8x8 block of C into registers.
    vmovaps (%r12), %ymm0
    vmovaps 32(%r12), %ymm1
    vmovaps 64(%r12), %ymm2
    vmovaps 96(%r12), %ymm3
    vmovaps 128(%r12), %ymm4
    vmovaps 160(%r12), %ymm5
    vmovaps 192(%r12), %ymm6
    vmovaps 224(%r12), %ymm7

    # Set up innermost loop. 
    # rax will hold the index over k.
    # r11 will hold the pointer to A.
    movq $0, %rax
    movq %rsi, %r11
    testq %r9, %r9
    je .Ktail_start_s8
.Kloop_unrolled_4:
    # Perfmorm ymm[0:7] += A * B'
    vmovaps (%r11), %ymm8
    vbroadcastss (%r10), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm0
    vbroadcastss 4(%r10), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm1
    vbroadcastss 8(%r10), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm2
    vbroadcastss 12(%r10), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm3
    vbroadcastss 16(%r10), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm4
    vbroadcastss 20(%r10), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm5
    vbroadcastss 24(%r10), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm6
    vbroadcastss 28(%r10), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm7

    # Perfmorm ymm[0:7] += A * B'
    vmovaps 32(%r11), %ymm8
    vbroadcastss 32(%r10), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm0
    vbroadcastss 36(%r10), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm1
    vbroadcastss 40(%r10), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm2
    vbroadcastss 44(%r10), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm3
    vbroadcastss 48(%r10), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm4
    vbroadcastss 52(%r10), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm5
    vbroadcastss 56(%r10), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm6
    vbroadcastss 60(%r10), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm7

    # Perfmorm ymm[0:7] += A * B'
    vmovaps 64(%r11), %ymm8
    vbroadcastss 64(%r10), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm0
    vbroadcastss 68(%r10), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm1
    vbroadcastss 72(%r10), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm2
    vbroadcastss 76(%r10), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm3
    vbroadcastss 80(%r10), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm4
    vbroadcastss 84(%r10), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm5
    vbroadcastss 88(%r10), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm6
    vbroadcastss 92(%r10), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm7

    # Perfmorm ymm[0:7] += A * B'
    vmovaps 96(%r11), %ymm8
    vbroadcastss 96(%r10), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm0
    vbroadcastss 100(%r10), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm1
    vbroadcastss 104(%r10), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm2
    vbroadcastss 108(%r10), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm3
    vbroadcastss 112(%r10), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm4
    vbroadcastss 116(%r10), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm5
    vbroadcastss 120(%r10), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm6
    vbroadcastss 124(%r10), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm7

    # Increment pointers to A and B, as well as k
    addq $128, %r10
    addq $128, %r11
    addq $16, %rax # rax = 4 (unroll stride) * 4 (to comply with k rescaling)
    cmpq %rax, %r9
    jne .Kloop_unrolled_4 

.Ktail_start_s8:
    movq %r14, %rax
    testq %rax, %rax
    je .Kloop_done_s8

.Ktail_s8:
    vmovaps (%r11), %ymm8
    vbroadcastss (%r10), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm0
    vbroadcastss 4(%r10), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm1
    vbroadcastss 8(%r10), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm2
    vbroadcastss 12(%r10), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm3
    vbroadcastss 16(%r10), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm4
    vbroadcastss 20(%r10), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm5
    vbroadcastss 24(%r10), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm6
    vbroadcastss 28(%r10), %ymm9
    vfmadd231ps %ymm8, %ymm9, %ymm7

    addq $32, %r10
    addq $32, %r11
    decq %rax
    jne .Ktail_s8

.Kloop_done_s8:

    # Exiting the K-loop, we store C and increment
    # it's pointer.
    vmovaps %ymm0, (%rdi)
    vmovaps %ymm1, 32(%rdi)
    vmovaps %ymm2, 64(%rdi)
    vmovaps %ymm3, 96(%rdi)
    vmovaps %ymm4, 128(%rdi)
    vmovaps %ymm5, 160(%rdi)
    vmovaps %ymm6, 192(%rdi)
    vmovaps %ymm7, 224(%rdi)
    addq $256, %rdi
    addq $256, %r12

    # We check if we reached the end of B,
    # and if so move to the next row.
    cmpq %r10, %r8
    jne .RowloopB

    # Increment pointer to A, then
    # check if we reached end of C
    addq %r13, %rsi
    cmpq %rdi, %rcx
    jne .RowloopA
    popq %r14
    popq %r13
    popq %r12
    vzeroupper
    ret

    .size s_fma_mm_nt_8x8_th8, .-s_fma_mm_nt_8x8_th8

# ============================================================================
# 16×4 Microkernel for TH=16 storage
#
# Computes C[16×4] += A[16×k] @ B[4×k].T with TH=16 tiled storage
#
# For TH=16: 16 rows = 1 tile (perfect match!)
# Each A column load = 2 YMM vectors (16 floats)
# Each B tile is 16 columns, we use 4 at a time
#
# Accumulators: ymm0-3 (C rows 0-7), ymm4-7 (C rows 8-15)
# A vectors: ymm8, ymm9
# Broadcast: ymm10
#
# REQUIRES: n divisible by 16, m divisible by 4
# ============================================================================
    .global s_fma_mm_nt_16x4_th16
    .type s_fma_mm_nt_16x4_th16, @function

s_fma_mm_nt_16x4_th16:
    testq %r8, %r8
    je .L_s16_avx_ret
    testq %r9, %r9
    je .L_s16_avx_ret
    movq 8(%rsp), %rax
    movq %r8, %r10
    orq %r9, %r10
    testq $15, %r10
    jne .L_s16_avx_hybrid
    jmp s_fma_mm_nt_16x4_th16_core

.L_s16_avx_ret:
    ret

.L_s16_avx_hybrid:
    pushq %rbx
    pushq %rbp
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15

    movq %rdi, %r12        # dst row-tile pointer
    movq %rsi, %r13        # C row-tile pointer
    movq %rdx, %r14        # A row-tile pointer
    movq %rcx, %r15        # B base pointer
    movq %r8, %rbx         # rows remaining
    movq %r9, %rbp         # m

.L_s16_h_row:
    cmpq $16, %rbx
    jb .L_s16_h_tail_row

    movq %rbp, %r10
    andq $-16, %r10        # full_m
    movq 56(%rsp), %r11    # k
    testq %r10, %r10
    je .L_s16_h_full_row_edge_all

    movq %r12, %rdi
    movq %r13, %rsi
    movq %r14, %rdx
    movq %r15, %rcx
    movq $16, %r8
    movq %r10, %r9
    pushq %r11
    call s_fma_mm_nt_16x4_th16_core
    addq $8, %rsp

    movq %rbp, %r10
    andq $-16, %r10
    movq 56(%rsp), %r11
    cmpq %rbp, %r10
    je .L_s16_h_row_done

    movq %r10, %rax
    shlq $6, %rax
    leaq (%r12, %rax), %rdi
    leaq (%r13, %rax), %rsi
    movq %r10, %rax
    imulq %r11, %rax
    shlq $2, %rax
    leaq (%r15, %rax), %rcx
    movq %r14, %rdx
    movq $16, %r8
    movq %rbp, %r9
    subq %r10, %r9
    pushq %r11
    call .L_s_fma_mm_nt_edge_th16_avx
    addq $8, %rsp
    jmp .L_s16_h_row_done

.L_s16_h_full_row_edge_all:
    movq %r12, %rdi
    movq %r13, %rsi
    movq %r14, %rdx
    movq %r15, %rcx
    movq $16, %r8
    movq %rbp, %r9
    pushq %r11
    call .L_s_fma_mm_nt_edge_th16_avx
    addq $8, %rsp

.L_s16_h_row_done:
    movq %rbp, %rax
    shlq $6, %rax
    addq %rax, %r12
    addq %rax, %r13
    movq 56(%rsp), %rax
    shlq $6, %rax
    addq %rax, %r14
    subq $16, %rbx
    ja .L_s16_h_row
    jmp .L_s16_h_done

.L_s16_h_tail_row:
    testq %rbx, %rbx
    je .L_s16_h_done
    movq 56(%rsp), %r11
    movq %r12, %rdi
    movq %r13, %rsi
    movq %r14, %rdx
    movq %r15, %rcx
    movq %rbx, %r8
    movq %rbp, %r9
    pushq %r11
    call .L_s_fma_mm_nt_edge_th16_avx
    addq $8, %rsp

.L_s16_h_done:
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbp
    popq %rbx
    vzeroupper
    ret

s_fma_mm_nt_16x4_th16_core:
    # New ABI:
    # rdi = dst, rsi = C, rdx = A, rcx = B, r8 = n, r9 = m, [rsp+8] = k
    # No pre-copy: accumulators are loaded from C and stored to dst.
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    pushq %rbx
    
    # rdi = dst, rsi = C, rdx = A, rcx = B, r8 = n, r9 = m, [rsp+8] = k
    subq $16, %rsp

    # Save additive input pointer (C) and remap args to legacy register roles.
    movq %rsi, (%rsp)
    movq %rdx, %rsi
    movq %rcx, %rdx
    movq %r8, %rcx
    movq %r9, %r8
    movq 64(%rsp), %r9
    
    # r12 = A tile stride = k * 64 (TH=16, 16 floats per column = 64 bytes)
    movq %r9, %r12
    shl $6, %r12
    movq %r9, %rax
    andq $3, %rax
    movq %rax, 8(%rsp)
    
    # r14 = m (for column loop)
    movq %r8, %r14
    
    # rbx = C_end = C + n * m * 4
    imulq %r8, %rcx
    shl $2, %rcx
    leaq (%rdi, %rcx, 1), %rbx  # rbx = C_end
    
    # r15 = floor(k / 4) * 4 * 64 (for the unrolled K loop)
    movq %r9, %r15
    andq $-4, %r15
    shl $6, %r15

.RowloopA_16x4_th16:
    movq %rdx, %r10         # B tile pointer
    movq %rdi, %r11         # C pointer for this row block
    xorq %r8, %r8           # Column counter

.TileLoop_16x4_th16:
    # ---------------------------------------------------------------------
    # Subtile 0 (rows 0-3 of B tile)
    # ---------------------------------------------------------------------
    leaq 0(%r10), %rcx
    # Load 16×4 C block (in TH=16 layout: each column is 64 bytes contiguous)
    movq (%rsp), %rax
    vmovaps (%rax), %ymm0           # C[0:8, col+0]
    vmovaps 32(%rax), %ymm4         # C[8:16, col+0]
    vmovaps 64(%rax), %ymm1         # C[0:8, col+1]
    vmovaps 96(%rax), %ymm5         # C[8:16, col+1]
    vmovaps 128(%rax), %ymm2        # C[0:8, col+2]
    vmovaps 160(%rax), %ymm6        # C[8:16, col+2]
    vmovaps 192(%rax), %ymm3        # C[0:8, col+3]
    vmovaps 224(%rax), %ymm7        # C[8:16, col+3]

	    leaq (%rcx, %r15, 1), %rax       # rax = B end pointer for this subtile
	    movq %rsi, %r13                  # r13 = A pointer
	    cmpq %rax, %rcx
	    je .Ktail_16x4_th16_s0_start

	.Kloop_16x4_th16_s0:
    # k + 0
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

    # k + 1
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

    # k + 2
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

    # k + 3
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

    addq $256, %r13                  # A += 4 * 64
	    addq $256, %rcx                  # B += 4 * 64
	    cmpq %rax, %rcx                  # Compare with B end
	    jb .Kloop_16x4_th16_s0

.Ktail_16x4_th16_s0_start:
	    movq 8(%rsp), %rax
	    testq %rax, %rax
	    je .Kdone_16x4_th16_s0

.Ktail_16x4_th16_s0:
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
	    addq $64, %r13
	    addq $64, %rcx
	    decq %rax
	    jne .Ktail_16x4_th16_s0

.Kdone_16x4_th16_s0:

    # Store C
    vmovaps %ymm0, (%r11)
    vmovaps %ymm4, 32(%r11)
    vmovaps %ymm1, 64(%r11)
    vmovaps %ymm5, 96(%r11)
    vmovaps %ymm2, 128(%r11)
    vmovaps %ymm6, 160(%r11)
    vmovaps %ymm3, 192(%r11)
    vmovaps %ymm7, 224(%r11)

    addq $256, %r11                 # C += 4 cols * 64 bytes
    addq $256, (%rsp)

    # ---------------------------------------------------------------------
    # Subtile 1 (rows 4-7 of B tile)
    # ---------------------------------------------------------------------
    leaq 16(%r10), %rcx
    movq (%rsp), %rax
    vmovaps (%rax), %ymm0
    vmovaps 32(%rax), %ymm4
    vmovaps 64(%rax), %ymm1
    vmovaps 96(%rax), %ymm5
    vmovaps 128(%rax), %ymm2
    vmovaps 160(%rax), %ymm6
    vmovaps 192(%rax), %ymm3
    vmovaps 224(%rax), %ymm7

	    leaq (%rcx, %r15, 1), %rax
	    movq %rsi, %r13
	    cmpq %rax, %rcx
	    je .Ktail_16x4_th16_s1_start

	.Kloop_16x4_th16_s1:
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

	    addq $256, %r13
	    addq $256, %rcx
	    cmpq %rax, %rcx
	    jb .Kloop_16x4_th16_s1

.Ktail_16x4_th16_s1_start:
	    movq 8(%rsp), %rax
	    testq %rax, %rax
	    je .Kdone_16x4_th16_s1

.Ktail_16x4_th16_s1:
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
	    addq $64, %r13
	    addq $64, %rcx
	    decq %rax
	    jne .Ktail_16x4_th16_s1

.Kdone_16x4_th16_s1:

    vmovaps %ymm0, (%r11)
    vmovaps %ymm4, 32(%r11)
    vmovaps %ymm1, 64(%r11)
    vmovaps %ymm5, 96(%r11)
    vmovaps %ymm2, 128(%r11)
    vmovaps %ymm6, 160(%r11)
    vmovaps %ymm3, 192(%r11)
    vmovaps %ymm7, 224(%r11)

    addq $256, %r11
    addq $256, (%rsp)

    # ---------------------------------------------------------------------
    # Subtile 2 (rows 8-11 of B tile)
    # ---------------------------------------------------------------------
    leaq 32(%r10), %rcx
    movq (%rsp), %rax
    vmovaps (%rax), %ymm0
    vmovaps 32(%rax), %ymm4
    vmovaps 64(%rax), %ymm1
    vmovaps 96(%rax), %ymm5
    vmovaps 128(%rax), %ymm2
    vmovaps 160(%rax), %ymm6
    vmovaps 192(%rax), %ymm3
    vmovaps 224(%rax), %ymm7

	    leaq (%rcx, %r15, 1), %rax
	    movq %rsi, %r13
	    cmpq %rax, %rcx
	    je .Ktail_16x4_th16_s2_start

	.Kloop_16x4_th16_s2:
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

	    addq $256, %r13
	    addq $256, %rcx
	    cmpq %rax, %rcx
	    jb .Kloop_16x4_th16_s2

.Ktail_16x4_th16_s2_start:
	    movq 8(%rsp), %rax
	    testq %rax, %rax
	    je .Kdone_16x4_th16_s2

.Ktail_16x4_th16_s2:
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
	    addq $64, %r13
	    addq $64, %rcx
	    decq %rax
	    jne .Ktail_16x4_th16_s2

.Kdone_16x4_th16_s2:

    vmovaps %ymm0, (%r11)
    vmovaps %ymm4, 32(%r11)
    vmovaps %ymm1, 64(%r11)
    vmovaps %ymm5, 96(%r11)
    vmovaps %ymm2, 128(%r11)
    vmovaps %ymm6, 160(%r11)
    vmovaps %ymm3, 192(%r11)
    vmovaps %ymm7, 224(%r11)

    addq $256, %r11
    addq $256, (%rsp)

    # ---------------------------------------------------------------------
    # Subtile 3 (rows 12-15 of B tile)
    # ---------------------------------------------------------------------
    leaq 48(%r10), %rcx
    movq (%rsp), %rax
    vmovaps (%rax), %ymm0
    vmovaps 32(%rax), %ymm4
    vmovaps 64(%rax), %ymm1
    vmovaps 96(%rax), %ymm5
    vmovaps 128(%rax), %ymm2
    vmovaps 160(%rax), %ymm6
    vmovaps 192(%rax), %ymm3
    vmovaps 224(%rax), %ymm7

	    leaq (%rcx, %r15, 1), %rax
	    movq %rsi, %r13
	    cmpq %rax, %rcx
	    je .Ktail_16x4_th16_s3_start

	.Kloop_16x4_th16_s3:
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

	    addq $256, %r13
	    addq $256, %rcx
	    cmpq %rax, %rcx
	    jb .Kloop_16x4_th16_s3

.Ktail_16x4_th16_s3_start:
	    movq 8(%rsp), %rax
	    testq %rax, %rax
	    je .Kdone_16x4_th16_s3

.Ktail_16x4_th16_s3:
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
	    addq $64, %r13
	    addq $64, %rcx
	    decq %rax
	    jne .Ktail_16x4_th16_s3

.Kdone_16x4_th16_s3:

    vmovaps %ymm0, (%r11)
    vmovaps %ymm4, 32(%r11)
    vmovaps %ymm1, 64(%r11)
    vmovaps %ymm5, 96(%r11)
    vmovaps %ymm2, 128(%r11)
    vmovaps %ymm6, 160(%r11)
    vmovaps %ymm3, 192(%r11)
    vmovaps %ymm7, 224(%r11)

    addq $256, %r11
    addq $256, (%rsp)

    # Advance to next B tile (16 columns) and C block group
    addq %r12, %r10                 # B += k*64
    addq $16, %r8                   # columns += 16
    cmpq %r14, %r8
    jb .TileLoop_16x4_th16

    # Move to next 16-row block
    addq %r12, %rsi                 # A += k*64 (one TH=16 tile)
    movq %r11, %rdi                 # Update C base
    
    cmpq %rbx, %rdi                 # Compare C with C_end
    jb .RowloopA_16x4_th16
    
	    addq $16, %rsp
    popq %rbx
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    vzeroupper
    ret

    .size s_fma_mm_nt_16x4_th16, .-s_fma_mm_nt_16x4_th16

# ============================================================================
# 8x4 Microkernel for TH=8 storage, double precision
#
# Computes dst = C + A @ B.T for f64 matrices in TH=8 tiled storage.
# Each TH=8 output tile is handled as two 8x4 subtiles, matching the ARMv8
# implementation while using 256-bit AVX2 registers for rows 0:4 and 4:8.
# ============================================================================
    .macro DMM_8X4_KSTEP a0, a1, b0, b1, b2, b3
    vmovapd \a0(%r11), %ymm8
    vmovapd \a1(%r11), %ymm9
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

    .p2align 5
    .global d_fma_mm_nt_8x4_th8
    .type d_fma_mm_nt_8x4_th8, @function

d_fma_mm_nt_8x4_th8:
    testq %r8, %r8
    je .L_d8_avx_ret
    testq %r9, %r9
    je .L_d8_avx_ret
    movq 8(%rsp), %rax
    testq %rax, %rax
    je .L_d8_avx_hybrid
    movq %r8, %r10
    orq %r9, %r10
    testq $7, %r10
    jne .L_d8_avx_hybrid
    jmp d_fma_mm_nt_8x4_th8_core

.L_d8_avx_ret:
    ret

.L_d8_avx_hybrid:
    pushq %rbx
    pushq %rbp
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15

    movq %rdi, %r12        # dst row-tile pointer
    movq %rsi, %r13        # C row-tile pointer
    movq %rdx, %r14        # A row-tile pointer
    movq %rcx, %r15        # B base pointer
    movq %r8, %rbx         # rows remaining
    movq %r9, %rbp         # m

.L_d8_h_row:
    cmpq $8, %rbx
    jb .L_d8_h_tail_row

    movq %rbp, %r10
    andq $-8, %r10         # full_m
    movq 56(%rsp), %r11    # k
    testq %r11, %r11
    je .L_d8_h_full_row_edge_all
    testq %r10, %r10
    je .L_d8_h_full_row_edge_all

    movq %r12, %rdi
    movq %r13, %rsi
    movq %r14, %rdx
    movq %r15, %rcx
    movq $8, %r8
    movq %r10, %r9
    pushq %r11
    call d_fma_mm_nt_8x4_th8_core
    addq $8, %rsp

    movq %rbp, %r10
    andq $-8, %r10
    movq 56(%rsp), %r11
    cmpq %rbp, %r10
    je .L_d8_h_row_done

    movq %r10, %rax
    shlq $6, %rax
    leaq (%r12, %rax), %rdi
    leaq (%r13, %rax), %rsi
    movq %r10, %rax
    imulq %r11, %rax
    shlq $3, %rax
    leaq (%r15, %rax), %rcx
    movq %r14, %rdx
    movq $8, %r8
    movq %rbp, %r9
    subq %r10, %r9
    pushq %r11
    call .L_d_fma_mm_nt_edge_th8_avx
    addq $8, %rsp
    jmp .L_d8_h_row_done

.L_d8_h_full_row_edge_all:
    movq %r12, %rdi
    movq %r13, %rsi
    movq %r14, %rdx
    movq %r15, %rcx
    movq $8, %r8
    movq %rbp, %r9
    pushq %r11
    call .L_d_fma_mm_nt_edge_th8_avx
    addq $8, %rsp

.L_d8_h_row_done:
    movq %rbp, %rax
    shlq $6, %rax
    addq %rax, %r12
    addq %rax, %r13
    movq 56(%rsp), %rax
    shlq $6, %rax
    addq %rax, %r14
    subq $8, %rbx
    ja .L_d8_h_row
    jmp .L_d8_h_done

.L_d8_h_tail_row:
    testq %rbx, %rbx
    je .L_d8_h_done
    movq %rbp, %r10
    andq $-8, %r10
    movq 56(%rsp), %r11
    testq %r11, %r11
    je .L_d8_h_tail_row_edge_all
    testq %r10, %r10
    je .L_d8_h_tail_row_edge_all

    movq %r12, %rdi
    movq %r13, %rsi
    movq %r14, %rdx
    movq %r15, %rcx
    movq $8, %r8
    movq %r10, %r9
    pushq %r11
    call d_fma_mm_nt_8x4_th8_core
    addq $8, %rsp

    movq %rbp, %r10
    andq $-8, %r10
    movq 56(%rsp), %r11
    cmpq %rbp, %r10
    je .L_d8_h_done

    movq %r10, %rax
    shlq $6, %rax
    leaq (%r12, %rax), %rdi
    leaq (%r13, %rax), %rsi
    movq %r10, %rax
    imulq %r11, %rax
    shlq $3, %rax
    leaq (%r15, %rax), %rcx
    movq %r14, %rdx
    movq %rbx, %r8
    movq %rbp, %r9
    subq %r10, %r9
    pushq %r11
    call .L_d_fma_mm_nt_edge_th8_avx
    addq $8, %rsp
    jmp .L_d8_h_done

.L_d8_h_tail_row_edge_all:
    movq %r12, %rdi
    movq %r13, %rsi
    movq %r14, %rdx
    movq %r15, %rcx
    movq %rbx, %r8
    movq %rbp, %r9
    pushq %r11
    call .L_d_fma_mm_nt_edge_th8_avx
    addq $8, %rsp

.L_d8_h_done:
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbp
    popq %rbx
    vzeroupper
    ret

d_fma_mm_nt_8x4_th8_core:
    # rdi = dst
    # rsi = C (additive input)
    # rdx = A
    # rcx = B (to be transposed during operation)
    # r8 = n
    # r9 = m
    # [rsp+8] = k

    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15

    # Keep C in r12 and remap A/B into the same roles as the f32 kernels.
    movq %rsi, %r12
    movq %rdx, %rsi
    movq %rcx, %rdx
    movq 40(%rsp), %rax

    # r14 = dst_end = dst + n * m * sizeof(f64)
    movq %r8, %r14
    imulq %r9, %r14
    shlq $3, %r14
    addq %rdi, %r14

    # r8 = B_end = B + m * k * sizeof(f64)
    movq %r9, %r8
    imulq %rax, %r8
    shlq $3, %r8
    addq %rdx, %r8

    # r9 = unrolled k bytes, r13 = one TH=8 tile stride, r15 = tail k count.
    movq %rax, %r15
    andq $3, %r15
    movq %rax, %r9
    andq $-4, %r9
    shlq $3, %r9
    movq %rax, %r13
    shlq $6, %r13

    .p2align 4
.L_dmm_rowA:
    movq %rdx, %r10

    .p2align 4
.L_dmm_rowB:
	    # ---- Subtile 0: columns 0..3 of the TH=8 B tile ----
		    movq %r10, %rcx
		    movq %rsi, %r11
		    xorq %rax, %rax

		    vmovapd (%r12), %ymm0
	    vmovapd 32(%r12), %ymm1
	    vmovapd 64(%r12), %ymm2
    vmovapd 96(%r12), %ymm3
    vmovapd 128(%r12), %ymm4
	    vmovapd 160(%r12), %ymm5
	    vmovapd 192(%r12), %ymm6
	    vmovapd 224(%r12), %ymm7
	    testq %r9, %r9
	    je .L_dmm_tail_s0_start

	    .p2align 4
.L_dmm_k_s0:
    DMM_8X4_KSTEP 0, 32, 0, 8, 16, 24
    DMM_8X4_KSTEP 64, 96, 64, 72, 80, 88
    DMM_8X4_KSTEP 128, 160, 128, 136, 144, 152
    DMM_8X4_KSTEP 192, 224, 192, 200, 208, 216

    addq $256, %r11
    addq $256, %rcx
    addq $32, %rax
	    cmpq %rax, %r9
	    jne .L_dmm_k_s0

.L_dmm_tail_s0_start:
	    movq %r15, %rax
	    testq %rax, %rax
	    je .L_dmm_done_s0

.L_dmm_tail_s0:
	    DMM_8X4_KSTEP 0, 32, 0, 8, 16, 24
	    addq $64, %r11
	    addq $64, %rcx
	    decq %rax
	    jne .L_dmm_tail_s0

.L_dmm_done_s0:

    vmovapd %ymm0, (%rdi)
    vmovapd %ymm1, 32(%rdi)
    vmovapd %ymm2, 64(%rdi)
    vmovapd %ymm3, 96(%rdi)
    vmovapd %ymm4, 128(%rdi)
    vmovapd %ymm5, 160(%rdi)
    vmovapd %ymm6, 192(%rdi)
    vmovapd %ymm7, 224(%rdi)

	    # ---- Subtile 1: columns 4..7 of the TH=8 B tile ----
		    leaq 32(%r10), %rcx
		    movq %rsi, %r11
		    xorq %rax, %rax

		    vmovapd 256(%r12), %ymm0
	    vmovapd 288(%r12), %ymm1
	    vmovapd 320(%r12), %ymm2
    vmovapd 352(%r12), %ymm3
    vmovapd 384(%r12), %ymm4
	    vmovapd 416(%r12), %ymm5
	    vmovapd 448(%r12), %ymm6
	    vmovapd 480(%r12), %ymm7
	    testq %r9, %r9
	    je .L_dmm_tail_s1_start

	    .p2align 4
.L_dmm_k_s1:
    DMM_8X4_KSTEP 0, 32, 0, 8, 16, 24
    DMM_8X4_KSTEP 64, 96, 64, 72, 80, 88
    DMM_8X4_KSTEP 128, 160, 128, 136, 144, 152
    DMM_8X4_KSTEP 192, 224, 192, 200, 208, 216

    addq $256, %r11
    addq $256, %rcx
    addq $32, %rax
	    cmpq %rax, %r9
	    jne .L_dmm_k_s1

.L_dmm_tail_s1_start:
	    movq %r15, %rax
	    testq %rax, %rax
	    je .L_dmm_done_s1

.L_dmm_tail_s1:
	    DMM_8X4_KSTEP 0, 32, 0, 8, 16, 24
	    addq $64, %r11
	    addq $64, %rcx
	    decq %rax
	    jne .L_dmm_tail_s1

.L_dmm_done_s1:

    vmovapd %ymm0, 256(%rdi)
    vmovapd %ymm1, 288(%rdi)
    vmovapd %ymm2, 320(%rdi)
    vmovapd %ymm3, 352(%rdi)
    vmovapd %ymm4, 384(%rdi)
    vmovapd %ymm5, 416(%rdi)
    vmovapd %ymm6, 448(%rdi)
    vmovapd %ymm7, 480(%rdi)

    addq %r13, %r10
    addq $512, %rdi
    addq $512, %r12
    cmpq %r10, %r8
    jne .L_dmm_rowB

    addq %r13, %rsi
    cmpq %rdi, %r14
    jne .L_dmm_rowA

    popq %r15
    popq %r14
    popq %r13
    popq %r12
    vzeroupper
    ret

	    .size d_fma_mm_nt_8x4_th8, .-d_fma_mm_nt_8x4_th8
	    .purgem DMM_8X4_KSTEP

	# Edge kernels operate on one physical row tile and an arbitrary number
	# of logical columns.  They intentionally write the padded row lanes.
.L_s_fma_mm_nt_edge_th8_avx:
	    testq %r8, %r8
	    je .L_s_edge8_ret_fast
	    testq %r9, %r9
	    je .L_s_edge8_ret_fast
	    pushq %rbx
	    pushq %rbp
	    pushq %r12
	    pushq %r13
	    pushq %r14
	    pushq %r15

	    movq %rdi, %r12        # current dst column tile
	    movq %rsi, %r13        # current C column tile
	    movq %rdx, %r14        # A row tile
	    movq %rcx, %r15        # current B row tile
	    movq %r9, %rbx         # columns remaining
	    movq 56(%rsp), %rbp    # k

.L_s_edge8_coltile:
	    movq $8, %r8
	    cmpq %r8, %rbx
	    cmovbq %rbx, %r8       # columns in this tile
	    xorq %r9, %r9          # column within tile

.L_s_edge8_col:
	    cmpq %r8, %r9
	    jae .L_s_edge8_next_coltile

	    movq %r9, %rax
	    shlq $5, %rax
	    leaq (%r13, %rax), %r10
	    leaq (%r12, %rax), %r11
	    leaq (%r15, %r9, 4), %rcx

	    vmovaps (%r10), %ymm0
	    testq %rbp, %rbp
	    je .L_s_edge8_store
	    movq %r14, %rdx
	    movq %rcx, %rsi
	    movq %rbp, %rax

.L_s_edge8_k:
	    vmovaps (%rdx), %ymm1
	    vbroadcastss (%rsi), %ymm2
	    vfmadd231ps %ymm1, %ymm2, %ymm0
	    addq $32, %rdx
	    addq $32, %rsi
	    decq %rax
	    jne .L_s_edge8_k

.L_s_edge8_store:
	    vmovaps %ymm0, (%r11)
	    incq %r9
	    jmp .L_s_edge8_col

.L_s_edge8_next_coltile:
	    subq %r8, %rbx
	    je .L_s_edge8_done
	    addq $256, %r12
	    addq $256, %r13
	    movq %rbp, %rax
	    shlq $5, %rax
	    addq %rax, %r15
	    jmp .L_s_edge8_coltile

.L_s_edge8_done:
	    popq %r15
	    popq %r14
	    popq %r13
	    popq %r12
	    popq %rbp
	    popq %rbx
.L_s_edge8_ret_fast:
	    ret

.L_d_fma_mm_nt_edge_th8_avx:
	    testq %r8, %r8
	    je .L_d_edge8_ret_fast
	    testq %r9, %r9
	    je .L_d_edge8_ret_fast
	    pushq %rbx
	    pushq %rbp
	    pushq %r12
	    pushq %r13
	    pushq %r14
	    pushq %r15

	    movq %rdi, %r12
	    movq %rsi, %r13
	    movq %rdx, %r14
	    movq %rcx, %r15
	    movq %r9, %rbx
	    movq 56(%rsp), %rbp

.L_d_edge8_coltile:
	    movq $8, %r8
	    cmpq %r8, %rbx
	    cmovbq %rbx, %r8
	    xorq %r9, %r9

.L_d_edge8_col:
	    cmpq %r8, %r9
	    jae .L_d_edge8_next_coltile

	    movq %r9, %rax
	    shlq $6, %rax
	    leaq (%r13, %rax), %r10
	    leaq (%r12, %rax), %r11
	    leaq (%r15, %r9, 8), %rcx

	    vmovapd (%r10), %ymm0
	    vmovapd 32(%r10), %ymm1
	    testq %rbp, %rbp
	    je .L_d_edge8_store
	    movq %r14, %rdx
	    movq %rcx, %rsi
	    movq %rbp, %rax

.L_d_edge8_k:
	    vmovapd (%rdx), %ymm2
	    vmovapd 32(%rdx), %ymm3
	    vbroadcastsd (%rsi), %ymm4
	    vfmadd231pd %ymm2, %ymm4, %ymm0
	    vfmadd231pd %ymm3, %ymm4, %ymm1
	    addq $64, %rdx
	    addq $64, %rsi
	    decq %rax
	    jne .L_d_edge8_k

.L_d_edge8_store:
	    vmovapd %ymm0, (%r11)
	    vmovapd %ymm1, 32(%r11)
	    incq %r9
	    jmp .L_d_edge8_col

.L_d_edge8_next_coltile:
	    subq %r8, %rbx
	    je .L_d_edge8_done
	    addq $512, %r12
	    addq $512, %r13
	    movq %rbp, %rax
	    shlq $6, %rax
	    addq %rax, %r15
	    jmp .L_d_edge8_coltile

.L_d_edge8_done:
	    popq %r15
	    popq %r14
	    popq %r13
	    popq %r12
	    popq %rbp
	    popq %rbx
.L_d_edge8_ret_fast:
	    ret

.L_s_fma_mm_nt_edge_th16_avx:
	    testq %r8, %r8
	    je .L_s_edge16_ret_fast
	    testq %r9, %r9
	    je .L_s_edge16_ret_fast
	    pushq %rbx
	    pushq %rbp
	    pushq %r12
	    pushq %r13
	    pushq %r14
	    pushq %r15

	    movq %rdi, %r12
	    movq %rsi, %r13
	    movq %rdx, %r14
	    movq %rcx, %r15
	    movq %r9, %rbx
	    movq 56(%rsp), %rbp

.L_s_edge16_coltile:
	    movq $16, %r8
	    cmpq %r8, %rbx
	    cmovbq %rbx, %r8       # columns in this tile
	    xorq %r9, %r9

.L_s_edge16_4col:
	    movq %r8, %rax
	    subq %r9, %rax
	    cmpq $4, %rax
	    jb .L_s_edge16_1col

	    movq %r9, %rax
	    shlq $6, %rax
	    leaq (%r13, %rax), %r10
	    leaq (%r12, %rax), %r11
	    leaq (%r15, %r9, 4), %rcx

	    vmovaps (%r10), %ymm0
	    vmovaps 32(%r10), %ymm4
	    vmovaps 64(%r10), %ymm1
	    vmovaps 96(%r10), %ymm5
	    vmovaps 128(%r10), %ymm2
	    vmovaps 160(%r10), %ymm6
	    vmovaps 192(%r10), %ymm3
	    vmovaps 224(%r10), %ymm7
	    testq %rbp, %rbp
	    je .L_s_edge16_store4
	    movq %r14, %rdx
	    movq %rcx, %rsi
	    movq %rbp, %rax

.L_s_edge16_k4:
	    vmovaps (%rdx), %ymm8
	    vmovaps 32(%rdx), %ymm9
	    vbroadcastss (%rsi), %ymm10
	    vfmadd231ps %ymm8, %ymm10, %ymm0
	    vfmadd231ps %ymm9, %ymm10, %ymm4
	    vbroadcastss 4(%rsi), %ymm10
	    vfmadd231ps %ymm8, %ymm10, %ymm1
	    vfmadd231ps %ymm9, %ymm10, %ymm5
	    vbroadcastss 8(%rsi), %ymm10
	    vfmadd231ps %ymm8, %ymm10, %ymm2
	    vfmadd231ps %ymm9, %ymm10, %ymm6
	    vbroadcastss 12(%rsi), %ymm10
	    vfmadd231ps %ymm8, %ymm10, %ymm3
	    vfmadd231ps %ymm9, %ymm10, %ymm7
	    addq $64, %rdx
	    addq $64, %rsi
	    decq %rax
	    jne .L_s_edge16_k4

.L_s_edge16_store4:
	    vmovaps %ymm0, (%r11)
	    vmovaps %ymm4, 32(%r11)
	    vmovaps %ymm1, 64(%r11)
	    vmovaps %ymm5, 96(%r11)
	    vmovaps %ymm2, 128(%r11)
	    vmovaps %ymm6, 160(%r11)
	    vmovaps %ymm3, 192(%r11)
	    vmovaps %ymm7, 224(%r11)
	    addq $4, %r9
	    jmp .L_s_edge16_4col

.L_s_edge16_1col:
	    cmpq %r8, %r9
	    jae .L_s_edge16_next_coltile

	    movq %r9, %rax
	    shlq $6, %rax
	    leaq (%r13, %rax), %r10
	    leaq (%r12, %rax), %r11
	    leaq (%r15, %r9, 4), %rcx

	    vmovaps (%r10), %ymm0
	    vmovaps 32(%r10), %ymm1
	    testq %rbp, %rbp
	    je .L_s_edge16_store1
	    movq %r14, %rdx
	    movq %rcx, %rsi
	    movq %rbp, %rax

.L_s_edge16_k1:
	    vmovaps (%rdx), %ymm8
	    vmovaps 32(%rdx), %ymm9
	    vbroadcastss (%rsi), %ymm10
	    vfmadd231ps %ymm8, %ymm10, %ymm0
	    vfmadd231ps %ymm9, %ymm10, %ymm1
	    addq $64, %rdx
	    addq $64, %rsi
	    decq %rax
	    jne .L_s_edge16_k1

.L_s_edge16_store1:
	    vmovaps %ymm0, (%r11)
	    vmovaps %ymm1, 32(%r11)
	    incq %r9
	    jmp .L_s_edge16_1col

.L_s_edge16_next_coltile:
	    subq %r8, %rbx
	    je .L_s_edge16_done
	    addq $1024, %r12
	    addq $1024, %r13
	    movq %rbp, %rax
	    shlq $6, %rax
	    addq %rax, %r15
	    jmp .L_s_edge16_coltile

.L_s_edge16_done:
	    popq %r15
	    popq %r14
	    popq %r13
	    popq %r12
	    popq %rbp
	    popq %rbx
.L_s_edge16_ret_fast:
	    ret

# void update_block_col_16(float* Bi, const float* Xi, const float* Li, size_t stride_elements, size_t n_blocks);

.text
.p2align 5
.global s_rank16_update
s_rank16_update:
    # Arguments:
    # rdi: ptr_Bi
    # rsi: ptr_Xi
    # rdx: ptr_Li
    # rcx: nb_X (blocks)
    # r8:  ncols (trailing columns)
    # r9:  TS (floats)

    # Save callee-saved registers
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    pushq %rbx
    pushq %rbp

    # Create stack space for local variables:
    # [rsp] full TH-column blocks, [rsp+8] TS_bytes, [rsp+16] tail columns.
    subq $24, %rsp

    # --- Setup Constants and Pointers ---
    movq %rdi, %rbx         # rbx = ptr_Bi (Base of B)
    movq %rsi, %r15         # r15 = ptr_Xi (Base of X)
    movq %rdx, %r14         # r14 = ptr_Li (Base of L)
    movq %rcx, %rbp         # rbp = nb_X (Limit for inner loop i)
    
    # Split trailing columns into full TH blocks and a column tail.
    movq %r8, %rax
    andq $15, %rax
    movq %rax, 16(%rsp)     # [rsp+16] = tail columns
    shrq $4, %r8
    movq %r8, 0(%rsp)       # [rsp] = full TH-column blocks

    # Calculate and store TS in bytes
    shl $2, %r9             # TS_floats * 4 = TS_bytes
    movq %r9, 8(%rsp)       # [rsp+8] = TS_bytes

    # --- Loops ---
    xorq %r8, %r8           # j = 0 (Outer loop index)

.Loop_j_16:
    cmpq 0(%rsp), %r8       # Compare j with nb_L
    jge .End_All

    # Compute Address of L_j (Operand B in kernel)
    # L_j = ptr_Li + j * TS_bytes
    movq %r8, %rax
    imulq 8(%rsp), %rax     # rax = j * TS
    leaq (%r14, %rax, 1), %r10  # r10 = L_j ptr

    # Precompute B column offset base for this j
    # B_col_j_offset = j * 1024 (16x16 floats = 1024 bytes)
    movq %r8, %rdx
    shl $10, %rdx           # rdx = j * 1024

    xorq %r9, %r9           # i = 0 (Inner loop index)

.Loop_i_16:
    cmpq %rbp, %r9          # Compare i with nb_X
    jge .End_i_16

    # Compute Address offset for row i
    # Offset = i * TS_bytes
    movq %r9, %rax
    imulq 8(%rsp), %rax     # rax = i * TS

    # Compute Address of X_i (Operand A in kernel)
    # X_i = ptr_Xi + i * TS_bytes
    leaq (%r15, %rax, 1), %r11  # r11 = X_i ptr

    # Compute Address of B_ij (Result accumulator)
    # B_ij = ptr_Bi + i * TS_bytes + j * 1024
    addq %rdx, %rax             # rax = i*TS + j*1024
    leaq (%rbx, %rax, 1), %r12  # r12 = B_ij ptr

    # --- 16x16 Rank-k Update Kernel ---
    # Updates: (%r12) -= (%r11) * (%r10)^T
    # r10: L_j (B operand), r11: X_i (A operand), r12: B_ij (Result)
    
    xorq %r13, %r13         # c = 0 (Column within block)

.Loop_c_16:
    cmpq $16, %r13
    jge .End_c_16

    # Calculate pointer to column c of B_ij
    movq %r13, %rax
    shl $6, %rax            # c * 64 bytes (16 floats)
    leaq (%r12, %rax, 1), %rdi  # rdi = B_ij + c*64

    # Load 4 columns of B_ij (Accumulators)
    vmovaps (%rdi), %ymm0
    vmovaps 32(%rdi), %ymm4
    vmovaps 64(%rdi), %ymm1
    vmovaps 96(%rdi), %ymm5
    vmovaps 128(%rdi), %ymm2
    vmovaps 160(%rdi), %ymm6
    vmovaps 192(%rdi), %ymm3
    vmovaps 224(%rdi), %ymm7

    # Precompute c*4 for broadcast offsets
    movq %r13, %rsi
    shl $2, %rsi            # rsi = c * 4 bytes

    # --- Unrolled FMA operations (k=0 to 15) ---
    
    # k=0
    vmovaps (%r11), %ymm8
    vmovaps 32(%r11), %ymm9
    vbroadcastss (%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 4(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 8(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 12(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7

    # k=1
    vmovaps 64(%r11), %ymm8
    vmovaps 96(%r11), %ymm9
    vbroadcastss 64(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 68(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 72(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 76(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7

    # k=2
    vmovaps 128(%r11), %ymm8
    vmovaps 160(%r11), %ymm9
    vbroadcastss 128(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 132(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 136(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 140(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7

    # k=3
    vmovaps 192(%r11), %ymm8
    vmovaps 224(%r11), %ymm9
    vbroadcastss 192(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 196(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 200(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 204(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7

    # k=4
    vmovaps 256(%r11), %ymm8
    vmovaps 288(%r11), %ymm9
    vbroadcastss 256(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 260(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 264(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 268(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7

    # k=5
    vmovaps 320(%r11), %ymm8
    vmovaps 352(%r11), %ymm9
    vbroadcastss 320(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 324(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 328(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 332(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7

    # k=6
    vmovaps 384(%r11), %ymm8
    vmovaps 416(%r11), %ymm9
    vbroadcastss 384(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 388(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 392(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 396(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7

    # k=7
    vmovaps 448(%r11), %ymm8
    vmovaps 480(%r11), %ymm9
    vbroadcastss 448(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 452(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 456(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 460(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7

    # k=8
    vmovaps 512(%r11), %ymm8
    vmovaps 544(%r11), %ymm9
    vbroadcastss 512(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 516(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 520(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 524(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7

    # k=9
    vmovaps 576(%r11), %ymm8
    vmovaps 608(%r11), %ymm9
    vbroadcastss 576(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 580(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 584(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 588(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7

    # k=10
    vmovaps 640(%r11), %ymm8
    vmovaps 672(%r11), %ymm9
    vbroadcastss 640(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 644(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 648(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 652(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7

    # k=11
    vmovaps 704(%r11), %ymm8
    vmovaps 736(%r11), %ymm9
    vbroadcastss 704(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 708(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 712(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 716(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7

    # k=12
    vmovaps 768(%r11), %ymm8
    vmovaps 800(%r11), %ymm9
    vbroadcastss 768(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 772(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 776(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 780(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7

    # k=13
    vmovaps 832(%r11), %ymm8
    vmovaps 864(%r11), %ymm9
    vbroadcastss 832(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 836(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 840(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 844(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7

    # k=14
    vmovaps 896(%r11), %ymm8
    vmovaps 928(%r11), %ymm9
    vbroadcastss 896(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 900(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 904(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 908(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7

    # k=15
    vmovaps 960(%r11), %ymm8
    vmovaps 992(%r11), %ymm9
    vbroadcastss 960(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 964(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 968(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 972(%r10, %rsi, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7

    # Store results back to B_ij
    vmovaps %ymm0, (%rdi)
    vmovaps %ymm4, 32(%rdi)
    vmovaps %ymm1, 64(%rdi)
    vmovaps %ymm5, 96(%rdi)
    vmovaps %ymm2, 128(%rdi)
    vmovaps %ymm6, 160(%rdi)
    vmovaps %ymm3, 192(%rdi)
    vmovaps %ymm7, 224(%rdi)

    addq $4, %r13
    jmp .Loop_c_16

.End_c_16:
    incq %r9
    jmp .Loop_i_16

.End_i_16:
    incq %r8
    jmp .Loop_j_16

.End_All:
    cmpq $0, 16(%rsp)
    je .Rank16_Cleanup

    # Tail columns after the full 16-column blocks.  Matrix columns are not
    # padded, so update one real trailing column at a time.
    movq 0(%rsp), %rax
    imulq 8(%rsp), %rax
    leaq (%r14, %rax, 1), %r10     # r10 = L tail tile

    movq 0(%rsp), %rdx
    shlq $10, %rdx                 # rdx = B tail column offset

    xorq %r9, %r9                  # i = 0

.Rank16_Tail_i:
    cmpq %rbp, %r9
    jge .Rank16_Cleanup

    movq %r9, %rax
    imulq 8(%rsp), %rax
    leaq (%r15, %rax, 1), %r11     # X_i
    leaq (%rbx, %rax, 1), %r12
    addq %rdx, %r12                # B_i tail base
    xorq %r13, %r13                # c = 0

.Rank16_Tail_col:
    cmpq 16(%rsp), %r13
    jge .Rank16_Tail_next_i

    movq %r13, %rax
    shlq $6, %rax
    leaq (%r12, %rax, 1), %rdi     # B column
    movq %r13, %rsi
    shlq $2, %rsi
    leaq (%r10, %rsi, 1), %rsi     # L column coefficients

    vmovaps (%rdi), %ymm0
    vmovaps 32(%rdi), %ymm4

    xorq %rax, %rax
.Rank16_Tail_k:
    movq %rax, %rcx
    shlq $6, %rcx
    leaq (%r11, %rcx, 1), %r14
    vmovaps (%r14), %ymm8
    vmovaps 32(%r14), %ymm9
    vbroadcastss (%rsi, %rcx, 1), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    incq %rax
    cmpq $16, %rax
    jl .Rank16_Tail_k

    vmovaps %ymm0, (%rdi)
    vmovaps %ymm4, 32(%rdi)
    incq %r13
    jmp .Rank16_Tail_col

.Rank16_Tail_next_i:
    incq %r9
    jmp .Rank16_Tail_i

.Rank16_Cleanup:
    # Cleanup and Return
    addq $24, %rsp
    popq %rbp
    popq %rbx
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    vzeroupper
    ret
     
    .size s_rank16_update, .-s_rank16_update

    .section .note.GNU-stack,"",@progbits
