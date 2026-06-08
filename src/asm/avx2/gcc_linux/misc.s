# ============================================================================
# s_materialize_identity_th8 / s_materialize_identity_th16
#
# Materializes an n x n identity matrix in tiled format.
#
# void s_materialize_identity_th8(f32* dst, u64 n)
#   - TH = 8, n must be a multiple of 8
#   - Block size: 8x8 = 256 bytes
#
# void s_materialize_identity_th16(f32* dst, u64 n)
#   - TH = 16, n must be a multiple of 16
#   - Block size: 16x16 = 1024 bytes
#
# Strategy:
#   1. Write the first TH x TH identity block at dst.
#   2. Save a pointer to this reference block.
#   3. Loop (n/TH - 1) times:
#      a. Write n/TH s_zero blocks (inner loop, unrolled by TH ymm stores).
#      b. Copy the reference identity block to dst.
#
# Between consecutive identity blocks on the diagonal there are always
# exactly n/TH s_zero blocks (end-of-tile zeros + beginning-of-next-tile
# zeros cancel out to a constant).
# ============================================================================

.section .text

# ============================================================================
#  s_materialize_identity_th8
# ============================================================================
    .global s_materialize_identity_th8
    .type s_materialize_identity_th8, @function
s_materialize_identity_th8:
    # rdi = f32* dst
    # rsi = u64 n  (must be multiple of 8)

    # ----- Zero register --------------------------------------------------
    vxorps %ymm0, %ymm0, %ymm0

    # ----- Write first 8x8 identity block (256 bytes) ---------------------
    # Zero out 8 columns (8 x 32 bytes = 256 bytes)
    vmovups %ymm0,   0(%rdi)
    vmovups %ymm0,  32(%rdi)
    vmovups %ymm0,  64(%rdi)
    vmovups %ymm0,  96(%rdi)
    vmovups %ymm0, 128(%rdi)
    vmovups %ymm0, 160(%rdi)
    vmovups %ymm0, 192(%rdi)
    vmovups %ymm0, 224(%rdi)

    # Store 1.0f on the diagonal.
    # Element (i,i) is at byte offset i*(TH*4 + 4) = i*36.
    movl $0x3f800000, %eax          # IEEE-754 1.0f
    movl %eax,   0(%rdi)            # (0,0)
    movl %eax,  36(%rdi)            # (1,1)
    movl %eax,  72(%rdi)            # (2,2)
    movl %eax, 108(%rdi)            # (3,3)
    movl %eax, 144(%rdi)            # (4,4)
    movl %eax, 180(%rdi)            # (5,5)
    movl %eax, 216(%rdi)            # (6,6)
    movl %eax, 252(%rdi)            # (7,7)

    # ----- Save reference pointer & advance dst ---------------------------
    movq %rdi, %r8                  # r8 = pointer to reference identity block
    addq $256, %rdi                 # advance past first block

    # ----- Compute loop bounds --------------------------------------------
    movq %rsi, %r9
    shrq $3,   %r9                  # r9 = n/8 (blocks per tile row)

    movq %r9,  %r10
    decq %r10                       # r10 = n/8 - 1 (outer loop count)
    jz .Ldone_th8                   # if n == 8 only one block, we are done

    .p2align 4
.Louter_th8:
    # --- Write n/8 s_zero blocks (inner loop) --------------------------------
    movq %r9, %rcx                  # rcx = inner loop counter (n/8)

    .p2align 4
.Lzero_block_th8:
    vmovups %ymm0,   0(%rdi)
    vmovups %ymm0,  32(%rdi)
    vmovups %ymm0,  64(%rdi)
    vmovups %ymm0,  96(%rdi)
    vmovups %ymm0, 128(%rdi)
    vmovups %ymm0, 160(%rdi)
    vmovups %ymm0, 192(%rdi)
    vmovups %ymm0, 224(%rdi)
    addq $256, %rdi
    decq %rcx
    jnz .Lzero_block_th8

    # --- Copy reference identity block (256 bytes) -------------------------
    vmovups   0(%r8), %ymm1
    vmovups  32(%r8), %ymm2
    vmovups  64(%r8), %ymm3
    vmovups  96(%r8), %ymm4
    vmovups 128(%r8), %ymm5
    vmovups 160(%r8), %ymm6
    vmovups 192(%r8), %ymm7
    vmovups 224(%r8), %ymm8
    vmovups %ymm1,   0(%rdi)
    vmovups %ymm2,  32(%rdi)
    vmovups %ymm3,  64(%rdi)
    vmovups %ymm4,  96(%rdi)
    vmovups %ymm5, 128(%rdi)
    vmovups %ymm6, 160(%rdi)
    vmovups %ymm7, 192(%rdi)
    vmovups %ymm8, 224(%rdi)
    addq $256, %rdi

    decq %r10
    jnz .Louter_th8

.Ldone_th8:
    vzeroupper
    ret
    .size s_materialize_identity_th8, .-s_materialize_identity_th8


# ============================================================================
#  s_materialize_identity_th16
# ============================================================================
    .global s_materialize_identity_th16
    .type s_materialize_identity_th16, @function
s_materialize_identity_th16:
    # rdi = f32* dst
    # rsi = u64 n

    testq %rsi, %rsi
    je .Ldone_th16

    vxorps %ymm0, %ymm0, %ymm0
    movq %rdi, %r8                  # r8 = dst base

    movq %rsi, %r9
    addq $15, %r9
    shrq $4, %r9                    # r9 = ceil(n / 16)
    imulq %rsi, %r9                 # r9 = number of 64-byte column chunks

    movq %r9, %rcx
    shrq $2, %rcx                   # 4 chunks = 256 bytes per main iteration
    jz .Lzero_tail_th16

    .p2align 4
.Lzero_256_th16:
    vmovups %ymm0,    0(%rdi)
    vmovups %ymm0,   32(%rdi)
    vmovups %ymm0,   64(%rdi)
    vmovups %ymm0,   96(%rdi)
    vmovups %ymm0,  128(%rdi)
    vmovups %ymm0,  160(%rdi)
    vmovups %ymm0,  192(%rdi)
    vmovups %ymm0,  224(%rdi)
    addq $256, %rdi
    decq %rcx
    jnz .Lzero_256_th16

.Lzero_tail_th16:
    andq $3, %r9
    jz .Ldiag_th16

.Lzero_64_th16:
    vmovups %ymm0,   0(%rdi)
    vmovups %ymm0,  32(%rdi)
    addq $64, %rdi
    decq %r9
    jnz .Lzero_64_th16

.Ldiag_th16:
    movl $0x3f800000, %eax          # IEEE-754 1.0f
    movq %r8, %rdi
    movq %rsi, %rcx
    xorl %r9d, %r9d                 # row index within the current tile
    movq %rsi, %r10
    shlq $6, %r10
    addq $4, %r10                   # stride from row 15 to row 16 on the diagonal

.Ldiag_loop_th16:
    movl %eax, (%rdi)
    decq %rcx
    jz .Ldone_th16
    cmpq $15, %r9
    je .Ldiag_next_tile_th16
    addq $68, %rdi
    incq %r9
    jmp .Ldiag_loop_th16

.Ldiag_next_tile_th16:
    addq %r10, %rdi
    xorl %r9d, %r9d
    jmp .Ldiag_loop_th16

.Ldone_th16:
    vzeroupper
    ret
    .size s_materialize_identity_th16, .-s_materialize_identity_th16

# ============================================================================
# s_zero(f32* dst, u64 n)
#
# Zeroes out n fp32 elements at dst.
# Main body: 16 floats per iteration (2 vmovups stores).
# Tail: compact scalar stores for n % 16.
# ============================================================================

.section .text
    .global s_zero
    .type s_zero, @function

s_zero:
    # rdi = dst
    # rsi = n (elements)
    testq %rsi, %rsi
    je .Lzero_done

    vxorps %ymm0, %ymm0, %ymm0

    movq %rsi, %rcx
    shrq $4, %rcx
    jz .Lzero_tail

    .p2align 4
.Lzero_loop16:
    vmovups %ymm0,   0(%rdi)
    vmovups %ymm0,  32(%rdi)
    addq $64, %rdi
    decq %rcx
    jne .Lzero_loop16

.Lzero_tail:
    andq $15, %rsi
    jz .Lzero_done

    xorl %eax, %eax
    movq %rsi, %rcx
    rep stosl

.Lzero_done:
    vzeroupper
    ret

    .size s_zero, .-s_zero

# ===================================
# void s_axpy(f32* x, f32* y, f32 a, f32 b, u64 n)
# Computes y = a * x + b * y
# Main body: 16 fp32 / iter
# Tail: scalar for n % 16
# ===================================
.section .text
    .global s_axpy
    .type s_axpy, @function
s_axpy:
    # rdi = x
    # rsi = y
    # rdx = n
    # xmm0 = a
    # xmm1 = b
    testq %rdx, %rdx
    je .Laxpy_done

    vmovups %xmm0, %xmm14
    vmovups %xmm1, %xmm15
    vbroadcastss %xmm0, %ymm8
    vbroadcastss %xmm1, %ymm9

    movq %rdx, %rcx
    shrq $4, %rcx
    jz .Laxpy_tail

    .p2align 4
.Laxpy_loop16:
    vmulps   0(%rdi), %ymm8, %ymm0
    vmulps   0(%rsi), %ymm9, %ymm2
    vaddps %ymm2, %ymm0, %ymm0
    vmovups %ymm0,   0(%rsi)

    vmulps  32(%rdi), %ymm8, %ymm1
    vmulps  32(%rsi), %ymm9, %ymm3
    vaddps %ymm3, %ymm1, %ymm1
    vmovups %ymm1,  32(%rsi)

    addq $64, %rdi
    addq $64, %rsi
    decq %rcx
    jne .Laxpy_loop16

.Laxpy_tail:
    andq $15, %rdx
    jz .Laxpy_done

    movq %rdx, %rcx
.Laxpy_tail_loop:
    vmovss   (%rdi), %xmm2
    vmulss %xmm14, %xmm2, %xmm2
    vmovss   (%rsi), %xmm3
    vmulss %xmm15, %xmm3, %xmm3
    vaddss %xmm3, %xmm2, %xmm2
    vmovss %xmm2,   (%rsi)
    addq $4, %rdi
    addq $4, %rsi
    decq %rcx
    jne .Laxpy_tail_loop

.Laxpy_done:
    vzeroupper
    ret
    .size s_axpy, .-s_axpy


# ===============================
# void s_add(f32* x, f32* y, u64 n)
# Computes x = x + y
# Main body: 16 fp32 / iter
# Tail: scalar for n % 16
# ===============================

.section .text
    .global s_add
    .type s_add, @function
s_add:
    # rdi = x
    # rsi = y
    # rdx = n
    testq %rdx, %rdx
    je .Ladd_done

    movq %rdx, %rcx
    shrq $4, %rcx
    jz .Ladd_tail

    .p2align 4
.Ladd_loop16:
    vmovups   0(%rdi), %ymm0
    vaddps    0(%rsi), %ymm0, %ymm0
    vmovups %ymm0,   0(%rdi)

    vmovups  32(%rdi), %ymm1
    vaddps   32(%rsi), %ymm1, %ymm1
    vmovups %ymm1,  32(%rdi)

    addq $64, %rdi
    addq $64, %rsi
    decq %rcx
    jne .Ladd_loop16

.Ladd_tail:
    andq $15, %rdx
    jz .Ladd_done

    movq %rdx, %rcx
.Ladd_tail_loop:
    vmovss   (%rdi), %xmm0
    vaddss   (%rsi), %xmm0, %xmm0
    vmovss %xmm0,   (%rdi)
    addq $4, %rdi
    addq $4, %rsi
    decq %rcx
    jne .Ladd_tail_loop

.Ladd_done:
    vzeroupper
    ret
    .size s_add, .-s_add
    
# ============================================================================
# s_transpose_th16
#
# Transpose an n x m matrix stored in TH=16 tiled format.
# The result is an m x n matrix, also stored in TH=16 tiled format.
#
# void s_transpose_th16(f32* dst, f32* src, u64 nrows, u64 ncols);
#
# Arguments (System V AMD64 ABI):
#   rdi = f32* dst   (output, m x n tiled)
#   rsi = f32* src   (input,  n x m tiled)
#   rdx = u64 nrows
#   rcx = u64 ncols
#
# Strategy:
#   Loop over all 16x16 tile-blocks of the source matrix.
#   For source block at tile position (bi, bj), we:
#     1. Load the 16x16 block from src
#     2. Transpose it in-register using AVX2 shuffles
#     3. Store to dst at tile position (bj, bi)
#
#   The 16x16 in-register transpose is done as four 8x8 sub-transposes
#   using vunpcklps/vunpckhps, vshufps, and vperm2f128.
#
# Memory layout:
#   src block(bi, bj) = src + bi * src_tile_stride + bj * 1024
#   dst block(bj, bi) = dst + bj * dst_tile_stride + bi * 1024
#   where src_tile_stride = ncols * 64, dst_tile_stride = nrows * 64
# ============================================================================

.section .text

# ============================================================================
# 8x8 transpose subroutine (in-register)
#
# Input:  ymm0..ymm7  = 8 rows, each containing 8 floats
# Output: ymm0..ymm7  = transposed 8 rows
# Clobbers: ymm8..ymm15
# ============================================================================
    .macro S_MISC_TRANSPOSE8_LOAD src_off
    vmovups \src_off(%rax),      %ymm0
    vmovups \src_off+64(%rax),   %ymm1
    vmovups \src_off+128(%rax),  %ymm2
    vmovups \src_off+192(%rax),  %ymm3
    vmovups \src_off+256(%rax),  %ymm4
    vmovups \src_off+320(%rax),  %ymm5
    vmovups \src_off+384(%rax),  %ymm6
    vmovups \src_off+448(%rax),  %ymm7

    vunpcklps %ymm1, %ymm0, %ymm8
    vunpckhps %ymm1, %ymm0, %ymm9
    vunpcklps %ymm3, %ymm2, %ymm10
    vunpckhps %ymm3, %ymm2, %ymm11
    vunpcklps %ymm5, %ymm4, %ymm12
    vunpckhps %ymm5, %ymm4, %ymm13
    vunpcklps %ymm7, %ymm6, %ymm14
    vunpckhps %ymm7, %ymm6, %ymm15

    vshufps $0x44, %ymm10, %ymm8, %ymm0
    vshufps $0xEE, %ymm10, %ymm8, %ymm1
    vshufps $0x44, %ymm11, %ymm9, %ymm2
    vshufps $0xEE, %ymm11, %ymm9, %ymm3
    vshufps $0x44, %ymm14, %ymm12, %ymm4
    vshufps $0xEE, %ymm14, %ymm12, %ymm5
    vshufps $0x44, %ymm15, %ymm13, %ymm6
    vshufps $0xEE, %ymm15, %ymm13, %ymm7

    vperm2f128 $0x20, %ymm4, %ymm0, %ymm8
    vperm2f128 $0x20, %ymm5, %ymm1, %ymm9
    vperm2f128 $0x20, %ymm6, %ymm2, %ymm10
    vperm2f128 $0x20, %ymm7, %ymm3, %ymm11
    vperm2f128 $0x31, %ymm4, %ymm0, %ymm12
    vperm2f128 $0x31, %ymm5, %ymm1, %ymm13
    vperm2f128 $0x31, %ymm6, %ymm2, %ymm14
    vperm2f128 $0x31, %ymm7, %ymm3, %ymm15
    .endm

    .macro S_MISC_TRANSPOSE8_STORE dst_off
    vmovups %ymm8,  \dst_off(%rdi)
    vmovups %ymm9,  \dst_off+64(%rdi)
    vmovups %ymm10, \dst_off+128(%rdi)
    vmovups %ymm11, \dst_off+192(%rdi)
    vmovups %ymm12, \dst_off+256(%rdi)
    vmovups %ymm13, \dst_off+320(%rdi)
    vmovups %ymm14, \dst_off+384(%rdi)
    vmovups %ymm15, \dst_off+448(%rdi)
    .endm

    .macro S_MISC_TRANSPOSE8 src_off, dst_off
    S_MISC_TRANSPOSE8_LOAD \src_off
    S_MISC_TRANSPOSE8_STORE \dst_off
    .endm

    .macro S_MISC_TRANSPOSE8X4_LOAD src_off
    vmovups \src_off(%rax),      %ymm0
    vmovups \src_off+64(%rax),   %ymm1
    vmovups \src_off+128(%rax),  %ymm2
    vmovups \src_off+192(%rax),  %ymm3

    vunpcklps %ymm1, %ymm0, %ymm8
    vunpckhps %ymm1, %ymm0, %ymm9
    vunpcklps %ymm3, %ymm2, %ymm10
    vunpckhps %ymm3, %ymm2, %ymm11

    vshufps $0x44, %ymm10, %ymm8, %ymm4
    vshufps $0xEE, %ymm10, %ymm8, %ymm5
    vshufps $0x44, %ymm11, %ymm9, %ymm6
    vshufps $0xEE, %ymm11, %ymm9, %ymm7
    .endm

    .macro S_MISC_TRANSPOSE8X4_STORE dst_off
    vmovups      %xmm4, \dst_off(%rdi)
    vmovups      %xmm5, \dst_off+64(%rdi)
    vmovups      %xmm6, \dst_off+128(%rdi)
    vmovups      %xmm7, \dst_off+192(%rdi)
    vextractf128 $1, %ymm4, \dst_off+256(%rdi)
    vextractf128 $1, %ymm5, \dst_off+320(%rdi)
    vextractf128 $1, %ymm6, \dst_off+384(%rdi)
    vextractf128 $1, %ymm7, \dst_off+448(%rdi)
    .endm

    .macro S_MISC_TRANSPOSE8X4 src_off, dst_off
    S_MISC_TRANSPOSE8X4_LOAD \src_off
    S_MISC_TRANSPOSE8X4_STORE \dst_off
    .endm

# ============================================================================
# Main transpose routine
# ============================================================================
    .global s_transpose_th16
    .type s_transpose_th16, @function
    .p2align 5

s_transpose_th16:
    # rdi = dst base, rsi = src base, rdx = nrows, rcx = ncols

    subq $64, %rsp
    movq %rdi, 0(%rsp)
    movq %rsi, 8(%rsp)
    movq %rdx, 16(%rsp)
    movq %rcx, 24(%rsp)

    # Compute strides
    # r8 = src_tile_stride = ncols * 64
    movq %rcx, %r8
    shlq $6, %r8

    # r9 = dst_tile_stride = nrows * 64
    movq %rdx, %r9
    shlq $6, %r9

    # Tile counts
    # r10 = n_tile_rows = nrows / 16
    movq %rdx, %r10
    shrq $4, %r10

    # r11 = n_tile_cols = ncols / 16
    movq %rcx, %r11
    shrq $4, %r11

    # Running bases for current tile-row / tile-column block
    # rsi = src_row_base, rdx = dst_col_base
    movq %rdi, %rdx

.Lloop_bi:
    testq %r10, %r10
    jz .Ldone

    # Inner loop over column tiles
    # src_ptr starts at src_row_base and advances by 1024 bytes per tile.
    # dst_ptr starts at dst_col_base and advances by dst_tile_stride per tile.
    movq %r11, %rcx             # rcx = remaining tile columns
    movq %rsi, %rax             # rax = src_ptr
    movq %rdx, %rdi             # rdi = dst_ptr

.Lloop_bj:
    testq %rcx, %rcx
    jz .Lnext_bi

    # ================================================================
    # Transpose 16x16 block, decomposed as four 8x8 sub-transposes.
    # Each quadrant uses the standard AVX2 8x8 transpose:
    #   Step 1: vunpcklps/vunpckhps  (interleave 32-bit pairs)
    #   Step 2: vshufps              (interleave 64-bit groups)
    #   Step 3: vperm2f128           (interleave 128-bit lanes)
    #
    # We interleave the final vperm2f128 + store instructions to allow
    # the CPU's OOO engine to overlap store latency with ALU work.
    # ================================================================

    # ===== Quadrant TL: src rows 0-7, cols 0-7 -> dst cols 0-7, rows 0-7 =====
    vmovups    0(%rax), %ymm0
    vmovups   64(%rax), %ymm1
    vmovups  128(%rax), %ymm2
    vmovups  192(%rax), %ymm3
    vmovups  256(%rax), %ymm4
    vmovups  320(%rax), %ymm5
    vmovups  384(%rax), %ymm6
    vmovups  448(%rax), %ymm7

    vunpcklps %ymm1, %ymm0, %ymm8
    vunpckhps %ymm1, %ymm0, %ymm9
    vunpcklps %ymm3, %ymm2, %ymm10
    vunpckhps %ymm3, %ymm2, %ymm11
    vunpcklps %ymm5, %ymm4, %ymm12
    vunpckhps %ymm5, %ymm4, %ymm13
    vunpcklps %ymm7, %ymm6, %ymm14
    vunpckhps %ymm7, %ymm6, %ymm15

    vshufps $0x44, %ymm10, %ymm8, %ymm0
    vshufps $0xEE, %ymm10, %ymm8, %ymm1
    vshufps $0x44, %ymm11, %ymm9, %ymm2
    vshufps $0xEE, %ymm11, %ymm9, %ymm3
    vshufps $0x44, %ymm14, %ymm12, %ymm4
    vshufps $0xEE, %ymm14, %ymm12, %ymm5
    vshufps $0x44, %ymm15, %ymm13, %ymm6
    vshufps $0xEE, %ymm15, %ymm13, %ymm7

    vperm2f128 $0x20, %ymm4, %ymm0, %ymm8
    vperm2f128 $0x31, %ymm4, %ymm0, %ymm12
    vmovups %ymm8,    0(%rdi)
    vperm2f128 $0x20, %ymm5, %ymm1, %ymm9
    vperm2f128 $0x31, %ymm5, %ymm1, %ymm13
    vmovups %ymm9,   64(%rdi)
    vperm2f128 $0x20, %ymm6, %ymm2, %ymm10
    vperm2f128 $0x31, %ymm6, %ymm2, %ymm14
    vmovups %ymm10, 128(%rdi)
    vperm2f128 $0x20, %ymm7, %ymm3, %ymm11
    vperm2f128 $0x31, %ymm7, %ymm3, %ymm15
    vmovups %ymm11, 192(%rdi)
    vmovups %ymm12, 256(%rdi)
    vmovups %ymm13, 320(%rdi)
    vmovups %ymm14, 384(%rdi)
    vmovups %ymm15, 448(%rdi)

    # ===== Quadrant TR: src rows 0-7, cols 8-15 -> dst cols 0-7, rows 8-15 =====
    vmovups  512(%rax), %ymm0
    vmovups  576(%rax), %ymm1
    vmovups  640(%rax), %ymm2
    vmovups  704(%rax), %ymm3
    vmovups  768(%rax), %ymm4
    vmovups  832(%rax), %ymm5
    vmovups  896(%rax), %ymm6
    vmovups  960(%rax), %ymm7

    vunpcklps %ymm1, %ymm0, %ymm8
    vunpckhps %ymm1, %ymm0, %ymm9
    vunpcklps %ymm3, %ymm2, %ymm10
    vunpckhps %ymm3, %ymm2, %ymm11
    vunpcklps %ymm5, %ymm4, %ymm12
    vunpckhps %ymm5, %ymm4, %ymm13
    vunpcklps %ymm7, %ymm6, %ymm14
    vunpckhps %ymm7, %ymm6, %ymm15

    vshufps $0x44, %ymm10, %ymm8, %ymm0
    vshufps $0xEE, %ymm10, %ymm8, %ymm1
    vshufps $0x44, %ymm11, %ymm9, %ymm2
    vshufps $0xEE, %ymm11, %ymm9, %ymm3
    vshufps $0x44, %ymm14, %ymm12, %ymm4
    vshufps $0xEE, %ymm14, %ymm12, %ymm5
    vshufps $0x44, %ymm15, %ymm13, %ymm6
    vshufps $0xEE, %ymm15, %ymm13, %ymm7

    vperm2f128 $0x20, %ymm4, %ymm0, %ymm8
    vperm2f128 $0x31, %ymm4, %ymm0, %ymm12
    vmovups %ymm8,   32(%rdi)
    vperm2f128 $0x20, %ymm5, %ymm1, %ymm9
    vperm2f128 $0x31, %ymm5, %ymm1, %ymm13
    vmovups %ymm9,   96(%rdi)
    vperm2f128 $0x20, %ymm6, %ymm2, %ymm10
    vperm2f128 $0x31, %ymm6, %ymm2, %ymm14
    vmovups %ymm10, 160(%rdi)
    vperm2f128 $0x20, %ymm7, %ymm3, %ymm11
    vperm2f128 $0x31, %ymm7, %ymm3, %ymm15
    vmovups %ymm11, 224(%rdi)
    vmovups %ymm12, 288(%rdi)
    vmovups %ymm13, 352(%rdi)
    vmovups %ymm14, 416(%rdi)
    vmovups %ymm15, 480(%rdi)

    # ===== Quadrant BL: src rows 8-15, cols 0-7 -> dst cols 8-15, rows 0-7 =====
    vmovups   32(%rax), %ymm0
    vmovups   96(%rax), %ymm1
    vmovups  160(%rax), %ymm2
    vmovups  224(%rax), %ymm3
    vmovups  288(%rax), %ymm4
    vmovups  352(%rax), %ymm5
    vmovups  416(%rax), %ymm6
    vmovups  480(%rax), %ymm7

    vunpcklps %ymm1, %ymm0, %ymm8
    vunpckhps %ymm1, %ymm0, %ymm9
    vunpcklps %ymm3, %ymm2, %ymm10
    vunpckhps %ymm3, %ymm2, %ymm11
    vunpcklps %ymm5, %ymm4, %ymm12
    vunpckhps %ymm5, %ymm4, %ymm13
    vunpcklps %ymm7, %ymm6, %ymm14
    vunpckhps %ymm7, %ymm6, %ymm15

    vshufps $0x44, %ymm10, %ymm8, %ymm0
    vshufps $0xEE, %ymm10, %ymm8, %ymm1
    vshufps $0x44, %ymm11, %ymm9, %ymm2
    vshufps $0xEE, %ymm11, %ymm9, %ymm3
    vshufps $0x44, %ymm14, %ymm12, %ymm4
    vshufps $0xEE, %ymm14, %ymm12, %ymm5
    vshufps $0x44, %ymm15, %ymm13, %ymm6
    vshufps $0xEE, %ymm15, %ymm13, %ymm7

    vperm2f128 $0x20, %ymm4, %ymm0, %ymm8
    vperm2f128 $0x31, %ymm4, %ymm0, %ymm12
    vmovups %ymm8,  512(%rdi)
    vperm2f128 $0x20, %ymm5, %ymm1, %ymm9
    vperm2f128 $0x31, %ymm5, %ymm1, %ymm13
    vmovups %ymm9,  576(%rdi)
    vperm2f128 $0x20, %ymm6, %ymm2, %ymm10
    vperm2f128 $0x31, %ymm6, %ymm2, %ymm14
    vmovups %ymm10, 640(%rdi)
    vperm2f128 $0x20, %ymm7, %ymm3, %ymm11
    vperm2f128 $0x31, %ymm7, %ymm3, %ymm15
    vmovups %ymm11, 704(%rdi)
    vmovups %ymm12, 768(%rdi)
    vmovups %ymm13, 832(%rdi)
    vmovups %ymm14, 896(%rdi)
    vmovups %ymm15, 960(%rdi)

    # ===== Quadrant BR: src rows 8-15, cols 8-15 -> dst cols 8-15, rows 8-15 =====
    vmovups  544(%rax), %ymm0
    vmovups  608(%rax), %ymm1
    vmovups  672(%rax), %ymm2
    vmovups  736(%rax), %ymm3
    vmovups  800(%rax), %ymm4
    vmovups  864(%rax), %ymm5
    vmovups  928(%rax), %ymm6
    vmovups  992(%rax), %ymm7

    vunpcklps %ymm1, %ymm0, %ymm8
    vunpckhps %ymm1, %ymm0, %ymm9
    vunpcklps %ymm3, %ymm2, %ymm10
    vunpckhps %ymm3, %ymm2, %ymm11
    vunpcklps %ymm5, %ymm4, %ymm12
    vunpckhps %ymm5, %ymm4, %ymm13
    vunpcklps %ymm7, %ymm6, %ymm14
    vunpckhps %ymm7, %ymm6, %ymm15

    vshufps $0x44, %ymm10, %ymm8, %ymm0
    vshufps $0xEE, %ymm10, %ymm8, %ymm1
    vshufps $0x44, %ymm11, %ymm9, %ymm2
    vshufps $0xEE, %ymm11, %ymm9, %ymm3
    vshufps $0x44, %ymm14, %ymm12, %ymm4
    vshufps $0xEE, %ymm14, %ymm12, %ymm5
    vshufps $0x44, %ymm15, %ymm13, %ymm6
    vshufps $0xEE, %ymm15, %ymm13, %ymm7

    vperm2f128 $0x20, %ymm4, %ymm0, %ymm8
    vperm2f128 $0x31, %ymm4, %ymm0, %ymm12
    vmovups %ymm8,  544(%rdi)
    vperm2f128 $0x20, %ymm5, %ymm1, %ymm9
    vperm2f128 $0x31, %ymm5, %ymm1, %ymm13
    vmovups %ymm9,  608(%rdi)
    vperm2f128 $0x20, %ymm6, %ymm2, %ymm10
    vperm2f128 $0x31, %ymm6, %ymm2, %ymm14
    vmovups %ymm10, 672(%rdi)
    vperm2f128 $0x20, %ymm7, %ymm3, %ymm11
    vperm2f128 $0x31, %ymm7, %ymm3, %ymm15
    vmovups %ymm11, 736(%rdi)
    vmovups %ymm12, 800(%rdi)
    vmovups %ymm13, 864(%rdi)
    vmovups %ymm14, 928(%rdi)
    vmovups %ymm15, 992(%rdi)

    # ---- Next column tile ----
    addq $1024, %rax
    addq %r9, %rdi
    decq %rcx
    jmp .Lloop_bj

.Lnext_bi:
    addq %r8, %rsi
    addq $1024, %rdx
    decq %r10
    jmp .Lloop_bi

.Ldone:
    # Full 16x16 tiles are complete. Handle the final partial column tile
    # for every full source row tile.
    movq 24(%rsp), %rax
    andq $15, %rax                  # ncols % 16
    testq %rax, %rax
    jz .Ls_transpose_tail_rows
    movq 16(%rsp), %rdx
    shrq $4, %rdx                   # full source row tiles
    testq %rdx, %rdx
    jz .Ls_transpose_tail_rows
    movq %rdx, 32(%rsp)
    movq %rax, 40(%rsp)
    xorq %r10, %r10                 # bi

.Ls_transpose_tail_col_bi:
    cmpq 32(%rsp), %r10
    jae .Ls_transpose_tail_rows

    movq %r10, %rax
    imulq %r8, %rax
    addq 8(%rsp), %rax              # src tile-row base
    movq 24(%rsp), %rcx
    andq $-16, %rcx                 # first tail column
    shlq $6, %rcx
    addq %rcx, %rax                 # first tail source column

    movq 24(%rsp), %rdi
    shrq $4, %rdi                   # destination tail row tile
    imulq %r9, %rdi
    addq 0(%rsp), %rdi
    movq %r10, %rsi
    shlq $10, %rsi
    addq %rsi, %rdi                 # row offset is zero for tail tile

    movq 40(%rsp), %r11             # columns in partial tile
    cmpq $8, %r11
    jb .Ls_transpose_tail_col_try4

    S_MISC_TRANSPOSE8 0, 0
    S_MISC_TRANSPOSE8 32, 512
    addq $512, %rax
    addq $32, %rdi
    subq $8, %r11
    jz .Ls_transpose_tail_col_next_bi

.Ls_transpose_tail_col_try4:
    cmpq $4, %r11
    jb .Ls_transpose_tail_col_scalar
    S_MISC_TRANSPOSE8X4 0, 0
    S_MISC_TRANSPOSE8X4 32, 512
    addq $256, %rax
    addq $16, %rdi
    subq $4, %r11
    jz .Ls_transpose_tail_col_next_bi

.Ls_transpose_tail_col_scalar:
    testq %r11, %r11
    jz .Ls_transpose_tail_col_next_bi

.Ls_transpose_tail_col_scalar_loop:
    vmovss    0(%rax), %xmm0
    vmovss %xmm0,    0(%rdi)
    vmovss    4(%rax), %xmm0
    vmovss %xmm0,   64(%rdi)
    vmovss    8(%rax), %xmm0
    vmovss %xmm0,  128(%rdi)
    vmovss   12(%rax), %xmm0
    vmovss %xmm0,  192(%rdi)
    vmovss   16(%rax), %xmm0
    vmovss %xmm0,  256(%rdi)
    vmovss   20(%rax), %xmm0
    vmovss %xmm0,  320(%rdi)
    vmovss   24(%rax), %xmm0
    vmovss %xmm0,  384(%rdi)
    vmovss   28(%rax), %xmm0
    vmovss %xmm0,  448(%rdi)
    vmovss   32(%rax), %xmm0
    vmovss %xmm0,  512(%rdi)
    vmovss   36(%rax), %xmm0
    vmovss %xmm0,  576(%rdi)
    vmovss   40(%rax), %xmm0
    vmovss %xmm0,  640(%rdi)
    vmovss   44(%rax), %xmm0
    vmovss %xmm0,  704(%rdi)
    vmovss   48(%rax), %xmm0
    vmovss %xmm0,  768(%rdi)
    vmovss   52(%rax), %xmm0
    vmovss %xmm0,  832(%rdi)
    vmovss   56(%rax), %xmm0
    vmovss %xmm0,  896(%rdi)
    vmovss   60(%rax), %xmm0
    vmovss %xmm0,  960(%rdi)

    addq $64, %rax
    addq $4, %rdi
    decq %r11
    jnz .Ls_transpose_tail_col_scalar_loop

.Ls_transpose_tail_col_next_bi:
    incq %r10
    jmp .Ls_transpose_tail_col_bi

.Ls_transpose_tail_rows:
    # Handle the final partial source row tile across all columns.
    movq 16(%rsp), %r11
    andq $15, %r11                  # tail row count
    testq %r11, %r11
    jz .Ls_transpose_all_done

    movq 16(%rsp), %r10
    shrq $4, %r10                   # full source row tiles
    movq %r10, %rax
    imulq %r8, %rax
    addq 8(%rsp), %rax              # src tail tile-row base
    movq %rax, 56(%rsp)
    movq %r10, %rax
    shlq $10, %rax
    movq %rax, 40(%rsp)             # destination column offset
    xorq %r10, %r10                 # row offset within source tail tile

.Ls_transpose_tail_row_chunk:
    testq %r11, %r11
    jz .Ls_transpose_all_done
    movq %r11, %rdx
    cmpq $8, %rdx
    jbe .Ls_transpose_tail_row_chunk_ready
    movq $8, %rdx

.Ls_transpose_tail_row_chunk_ready:
    xorq %rcx, %rcx                 # source column

.Ls_transpose_tail_row_col8:
    movq 24(%rsp), %rsi
    subq %rcx, %rsi
    cmpq $8, %rsi
    jb .Ls_transpose_tail_row_scalar_cols

    movq 56(%rsp), %rax
    movq %rcx, %rsi
    shlq $6, %rsi
    addq %rsi, %rax
    leaq (%rax,%r10,4), %rax        # src block pointer

    movq %rcx, %rdi
    shrq $4, %rdi
    imulq %r9, %rdi
    addq 0(%rsp), %rdi
    addq 40(%rsp), %rdi
    movq %r10, %rsi
    shlq $6, %rsi
    addq %rsi, %rdi
    movq %rcx, %rsi
    andq $15, %rsi
    leaq (%rdi,%rsi,4), %rdi        # dst block pointer

    cmpq $8, %rdx
    jne .Ls_transpose_tail_row_partial8
    S_MISC_TRANSPOSE8 0, 0
    jmp .Ls_transpose_tail_row_col8_next

.Ls_transpose_tail_row_partial8:
    S_MISC_TRANSPOSE8_LOAD 0
    vmovups %ymm8,    0(%rdi)
    cmpq $1, %rdx
    je .Ls_transpose_tail_row_col8_next
    vmovups %ymm9,   64(%rdi)
    cmpq $2, %rdx
    je .Ls_transpose_tail_row_col8_next
    vmovups %ymm10, 128(%rdi)
    cmpq $3, %rdx
    je .Ls_transpose_tail_row_col8_next
    vmovups %ymm11, 192(%rdi)
    cmpq $4, %rdx
    je .Ls_transpose_tail_row_col8_next
    vmovups %ymm12, 256(%rdi)
    cmpq $5, %rdx
    je .Ls_transpose_tail_row_col8_next
    vmovups %ymm13, 320(%rdi)
    cmpq $6, %rdx
    je .Ls_transpose_tail_row_col8_next
    vmovups %ymm14, 384(%rdi)

.Ls_transpose_tail_row_col8_next:
    addq $8, %rcx
    jmp .Ls_transpose_tail_row_col8

.Ls_transpose_tail_row_scalar_cols:
    movq 24(%rsp), %rsi
    subq %rcx, %rsi
    cmpq $4, %rsi
    jb .Ls_transpose_tail_row_scalar_cols_really

    movq 56(%rsp), %rax
    movq %rcx, %rsi
    shlq $6, %rsi
    addq %rsi, %rax
    leaq (%rax,%r10,4), %rax        # src block pointer

    movq %rcx, %rdi
    shrq $4, %rdi
    imulq %r9, %rdi
    addq 0(%rsp), %rdi
    addq 40(%rsp), %rdi
    movq %r10, %rsi
    shlq $6, %rsi
    addq %rsi, %rdi
    movq %rcx, %rsi
    andq $15, %rsi
    leaq (%rdi,%rsi,4), %rdi        # dst block pointer

    cmpq $8, %rdx
    jne .Ls_transpose_tail_row_partial4
    S_MISC_TRANSPOSE8X4 0, 0
    jmp .Ls_transpose_tail_row_col4_next

.Ls_transpose_tail_row_partial4:
    S_MISC_TRANSPOSE8X4_LOAD 0
    vmovups %xmm4,    0(%rdi)
    cmpq $1, %rdx
    je .Ls_transpose_tail_row_col4_next
    vmovups %xmm5,   64(%rdi)
    cmpq $2, %rdx
    je .Ls_transpose_tail_row_col4_next
    vmovups %xmm6,  128(%rdi)
    cmpq $3, %rdx
    je .Ls_transpose_tail_row_col4_next
    vmovups %xmm7,  192(%rdi)
    cmpq $4, %rdx
    je .Ls_transpose_tail_row_col4_next
    vextractf128 $1, %ymm4, 256(%rdi)
    cmpq $5, %rdx
    je .Ls_transpose_tail_row_col4_next
    vextractf128 $1, %ymm5, 320(%rdi)
    cmpq $6, %rdx
    je .Ls_transpose_tail_row_col4_next
    vextractf128 $1, %ymm6, 384(%rdi)

.Ls_transpose_tail_row_col4_next:
    addq $4, %rcx
    jmp .Ls_transpose_tail_row_col8

.Ls_transpose_tail_row_scalar_cols_really:
    cmpq 24(%rsp), %rcx
    jae .Ls_transpose_tail_row_chunk_done

.Ls_transpose_tail_row_scalar_col_loop:
    movq 56(%rsp), %rax
    movq %rcx, %rsi
    shlq $6, %rsi
    addq %rsi, %rax
    leaq (%rax,%r10,4), %rax        # src column pointer

    movq %rcx, %rdi
    shrq $4, %rdi
    imulq %r9, %rdi
    addq 0(%rsp), %rdi
    addq 40(%rsp), %rdi
    movq %r10, %rsi
    shlq $6, %rsi
    addq %rsi, %rdi
    movq %rcx, %rsi
    andq $15, %rsi
    leaq (%rdi,%rsi,4), %rdi        # dst column pointer

    vmovss    0(%rax), %xmm0
    vmovss %xmm0,    0(%rdi)
    cmpq $1, %rdx
    je .Ls_transpose_tail_row_scalar_next
    vmovss    4(%rax), %xmm0
    vmovss %xmm0,   64(%rdi)
    cmpq $2, %rdx
    je .Ls_transpose_tail_row_scalar_next
    vmovss    8(%rax), %xmm0
    vmovss %xmm0,  128(%rdi)
    cmpq $3, %rdx
    je .Ls_transpose_tail_row_scalar_next
    vmovss   12(%rax), %xmm0
    vmovss %xmm0,  192(%rdi)
    cmpq $4, %rdx
    je .Ls_transpose_tail_row_scalar_next
    vmovss   16(%rax), %xmm0
    vmovss %xmm0,  256(%rdi)
    cmpq $5, %rdx
    je .Ls_transpose_tail_row_scalar_next
    vmovss   20(%rax), %xmm0
    vmovss %xmm0,  320(%rdi)
    cmpq $6, %rdx
    je .Ls_transpose_tail_row_scalar_next
    vmovss   24(%rax), %xmm0
    vmovss %xmm0,  384(%rdi)
    cmpq $7, %rdx
    je .Ls_transpose_tail_row_scalar_next
    vmovss   28(%rax), %xmm0
    vmovss %xmm0,  448(%rdi)

.Ls_transpose_tail_row_scalar_next:
    incq %rcx
    cmpq 24(%rsp), %rcx
    jb .Ls_transpose_tail_row_scalar_col_loop

.Ls_transpose_tail_row_chunk_done:
    subq %rdx, %r11
    addq %rdx, %r10
    jmp .Ls_transpose_tail_row_chunk

.Ls_transpose_all_done:
    vzeroupper
    addq $64, %rsp
    ret

    .size s_transpose_th16, .-s_transpose_th16


# ============================================================================
# s_memcpy
#
# Copies n fp32 elements from src to dst.
# Main body: 16 floats per iteration (2+2 vmovups instructions).
# Tail: compact scalar copy for n % 16.
# ============================================================================
    .global s_memcpy
    .type s_memcpy, @function
    .p2align 5

s_memcpy:
    # rdi = dst
    # rsi = src
    # rdx = n (elements)

    testq %rdx, %rdx
    je .Lfp32memcpy_done

    movq %rdx, %rcx
    shrq $4, %rcx
    jz .Lfp32memcpy_tail

    .p2align 4
.Lfp32memcpy_loop16:
    vmovups    0(%rsi), %ymm0
    vmovups   32(%rsi), %ymm1
    vmovups %ymm0,    0(%rdi)
    vmovups %ymm1,   32(%rdi)

    addq $64, %rsi
    addq $64, %rdi
    decq %rcx
    jne .Lfp32memcpy_loop16

.Lfp32memcpy_tail:
    andq $15, %rdx
    jz .Lfp32memcpy_done

    movq %rdx, %rcx
    shlq $2, %rcx
    rep movsb

.Lfp32memcpy_done:
    vzeroupper
    ret

    .size s_memcpy, .-s_memcpy

# ============================================================================
# s_scalar_multiply
# void s_scalar_multiply(f32* dst, f32 a, u64 n)
# Computes dst *= a.
# Main body: 16 fp32 / iter
# Tail: scalar for n % 16
# ============================================================================
    .global s_scalar_multiply
    .type s_scalar_multiply, @function
    .p2align 5

s_scalar_multiply:
    # rdi = dst
    # rsi = n
    # xmm0 = a

    testq %rsi, %rsi
    je .Lsm_done

    vmovups %xmm0, %xmm14
    vbroadcastss %xmm0, %ymm8

    movq %rsi, %rcx
    shrq $4, %rcx
    jz .Lsm_tail

    .p2align 4
.Lsm_loop16:
    vmulps    0(%rdi), %ymm8, %ymm0
    vmulps   32(%rdi), %ymm8, %ymm1
    vmovups %ymm0,    0(%rdi)
    vmovups %ymm1,   32(%rdi)

    addq $64, %rdi
    decq %rcx
    jne .Lsm_loop16

.Lsm_tail:
    andq $15, %rsi
    jz .Lsm_done

    movq %rsi, %rcx
.Lsm_tail_loop:
    vmovss   (%rdi), %xmm2
    vmulss %xmm14, %xmm2, %xmm2
    vmovss %xmm2,   (%rdi)
    addq $4, %rdi
    decq %rcx
    jne .Lsm_tail_loop

.Lsm_done:
    vzeroupper
    ret

    .size s_scalar_multiply, .-s_scalar_multiply

# ============================================================================
# s_patch_chol_diag_th16
# void s_patch_chol_diag_th16(f32* dst, u64 n)
#
# For TH=16 tiled lower-triangular factors, invert diagonal entries in place:
#   dst(i,i) <- 1.0f / dst(i,i)
# Handles arbitrary n.
# ============================================================================
    .global s_patch_chol_diag_th16
    .type s_patch_chol_diag_th16, @function
    .p2align 5

s_patch_chol_diag_th16:
    # rdi = dst
    # rsi = n

    testq %rsi, %rsi
    je .Lpatch_done

    movq %rsi, %r8
    andq $15, %r8                  # tail rows in final partial tile

    movq %rsi, %rcx
    shrq $4, %rcx                  # nblocks = n/16

    movq %rsi, %rdx
    shlq $6, %rdx                  # n*64
    addq $1024, %rdx               # diagonal-block stride in bytes

    movl $0x3f800000, %eax         # 1.0f
    vmovd %eax, %xmm15

    testq %rcx, %rcx
    je .Lpatch_tail

.Lpatch_block:
    vmovss    0(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,    0(%rdi)

    vmovss   68(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,   68(%rdi)

    vmovss  136(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,  136(%rdi)

    vmovss  204(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,  204(%rdi)

    vmovss  272(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,  272(%rdi)

    vmovss  340(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,  340(%rdi)

    vmovss  408(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,  408(%rdi)

    vmovss  476(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,  476(%rdi)

    vmovss  544(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,  544(%rdi)

    vmovss  612(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,  612(%rdi)

    vmovss  680(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,  680(%rdi)

    vmovss  748(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,  748(%rdi)

    vmovss  816(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,  816(%rdi)

    vmovss  884(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,  884(%rdi)

    vmovss  952(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,  952(%rdi)

    vmovss 1020(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0, 1020(%rdi)

    addq %rdx, %rdi
    decq %rcx
    jne .Lpatch_block

.Lpatch_tail:
    testq %r8, %r8
    je .Lpatch_done

    vmovss    0(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,    0(%rdi)
    cmpq $1, %r8
    je .Lpatch_done

    vmovss   68(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,   68(%rdi)
    cmpq $2, %r8
    je .Lpatch_done

    vmovss  136(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,  136(%rdi)
    cmpq $3, %r8
    je .Lpatch_done

    vmovss  204(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,  204(%rdi)
    cmpq $4, %r8
    je .Lpatch_done

    vmovss  272(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,  272(%rdi)
    cmpq $5, %r8
    je .Lpatch_done

    vmovss  340(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,  340(%rdi)
    cmpq $6, %r8
    je .Lpatch_done

    vmovss  408(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,  408(%rdi)
    cmpq $7, %r8
    je .Lpatch_done

    vmovss  476(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,  476(%rdi)
    cmpq $8, %r8
    je .Lpatch_done

    vmovss  544(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,  544(%rdi)
    cmpq $9, %r8
    je .Lpatch_done

    vmovss  612(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,  612(%rdi)
    cmpq $10, %r8
    je .Lpatch_done

    vmovss  680(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,  680(%rdi)
    cmpq $11, %r8
    je .Lpatch_done

    vmovss  748(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,  748(%rdi)
    cmpq $12, %r8
    je .Lpatch_done

    vmovss  816(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,  816(%rdi)
    cmpq $13, %r8
    je .Lpatch_done

    vmovss  884(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,  884(%rdi)
    cmpq $14, %r8
    je .Lpatch_done

    vmovss  952(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,  952(%rdi)

.Lpatch_done:
    vzeroupper
    ret

    .size s_patch_chol_diag_th16, .-s_patch_chol_diag_th16

# ============================================================================
# s_patch_chol_diag_th8
# void s_patch_chol_diag_th8(f32* dst, u64 n)
#
# For TH=8 tiled lower-triangular factors, invert diagonal entries in place:
#   dst(i,i) <- 1.0f / dst(i,i)
# Handles arbitrary n.
# ============================================================================
    .global s_patch_chol_diag_th8
    .type s_patch_chol_diag_th8, @function
    .p2align 5

s_patch_chol_diag_th8:
    # rdi = dst
    # rsi = n

    testq %rsi, %rsi
    je .Ls_patch8_done

    movq %rsi, %r8
    andq $7, %r8                   # tail rows in final partial tile

    movq %rsi, %rcx
    shrq $3, %rcx                  # nblocks = n/8

    movq %rsi, %rdx
    shlq $5, %rdx                  # n*32
    addq $256, %rdx                # diagonal-block stride in bytes

    movl $0x3f800000, %eax         # 1.0f
    vmovd %eax, %xmm15

    testq %rcx, %rcx
    je .Ls_patch8_tail

.Ls_patch8_block:
    vmovss    0(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,    0(%rdi)

    vmovss   36(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,   36(%rdi)

    vmovss   72(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,   72(%rdi)

    vmovss  108(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,  108(%rdi)

    vmovss  144(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,  144(%rdi)

    vmovss  180(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,  180(%rdi)

    vmovss  216(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,  216(%rdi)

    vmovss  252(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,  252(%rdi)

    addq %rdx, %rdi
    decq %rcx
    jne .Ls_patch8_block

.Ls_patch8_tail:
    testq %r8, %r8
    je .Ls_patch8_done

    vmovss    0(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,    0(%rdi)
    cmpq $1, %r8
    je .Ls_patch8_done

    vmovss   36(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,   36(%rdi)
    cmpq $2, %r8
    je .Ls_patch8_done

    vmovss   72(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,   72(%rdi)
    cmpq $3, %r8
    je .Ls_patch8_done

    vmovss  108(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,  108(%rdi)
    cmpq $4, %r8
    je .Ls_patch8_done

    vmovss  144(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,  144(%rdi)
    cmpq $5, %r8
    je .Ls_patch8_done

    vmovss  180(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,  180(%rdi)
    cmpq $6, %r8
    je .Ls_patch8_done

    vmovss  216(%rdi), %xmm0
    vdivss %xmm0, %xmm15, %xmm0
    vmovss %xmm0,  216(%rdi)

.Ls_patch8_done:
    vzeroupper
    ret

    .size s_patch_chol_diag_th8, .-s_patch_chol_diag_th8


# ============================================================================
# d_memcpy
#
# Copies n fp64 elements from src to dst.
# Main body: 8 doubles per iteration (2+2 vmovupd instructions).
# Tail: compact byte copy for n % 8.
# ============================================================================
    .global d_memcpy
    .type d_memcpy, @function
    .p2align 5

d_memcpy:
    # rdi = dst
    # rsi = src
    # rdx = n (elements)

    testq %rdx, %rdx
    je .Ld_memcpy_done

    movq %rdx, %rcx
    shrq $3, %rcx
    jz .Ld_memcpy_tail

    .p2align 4
.Ld_memcpy_loop8:
    vmovupd    0(%rsi), %ymm0
    vmovupd   32(%rsi), %ymm1
    vmovupd %ymm0,    0(%rdi)
    vmovupd %ymm1,   32(%rdi)

    addq $64, %rsi
    addq $64, %rdi
    decq %rcx
    jne .Ld_memcpy_loop8

.Ld_memcpy_tail:
    andq $7, %rdx
    jz .Ld_memcpy_done

    movq %rdx, %rcx
    shlq $3, %rcx
    rep movsb

.Ld_memcpy_done:
    vzeroupper
    ret

    .size d_memcpy, .-d_memcpy

# ============================================================================
# s_right_diag_multiply_th16
# void s_right_diag_multiply_th16(f32* dst, f32* A, f32* d, u64 n, u64 m)
#
# Computes dst = A * diag(d) for an n x m fp32 matrix in TH=16 tiled format.
# Handles arbitrary n and m by operating over padded final row tiles.
# ============================================================================
    .global s_right_diag_multiply_th16
    .type s_right_diag_multiply_th16, @function
    .p2align 5

s_right_diag_multiply_th16:
    # rdi = dst, rsi = A, rdx = d, rcx = n, r8 = m
    pushq %rbx

    testq %rcx, %rcx
    je .Ls_rdiag16_done
    testq %r8, %r8
    je .Ls_rdiag16_done

    movq %rdx, %rbx                # d base
    movq %rdi, %r9                 # dst tile pointer
    movq %rsi, %r10                # A tile pointer
    leaq 15(%rcx), %r11
    shrq $4, %r11                  # number of row tiles
    movq %r8, %rax
    shlq $6, %rax                  # tile stride = m * 16 * sizeof(f32)

.Ls_rdiag16_tile_loop:
    movq %r9, %rdi                 # dst column pointer
    movq %r10, %rsi                # A column pointer
    movq %rbx, %rcx                # d pointer
    movq %r8, %rdx                 # columns remaining

    .p2align 4
.Ls_rdiag16_col_loop:
    vbroadcastss (%rcx), %ymm4
    vmulps    0(%rsi), %ymm4, %ymm0
    vmulps   32(%rsi), %ymm4, %ymm1
    vmovups %ymm0,    0(%rdi)
    vmovups %ymm1,   32(%rdi)

    addq $4, %rcx
    addq $64, %rsi
    addq $64, %rdi
    decq %rdx
    jne .Ls_rdiag16_col_loop

    addq %rax, %r10
    addq %rax, %r9
    decq %r11
    jne .Ls_rdiag16_tile_loop

.Ls_rdiag16_done:
    vzeroupper
    popq %rbx
    ret

    .size s_right_diag_multiply_th16, .-s_right_diag_multiply_th16


# ============================================================================
# s_right_diag_multiply_th8
# void s_right_diag_multiply_th8(f32* dst, f32* A, f32* d, u64 n, u64 m)
#
# Computes dst = A * diag(d) for an n x m fp32 matrix in TH=8 tiled format.
# ============================================================================
    .global s_right_diag_multiply_th8
    .type s_right_diag_multiply_th8, @function
    .p2align 5

s_right_diag_multiply_th8:
    # rdi = dst, rsi = A, rdx = d, rcx = n, r8 = m
    pushq %rbx

    testq %rcx, %rcx
    je .Ls_rdiag8_done
    testq %r8, %r8
    je .Ls_rdiag8_done

    movq %rdx, %rbx
    movq %rdi, %r9
    movq %rsi, %r10
    leaq 7(%rcx), %r11
    shrq $3, %r11                  # number of row tiles
    movq %r8, %rax
    shlq $5, %rax                  # tile stride = m * 8 * sizeof(f32)

.Ls_rdiag8_tile_loop:
    movq %r9, %rdi
    movq %r10, %rsi
    movq %rbx, %rcx
    movq %r8, %rdx

    .p2align 4
.Ls_rdiag8_col4_loop:
    cmpq $4, %rdx
    jb .Ls_rdiag8_col_tail

    vbroadcastss    0(%rcx), %ymm4
    vbroadcastss    4(%rcx), %ymm5
    vbroadcastss    8(%rcx), %ymm6
    vbroadcastss   12(%rcx), %ymm7
    vmulps    0(%rsi), %ymm4, %ymm0
    vmulps   32(%rsi), %ymm5, %ymm1
    vmulps   64(%rsi), %ymm6, %ymm2
    vmulps   96(%rsi), %ymm7, %ymm3
    vmovups %ymm0,    0(%rdi)
    vmovups %ymm1,   32(%rdi)
    vmovups %ymm2,   64(%rdi)
    vmovups %ymm3,   96(%rdi)

    addq $16, %rcx
    addq $128, %rsi
    addq $128, %rdi
    subq $4, %rdx
    jne .Ls_rdiag8_col4_loop

.Ls_rdiag8_col_tail:
    testq %rdx, %rdx
    je .Ls_rdiag8_full_tile_done

.Ls_rdiag8_col_tail_loop:
    vbroadcastss (%rcx), %ymm4
    vmulps    0(%rsi), %ymm4, %ymm0
    vmovups %ymm0,    0(%rdi)

    addq $4, %rcx
    addq $32, %rsi
    addq $32, %rdi
    decq %rdx
    jne .Ls_rdiag8_col_tail_loop

.Ls_rdiag8_full_tile_done:
    addq %rax, %r10
    addq %rax, %r9
    decq %r11
    jne .Ls_rdiag8_tile_loop

.Ls_rdiag8_done:
    vzeroupper
    popq %rbx
    ret

    .size s_right_diag_multiply_th8, .-s_right_diag_multiply_th8


# ============================================================================
# d_right_diag_multiply_th8
# void d_right_diag_multiply_th8(f64* dst, f64* A, f64* d, u64 n, u64 m)
#
# Computes dst = A * diag(d) for an n x m fp64 matrix in TH=8 tiled format.
# ============================================================================
    .global d_right_diag_multiply_th8
    .type d_right_diag_multiply_th8, @function
    .p2align 5

d_right_diag_multiply_th8:
    # rdi = dst, rsi = A, rdx = d, rcx = n, r8 = m
    pushq %rbx

    testq %rcx, %rcx
    je .Ld_rdiag8_done
    testq %r8, %r8
    je .Ld_rdiag8_done

    movq %rdx, %rbx
    movq %rdi, %r9
    movq %rsi, %r10
    leaq 7(%rcx), %r11
    shrq $3, %r11                  # number of row tiles
    movq %r8, %rax
    shlq $6, %rax                  # tile stride = m * 8 * sizeof(f64)

.Ld_rdiag8_tile_loop:
    movq %r9, %rdi
    movq %r10, %rsi
    movq %rbx, %rcx
    movq %r8, %rdx

    .p2align 4
.Ld_rdiag8_col_loop:
    vbroadcastsd (%rcx), %ymm4
    vmulpd    0(%rsi), %ymm4, %ymm0
    vmulpd   32(%rsi), %ymm4, %ymm1
    vmovupd %ymm0,    0(%rdi)
    vmovupd %ymm1,   32(%rdi)

    addq $8, %rcx
    addq $64, %rsi
    addq $64, %rdi
    decq %rdx
    jne .Ld_rdiag8_col_loop

    addq %rax, %r10
    addq %rax, %r9
    decq %r11
    jne .Ld_rdiag8_tile_loop

.Ld_rdiag8_done:
    vzeroupper
    popq %rbx
    ret

    .size d_right_diag_multiply_th8, .-d_right_diag_multiply_th8


# ============================================================================
# d_zero(f64* dst, u64 n)
#
# Zeroes out n fp64 elements at dst.
# Main body: 8 doubles per iteration (2 vmovupd stores).
# Tail: compact scalar stores for n % 8.
# ============================================================================
    .global d_zero
    .type d_zero, @function
    .p2align 5

d_zero:
    # rdi = dst
    # rsi = n (elements)
    testq %rsi, %rsi
    je .Ld_zero_done

    vxorpd %ymm0, %ymm0, %ymm0

    movq %rsi, %rcx
    shrq $3, %rcx
    jz .Ld_zero_tail

    .p2align 4
.Ld_zero_loop8:
    vmovupd %ymm0,   0(%rdi)
    vmovupd %ymm0,  32(%rdi)
    addq $64, %rdi
    decq %rcx
    jne .Ld_zero_loop8

.Ld_zero_tail:
    andq $7, %rsi
    jz .Ld_zero_done

    xorl %eax, %eax
    movq %rsi, %rcx
    rep stosq

.Ld_zero_done:
    vzeroupper
    ret

    .size d_zero, .-d_zero

# ============================================================================
# void d_axpy(f64* x, f64* y, f64 a, f64 b, u64 n)
# Computes y = a * x + b * y
# Main body: 8 fp64 / iter
# Tail: scalar for n % 8
# ============================================================================
    .global d_axpy
    .type d_axpy, @function
    .p2align 5

d_axpy:
    # rdi = x
    # rsi = y
    # rdx = n
    # xmm0 = a
    # xmm1 = b
    testq %rdx, %rdx
    je .Ld_axpy_done

    vmovupd %xmm0, %xmm14
    vmovupd %xmm1, %xmm15
    vbroadcastsd %xmm0, %ymm8
    vbroadcastsd %xmm1, %ymm9

    movq %rdx, %rcx
    shrq $3, %rcx
    jz .Ld_axpy_tail

    .p2align 4
.Ld_axpy_loop8:
    vmulpd   0(%rdi), %ymm8, %ymm0
    vmulpd   0(%rsi), %ymm9, %ymm2
    vaddpd %ymm2, %ymm0, %ymm0
    vmovupd %ymm0,   0(%rsi)

    vmulpd  32(%rdi), %ymm8, %ymm1
    vmulpd  32(%rsi), %ymm9, %ymm3
    vaddpd %ymm3, %ymm1, %ymm1
    vmovupd %ymm1,  32(%rsi)

    addq $64, %rdi
    addq $64, %rsi
    decq %rcx
    jne .Ld_axpy_loop8

.Ld_axpy_tail:
    andq $7, %rdx
    jz .Ld_axpy_done

    movq %rdx, %rcx
.Ld_axpy_tail_loop:
    vmovsd   (%rdi), %xmm2
    vmulsd %xmm14, %xmm2, %xmm2
    vmovsd   (%rsi), %xmm3
    vmulsd %xmm15, %xmm3, %xmm3
    vaddsd %xmm3, %xmm2, %xmm2
    vmovsd %xmm2,   (%rsi)
    addq $8, %rdi
    addq $8, %rsi
    decq %rcx
    jne .Ld_axpy_tail_loop

.Ld_axpy_done:
    vzeroupper
    ret

    .size d_axpy, .-d_axpy

# ============================================================================
# void d_add(f64* x, f64* y, u64 n)
# Computes x = x + y
# Main body: 8 fp64 / iter
# Tail: scalar for n % 8
# ============================================================================
    .global d_add
    .type d_add, @function
    .p2align 5

d_add:
    # rdi = x
    # rsi = y
    # rdx = n
    testq %rdx, %rdx
    je .Ld_add_done

    movq %rdx, %rcx
    shrq $3, %rcx
    jz .Ld_add_tail

    .p2align 4
.Ld_add_loop8:
    vmovupd   0(%rdi), %ymm0
    vaddpd    0(%rsi), %ymm0, %ymm0
    vmovupd %ymm0,   0(%rdi)

    vmovupd  32(%rdi), %ymm1
    vaddpd   32(%rsi), %ymm1, %ymm1
    vmovupd %ymm1,  32(%rdi)

    addq $64, %rdi
    addq $64, %rsi
    decq %rcx
    jne .Ld_add_loop8

.Ld_add_tail:
    andq $7, %rdx
    jz .Ld_add_done

    movq %rdx, %rcx
.Ld_add_tail_loop:
    vmovsd   (%rdi), %xmm0
    vaddsd   (%rsi), %xmm0, %xmm0
    vmovsd %xmm0,   (%rdi)
    addq $8, %rdi
    addq $8, %rsi
    decq %rcx
    jne .Ld_add_tail_loop

.Ld_add_done:
    vzeroupper
    ret

    .size d_add, .-d_add

# ============================================================================
# d_scalar_multiply
# void d_scalar_multiply(f64* dst, f64 a, u64 n)
# Computes dst *= a.
# Main body: 8 fp64 / iter
# Tail: scalar for n % 8
# ============================================================================
    .global d_scalar_multiply
    .type d_scalar_multiply, @function
    .p2align 5

d_scalar_multiply:
    # rdi = dst
    # rsi = n
    # xmm0 = a

    testq %rsi, %rsi
    je .Ld_sm_done

    vmovupd %xmm0, %xmm14
    vbroadcastsd %xmm0, %ymm8

    movq %rsi, %rcx
    shrq $3, %rcx
    jz .Ld_sm_tail

    .p2align 4
.Ld_sm_loop8:
    vmulpd    0(%rdi), %ymm8, %ymm0
    vmulpd   32(%rdi), %ymm8, %ymm1
    vmovupd %ymm0,    0(%rdi)
    vmovupd %ymm1,   32(%rdi)

    addq $64, %rdi
    decq %rcx
    jne .Ld_sm_loop8

.Ld_sm_tail:
    andq $7, %rsi
    jz .Ld_sm_done

    movq %rsi, %rcx
.Ld_sm_tail_loop:
    vmovsd   (%rdi), %xmm2
    vmulsd %xmm14, %xmm2, %xmm2
    vmovsd %xmm2,   (%rdi)
    addq $8, %rdi
    decq %rcx
    jne .Ld_sm_tail_loop

.Ld_sm_done:
    vzeroupper
    ret

    .size d_scalar_multiply, .-d_scalar_multiply

# ============================================================================
# d_materialize_identity_th8
#
# Materializes an n x n fp64 identity matrix in TH=8 tiled format.
# Storage is ceil(n / 8) row tiles, each 8 x n elements.
# ============================================================================
    .global d_materialize_identity_th8
    .type d_materialize_identity_th8, @function
    .p2align 5

d_materialize_identity_th8:
    # rdi = f64* dst
    # rsi = u64 n

    testq %rsi, %rsi
    je .Ld_id_done

    vxorpd %ymm0, %ymm0, %ymm0
    movq %rdi, %r8                  # r8 = dst base
    movq %rsi, %r9
    addq $7, %r9
    shrq $3, %r9                    # r9 = ceil(n / 8)
    imulq %rsi, %r9                 # r9 = number of 64-byte column chunks

    movq %r9, %rcx
    shrq $2, %rcx                   # 4 chunks = 256 bytes per main iteration
    jz .Ld_id_zero_tail

    .p2align 4
.Ld_id_zero_256:
    vmovupd %ymm0,    0(%rdi)
    vmovupd %ymm0,   32(%rdi)
    vmovupd %ymm0,   64(%rdi)
    vmovupd %ymm0,   96(%rdi)
    vmovupd %ymm0,  128(%rdi)
    vmovupd %ymm0,  160(%rdi)
    vmovupd %ymm0,  192(%rdi)
    vmovupd %ymm0,  224(%rdi)
    addq $256, %rdi
    decq %rcx
    jnz .Ld_id_zero_256

.Ld_id_zero_tail:
    andq $3, %r9
    jz .Ld_id_diag

.Ld_id_zero_64:
    vmovupd %ymm0,   0(%rdi)
    vmovupd %ymm0,  32(%rdi)
    addq $64, %rdi
    decq %r9
    jnz .Ld_id_zero_64

.Ld_id_diag:
    movabsq $0x3ff0000000000000, %rax
    movq %r8, %rdi
    movq %rsi, %rcx
    xorl %r9d, %r9d                 # row index within the current tile
    movq %rsi, %r10
    shlq $6, %r10
    addq $8, %r10                   # stride from row 7 to row 8 on the diagonal

.Ld_id_diag_loop:
    movq %rax, (%rdi)
    decq %rcx
    jz .Ld_id_done
    cmpq $7, %r9
    je .Ld_id_diag_next_tile
    addq $72, %rdi
    incq %r9
    jmp .Ld_id_diag_loop

.Ld_id_diag_next_tile:
    addq %r10, %rdi
    xorl %r9d, %r9d
    jmp .Ld_id_diag_loop

.Ld_id_done:
    vzeroupper
    ret

    .size d_materialize_identity_th8, .-d_materialize_identity_th8

# ============================================================================
# d_transpose_th8
#
# Transpose an nrows x ncols fp64 matrix stored in TH=8 tiled format.
# The result is an ncols x nrows matrix, also stored in TH=8 tiled format.
#
# void d_transpose_th8(f64* dst, f64* src, u64 nrows, u64 ncols);
# ============================================================================

    .macro D_MISC_TRANSPOSE4_LOAD src_off
    vmovupd \src_off(%rax), %ymm0
    vmovupd \src_off+64(%rax), %ymm1
    vmovupd \src_off+128(%rax), %ymm2
    vmovupd \src_off+192(%rax), %ymm3

    vunpcklpd %ymm1, %ymm0, %ymm4
    vunpckhpd %ymm1, %ymm0, %ymm5
    vunpcklpd %ymm3, %ymm2, %ymm6
    vunpckhpd %ymm3, %ymm2, %ymm7

    vperm2f128 $0x20, %ymm6, %ymm4, %ymm0
    vperm2f128 $0x20, %ymm7, %ymm5, %ymm1
    vperm2f128 $0x31, %ymm6, %ymm4, %ymm2
    vperm2f128 $0x31, %ymm7, %ymm5, %ymm3
    .endm

    .macro D_MISC_TRANSPOSE4_STORE dst_off
    vmovupd %ymm0, \dst_off(%rdi)
    vmovupd %ymm1, \dst_off+64(%rdi)
    vmovupd %ymm2, \dst_off+128(%rdi)
    vmovupd %ymm3, \dst_off+192(%rdi)
    .endm

    .macro D_MISC_TRANSPOSE4 src_off, dst_off
    D_MISC_TRANSPOSE4_LOAD \src_off
    D_MISC_TRANSPOSE4_STORE \dst_off
    .endm

    .global d_transpose_th8
    .type d_transpose_th8, @function
    .p2align 5

d_transpose_th8:
    # rdi = dst base, rsi = src base, rdx = nrows, rcx = ncols

    subq $64, %rsp
    movq %rdi, 0(%rsp)
    movq %rsi, 8(%rsp)
    movq %rdx, 16(%rsp)
    movq %rcx, 24(%rsp)

    movq %rcx, %r8
    shlq $6, %r8                   # r8 = src tile-row stride = ncols * 64

    movq %rdx, %r9
    shlq $6, %r9                   # r9 = dst tile-row stride = nrows * 64

    movq %rdx, %r10
    shrq $3, %r10                  # r10 = n_tile_rows

    movq %rcx, %r11
    shrq $3, %r11                  # r11 = n_tile_cols

    movq %rdi, %rdx                # rdx = dst block base for current source tile-row

    .p2align 4
.Ld_transpose_loop_bi:
    testq %r10, %r10
    jz .Ld_transpose_done

    movq %r11, %rcx                # remaining tile columns
    movq %rsi, %rax                # source block pointer
    movq %rdx, %rdi                # destination block pointer

    .p2align 4
.Ld_transpose_loop_bj:
    testq %rcx, %rcx
    jz .Ld_transpose_next_bi

    D_MISC_TRANSPOSE4 0, 0
    D_MISC_TRANSPOSE4 256, 32
    D_MISC_TRANSPOSE4 32, 256
    D_MISC_TRANSPOSE4 288, 288

    addq $512, %rax
    addq %r9, %rdi
    decq %rcx
    jmp .Ld_transpose_loop_bj

.Ld_transpose_next_bi:
    addq %r8, %rsi
    addq $512, %rdx
    decq %r10
    jmp .Ld_transpose_loop_bi

.Ld_transpose_done:
    # Full 8x8 tiles are complete. Handle the final partial column tile
    # for every full source row tile.
    movq 24(%rsp), %rax
    andq $7, %rax
    testq %rax, %rax
    jz .Ld_transpose_tail_rows
    movq 16(%rsp), %rdx
    shrq $3, %rdx                   # full source row tiles
    testq %rdx, %rdx
    jz .Ld_transpose_tail_rows
    movq %rdx, 32(%rsp)
    movq %rax, 40(%rsp)
    xorq %r10, %r10                 # bi

.Ld_transpose_tail_col_bi:
    cmpq 32(%rsp), %r10
    jae .Ld_transpose_tail_rows

    movq %r10, %rax
    imulq %r8, %rax
    addq 8(%rsp), %rax              # src tile-row base
    movq 24(%rsp), %rcx
    andq $-8, %rcx                  # first tail column
    shlq $6, %rcx
    addq %rcx, %rax

    movq 24(%rsp), %rdi
    shrq $3, %rdi                   # destination tail row tile
    imulq %r9, %rdi
    addq 0(%rsp), %rdi
    movq %r10, %rsi
    shlq $9, %rsi
    addq %rsi, %rdi                 # row offset is zero for tail tile

    movq 40(%rsp), %r11
    cmpq $4, %r11
    jb .Ld_transpose_tail_col_scalar
    D_MISC_TRANSPOSE4 0, 0
    D_MISC_TRANSPOSE4 32, 256
    addq $256, %rax
    addq $32, %rdi
    subq $4, %r11
    jz .Ld_transpose_tail_col_next_bi

.Ld_transpose_tail_col_scalar:
    testq %r11, %r11
    jz .Ld_transpose_tail_col_next_bi

.Ld_transpose_tail_col_scalar_loop:
    vmovsd    0(%rax), %xmm0
    vmovsd %xmm0,    0(%rdi)
    vmovsd    8(%rax), %xmm0
    vmovsd %xmm0,   64(%rdi)
    vmovsd   16(%rax), %xmm0
    vmovsd %xmm0,  128(%rdi)
    vmovsd   24(%rax), %xmm0
    vmovsd %xmm0,  192(%rdi)
    vmovsd   32(%rax), %xmm0
    vmovsd %xmm0,  256(%rdi)
    vmovsd   40(%rax), %xmm0
    vmovsd %xmm0,  320(%rdi)
    vmovsd   48(%rax), %xmm0
    vmovsd %xmm0,  384(%rdi)
    vmovsd   56(%rax), %xmm0
    vmovsd %xmm0,  448(%rdi)

    addq $64, %rax
    addq $8, %rdi
    decq %r11
    jnz .Ld_transpose_tail_col_scalar_loop

.Ld_transpose_tail_col_next_bi:
    incq %r10
    jmp .Ld_transpose_tail_col_bi

.Ld_transpose_tail_rows:
    # Handle the final partial source row tile across all columns.
    movq 16(%rsp), %r11
    andq $7, %r11                   # tail row count
    testq %r11, %r11
    jz .Ld_transpose_all_done

    movq 16(%rsp), %r10
    shrq $3, %r10                   # full source row tiles
    movq %r10, %rax
    imulq %r8, %rax
    addq 8(%rsp), %rax              # src tail tile-row base
    movq %rax, 56(%rsp)
    movq %r10, %rax
    shlq $9, %rax
    movq %rax, 40(%rsp)             # destination column offset
    xorq %r10, %r10                 # row offset within source tail tile

.Ld_transpose_tail_row_chunk:
    testq %r11, %r11
    jz .Ld_transpose_all_done
    movq %r11, %rdx
    cmpq $4, %rdx
    jbe .Ld_transpose_tail_row_chunk_ready
    movq $4, %rdx

.Ld_transpose_tail_row_chunk_ready:
    xorq %rcx, %rcx                 # source column

.Ld_transpose_tail_row_col4:
    movq 24(%rsp), %rsi
    subq %rcx, %rsi
    cmpq $4, %rsi
    jb .Ld_transpose_tail_row_scalar_cols

    movq 56(%rsp), %rax
    movq %rcx, %rsi
    shlq $6, %rsi
    addq %rsi, %rax
    leaq (%rax,%r10,8), %rax        # src block pointer

    movq %rcx, %rdi
    shrq $3, %rdi
    imulq %r9, %rdi
    addq 0(%rsp), %rdi
    addq 40(%rsp), %rdi
    movq %r10, %rsi
    shlq $6, %rsi
    addq %rsi, %rdi
    movq %rcx, %rsi
    andq $7, %rsi
    leaq (%rdi,%rsi,8), %rdi        # dst block pointer

    cmpq $4, %rdx
    jne .Ld_transpose_tail_row_partial4
    D_MISC_TRANSPOSE4 0, 0
    jmp .Ld_transpose_tail_row_col4_next

.Ld_transpose_tail_row_partial4:
    D_MISC_TRANSPOSE4_LOAD 0
    vmovupd %ymm0,   0(%rdi)
    cmpq $1, %rdx
    je .Ld_transpose_tail_row_col4_next
    vmovupd %ymm1,  64(%rdi)
    cmpq $2, %rdx
    je .Ld_transpose_tail_row_col4_next
    vmovupd %ymm2, 128(%rdi)

.Ld_transpose_tail_row_col4_next:
    addq $4, %rcx
    jmp .Ld_transpose_tail_row_col4

.Ld_transpose_tail_row_scalar_cols:
    cmpq 24(%rsp), %rcx
    jae .Ld_transpose_tail_row_chunk_done

.Ld_transpose_tail_row_scalar_col_loop:
    movq 56(%rsp), %rax
    movq %rcx, %rsi
    shlq $6, %rsi
    addq %rsi, %rax
    leaq (%rax,%r10,8), %rax        # src column pointer

    movq %rcx, %rdi
    shrq $3, %rdi
    imulq %r9, %rdi
    addq 0(%rsp), %rdi
    addq 40(%rsp), %rdi
    movq %r10, %rsi
    shlq $6, %rsi
    addq %rsi, %rdi
    movq %rcx, %rsi
    andq $7, %rsi
    leaq (%rdi,%rsi,8), %rdi        # dst column pointer

    vmovsd    0(%rax), %xmm0
    vmovsd %xmm0,    0(%rdi)
    cmpq $1, %rdx
    je .Ld_transpose_tail_row_scalar_next
    vmovsd    8(%rax), %xmm0
    vmovsd %xmm0,   64(%rdi)
    cmpq $2, %rdx
    je .Ld_transpose_tail_row_scalar_next
    vmovsd   16(%rax), %xmm0
    vmovsd %xmm0,  128(%rdi)
    cmpq $3, %rdx
    je .Ld_transpose_tail_row_scalar_next
    vmovsd   24(%rax), %xmm0
    vmovsd %xmm0,  192(%rdi)

.Ld_transpose_tail_row_scalar_next:
    incq %rcx
    cmpq 24(%rsp), %rcx
    jb .Ld_transpose_tail_row_scalar_col_loop

.Ld_transpose_tail_row_chunk_done:
    subq %rdx, %r11
    addq %rdx, %r10
    jmp .Ld_transpose_tail_row_chunk

.Ld_transpose_all_done:
    vzeroupper
    addq $64, %rsp
    ret

    .size d_transpose_th8, .-d_transpose_th8

# ============================================================================
# d_patch_chol_diag_th8
# void d_patch_chol_diag_th8(f64* dst, u64 n)
#
# For TH=8 tiled lower-triangular factors, invert diagonal entries in place:
#   dst(i,i) <- 1.0 / dst(i,i)
# Handles arbitrary n.
# ============================================================================
    .global d_patch_chol_diag_th8
    .type d_patch_chol_diag_th8, @function
    .p2align 5

d_patch_chol_diag_th8:
    # rdi = dst
    # rsi = n

    testq %rsi, %rsi
    je .Ld_patch_done

    movq %rsi, %r8
    andq $7, %r8                   # tail rows in final partial tile

    movq %rsi, %rcx
    shrq $3, %rcx                  # nblocks = n/8

    movq %rsi, %rdx
    shlq $6, %rdx                  # n*64
    addq $512, %rdx                # diagonal-block stride in bytes

    movabsq $0x3ff0000000000000, %rax
    vmovq %rax, %xmm15

    testq %rcx, %rcx
    je .Ld_patch_tail

.Ld_patch_block:
    vmovsd    0(%rdi), %xmm0
    vdivsd %xmm0, %xmm15, %xmm0
    vmovsd %xmm0,    0(%rdi)

    vmovsd   72(%rdi), %xmm0
    vdivsd %xmm0, %xmm15, %xmm0
    vmovsd %xmm0,   72(%rdi)

    vmovsd  144(%rdi), %xmm0
    vdivsd %xmm0, %xmm15, %xmm0
    vmovsd %xmm0,  144(%rdi)

    vmovsd  216(%rdi), %xmm0
    vdivsd %xmm0, %xmm15, %xmm0
    vmovsd %xmm0,  216(%rdi)

    vmovsd  288(%rdi), %xmm0
    vdivsd %xmm0, %xmm15, %xmm0
    vmovsd %xmm0,  288(%rdi)

    vmovsd  360(%rdi), %xmm0
    vdivsd %xmm0, %xmm15, %xmm0
    vmovsd %xmm0,  360(%rdi)

    vmovsd  432(%rdi), %xmm0
    vdivsd %xmm0, %xmm15, %xmm0
    vmovsd %xmm0,  432(%rdi)

    vmovsd  504(%rdi), %xmm0
    vdivsd %xmm0, %xmm15, %xmm0
    vmovsd %xmm0,  504(%rdi)

    addq %rdx, %rdi
    decq %rcx
    jne .Ld_patch_block

.Ld_patch_tail:
    testq %r8, %r8
    je .Ld_patch_done

    vmovsd    0(%rdi), %xmm0
    vdivsd %xmm0, %xmm15, %xmm0
    vmovsd %xmm0,    0(%rdi)
    cmpq $1, %r8
    je .Ld_patch_done

    vmovsd   72(%rdi), %xmm0
    vdivsd %xmm0, %xmm15, %xmm0
    vmovsd %xmm0,   72(%rdi)
    cmpq $2, %r8
    je .Ld_patch_done

    vmovsd  144(%rdi), %xmm0
    vdivsd %xmm0, %xmm15, %xmm0
    vmovsd %xmm0,  144(%rdi)
    cmpq $3, %r8
    je .Ld_patch_done

    vmovsd  216(%rdi), %xmm0
    vdivsd %xmm0, %xmm15, %xmm0
    vmovsd %xmm0,  216(%rdi)
    cmpq $4, %r8
    je .Ld_patch_done

    vmovsd  288(%rdi), %xmm0
    vdivsd %xmm0, %xmm15, %xmm0
    vmovsd %xmm0,  288(%rdi)
    cmpq $5, %r8
    je .Ld_patch_done

    vmovsd  360(%rdi), %xmm0
    vdivsd %xmm0, %xmm15, %xmm0
    vmovsd %xmm0,  360(%rdi)
    cmpq $6, %r8
    je .Ld_patch_done

    vmovsd  432(%rdi), %xmm0
    vdivsd %xmm0, %xmm15, %xmm0
    vmovsd %xmm0,  432(%rdi)

.Ld_patch_done:
    vzeroupper
    ret

    .size d_patch_chol_diag_th8, .-d_patch_chol_diag_th8


    .section .note.GNU-stack,"",@progbits
