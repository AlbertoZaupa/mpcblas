# ============================================================================
# materialize_identity_th8 / materialize_identity_th16
#
# Materializes an n x n identity matrix in tiled format.
#
# void materialize_identity_th8(f32* dst, u64 n)
#   - TH = 8, n must be a multiple of 8
#   - Block size: 8x8 = 256 bytes
#
# void materialize_identity_th16(f32* dst, u64 n)
#   - TH = 16, n must be a multiple of 16
#   - Block size: 16x16 = 1024 bytes
#
# Strategy:
#   1. Write the first TH x TH identity block at dst.
#   2. Save a pointer to this reference block.
#   3. Loop (n/TH - 1) times:
#      a. Write n/TH zero blocks (inner loop, unrolled by TH ymm stores).
#      b. Copy the reference identity block to dst.
#
# Between consecutive identity blocks on the diagonal there are always
# exactly n/TH zero blocks (end-of-tile zeros + beginning-of-next-tile
# zeros cancel out to a constant).
# ============================================================================

.section .text

# ============================================================================
#  materialize_identity_th8
# ============================================================================
    .global materialize_identity_th8
    .type materialize_identity_th8, @function
materialize_identity_th8:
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
    # --- Write n/8 zero blocks (inner loop) --------------------------------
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
    .size materialize_identity_th8, .-materialize_identity_th8


# ============================================================================
#  materialize_identity_th16
# ============================================================================
    .global materialize_identity_th16
    .type materialize_identity_th16, @function
materialize_identity_th16:
    # rdi = f32* dst
    # rsi = u64 n  (must be multiple of 16)

    # ----- Zero register --------------------------------------------------
    vxorps %ymm0, %ymm0, %ymm0

    # ----- Write first 16x16 identity block (1024 bytes) ------------------
    # Zero out 16 columns (16 x 64 bytes = 1024 bytes = 32 ymm stores)
    vmovups %ymm0,    0(%rdi)
    vmovups %ymm0,   32(%rdi)
    vmovups %ymm0,   64(%rdi)
    vmovups %ymm0,   96(%rdi)
    vmovups %ymm0,  128(%rdi)
    vmovups %ymm0,  160(%rdi)
    vmovups %ymm0,  192(%rdi)
    vmovups %ymm0,  224(%rdi)
    vmovups %ymm0,  256(%rdi)
    vmovups %ymm0,  288(%rdi)
    vmovups %ymm0,  320(%rdi)
    vmovups %ymm0,  352(%rdi)
    vmovups %ymm0,  384(%rdi)
    vmovups %ymm0,  416(%rdi)
    vmovups %ymm0,  448(%rdi)
    vmovups %ymm0,  480(%rdi)
    vmovups %ymm0,  512(%rdi)
    vmovups %ymm0,  544(%rdi)
    vmovups %ymm0,  576(%rdi)
    vmovups %ymm0,  608(%rdi)
    vmovups %ymm0,  640(%rdi)
    vmovups %ymm0,  672(%rdi)
    vmovups %ymm0,  704(%rdi)
    vmovups %ymm0,  736(%rdi)
    vmovups %ymm0,  768(%rdi)
    vmovups %ymm0,  800(%rdi)
    vmovups %ymm0,  832(%rdi)
    vmovups %ymm0,  864(%rdi)
    vmovups %ymm0,  896(%rdi)
    vmovups %ymm0,  928(%rdi)
    vmovups %ymm0,  960(%rdi)
    vmovups %ymm0,  992(%rdi)

    # Store 1.0f on the diagonal.
    # Element (i,i) is at byte offset i*(TH*4 + 4) = i*68.
    movl $0x3f800000, %eax          # IEEE-754 1.0f
    movl %eax,    0(%rdi)           # ( 0, 0)
    movl %eax,   68(%rdi)           # ( 1, 1)
    movl %eax,  136(%rdi)           # ( 2, 2)
    movl %eax,  204(%rdi)           # ( 3, 3)
    movl %eax,  272(%rdi)           # ( 4, 4)
    movl %eax,  340(%rdi)           # ( 5, 5)
    movl %eax,  408(%rdi)           # ( 6, 6)
    movl %eax,  476(%rdi)           # ( 7, 7)
    movl %eax,  544(%rdi)           # ( 8, 8)
    movl %eax,  612(%rdi)           # ( 9, 9)
    movl %eax,  680(%rdi)           # (10,10)
    movl %eax,  748(%rdi)           # (11,11)
    movl %eax,  816(%rdi)           # (12,12)
    movl %eax,  884(%rdi)           # (13,13)
    movl %eax,  952(%rdi)           # (14,14)
    movl %eax, 1020(%rdi)           # (15,15)

    # ----- Save reference pointer & advance dst ---------------------------
    movq %rdi, %r8                  # r8 = pointer to reference identity block
    addq $1024, %rdi                # advance past first block

    # ----- Compute loop bounds --------------------------------------------
    movq %rsi, %r9
    shrq $4,   %r9                  # r9 = n/16 (blocks per tile row)

    movq %r9,  %r10
    decq %r10                       # r10 = n/16 - 1 (outer loop count)
    jz .Ldone_th16                  # if n == 16 only one block, we are done

    .p2align 4
.Louter_th16:
    # --- Write n/16 zero blocks (inner loop) -------------------------------
    movq %r9, %rcx                  # rcx = inner loop counter (n/16)

    .p2align 4
.Lzero_block_th16:
    vmovups %ymm0,    0(%rdi)
    vmovups %ymm0,   32(%rdi)
    vmovups %ymm0,   64(%rdi)
    vmovups %ymm0,   96(%rdi)
    vmovups %ymm0,  128(%rdi)
    vmovups %ymm0,  160(%rdi)
    vmovups %ymm0,  192(%rdi)
    vmovups %ymm0,  224(%rdi)
    vmovups %ymm0,  256(%rdi)
    vmovups %ymm0,  288(%rdi)
    vmovups %ymm0,  320(%rdi)
    vmovups %ymm0,  352(%rdi)
    vmovups %ymm0,  384(%rdi)
    vmovups %ymm0,  416(%rdi)
    vmovups %ymm0,  448(%rdi)
    vmovups %ymm0,  480(%rdi)
    vmovups %ymm0,  512(%rdi)
    vmovups %ymm0,  544(%rdi)
    vmovups %ymm0,  576(%rdi)
    vmovups %ymm0,  608(%rdi)
    vmovups %ymm0,  640(%rdi)
    vmovups %ymm0,  672(%rdi)
    vmovups %ymm0,  704(%rdi)
    vmovups %ymm0,  736(%rdi)
    vmovups %ymm0,  768(%rdi)
    vmovups %ymm0,  800(%rdi)
    vmovups %ymm0,  832(%rdi)
    vmovups %ymm0,  864(%rdi)
    vmovups %ymm0,  896(%rdi)
    vmovups %ymm0,  928(%rdi)
    vmovups %ymm0,  960(%rdi)
    vmovups %ymm0,  992(%rdi)
    addq $1024, %rdi
    decq %rcx
    jnz .Lzero_block_th16

    # --- Copy reference identity block (1024 bytes) in 4 rounds of 8 ------

    # Round 1: bytes 0..255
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

    # Round 2: bytes 256..511
    vmovups 256(%r8), %ymm1
    vmovups 288(%r8), %ymm2
    vmovups 320(%r8), %ymm3
    vmovups 352(%r8), %ymm4
    vmovups 384(%r8), %ymm5
    vmovups 416(%r8), %ymm6
    vmovups 448(%r8), %ymm7
    vmovups 480(%r8), %ymm8
    vmovups %ymm1, 256(%rdi)
    vmovups %ymm2, 288(%rdi)
    vmovups %ymm3, 320(%rdi)
    vmovups %ymm4, 352(%rdi)
    vmovups %ymm5, 384(%rdi)
    vmovups %ymm6, 416(%rdi)
    vmovups %ymm7, 448(%rdi)
    vmovups %ymm8, 480(%rdi)

    # Round 3: bytes 512..767
    vmovups 512(%r8), %ymm1
    vmovups 544(%r8), %ymm2
    vmovups 576(%r8), %ymm3
    vmovups 608(%r8), %ymm4
    vmovups 640(%r8), %ymm5
    vmovups 672(%r8), %ymm6
    vmovups 704(%r8), %ymm7
    vmovups 736(%r8), %ymm8
    vmovups %ymm1, 512(%rdi)
    vmovups %ymm2, 544(%rdi)
    vmovups %ymm3, 576(%rdi)
    vmovups %ymm4, 608(%rdi)
    vmovups %ymm5, 640(%rdi)
    vmovups %ymm6, 672(%rdi)
    vmovups %ymm7, 704(%rdi)
    vmovups %ymm8, 736(%rdi)

    # Round 4: bytes 768..1023
    vmovups 768(%r8), %ymm1
    vmovups 800(%r8), %ymm2
    vmovups 832(%r8), %ymm3
    vmovups 864(%r8), %ymm4
    vmovups 896(%r8), %ymm5
    vmovups 928(%r8), %ymm6
    vmovups 960(%r8), %ymm7
    vmovups 992(%r8), %ymm8
    vmovups %ymm1, 768(%rdi)
    vmovups %ymm2, 800(%rdi)
    vmovups %ymm3, 832(%rdi)
    vmovups %ymm4, 864(%rdi)
    vmovups %ymm5, 896(%rdi)
    vmovups %ymm6, 928(%rdi)
    vmovups %ymm7, 960(%rdi)
    vmovups %ymm8, 992(%rdi)

    addq $1024, %rdi

    decq %r10
    jnz .Louter_th16

.Ldone_th16:
    vzeroupper
    ret
    .size materialize_identity_th16, .-materialize_identity_th16

# ============================================================================
# zero_64(f32* dst, u64 n)
#
# Zeroes out n f32 elements at dst.
# n must be a multiple of 64 (we zero-out 256 bytes at a time).
#
# Arguments:
#   rdi = f32* dst
#   rsi = u64  n   (number of f32 elements)
# ============================================================================

.section .text
    .global zero_64
    .type zero_64, @function

zero_64:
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

    addq $256, %rdi
    cmpq %rsi, %rdi
    jb .Lzero_loop

    vzeroupper
    ret

    .size zero_64, .-zero_64

# ===============================
# void axpy_32(f32* x, f32* y, f32 a, f32 b, u64 n)
# Computes y = a * x + b  y
# ===============================
.section .text
    .global axpy_32
    .type axpy_32 @function
    # rdi = x
    # rsi = y
    # rdx = n
    # xmm0 = a
    # xmm1 = b
axpy_32:
    shl $2, %rdx          # r8 *= 4
    addq %rdi, %rdx       # r8 = x + 4 * n (end of x memory)

    # Broadcast a and b to the full width of their registers
    vbroadcastss %xmm0, %ymm0
    vbroadcastss %xmm1, %ymm1

    # Start looping over the vectors
.axpy_32_loop:
    vmulps (%rdi), %ymm0, %ymm2    # ymm2 = (*x) * a
    vmulps (%rsi), %ymm1, %ymm3    # ymm3 = (*y) * b
    vaddps %ymm2, %ymm3, %ymm3 
    vmovups %ymm3, (%rsi)

    vmulps 32(%rdi), %ymm0, %ymm2
    vmulps 32(%rsi), %ymm1, %ymm3
    vaddps %ymm2, %ymm3, %ymm3
    vmovups %ymm3, 32(%rsi)

    vmulps 64(%rdi), %ymm0, %ymm2
    vmulps 64(%rsi), %ymm1, %ymm3
    vaddps %ymm2, %ymm3, %ymm3
    vmovups %ymm3, 64(%rsi)

    vmulps 96(%rdi), %ymm0, %ymm2
    vmulps 96(%rsi), %ymm1, %ymm3
    vaddps %ymm2, %ymm3, %ymm3
    vmovups %ymm3, 96(%rsi)

    # Loop epilogue logic
    addq $128, %rdi
    addq $128, %rsi
    cmpq %rdi, %rdx
    jne .axpy_32_loop

    vzeroupper
    ret
    .size axpy_32, .-axpy_32


# ====================================
# void add_32(f32* x, f32* y, u64 n)
# Computes x = x + y
# ====================================

.section .text
    .global add_32
    .type add_32 @function
add_32:
    # rdi = x
    # rsi = y
    # rdx = n
    
    # rdx = x + 4 * n (end of x)
    shl $2, %rdx
    addq %rdi, %rdx
.add_32_loop:
    # x = x + y
    vmovups (%rdi), %ymm0
    vaddps (%rsi), %ymm0, %ymm1
    vmovups %ymm1, (%rdi)

    vmovups 32(%rdi), %ymm0
    vaddps 32(%rsi), %ymm0, %ymm1
    vmovups %ymm1, 32(%rdi)

    vmovups 64(%rdi), %ymm0
    vaddps 64(%rsi), %ymm0, %ymm1
    vmovups %ymm1, 64(%rdi)

    vmovups 96(%rdi), %ymm0
    vaddps 96(%rsi), %ymm0, %ymm1
    vmovups %ymm1, 96(%rdi)

    # Loop epilogue
    addq $128, %rdi
    addq $128, %rsi
    cmpq %rdi, %rdx
    jne .add_32_loop
    vzeroupper
    ret
    .size add_32, .-add_32
    
# ============================================================================
# transpose_th16
#
# Transpose an n x m matrix stored in TH=16 tiled format.
# The result is an m x n matrix, also stored in TH=16 tiled format.
#
# void transpose_th16(f32* dst, f32* src, u64 nrows, u64 ncols);
#
# Arguments (System V AMD64 ABI):
#   rdi = f32* dst   (output, m x n tiled)
#   rsi = f32* src   (input,  n x m tiled)
#   rdx = u64 nrows  (n, must be multiple of 16)
#   rcx = u64 ncols  (m, must be multiple of 16)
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

# ============================================================================
# Main transpose routine
# ============================================================================
    .global transpose_th16
    .type transpose_th16, @function
    .p2align 5

transpose_th16:
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    pushq %rbx
    pushq %rbp

    # Save arguments
    movq %rdi, %r12             # r12 = dst
    movq %rsi, %r13             # r13 = src
    movq %rdx, %r14             # r14 = nrows
    movq %rcx, %r15             # r15 = ncols

    # Compute strides
    # src_tile_stride = ncols * 64
    movq %rcx, %rax
    shlq $6, %rax
    movq %rax, %rbx             # rbx = src_tile_stride

    # dst_tile_stride = nrows * 64
    movq %rdx, %rax
    shlq $6, %rax
    movq %rax, %rbp             # rbp = dst_tile_stride

    # n_tile_rows = nrows / 16
    movq %r14, %r8
    shrq $4, %r8                # r8 = n_tile_rows

    # n_tile_cols = ncols / 16
    movq %r15, %r9
    shrq $4, %r9                # r9 = n_tile_cols

    # Outer loop: bi = 0 .. n_tile_rows-1
    xorq %r10, %r10             # r10 = bi

.Lloop_bi:
    cmpq %r8, %r10
    jge .Ldone

    # Inner loop: bj = 0 .. n_tile_cols-1
    xorq %r11, %r11             # r11 = bj

.Lloop_bj:
    cmpq %r9, %r11
    jge .Lnext_bi

    # Compute src_ptr = src + bi * src_tile_stride + bj * 1024
    movq %r10, %rax
    imulq %rbx, %rax            # bi * src_tile_stride
    movq %r11, %rcx
    shlq $10, %rcx              # bj * 1024
    addq %r13, %rax
    addq %rcx, %rax             # rax = src_ptr

    # Compute dst_ptr = dst + bj * dst_tile_stride + bi * 1024
    movq %r11, %rdi
    imulq %rbp, %rdi            # bj * dst_tile_stride
    movq %r10, %rcx
    shlq $10, %rcx              # bi * 1024
    addq %r12, %rdi
    addq %rcx, %rdi             # rdi = dst_ptr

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
    vmovaps    0(%rax), %ymm0
    vmovaps   64(%rax), %ymm1
    vmovaps  128(%rax), %ymm2
    vmovaps  192(%rax), %ymm3
    vmovaps  256(%rax), %ymm4
    vmovaps  320(%rax), %ymm5
    vmovaps  384(%rax), %ymm6
    vmovaps  448(%rax), %ymm7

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
    vmovaps %ymm8,    0(%rdi)
    vperm2f128 $0x20, %ymm5, %ymm1, %ymm9
    vperm2f128 $0x31, %ymm5, %ymm1, %ymm13
    vmovaps %ymm9,   64(%rdi)
    vperm2f128 $0x20, %ymm6, %ymm2, %ymm10
    vperm2f128 $0x31, %ymm6, %ymm2, %ymm14
    vmovaps %ymm10, 128(%rdi)
    vperm2f128 $0x20, %ymm7, %ymm3, %ymm11
    vperm2f128 $0x31, %ymm7, %ymm3, %ymm15
    vmovaps %ymm11, 192(%rdi)
    vmovaps %ymm12, 256(%rdi)
    vmovaps %ymm13, 320(%rdi)
    vmovaps %ymm14, 384(%rdi)
    vmovaps %ymm15, 448(%rdi)

    # ===== Quadrant TR: src rows 0-7, cols 8-15 -> dst cols 0-7, rows 8-15 =====
    vmovaps  512(%rax), %ymm0
    vmovaps  576(%rax), %ymm1
    vmovaps  640(%rax), %ymm2
    vmovaps  704(%rax), %ymm3
    vmovaps  768(%rax), %ymm4
    vmovaps  832(%rax), %ymm5
    vmovaps  896(%rax), %ymm6
    vmovaps  960(%rax), %ymm7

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
    vmovaps %ymm8,   32(%rdi)
    vperm2f128 $0x20, %ymm5, %ymm1, %ymm9
    vperm2f128 $0x31, %ymm5, %ymm1, %ymm13
    vmovaps %ymm9,   96(%rdi)
    vperm2f128 $0x20, %ymm6, %ymm2, %ymm10
    vperm2f128 $0x31, %ymm6, %ymm2, %ymm14
    vmovaps %ymm10, 160(%rdi)
    vperm2f128 $0x20, %ymm7, %ymm3, %ymm11
    vperm2f128 $0x31, %ymm7, %ymm3, %ymm15
    vmovaps %ymm11, 224(%rdi)
    vmovaps %ymm12, 288(%rdi)
    vmovaps %ymm13, 352(%rdi)
    vmovaps %ymm14, 416(%rdi)
    vmovaps %ymm15, 480(%rdi)

    # ===== Quadrant BL: src rows 8-15, cols 0-7 -> dst cols 8-15, rows 0-7 =====
    vmovaps   32(%rax), %ymm0
    vmovaps   96(%rax), %ymm1
    vmovaps  160(%rax), %ymm2
    vmovaps  224(%rax), %ymm3
    vmovaps  288(%rax), %ymm4
    vmovaps  352(%rax), %ymm5
    vmovaps  416(%rax), %ymm6
    vmovaps  480(%rax), %ymm7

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
    vmovaps %ymm8,  512(%rdi)
    vperm2f128 $0x20, %ymm5, %ymm1, %ymm9
    vperm2f128 $0x31, %ymm5, %ymm1, %ymm13
    vmovaps %ymm9,  576(%rdi)
    vperm2f128 $0x20, %ymm6, %ymm2, %ymm10
    vperm2f128 $0x31, %ymm6, %ymm2, %ymm14
    vmovaps %ymm10, 640(%rdi)
    vperm2f128 $0x20, %ymm7, %ymm3, %ymm11
    vperm2f128 $0x31, %ymm7, %ymm3, %ymm15
    vmovaps %ymm11, 704(%rdi)
    vmovaps %ymm12, 768(%rdi)
    vmovaps %ymm13, 832(%rdi)
    vmovaps %ymm14, 896(%rdi)
    vmovaps %ymm15, 960(%rdi)

    # ===== Quadrant BR: src rows 8-15, cols 8-15 -> dst cols 8-15, rows 8-15 =====
    vmovaps  544(%rax), %ymm0
    vmovaps  608(%rax), %ymm1
    vmovaps  672(%rax), %ymm2
    vmovaps  736(%rax), %ymm3
    vmovaps  800(%rax), %ymm4
    vmovaps  864(%rax), %ymm5
    vmovaps  928(%rax), %ymm6
    vmovaps  992(%rax), %ymm7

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
    vmovaps %ymm8,  544(%rdi)
    vperm2f128 $0x20, %ymm5, %ymm1, %ymm9
    vperm2f128 $0x31, %ymm5, %ymm1, %ymm13
    vmovaps %ymm9,  608(%rdi)
    vperm2f128 $0x20, %ymm6, %ymm2, %ymm10
    vperm2f128 $0x31, %ymm6, %ymm2, %ymm14
    vmovaps %ymm10, 672(%rdi)
    vperm2f128 $0x20, %ymm7, %ymm3, %ymm11
    vperm2f128 $0x31, %ymm7, %ymm3, %ymm15
    vmovaps %ymm11, 736(%rdi)
    vmovaps %ymm12, 800(%rdi)
    vmovaps %ymm13, 864(%rdi)
    vmovaps %ymm14, 928(%rdi)
    vmovaps %ymm15, 992(%rdi)

    # ---- Next column tile ----
    incq %r11
    jmp .Lloop_bj

.Lnext_bi:
    incq %r10
    jmp .Lloop_bi

.Ldone:
    popq %rbp
    popq %rbx
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    vzeroupper
    ret

    .size transpose_th16, .-transpose_th16


# ============================================================================
# memcpy_32
#
# Copies a vector of fp32 numbers from a source address to a destination address.
# It assumes that the number of elements of the vector is a multiple of 32.
# ============================================================================
    .global memcpy_32
    .type memcpy_32, @function
    .p2align 5

memcpy_32:
    # rdi = dst
    # rsi = src
    # rdx = n

    # Compute end pointer rdx = dst + n * 4
    shlq $2, %rdx
    addq %rdi, %rdx

    .p2align 4
.Lrw_32_loop:
    # Read 128 bytes from src
    vmovaps    0(%rsi), %ymm0
    vmovaps   32(%rsi), %ymm1
    vmovaps   64(%rsi), %ymm2
    vmovaps   96(%rsi), %ymm3

    # Write 128 bytes to dst
    vmovaps %ymm0,    0(%rdi)
    vmovaps %ymm1,   32(%rdi)
    vmovaps %ymm2,   64(%rdi)
    vmovaps %ymm3,   96(%rdi)

    addq $128, %rsi
    addq $128, %rdi
    cmpq %rdx, %rdi
    jb .Lrw_32_loop

    vzeroupper
    ret

    .size memcpy_32, .-memcpy_32

# ============================================================================
# memcpy_64
#
# Copies a vector of fp32 numbers from a source address to a destination address.
# It assumes that the number of elements of the vector is a multiple of 64.
# ============================================================================
    .global memcpy_64
    .type memcpy_64, @function
    .p2align 5

memcpy_64:
    # rdi = dst
    # rsi = src
    # rdx = n

    # Compute end pointer rdx = dst + n * 4
    shlq $2, %rdx
    addq %rdi, %rdx

    .p2align 4
.Lrw_64_loop:
    # Read 256 bytes from src
    vmovaps    0(%rsi), %ymm0
    vmovaps   32(%rsi), %ymm1
    vmovaps   64(%rsi), %ymm2
    vmovaps   96(%rsi), %ymm3
    vmovaps  128(%rsi), %ymm4
    vmovaps  160(%rsi), %ymm5
    vmovaps  192(%rsi), %ymm6
    vmovaps  224(%rsi), %ymm7

    # Write 256 bytes to dst
    vmovaps %ymm0,    0(%rdi)
    vmovaps %ymm1,   32(%rdi)
    vmovaps %ymm2,   64(%rdi)
    vmovaps %ymm3,   96(%rdi)
    vmovaps %ymm4,  128(%rdi)
    vmovaps %ymm5,  160(%rdi)
    vmovaps %ymm6,  192(%rdi)
    vmovaps %ymm7,  224(%rdi)

    addq $256, %rsi
    addq $256, %rdi
    cmpq %rdx, %rdi
    jb .Lrw_64_loop

    vzeroupper
    ret

    .size memcpy_64, .-memcpy_64

# ============================================================================
# scalar_multiply_64
# void scalar_multiply_64(f32* dst, f32 a, u64 n)
# Computes dst *= -1, assumes n to be a multiple of 64.
# ============================================================================
    .global scalar_multiply_64
    .type scalar_multiply_64, @function
    .p2align 5

scalar_multiply_64:
    # rdi = dst
    # rsi = n
    # xmm0 = a

    # Compute end pointer rsi = dst + n * 4
    shlq $2, %rsi
    addq %rdi, %rsi

    vbroadcastss %xmm0, %ymm8

    .p2align 4
.Lsm_64_loop:
    # Read 256 bytes from src
    vmulps    0(%rdi), %ymm8, %ymm0
    vmulps   32(%rdi), %ymm8, %ymm1
    vmulps   64(%rdi), %ymm8, %ymm2
    vmulps   96(%rdi), %ymm8, %ymm3
    vmulps  128(%rdi), %ymm8, %ymm4
    vmulps  160(%rdi), %ymm8, %ymm5
    vmulps  192(%rdi), %ymm8, %ymm6
    vmulps  224(%rdi), %ymm8, %ymm7
    

    # Write 256 bytes to dst
    vmovaps %ymm0,    0(%rdi)
    vmovaps %ymm1,   32(%rdi)
    vmovaps %ymm2,   64(%rdi)
    vmovaps %ymm3,   96(%rdi)
    vmovaps %ymm4,  128(%rdi)
    vmovaps %ymm5,  160(%rdi)
    vmovaps %ymm6,  192(%rdi)
    vmovaps %ymm7,  224(%rdi)

    addq $256, %rdi
    cmpq %rsi, %rdi
    jb .Lsm_64_loop

    vzeroupper
    ret

    .size scalar_multiply_64, .-scalar_multiply_64


    .section .note.GNU-stack,"",@progbits
