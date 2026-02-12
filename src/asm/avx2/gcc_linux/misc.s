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
    .section .note.GNU-stack,"",@progbits
    
