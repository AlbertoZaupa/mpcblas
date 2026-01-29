.section .text
    .global fma_mm_nt
    .type fma_mm_nt, @function

fma_mm_nt:
    # rdi = C
    # rsi = A
    # rdx = B (to be transposed during operation)
    # rcx = n 
    # r8 = m
    # r9 = k
    
    # We will store in rcx the "barrier" pointer
    # for C, and in r8 the barrier pointer for B.
    imulq %r8, %rcx
    shl $2, %rcx
    addq %rdi, %rcx

    imulq %r9, %r8
    shl $2, %r8
    addq %rdx, %r8

    # r9 now contains k * 4. we rescale
    # k in order to make use of lea and spare
    # integer registers within the loops.
    shl $2, %r9

    # Loop over rows of C and A.
.RowloopA:
    # Store in r10 the pointer to B.
    movq %rdx, %r10

    # Now we start looping over the block-row of C,
    # or in other words over tiles of B.
.RowloopB:
    # Load 8x8 block of C into registers.
    vmovaps (%rdi), %ymm0
    vmovaps 32(%rdi), %ymm1
    vmovaps 64(%rdi), %ymm2
    vmovaps 96(%rdi), %ymm3
    vmovaps 128(%rdi), %ymm4
    vmovaps 160(%rdi), %ymm5
    vmovaps 192(%rdi), %ymm6
    vmovaps 224(%rdi), %ymm7

    # Set up innermost loop. 
    # rax will hold the index over k.
    # r11 will hold the pointer to A.
    movq $0, %rax
    movq %rsi, %r11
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

    # We check if we reached the end of B,
    # and if so move to the next row.
    cmpq %r10, %r8
    jne .RowloopB

    # Increment pointer to A, then
    # check if we reached end of C
    leaq (%rsi, %r9, 8), %rsi
    cmpq %rdi, %rcx
    jne .RowloopA
    vzeroupper
    ret

    .size fma_mm_nt, .-fma_mm_nt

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
    .global fma_mm_nt_16x4_th16
    .type fma_mm_nt_16x4_th16, @function

fma_mm_nt_16x4_th16:
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    pushq %rbx
    
    # rdi = C, rsi = A, rdx = B, rcx = n, r8 = m, r9 = k
    
    # r12 = A tile stride = k * 64 (TH=16, 16 floats per column = 64 bytes)
    movq %r9, %r12
    shl $6, %r12
    
    # r14 = m (for column loop)
    movq %r8, %r14
    
    # rbx = C_end = C + n * m * 4
    imulq %r8, %rcx
    shl $2, %rcx
    leaq (%rdi, %rcx, 1), %rbx  # rbx = C_end
    
    # r15 = k * 64 (for K loop comparison)
    movq %r9, %r15
    shl $6, %r15

.RowloopA_16x4_th16:
    movq %rdx, %r10         # B tile pointer
    movq %rdi, %r11         # C pointer for this row block
    xorq %r8, %r8           # Column counter

.ColLoop_16x4_th16:
    # Load 16×4 C block (in TH=16 layout: each column is 64 bytes contiguous)
    vmovaps (%r11), %ymm0           # C[0:8, col+0]
    vmovaps 32(%r11), %ymm4         # C[8:16, col+0]
    vmovaps 64(%r11), %ymm1         # C[0:8, col+1]
    vmovaps 96(%r11), %ymm5         # C[8:16, col+1]
    vmovaps 128(%r11), %ymm2        # C[0:8, col+2]
    vmovaps 160(%r11), %ymm6        # C[8:16, col+2]
    vmovaps 192(%r11), %ymm3        # C[0:8, col+3]
    vmovaps 224(%r11), %ymm7        # C[8:16, col+3]

    xorq %rax, %rax                  # k*64 counter
    movq %rsi, %r13                  # r13 = A pointer (using r13 instead of rcx)

.Kloop_16x4_th16:
    # Load A[0:16, k] - TH=16: 16 contiguous floats = 64 bytes
    vmovaps (%r13), %ymm8           # A[0:8, k]
    vmovaps 32(%r13), %ymm9         # A[8:16, k]
    
    # B layout for TH=16: B[j, k] = B_base + k*64 + j*4
    # r10 points to current 4-col B block (updated by +16 bytes per iteration)
    # rax = k*64
    vbroadcastss (%r10, %rax, 1), %ymm10    # B[col+0, k]
    vfmadd231ps %ymm8, %ymm10, %ymm0
    vfmadd231ps %ymm9, %ymm10, %ymm4
    
    vbroadcastss 4(%r10, %rax, 1), %ymm10   # B[col+1, k]
    vfmadd231ps %ymm8, %ymm10, %ymm1
    vfmadd231ps %ymm9, %ymm10, %ymm5
    
    vbroadcastss 8(%r10, %rax, 1), %ymm10   # B[col+2, k]
    vfmadd231ps %ymm8, %ymm10, %ymm2
    vfmadd231ps %ymm9, %ymm10, %ymm6
    
    vbroadcastss 12(%r10, %rax, 1), %ymm10  # B[col+3, k]
    vfmadd231ps %ymm8, %ymm10, %ymm3
    vfmadd231ps %ymm9, %ymm10, %ymm7

    addq $64, %r13                  # A += 64
    addq $64, %rax                  # k counter += 64
    cmpq %r15, %rax                 # Compare with k*64
    jb .Kloop_16x4_th16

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
    
    # Advance B by 4 columns with TH=16 tile boundary handling
    # B tile has 16 columns, so after 64 bytes within-tile offset, cross to next tile
    addq $16, %r10                  # B += 4 cols * 4 bytes
    
    # Check if we need to advance to next B tile (every 16 columns = 64 bytes offset)
    # r8 tracks current column (0, 4, 8, 12, 16, ...)
    # After processing cols 12-15 (r8=12 before increment, r8=16 after), reset offset
    addq $4, %r8
    testq $15, %r8                  # Check if col % 16 == 0
    jnz .NoBTileCross_16x4_th16
    # Cross to next B tile: add (k*64 - 64) to r10
    addq %r12, %r10                 # Add k*64
    subq $64, %r10                  # Remove the 64 bytes we accumulated within the tile
.NoBTileCross_16x4_th16:
    
    cmpq %r14, %r8
    jb .ColLoop_16x4_th16

    # Move to next 16-row block
    addq %r12, %rsi                 # A += k*64 (one TH=16 tile)
    movq %r11, %rdi                 # Update C base
    
    cmpq %rbx, %rdi                 # Compare C with C_end
    jb .RowloopA_16x4_th16
    
    popq %rbx
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    vzeroupper
    ret

    .size fma_mm_nt_16x4_th16, .-fma_mm_nt_16x4_th16
    .section .note.GNU-stack,"",@progbits
