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
    .section .note.GNU-stack,"",@progbits
