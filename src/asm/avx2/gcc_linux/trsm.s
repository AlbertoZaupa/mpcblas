.section .text
    .global trsm_cholesky_32x8_reuse_Lii
    .global trsm_cholesky_th8
    .type trsm_cholesky_32x8_reuse_Lii, @function
    .type trsm_cholesky_mx8, @function

# Can be used within Cholesky for matrices
# of size up to 32x32, where number of 
# rows and columns is multiple of 8.
# TODO: Extend to greater sizes by adding
# one outer loop.
trsm_cholesky_32x8_reuse_Lii:
    # Arguments: Li, Pi, K, TS

    # Li points to the beginning of a diagonal
    # block of the cholesky.

    # Pi points to the beginning of the block
    # column of P beneath the diagonal.

    # K is the number of blocks underneath the
    # diagonal. Can be either 0, 1, 2, 3.
    # (For now the code assumes K = 3)
    
    # TS is the stride of one tile. It will
    # be equal to 8xn, where n is the number
    # of rows and columns of the matrix.

    # Multiply TS by 4 = sizeof(f32)
    shl $2, %rcx

    # Set up outer look over columns i=0:8
    movq $0, %r8
    # Store in r9 the pointer to the start of 
    # the block column beneath the diagonal block.
    movq %rdi, %r9
    addq %rcx, %r9

# ===================================================================
# K = 3 LOOP
# ===================================================================
.Cloopm3:
    # Increment the pointer to Lii and skip scalar 0s.
    lea (%rdi, %r8, 4), %rdi
    vbroadcastss (%rdi), %ymm0
    
    movq %rsi, %r10
    # Loop over rows to solve for the current variables.
    vmulps (%r10), %ymm0, %ymm8
    addq %rcx, %r10
    vmulps (%r10), %ymm0, %ymm9
    addq %rcx, %r10
    vmulps (%r10), %ymm0, %ymm10

    movq %r9, %r10
    # Store the results to memory (while keeping values in registers)
    vmovaps %ymm8, (%r10)
    addq %rcx, %r10
    vmovaps %ymm9, (%r10)
    addq %rcx, %r10
    vmovaps %ymm10, (%r10)
    
    # Increment P and L pointers
    addq $32, %rsi
    addq $32, %r9

    # Inner loop over columns
    movq %r8, %r10
    addq $1, %r10
    cmpq $8, %r10        # Check if k >= 8
    jge .Cloop_end3      # If so, skip the inner loop entirely
    movq %rsi, %r11

    addq $4, %rdi
.Cloop_innerm3:
    # Load element from Lii
    vbroadcastss (%rdi), %ymm0

    # Pointer used to traverse down P
    movq %r11, %rax
    
    # First row
    vmovaps (%rax), %ymm1
    vfnmadd231ps %ymm0, %ymm8, %ymm1
    vmovaps %ymm1, (%rax)
    addq %rcx, %rax

    # Second row
    vmovaps (%rax), %ymm2
    vfnmadd231ps %ymm0, %ymm9, %ymm2
    vmovaps %ymm2, (%rax)
    addq %rcx, %rax

    # Third row
    vmovaps (%rax), %ymm3
    vfnmadd231ps %ymm0, %ymm10, %ymm3
    vmovaps %ymm3, (%rax)

    # Increment base column pointer to P
    addq $32, %r11
    addq $1, %r10
    addq $4, %rdi
    cmpq $8, %r10
    jne .Cloop_innerm3

.Cloop_end3:
    # Increment index of outer loop over columns.
    addq $1, %r8
    cmpq $8, %r8
    jne .Cloopm3
    vzeroupper
    ret

# ===================================================================
# K = 2 LOOP
# ===================================================================
.Cloopm2:
    lea (%rdi, %r8, 4), %rdi
    vbroadcastss (%rdi), %ymm0
    
    movq %rsi, %r10
    vmulps (%r10), %ymm0, %ymm8
    addq %rcx, %r10
    vmulps (%r10), %ymm0, %ymm9

    movq %r9, %r10
    vmovaps %ymm8, (%r10)
    addq %rcx, %r10
    vmovaps %ymm9, (%r10)
    
    addq $32, %rsi
    addq $32, %r9

    movq %r8, %r10
    addq $1, %r10
    cmpq $8, %r10        # Check if k >= 8
    jge .Cloop_end2      # If so, skip the inner loop entirely
    movq %rsi, %r11
    addq $4, %rdi

.Cloop_innerm2:
    vbroadcastss (%rdi), %ymm0
    movq %r11, %rax
    
    vmovaps (%rax), %ymm1
    vfnmadd231ps %ymm0, %ymm8, %ymm1
    vmovaps %ymm1, (%rax)
    addq %rcx, %rax

    vmovaps (%rax), %ymm2
    vfnmadd231ps %ymm0, %ymm9, %ymm2
    vmovaps %ymm2, (%rax)

    addq $32, %r11
    addq $1, %r10
    addq $4, %rdi
    cmpq $8, %r10
    jne .Cloop_innerm2

.Cloop_end2:
    addq $1, %r8
    cmpq $8, %r8
    jne .Cloopm2
    vzeroupper
    ret

.Cloopm1:
    lea (%rdi, %r8, 4), %rdi
    vbroadcastss (%rdi), %ymm0
    
    movq %rsi, %r10
    vmulps (%r10), %ymm0, %ymm8

    movq %r9, %r10
    vmovaps %ymm8, (%r10)
    
    addq $32, %rsi
    addq $32, %r9

    movq %r8, %r10
    addq $1, %r10
    movq %rsi, %r11

    cmpq $8, %r10
    jge .Cloop_end1
    addq $4, %rdi

.Cloop_innerm1:
    vbroadcastss (%rdi), %ymm0
    vmovaps (%r11), %ymm1
    vfnmadd231ps %ymm0, %ymm8, %ymm1
    vmovaps %ymm1, (%r11)

    addq $32, %r11
    addq $1, %r10
    addq $4, %rdi
    cmpq $8, %r10
    jne .Cloop_innerm1

.Cloop_end1:
    addq $1, %r8
    cmpq $8, %r8
    jne .Cloopm1
    vzeroupper
    ret

trsm_cholesky_th8:
    # rdi = Li (pointer to the start of the i-th diagonal block of Li)
    # rsi = Pi (pointer to the start of the first block beneath the i-th diagonal of Pi)
    # rdx = m (number of blocks beneath the diagonal)
    # rcx = TS (tile size = 8*n, that is the stride between two blocks on the same column)
    shl $2, %rcx # express stride in bytes

    # Set r8 to the start of the first block beneath the i-th diagonal of Li
    movq %rdi, %r8
    addq %rcx, %r8

    # rax will be the counter for the outer loop that walks down the block-column.
    movq $0, %rax
.Walk_down_cols:
    # Load into registers the current block of P
    vmovaps (%rsi), %ymm0
    vmovaps 32(%rsi), %ymm1
    vmovaps 64(%rsi), %ymm2
    vmovaps 96(%rsi), %ymm3
    vmovaps 128(%rsi), %ymm4
    vmovaps 160(%rsi), %ymm5
    vmovaps 192(%rsi), %ymm6
    vmovaps 224(%rsi), %ymm7

    # Pointer to the beginning of Lii.
    movq %rdi, %r9

    # Outer "solve" loop is unrolled 8 times, in part to spare indices.

# ===================================================================
# OUTER LOOP, ITER = 0
# ===================================================================

    # Solve
    vbroadcastss (%r9), %ymm8
    vmulps %ymm0, %ymm8, %ymm15
    vmovaps %ymm15, (%r8) # store

    # Update "right-hand side"
    vbroadcastss 4(%r9), %ymm8
    vfnmadd231ps %ymm15, %ymm8, %ymm1 
    vbroadcastss 8(%r9), %ymm8
    vfnmadd231ps %ymm15, %ymm8, %ymm2
    vbroadcastss 12(%r9), %ymm8
    vfnmadd231ps %ymm15, %ymm8, %ymm3 
    vbroadcastss 16(%r9), %ymm8
    vfnmadd231ps %ymm15, %ymm8, %ymm4 
    vbroadcastss 20(%r9), %ymm8
    vfnmadd231ps %ymm15, %ymm8, %ymm5 
    vbroadcastss 24(%r9), %ymm8
    vfnmadd231ps %ymm15, %ymm8, %ymm6 
    vbroadcastss 28(%r9), %ymm8
    vfnmadd231ps %ymm15, %ymm8, %ymm7 

    # Increment r9 to move to next column (+32) and to skip zero (+4)
    addq $36, %r9

# ===================================================================
# OUTER LOOP, ITER = 1
# ===================================================================

    # Solve
    vbroadcastss (%r9), %ymm8
    vmulps %ymm1, %ymm8, %ymm15
    vmovaps %ymm15, 32(%r8) # store

    # Update "right-hand side"
    vbroadcastss 4(%r9), %ymm8
    vfnmadd231ps %ymm15, %ymm8, %ymm2 
    vbroadcastss 8(%r9), %ymm8
    vfnmadd231ps %ymm15, %ymm8, %ymm3
    vbroadcastss 12(%r9), %ymm8
    vfnmadd231ps %ymm15, %ymm8, %ymm4 
    vbroadcastss 16(%r9), %ymm8
    vfnmadd231ps %ymm15, %ymm8, %ymm5 
    vbroadcastss 20(%r9), %ymm8
    vfnmadd231ps %ymm15, %ymm8, %ymm6 
    vbroadcastss 24(%r9), %ymm8
    vfnmadd231ps %ymm15, %ymm8, %ymm7 

    # Increment r9 to move to next column (+32) and to skip zero (+4)
    addq $36, %r9

# ===================================================================
# OUTER LOOP, ITER = 2
# ===================================================================

    # Solve
    vbroadcastss (%r9), %ymm8
    vmulps %ymm2, %ymm8, %ymm15
    vmovaps %ymm15, 64(%r8) # store

    # Update "right-hand side"
    vbroadcastss 4(%r9), %ymm8
    vfnmadd231ps %ymm15, %ymm8, %ymm3 
    vbroadcastss 8(%r9), %ymm8
    vfnmadd231ps %ymm15, %ymm8, %ymm4
    vbroadcastss 12(%r9), %ymm8
    vfnmadd231ps %ymm15, %ymm8, %ymm5 
    vbroadcastss 16(%r9), %ymm8
    vfnmadd231ps %ymm15, %ymm8, %ymm6 
    vbroadcastss 20(%r9), %ymm8
    vfnmadd231ps %ymm15, %ymm8, %ymm7 

    # Increment r9 to move to next column (+32) and to skip zero (+4)
    addq $36, %r9

# ===================================================================
# OUTER LOOP, ITER = 3
# ===================================================================

    # Solve
    vbroadcastss (%r9), %ymm8
    vmulps %ymm3, %ymm8, %ymm15
    vmovaps %ymm15, 96(%r8) # store

    # Update "right-hand side"
    vbroadcastss 4(%r9), %ymm8
    vfnmadd231ps %ymm15, %ymm8, %ymm4 
    vbroadcastss 8(%r9), %ymm8
    vfnmadd231ps %ymm15, %ymm8, %ymm5
    vbroadcastss 12(%r9), %ymm8
    vfnmadd231ps %ymm15, %ymm8, %ymm6 
    vbroadcastss 16(%r9), %ymm8
    vfnmadd231ps %ymm15, %ymm8, %ymm7 

    # Increment r9 to move to next column (+32) and to skip zero (+4)
    addq $36, %r9

# ===================================================================
# OUTER LOOP, ITER = 4
# ===================================================================

    # Solve
    vbroadcastss (%r9), %ymm8
    vmulps %ymm4, %ymm8, %ymm15
    vmovaps %ymm15, 128(%r8) # store

    # Update "right-hand side"
    vbroadcastss 4(%r9), %ymm8
    vfnmadd231ps %ymm15, %ymm8, %ymm5 
    vbroadcastss 8(%r9), %ymm8
    vfnmadd231ps %ymm15, %ymm8, %ymm6
    vbroadcastss 12(%r9), %ymm8
    vfnmadd231ps %ymm15, %ymm8, %ymm7 

    # Increment r9 to move to next column (+32) and to skip zero (+4)
    addq $36, %r9

# ===================================================================
# OUTER LOOP, ITER = 5
# ===================================================================

    # Solve
    vbroadcastss (%r9), %ymm8
    vmulps %ymm5, %ymm8, %ymm15
    vmovaps %ymm15, 160(%r8) # store

    # Update "right-hand side"
    vbroadcastss 4(%r9), %ymm8
    vfnmadd231ps %ymm15, %ymm8, %ymm6 
    vbroadcastss 8(%r9), %ymm8
    vfnmadd231ps %ymm15, %ymm8, %ymm7

    # Increment r9 to move to next column (+32) and to skip zero (+4)
    addq $36, %r9

# ===================================================================
# OUTER LOOP, ITER = 6
# ===================================================================

    # Solve
    vbroadcastss (%r9), %ymm8
    vmulps %ymm6, %ymm8, %ymm15
    vmovaps %ymm15, 192(%r8) # store

    # Update "right-hand side"
    vbroadcastss 4(%r9), %ymm8
    vfnmadd231ps %ymm15, %ymm8, %ymm7 

    # Increment r9 to move to next column (+32) and to skip zero (+4)
    addq $36, %r9

# ===================================================================
# OUTER LOOP, ITER = 7
# ===================================================================

    # Solve
    vbroadcastss (%r9), %ymm8
    vmulps %ymm7, %ymm8, %ymm15
    vmovaps %ymm15, 224(%r8) # store

    # Increment r9 to move to next column (+32) and to skip zero (+4)
    addq $36, %r9

    # Increment the pointers to L and P.
    # Moving one block further down the column requires += rcx (stride)
    addq %rcx, %r8
    addq %rcx, %rsi
    addq $1, %rax
    cmpq %rax, %rdx
    jne .Walk_down_cols
    vzeroupper
    ret
    .size trsm_cholesky_32x8_reuse_Lii, .-trsm_cholesky_32x8_reuse_Lii
    .size trsm_cholesky_th8, .-trsm_cholesky_th8
    .section .note.GNU-stack,"",@progbits
