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

# ============================================================================
# trsm_right_lower_t_16x16_th16(L_diag, P_panel, L_panel, nb, TS)
# TRSM for TH=16 blocks with 4-column blocking
# rdi = L_diag (diagonal block with inverse diagonals)
# rsi = P_panel (input panel)
# rdx = L_panel (output panel)
# rcx = nb (number of blocks)
# r8 = TS (tile stride in floats)
# ============================================================================
    .global trsm_right_lower_t_16x16_th16
    .type trsm_right_lower_t_16x16_th16, @function

trsm_right_lower_t_16x16_th16:
    # r9 = TS in bytes
    movq %r8, %r9
    shl $2, %r9    

    # r11 = P_panel + nb * TS * sizeof(f32)
    # r11 will be used for loop termination.
    movq %r9, %r11
    imulq %rcx, %r11
    addq %rsi, %r11

.blocks_loop: # Loop over blocks
    # ===========
    # Columns 0-3
    # ===========

    # Load Columns 0-3 of P
    vmovups (%rsi), %ymm0     # col0, upper
    vmovups 32(%rsi), %ymm1   # col0, lower
    vmovups 64(%rsi), %ymm2   # col1, upper
    vmovups 96(%rsi), %ymm3   # col1, lower
    vmovups 128(%rsi), %ymm4  # col2, upper
    vmovups 160(%rsi), %ymm5  # col2, lower
    vmovups 192(%rsi), %ymm6  # col3, upper
    vmovups 224(%rsi), %ymm7  # col3, lower

    # solve for column 0
    vbroadcastss (%rdi), %ymm15
    vmulps %ymm15, %ymm0, %ymm0 
    vmulps %ymm15, %ymm1, %ymm1 

    # update left hand side
    vbroadcastss 4(%rdi), %ymm15
    vfnmadd231ps %ymm15, %ymm0, %ymm2  
    vfnmadd231ps %ymm15, %ymm1, %ymm3
    vbroadcastss 8(%rdi), %ymm15
    vfnmadd231ps %ymm15, %ymm0, %ymm4  
    vfnmadd231ps %ymm15, %ymm1, %ymm5
    vbroadcastss 12(%rdi), %ymm15
    vfnmadd231ps %ymm15, %ymm0, %ymm6  
    vfnmadd231ps %ymm15, %ymm1, %ymm7

    # Solve for column 1
    vbroadcastss 68(%rdi), %ymm15 
    vmulps %ymm15, %ymm2, %ymm2 
    vmulps %ymm15, %ymm3, %ymm3

    # update left hand side
    vbroadcastss 72(%rdi), %ymm15
    vfnmadd231ps %ymm15, %ymm2, %ymm4
    vfnmadd231ps %ymm15, %ymm3, %ymm5
    vbroadcastss 76(%rdi), %ymm15
    vfnmadd231ps %ymm15, %ymm2, %ymm6
    vfnmadd231ps %ymm15, %ymm3, %ymm7

    # Solve for column 2
    vbroadcastss 136(%rdi), %ymm15
    vmulps %ymm15, %ymm4, %ymm4
    vmulps %ymm15, %ymm5, %ymm5

    # update left hand side
    vbroadcastss 140(%rdi), %ymm15
    vfnmadd231ps %ymm15, %ymm4, %ymm6
    vfnmadd231ps %ymm15, %ymm5, %ymm7

    # Solve for column 3
    vbroadcastss 204(%rdi), %ymm15
    vmulps %ymm15, %ymm6, %ymm6
    vmulps %ymm15, %ymm7, %ymm7

    # Store L to memory
    vmovups %ymm0, (%rdx)
    vmovups %ymm1, 32(%rdx)
    vmovups %ymm2, 64(%rdx)
    vmovups %ymm3, 96(%rdx)
    vmovups %ymm4, 128(%rdx)
    vmovups %ymm5, 160(%rdx)
    vmovups %ymm6, 192(%rdx)
    vmovups %ymm7, 224(%rdx)

    # ===========
    # Columns 4-7
    # ===========
    # Regs: ymm0-7 hold Cols 0-3 (just stored, but live).
    # Load Cols 4-7 into ymm8-15.
    
    vmovups 256(%rsi), %ymm8
    vmovups 288(%rsi), %ymm9
    
    # Update Cols 4-7 with Col 0 (ymm0/1)
    # We need a temp for L broadcast. All 16 regs are busy.
    # Clobber ymm0 (Col 0 Upper) since it's already stored in memory.
    # Use (%rdx) [Col 0 Upper Mem] as source for the FMA to replace ymm0.
    
    # L(4,0): Offset 16 (Row 4, Col 0)
    vbroadcastss 16(%rdi), %ymm0 
    vfnmadd231ps (%rdx), %ymm0, %ymm8   # ymm8 -= L(4,0) * Col0_Upper(Mem)
    vfnmadd231ps %ymm0, %ymm1, %ymm9    # ymm9 -= L(4,0) * Col0_Lower(Reg)

    # Load Col 5
    vmovups 320(%rsi), %ymm10
    vmovups 352(%rsi), %ymm11

    # L(5,0): Offset 20
    vbroadcastss 20(%rdi), %ymm0
    vfnmadd231ps (%rdx), %ymm0, %ymm10
    vfnmadd231ps %ymm0, %ymm1, %ymm11

    # Load Col 6
    vmovups 384(%rsi), %ymm12
    vmovups 416(%rsi), %ymm13

    # L(6,0): Offset 24
    vbroadcastss 24(%rdi), %ymm0
    vfnmadd231ps (%rdx), %ymm0, %ymm12
    vfnmadd231ps %ymm0, %ymm1, %ymm13

    # Load Col 7
    vmovups 448(%rsi), %ymm14
    vmovups 480(%rsi), %ymm15

    # L(7,0): Offset 28
    vbroadcastss 28(%rdi), %ymm0
    vfnmadd231ps (%rdx), %ymm0, %ymm14
    vfnmadd231ps %ymm0, %ymm1, %ymm15

    # Update Cols 4-7 with Col 1 (ymm2/3 - Live)
    # ymm0 is free/clobbered, can use as temp.
    # L(Row, 1): Stride 64. Start 64+16=80.
    vbroadcastss 80(%rdi), %ymm0    # L(4,1)
    vfnmadd231ps %ymm0, %ymm2, %ymm8
    vfnmadd231ps %ymm0, %ymm3, %ymm9
    vbroadcastss 84(%rdi), %ymm0    # L(5,1)
    vfnmadd231ps %ymm0, %ymm2, %ymm10
    vfnmadd231ps %ymm0, %ymm3, %ymm11
    vbroadcastss 88(%rdi), %ymm0    # L(6,1)
    vfnmadd231ps %ymm0, %ymm2, %ymm12
    vfnmadd231ps %ymm0, %ymm3, %ymm13
    vbroadcastss 92(%rdi), %ymm0    # L(7,1)
    vfnmadd231ps %ymm0, %ymm2, %ymm14
    vfnmadd231ps %ymm0, %ymm3, %ymm15

    # Update Cols 4-7 with Col 2 (ymm4/5 - Live)
    # L(Row, 2): Start 128+16=144.
    vbroadcastss 144(%rdi), %ymm0   # L(4,2)
    vfnmadd231ps %ymm0, %ymm4, %ymm8
    vfnmadd231ps %ymm0, %ymm5, %ymm9
    vbroadcastss 148(%rdi), %ymm0   # L(5,2)
    vfnmadd231ps %ymm0, %ymm4, %ymm10
    vfnmadd231ps %ymm0, %ymm5, %ymm11
    vbroadcastss 152(%rdi), %ymm0   # L(6,2)
    vfnmadd231ps %ymm0, %ymm4, %ymm12
    vfnmadd231ps %ymm0, %ymm5, %ymm13
    vbroadcastss 156(%rdi), %ymm0   # L(7,2)
    vfnmadd231ps %ymm0, %ymm4, %ymm14
    vfnmadd231ps %ymm0, %ymm5, %ymm15

    # Update Cols 4-7 with Col 3 (ymm6/7 - Live)
    # L(Row, 3): Start 192+16=208.
    vbroadcastss 208(%rdi), %ymm0   # L(4,3)
    vfnmadd231ps %ymm0, %ymm6, %ymm8
    vfnmadd231ps %ymm0, %ymm7, %ymm9
    vbroadcastss 212(%rdi), %ymm0   # L(5,3)
    vfnmadd231ps %ymm0, %ymm6, %ymm10
    vfnmadd231ps %ymm0, %ymm7, %ymm11
    vbroadcastss 216(%rdi), %ymm0   # L(6,3)
    vfnmadd231ps %ymm0, %ymm6, %ymm12
    vfnmadd231ps %ymm0, %ymm7, %ymm13
    vbroadcastss 220(%rdi), %ymm0   # L(7,3)
    vfnmadd231ps %ymm0, %ymm6, %ymm14
    vfnmadd231ps %ymm0, %ymm7, %ymm15

    # ------------------------------------------
    # Internal Solve for Cols 4-7 (in ymm8-15)
    # ------------------------------------------

    # Solve Col 4
    # L(4,4) offset: Col 4 starts at 256. Row 4 is +16. -> 272
    vbroadcastss 272(%rdi), %ymm0
    vmulps %ymm0, %ymm8, %ymm8
    vmulps %ymm0, %ymm9, %ymm9

    # Update 5,6,7 with 4
    # L(Row, 4) offsets: 276, 280, 284
    vbroadcastss 276(%rdi), %ymm0
    vfnmadd231ps %ymm0, %ymm8, %ymm10
    vfnmadd231ps %ymm0, %ymm9, %ymm11
    vbroadcastss 280(%rdi), %ymm0
    vfnmadd231ps %ymm0, %ymm8, %ymm12
    vfnmadd231ps %ymm0, %ymm9, %ymm13
    vbroadcastss 284(%rdi), %ymm0
    vfnmadd231ps %ymm0, %ymm8, %ymm14
    vfnmadd231ps %ymm0, %ymm9, %ymm15

    # Solve Col 5
    # L(5,5) offset: Col 5 (320) + Row 5 (20) = 340
    vbroadcastss 340(%rdi), %ymm0
    vmulps %ymm0, %ymm10, %ymm10
    vmulps %ymm0, %ymm11, %ymm11

    # Update 6,7 with 5
    vbroadcastss 344(%rdi), %ymm0
    vfnmadd231ps %ymm0, %ymm10, %ymm12
    vfnmadd231ps %ymm0, %ymm11, %ymm13
    vbroadcastss 348(%rdi), %ymm0
    vfnmadd231ps %ymm0, %ymm10, %ymm14
    vfnmadd231ps %ymm0, %ymm11, %ymm15

    # Solve Col 6
    # L(6,6): 384 + 24 = 408
    vbroadcastss 408(%rdi), %ymm0
    vmulps %ymm0, %ymm12, %ymm12
    vmulps %ymm0, %ymm13, %ymm13

    # Update 7 with 6
    vbroadcastss 412(%rdi), %ymm0
    vfnmadd231ps %ymm0, %ymm12, %ymm14
    vfnmadd231ps %ymm0, %ymm13, %ymm15

    # Solve Col 7
    # L(7,7): 448 + 28 = 476
    vbroadcastss 476(%rdi), %ymm0
    vmulps %ymm0, %ymm14, %ymm14
    vmulps %ymm0, %ymm15, %ymm15

    # Store Cols 4-7
    vmovups %ymm8, 256(%rdx)
    vmovups %ymm9, 288(%rdx)
    vmovups %ymm10, 320(%rdx)
    vmovups %ymm11, 352(%rdx)
    vmovups %ymm12, 384(%rdx)
    vmovups %ymm13, 416(%rdx)
    vmovups %ymm14, 448(%rdx)
    vmovups %ymm15, 480(%rdx)

    # ===========
    # Columns 8-11
    # ===========
    # ymm8-15 hold Cols 4-7 (REUSE).
    # ymm0-7 will hold Cols 8-11.
    # Cols 0-3 are in Memory.
    
    # Load Col 8
    vmovups 512(%rsi), %ymm0
    vmovups 544(%rsi), %ymm1

    # Update Col 8 with Cols 0-3 (From MEMORY)
    # Use ymm2 as temp for L broadcast (Col 9 not loaded yet).
    
    # L(8,0): Offset 32 (Row 8, Col 0)
    vbroadcastss 32(%rdi), %ymm2
    vfnmadd231ps (%rdx), %ymm2, %ymm0     # Mem Op: Col 0 Upper
    vfnmadd231ps 32(%rdx), %ymm2, %ymm1   # Mem Op: Col 0 Lower
    # L(8,1): Offset 64+32=96
    vbroadcastss 96(%rdi), %ymm2
    vfnmadd231ps 64(%rdx), %ymm2, %ymm0
    vfnmadd231ps 96(%rdx), %ymm2, %ymm1
    # L(8,2): Offset 128+32=160
    vbroadcastss 160(%rdi), %ymm2
    vfnmadd231ps 128(%rdx), %ymm2, %ymm0
    vfnmadd231ps 160(%rdx), %ymm2, %ymm1
    # L(8,3): Offset 192+32=224
    vbroadcastss 224(%rdi), %ymm2
    vfnmadd231ps 192(%rdx), %ymm2, %ymm0
    vfnmadd231ps 224(%rdx), %ymm2, %ymm1

    # Update Col 8 with Cols 4-7 (From REGS ymm8-15)
    # L(8,4): Offset 256+32=288
    vbroadcastss 288(%rdi), %ymm2
    vfnmadd231ps %ymm2, %ymm8, %ymm0
    vfnmadd231ps %ymm2, %ymm9, %ymm1
    # L(8,5): Offset 320+32=352
    vbroadcastss 352(%rdi), %ymm2
    vfnmadd231ps %ymm2, %ymm10, %ymm0
    vfnmadd231ps %ymm2, %ymm11, %ymm1
    # L(8,6): Offset 384+32=416
    vbroadcastss 416(%rdi), %ymm2
    vfnmadd231ps %ymm2, %ymm12, %ymm0
    vfnmadd231ps %ymm2, %ymm13, %ymm1
    # L(8,7): Offset 448+32=480
    vbroadcastss 480(%rdi), %ymm2
    vfnmadd231ps %ymm2, %ymm14, %ymm0
    vfnmadd231ps %ymm2, %ymm15, %ymm1

    # Load Col 9
    vmovups 576(%rsi), %ymm2
    vmovups 608(%rsi), %ymm3

    # Update Col 9 with 0-3 (Mem) - Use ymm4 as temp
    # L(9,0): Offset 36
    vbroadcastss 36(%rdi), %ymm4
    vfnmadd231ps (%rdx), %ymm4, %ymm2
    vfnmadd231ps 32(%rdx), %ymm4, %ymm3
    # L(9,1): Offset 100
    vbroadcastss 100(%rdi), %ymm4
    vfnmadd231ps 64(%rdx), %ymm4, %ymm2
    vfnmadd231ps 96(%rdx), %ymm4, %ymm3
    # L(9,2): Offset 164
    vbroadcastss 164(%rdi), %ymm4
    vfnmadd231ps 128(%rdx), %ymm4, %ymm2
    vfnmadd231ps 160(%rdx), %ymm4, %ymm3
    # L(9,3): Offset 228
    vbroadcastss 228(%rdi), %ymm4
    vfnmadd231ps 192(%rdx), %ymm4, %ymm2
    vfnmadd231ps 224(%rdx), %ymm4, %ymm3

    # Update Col 9 with 4-7 (Regs)
    vbroadcastss 292(%rdi), %ymm4      # L(9,4)
    vfnmadd231ps %ymm4, %ymm8, %ymm2
    vfnmadd231ps %ymm4, %ymm9, %ymm3
    vbroadcastss 356(%rdi), %ymm4      # L(9,5)
    vfnmadd231ps %ymm4, %ymm10, %ymm2
    vfnmadd231ps %ymm4, %ymm11, %ymm3
    vbroadcastss 420(%rdi), %ymm4      # L(9,6)
    vfnmadd231ps %ymm4, %ymm12, %ymm2
    vfnmadd231ps %ymm4, %ymm13, %ymm3
    vbroadcastss 484(%rdi), %ymm4      # L(9,7)
    vfnmadd231ps %ymm4, %ymm14, %ymm2
    vfnmadd231ps %ymm4, %ymm15, %ymm3

    # Load Col 10
    vmovups 640(%rsi), %ymm4
    vmovups 672(%rsi), %ymm5

    # Update Col 10 with 0-3 (Mem) - Use ymm6 temp
    # L(10,0): Offset 40
    vbroadcastss 40(%rdi), %ymm6
    vfnmadd231ps (%rdx), %ymm6, %ymm4
    vfnmadd231ps 32(%rdx), %ymm6, %ymm5
    vbroadcastss 104(%rdi), %ymm6      # L(10,1)
    vfnmadd231ps 64(%rdx), %ymm6, %ymm4
    vfnmadd231ps 96(%rdx), %ymm6, %ymm5
    vbroadcastss 168(%rdi), %ymm6      # L(10,2)
    vfnmadd231ps 128(%rdx), %ymm6, %ymm4
    vfnmadd231ps 160(%rdx), %ymm6, %ymm5
    vbroadcastss 232(%rdi), %ymm6      # L(10,3)
    vfnmadd231ps 192(%rdx), %ymm6, %ymm4
    vfnmadd231ps 224(%rdx), %ymm6, %ymm5

    # Update Col 10 with 4-7 (Regs)
    vbroadcastss 296(%rdi), %ymm6      # L(10,4)
    vfnmadd231ps %ymm6, %ymm8, %ymm4
    vfnmadd231ps %ymm6, %ymm9, %ymm5
    vbroadcastss 360(%rdi), %ymm6      # L(10,5)
    vfnmadd231ps %ymm6, %ymm10, %ymm4
    vfnmadd231ps %ymm6, %ymm11, %ymm5
    vbroadcastss 424(%rdi), %ymm6      # L(10,6)
    vfnmadd231ps %ymm6, %ymm12, %ymm4
    vfnmadd231ps %ymm6, %ymm13, %ymm5
    vbroadcastss 488(%rdi), %ymm6      # L(10,7)
    vfnmadd231ps %ymm6, %ymm14, %ymm4
    vfnmadd231ps %ymm6, %ymm15, %ymm5

    # Load Col 11
    vmovups 704(%rsi), %ymm6
    vmovups 736(%rsi), %ymm7

    # Update Col 11
    # Registers FULL: ymm0-7 (Cols 8-11), ymm8-15 (Cols 4-7).
    # We need a temp for L broadcast.
    # Clobber ymm8 (Col 4 Upper). We can retrieve Col 4 Upper from memory (it's already stored).
    
    # Update 11 with 0-3 (Mem)
    vbroadcastss 44(%rdi), %ymm8       # L(11,0). CLOBBERS ymm8
    vfnmadd231ps (%rdx), %ymm8, %ymm6
    vfnmadd231ps 32(%rdx), %ymm8, %ymm7
    vbroadcastss 108(%rdi), %ymm8      # L(11,1)
    vfnmadd231ps 64(%rdx), %ymm8, %ymm6
    vfnmadd231ps 96(%rdx), %ymm8, %ymm7
    vbroadcastss 172(%rdi), %ymm8      # L(11,2)
    vfnmadd231ps 128(%rdx), %ymm8, %ymm6
    vfnmadd231ps 160(%rdx), %ymm8, %ymm7
    vbroadcastss 236(%rdi), %ymm8      # L(11,3)
    vfnmadd231ps 192(%rdx), %ymm8, %ymm6
    vfnmadd231ps 224(%rdx), %ymm8, %ymm7

    # Update 11 with 4 (ymm8 was clobbered)
    vbroadcastss 300(%rdi), %ymm8      # L(11,4)
    vfnmadd231ps 256(%rdx), %ymm8, %ymm6 # Src is Mem Col 4 Upper
    vfnmadd231ps 288(%rdx), %ymm8, %ymm7 # Src is Mem Col 4 Lower

    # Update 11 with 5,6,7 (ymm10-15 still valid)
    vbroadcastss 364(%rdi), %ymm8      # L(11,5)
    vfnmadd231ps %ymm8, %ymm10, %ymm6
    vfnmadd231ps %ymm8, %ymm11, %ymm7
    vbroadcastss 428(%rdi), %ymm8      # L(11,6)
    vfnmadd231ps %ymm8, %ymm12, %ymm6
    vfnmadd231ps %ymm8, %ymm13, %ymm7
    vbroadcastss 492(%rdi), %ymm8      # L(11,7)
    vfnmadd231ps %ymm8, %ymm14, %ymm6
    vfnmadd231ps %ymm8, %ymm15, %ymm7

    # Internal Solve 8-11
    # Solve 8
    vbroadcastss 544(%rdi), %ymm8      # L(8,8)
    vmulps %ymm8, %ymm0, %ymm0
    vmulps %ymm8, %ymm1, %ymm1

    # Update 9,10,11 with 8
    vbroadcastss 548(%rdi), %ymm8      # L(9,8)
    vfnmadd231ps %ymm8, %ymm0, %ymm2
    vfnmadd231ps %ymm8, %ymm1, %ymm3
    vbroadcastss 552(%rdi), %ymm8      # L(10,8)
    vfnmadd231ps %ymm8, %ymm0, %ymm4
    vfnmadd231ps %ymm8, %ymm1, %ymm5
    vbroadcastss 556(%rdi), %ymm8      # L(11,8)
    vfnmadd231ps %ymm8, %ymm0, %ymm6
    vfnmadd231ps %ymm8, %ymm1, %ymm7

    # Solve 9
    vbroadcastss 612(%rdi), %ymm8      # L(9,9)
    vmulps %ymm8, %ymm2, %ymm2
    vmulps %ymm8, %ymm3, %ymm3

    # Update 10,11 with 9
    vbroadcastss 616(%rdi), %ymm8
    vfnmadd231ps %ymm8, %ymm2, %ymm4
    vfnmadd231ps %ymm8, %ymm3, %ymm5
    vbroadcastss 620(%rdi), %ymm8
    vfnmadd231ps %ymm8, %ymm2, %ymm6
    vfnmadd231ps %ymm8, %ymm3, %ymm7

    # Solve 10
    vbroadcastss 680(%rdi), %ymm8
    vmulps %ymm8, %ymm4, %ymm4
    vmulps %ymm8, %ymm5, %ymm5

    # Update 11 with 10
    vbroadcastss 684(%rdi), %ymm8
    vfnmadd231ps %ymm8, %ymm4, %ymm6
    vfnmadd231ps %ymm8, %ymm5, %ymm7

    # Solve 11
    vbroadcastss 748(%rdi), %ymm8
    vmulps %ymm8, %ymm6, %ymm6
    vmulps %ymm8, %ymm7, %ymm7

    # Store Cols 8-11
    vmovups %ymm0, 512(%rdx)
    vmovups %ymm1, 544(%rdx)
    vmovups %ymm2, 576(%rdx)
    vmovups %ymm3, 608(%rdx)
    vmovups %ymm4, 640(%rdx)
    vmovups %ymm5, 672(%rdx)
    vmovups %ymm6, 704(%rdx)
    vmovups %ymm7, 736(%rdx)

    # ===========
    # Columns 12-15
    # ===========
    # ymm0-7 hold Cols 8-11 (REUSE)
    # ymm8-15 will hold Cols 12-15
    
    # Load Col 12
    vmovups 768(%rsi), %ymm8
    vmovups 800(%rsi), %ymm9

    # Update 12 with 0-3 (Mem) - Use ymm10 as temp
    # L(12,0): Offset 48
    vbroadcastss 48(%rdi), %ymm10
    vfnmadd231ps (%rdx), %ymm10, %ymm8
    vfnmadd231ps 32(%rdx), %ymm10, %ymm9
    # L(12,1): Offset 112
    vbroadcastss 112(%rdi), %ymm10
    vfnmadd231ps 64(%rdx), %ymm10, %ymm8
    vfnmadd231ps 96(%rdx), %ymm10, %ymm9
    # L(12,2): Offset 176
    vbroadcastss 176(%rdi), %ymm10
    vfnmadd231ps 128(%rdx), %ymm10, %ymm8
    vfnmadd231ps 160(%rdx), %ymm10, %ymm9
    # L(12,3): Offset 240
    vbroadcastss 240(%rdi), %ymm10
    vfnmadd231ps 192(%rdx), %ymm10, %ymm8
    vfnmadd231ps 224(%rdx), %ymm10, %ymm9

    # Update 12 with 4-7 (Mem) - Cols 4-7 were overwritten in regs, must reload from Mem
    # L(12,4): Offset 304
    vbroadcastss 304(%rdi), %ymm10
    vfnmadd231ps 256(%rdx), %ymm10, %ymm8
    vfnmadd231ps 288(%rdx), %ymm10, %ymm9
    # L(12,5)
    vbroadcastss 368(%rdi), %ymm10
    vfnmadd231ps 320(%rdx), %ymm10, %ymm8
    vfnmadd231ps 352(%rdx), %ymm10, %ymm9
    # L(12,6)
    vbroadcastss 432(%rdi), %ymm10
    vfnmadd231ps 384(%rdx), %ymm10, %ymm8
    vfnmadd231ps 416(%rdx), %ymm10, %ymm9
    # L(12,7)
    vbroadcastss 496(%rdi), %ymm10
    vfnmadd231ps 448(%rdx), %ymm10, %ymm8
    vfnmadd231ps 480(%rdx), %ymm10, %ymm9

    # Update 12 with 8-11 (Regs ymm0-7)
    vbroadcastss 560(%rdi), %ymm10     # L(12,8)
    vfnmadd231ps %ymm10, %ymm0, %ymm8
    vfnmadd231ps %ymm10, %ymm1, %ymm9
    vbroadcastss 624(%rdi), %ymm10     # L(12,9)
    vfnmadd231ps %ymm10, %ymm2, %ymm8
    vfnmadd231ps %ymm10, %ymm3, %ymm9
    vbroadcastss 688(%rdi), %ymm10     # L(12,10)
    vfnmadd231ps %ymm10, %ymm4, %ymm8
    vfnmadd231ps %ymm10, %ymm5, %ymm9
    vbroadcastss 752(%rdi), %ymm10     # L(12,11)
    vfnmadd231ps %ymm10, %ymm6, %ymm8
    vfnmadd231ps %ymm10, %ymm7, %ymm9

    # Load Col 13
    vmovups 832(%rsi), %ymm10
    vmovups 864(%rsi), %ymm11
    
    # Update 13 (Abbreviated comments, logic same as 12)
    # 0-3 Mem. Use ymm12 as temp.
    vbroadcastss 52(%rdi), %ymm12
    vfnmadd231ps (%rdx), %ymm12, %ymm10
    vfnmadd231ps 32(%rdx), %ymm12, %ymm11
    vbroadcastss 116(%rdi), %ymm12
    vfnmadd231ps 64(%rdx), %ymm12, %ymm10
    vfnmadd231ps 96(%rdx), %ymm12, %ymm11
    vbroadcastss 180(%rdi), %ymm12
    vfnmadd231ps 128(%rdx), %ymm12, %ymm10
    vfnmadd231ps 160(%rdx), %ymm12, %ymm11
    vbroadcastss 244(%rdi), %ymm12
    vfnmadd231ps 192(%rdx), %ymm12, %ymm10
    vfnmadd231ps 224(%rdx), %ymm12, %ymm11

    # 4-7 Mem
    vbroadcastss 308(%rdi), %ymm12
    vfnmadd231ps 256(%rdx), %ymm12, %ymm10
    vfnmadd231ps 288(%rdx), %ymm12, %ymm11
    vbroadcastss 372(%rdi), %ymm12
    vfnmadd231ps 320(%rdx), %ymm12, %ymm10
    vfnmadd231ps 352(%rdx), %ymm12, %ymm11
    vbroadcastss 436(%rdi), %ymm12
    vfnmadd231ps 384(%rdx), %ymm12, %ymm10
    vfnmadd231ps 416(%rdx), %ymm12, %ymm11
    vbroadcastss 500(%rdi), %ymm12
    vfnmadd231ps 448(%rdx), %ymm12, %ymm10
    vfnmadd231ps 480(%rdx), %ymm12, %ymm11

    # 8-11 Regs
    vbroadcastss 564(%rdi), %ymm12
    vfnmadd231ps %ymm12, %ymm0, %ymm10
    vfnmadd231ps %ymm12, %ymm1, %ymm11
    vbroadcastss 628(%rdi), %ymm12
    vfnmadd231ps %ymm12, %ymm2, %ymm10
    vfnmadd231ps %ymm12, %ymm3, %ymm11
    vbroadcastss 692(%rdi), %ymm12
    vfnmadd231ps %ymm12, %ymm4, %ymm10
    vfnmadd231ps %ymm12, %ymm5, %ymm11
    vbroadcastss 756(%rdi), %ymm12
    vfnmadd231ps %ymm12, %ymm6, %ymm10
    vfnmadd231ps %ymm12, %ymm7, %ymm11

    # Load Col 14
    vmovups 896(%rsi), %ymm12
    vmovups 928(%rsi), %ymm13
    
    # Update 14 (Use ymm14 temp)
    # 0-3 Mem
    vbroadcastss 56(%rdi), %ymm14
    vfnmadd231ps (%rdx), %ymm14, %ymm12
    vfnmadd231ps 32(%rdx), %ymm14, %ymm13
    vbroadcastss 120(%rdi), %ymm14
    vfnmadd231ps 64(%rdx), %ymm14, %ymm12
    vfnmadd231ps 96(%rdx), %ymm14, %ymm13
    vbroadcastss 184(%rdi), %ymm14
    vfnmadd231ps 128(%rdx), %ymm14, %ymm12
    vfnmadd231ps 160(%rdx), %ymm14, %ymm13
    vbroadcastss 248(%rdi), %ymm14
    vfnmadd231ps 192(%rdx), %ymm14, %ymm12
    vfnmadd231ps 224(%rdx), %ymm14, %ymm13

    # 4-7 Mem
    vbroadcastss 312(%rdi), %ymm14
    vfnmadd231ps 256(%rdx), %ymm14, %ymm12
    vfnmadd231ps 288(%rdx), %ymm14, %ymm13
    vbroadcastss 376(%rdi), %ymm14
    vfnmadd231ps 320(%rdx), %ymm14, %ymm12
    vfnmadd231ps 352(%rdx), %ymm14, %ymm13
    vbroadcastss 440(%rdi), %ymm14
    vfnmadd231ps 384(%rdx), %ymm14, %ymm12
    vfnmadd231ps 416(%rdx), %ymm14, %ymm13
    vbroadcastss 504(%rdi), %ymm14
    vfnmadd231ps 448(%rdx), %ymm14, %ymm12
    vfnmadd231ps 480(%rdx), %ymm14, %ymm13

    # 8-11 Regs
    vbroadcastss 568(%rdi), %ymm14
    vfnmadd231ps %ymm14, %ymm0, %ymm12
    vfnmadd231ps %ymm14, %ymm1, %ymm13
    vbroadcastss 632(%rdi), %ymm14
    vfnmadd231ps %ymm14, %ymm2, %ymm12
    vfnmadd231ps %ymm14, %ymm3, %ymm13
    vbroadcastss 696(%rdi), %ymm14
    vfnmadd231ps %ymm14, %ymm4, %ymm12
    vfnmadd231ps %ymm14, %ymm5, %ymm13
    vbroadcastss 760(%rdi), %ymm14
    vfnmadd231ps %ymm14, %ymm6, %ymm12
    vfnmadd231ps %ymm14, %ymm7, %ymm13

    # Load Col 15
    vmovups 960(%rsi), %ymm14
    vmovups 992(%rsi), %ymm15

    # Update 15
    # Full Regs: ymm0-7 (Cols 8-11), ymm8-15 (Cols 12-15).
    # Need temp. Clobber ymm0 (Col 8 Upper). Use Mem for Col 8 Source.
    
    # 0-3 Mem
    vbroadcastss 60(%rdi), %ymm0       # CLOBBER ymm0
    vfnmadd231ps (%rdx), %ymm0, %ymm14
    vfnmadd231ps 32(%rdx), %ymm0, %ymm15
    vbroadcastss 124(%rdi), %ymm0
    vfnmadd231ps 64(%rdx), %ymm0, %ymm14
    vfnmadd231ps 96(%rdx), %ymm0, %ymm15
    vbroadcastss 188(%rdi), %ymm0
    vfnmadd231ps 128(%rdx), %ymm0, %ymm14
    vfnmadd231ps 160(%rdx), %ymm0, %ymm15
    vbroadcastss 252(%rdi), %ymm0
    vfnmadd231ps 192(%rdx), %ymm0, %ymm14
    vfnmadd231ps 224(%rdx), %ymm0, %ymm15

    # 4-7 Mem
    vbroadcastss 316(%rdi), %ymm0
    vfnmadd231ps 256(%rdx), %ymm0, %ymm14
    vfnmadd231ps 288(%rdx), %ymm0, %ymm15
    vbroadcastss 380(%rdi), %ymm0
    vfnmadd231ps 320(%rdx), %ymm0, %ymm14
    vfnmadd231ps 352(%rdx), %ymm0, %ymm15
    vbroadcastss 444(%rdi), %ymm0
    vfnmadd231ps 384(%rdx), %ymm0, %ymm14
    vfnmadd231ps 416(%rdx), %ymm0, %ymm15
    vbroadcastss 508(%rdi), %ymm0
    vfnmadd231ps 448(%rdx), %ymm0, %ymm14
    vfnmadd231ps 480(%rdx), %ymm0, %ymm15

    # 8-11 Regs/Mem
    # Col 8 (ymm0 clobbered) -> Use Mem
    vbroadcastss 572(%rdi), %ymm0
    vfnmadd231ps 512(%rdx), %ymm0, %ymm14
    vfnmadd231ps 544(%rdx), %ymm0, %ymm15
    # Col 9 (ymm2/3 safe)
    vbroadcastss 636(%rdi), %ymm0
    vfnmadd231ps %ymm0, %ymm2, %ymm14
    vfnmadd231ps %ymm0, %ymm3, %ymm15
    # Col 10 (ymm4/5 safe)
    vbroadcastss 700(%rdi), %ymm0
    vfnmadd231ps %ymm0, %ymm4, %ymm14
    vfnmadd231ps %ymm0, %ymm5, %ymm15
    # Col 11 (ymm6/7 safe)
    vbroadcastss 764(%rdi), %ymm0
    vfnmadd231ps %ymm0, %ymm6, %ymm14
    vfnmadd231ps %ymm0, %ymm7, %ymm15

    # Internal Solve 12-15
    # Solve 12
    vbroadcastss 816(%rdi), %ymm0      # L(12,12)
    vmulps %ymm0, %ymm8, %ymm8
    vmulps %ymm0, %ymm9, %ymm9

    # Update 13-15 with 12
    vbroadcastss 820(%rdi), %ymm0
    vfnmadd231ps %ymm0, %ymm8, %ymm10
    vfnmadd231ps %ymm0, %ymm9, %ymm11
    vbroadcastss 824(%rdi), %ymm0
    vfnmadd231ps %ymm0, %ymm8, %ymm12
    vfnmadd231ps %ymm0, %ymm9, %ymm13
    vbroadcastss 828(%rdi), %ymm0
    vfnmadd231ps %ymm0, %ymm8, %ymm14
    vfnmadd231ps %ymm0, %ymm9, %ymm15

    # Solve 13
    vbroadcastss 884(%rdi), %ymm0
    vmulps %ymm0, %ymm10, %ymm10
    vmulps %ymm0, %ymm11, %ymm11

    # Update 14-15 with 13
    vbroadcastss 888(%rdi), %ymm0
    vfnmadd231ps %ymm0, %ymm10, %ymm12
    vfnmadd231ps %ymm0, %ymm11, %ymm13
    vbroadcastss 892(%rdi), %ymm0
    vfnmadd231ps %ymm0, %ymm10, %ymm14
    vfnmadd231ps %ymm0, %ymm11, %ymm15

    # Solve 14
    vbroadcastss 952(%rdi), %ymm0
    vmulps %ymm0, %ymm12, %ymm12
    vmulps %ymm0, %ymm13, %ymm13

    # Update 15 with 14
    vbroadcastss 956(%rdi), %ymm0
    vfnmadd231ps %ymm0, %ymm12, %ymm14
    vfnmadd231ps %ymm0, %ymm13, %ymm15

    # Solve 15
    vbroadcastss 1020(%rdi), %ymm0
    vmulps %ymm0, %ymm14, %ymm14
    vmulps %ymm0, %ymm15, %ymm15

    # Store Cols 12-15
    vmovups %ymm8, 768(%rdx)
    vmovups %ymm9, 800(%rdx)
    vmovups %ymm10, 832(%rdx)
    vmovups %ymm11, 864(%rdx)
    vmovups %ymm12, 896(%rdx)
    vmovups %ymm13, 928(%rdx)
    vmovups %ymm14, 960(%rdx)
    vmovups %ymm15, 992(%rdx)

    # ===========
    # Epilogue of blocks_loop.
    # ===========
    addq %r9, %rdx # Move L_panel pointer to next tile
    addq %r9, %rsi # Move P_panel pointer to next tile
    cmpq %rsi, %r11
    jne .blocks_loop

    vzeroupper
    ret

    .size trsm_right_lower_t_16x16_th16, .-trsm_right_lower_t_16x16_th16

# ============================================================================
# trsv_lower_t(y, x, L, n)
# Solves L^T x = y.
#
# Inputs:
#   rdi = y (updated in place)
#   rsi = x (output)
#   rdx = L (lower triangular matrix, tiled format with TH=16)
#   rcx = n (multiple of 16)
#
# For transpose handling, L is interpreted as L^T laid out as horizontal
# stacking of vertical tiles, each tile being n x 16 in row-major order.
#
# Diagonal entries are assumed to store the inverse diagonal values.
# ============================================================================
    .global trsv_lower_t
    .type trsv_lower_t, @function

    .macro TRSV_DIAG_STEP_16 k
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

trsv_lower_t:
    pushq %rbx
    pushq %rbp
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    subq $8, %rsp

    movq %rcx, %r12              # r12 = n
    movq %rdi, %r13              # r13 = y_base
    movq %rsi, %r14              # r14 = x_base (stores z = -x during solve)
    movq %rdx, %r15              # r15 = L_base

    testq %r12, %r12
    je .trsv_done

    movq %r12, %rbp
    shrq $4, %rbp                # number of 16-wide tiles
    jz .trsv_done
    decq %rbp                    # current block index b = (n/16)-1

.trsv_block_loop:
    # r8 = start row of current tile in x/y (start = b*16)
    movq %rbp, %r8
    shlq $4, %r8

    # r9 = strip stride in bytes = n * 16 * sizeof(f32) = n * 64
    movq %r12, %r9
    shlq $6, %r9

    # r10 = pointer to tile-strip b in transposed view
    movq %rbp, %rax
    imulq %r9, %rax
    leaq (%r15, %rax), %r10

    # r11 = pointer to diagonal 16x16 block inside strip
    movq %r8, %rax
    shlq $6, %rax                # start * 64 bytes
    leaq (%r10, %rax), %r11

    # rdx = &z[start], rcx = &y[start]
    leaq (%r14, %r8, 4), %rdx
    leaq (%r13, %r8, 4), %rcx

    # --------------------------------------------------------------------
    # Step 1: solve diagonal block (size 16), backward substitution
    # --------------------------------------------------------------------
    TRSV_DIAG_STEP_16 15
    TRSV_DIAG_STEP_16 14
    TRSV_DIAG_STEP_16 13
    TRSV_DIAG_STEP_16 12
    TRSV_DIAG_STEP_16 11
    TRSV_DIAG_STEP_16 10
    TRSV_DIAG_STEP_16 9
    TRSV_DIAG_STEP_16 8
    TRSV_DIAG_STEP_16 7
    TRSV_DIAG_STEP_16 6
    TRSV_DIAG_STEP_16 5
    TRSV_DIAG_STEP_16 4
    TRSV_DIAG_STEP_16 3
    TRSV_DIAG_STEP_16 2
    TRSV_DIAG_STEP_16 1
    TRSV_DIAG_STEP_16 0

    # --------------------------------------------------------------------
    # Step 2: update y[0:start) += U_top * z_local
    # (equivalent to y -= U_top * x_true since z = -x_true)
    # --------------------------------------------------------------------
    testq %r8, %r8
    jz .trsv_end_block

    # fma_mv_t_th16(dst=y, y=y, A=strip(16 x start view), x=z_local,
    #               rows=16, cols=start)
    movq %r13, %rdi
    movq %r13, %rsi
    movq %r10, %rdx
    leaq (%r14, %r8, 4), %rcx
    movq $16, %r8
    movq %rbp, %r9
    shlq $4, %r9
    call fma_mv_t_th16

.trsv_end_block:
    decq %rbp
    jns .trsv_block_loop

    # Convert z -> x by negating x buffer in place.
    vbroadcastss .Lminus_one(%rip), %ymm12
    xorq %rbx, %rbx

.trsv_neg_loop:
    cmpq %r12, %rbx
    jge .trsv_done

    vmovups (%r14, %rbx, 4), %ymm0
    vmovups 32(%r14, %rbx, 4), %ymm1
    vmulps %ymm12, %ymm0, %ymm0
    vmulps %ymm12, %ymm1, %ymm1
    vmovups %ymm0, (%r14, %rbx, 4)
    vmovups %ymm1, 32(%r14, %rbx, 4)

    addq $16, %rbx
    jmp .trsv_neg_loop

.trsv_done:
    vzeroupper
    addq $8, %rsp
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbp
    popq %rbx
    ret

    .size trsv_lower_t, .-trsv_lower_t

    .section .rodata
    .align 4
.Lminus_one:
    .long 0xbf800000

    .section .text
    .section .note.GNU-stack,"",@progbits
