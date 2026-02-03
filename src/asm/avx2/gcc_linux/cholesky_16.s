.section .text
    .global cholesky_rank16_update
    .type cholesky_rank16_update, @function

# cholesky_rank16_update(L_panel, P_trailing, nb, TS)
# P -= L @ L.T for TH=16 blocks, unrolled k-loop x4
cholesky_rank16_update:
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    pushq %rbx
    
    shl $2, %rcx              # TS in bytes
    movq %rdx, %r14           # nb
    movq %rdi, %r15           # L_panel base
    movq %rsi, %rbx           # P_trailing base
    
    xorq %r8, %r8             # j = 0
.Loop_j_16:
    cmpq %r14, %r8
    jge .End_16
    
    movq %r8, %rax
    imulq %rcx, %rax
    leaq (%r15, %rax, 1), %r10    # r10 = L_j
    
    movq %r8, %r9             # i = j
.Loop_i_16:
    cmpq %r14, %r9
    jge .End_i_16
    
    movq %r9, %rax
    imulq %rcx, %rax
    leaq (%r15, %rax, 1), %r11    # r11 = L_i
    
    movq %r9, %rax
    imulq %rcx, %rax
    movq %r8, %rdi
    shl $10, %rdi
    addq %rdi, %rax
    leaq (%rbx, %rax, 1), %r12    # r12 = P_ij
    
    xorq %r13, %r13           # c = 0
.Loop_c_16:
    cmpq $16, %r13
    jge .End_c_16
    
    movq %r13, %rax
    shl $6, %rax
    leaq (%r12, %rax, 1), %rdi
    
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
    shl $2, %rsi              # c * 4 bytes
    
    # k=0: A at 0, B at rsi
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
    
    # k=1: A at 64, B at rsi+64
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
    
.End_16:
    popq %rbx
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    vzeroupper
    ret

.size cholesky_rank16_update, .-cholesky_rank16_update

# ============================================================================
# trsm_right_16x16_th16(L_diag, P_panel, L_panel, nb, TS)
# TRSM for TH=16 blocks with 4-column blocking
# rdi = L_diag (diagonal block with inverse diagonals)
# rsi = P_panel (input panel)
# rdx = L_panel (output panel)
# rcx = nb (number of blocks)
# r8 = TS (tile stride in floats)
# ============================================================================
    .global trsm_right_16x16_th16
    .type trsm_right_16x16_th16, @function

trsm_right_16x16_th16:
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

.size trsm_right_16x16_th16, .-trsm_right_16x16_th16

# Constants
.section .rodata
.align 4
.LC_half:
    .long 0x3f000000    # 0.5f
.LC_three:
    .long 0x40400000    # 3.0f

.section .note.GNU-stack,"",@progbits

