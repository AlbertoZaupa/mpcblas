.section .text
    .global cholesky_rank16_update_asm
    .type cholesky_rank16_update_asm, @function

# cholesky_rank16_update_asm(L_panel, P_trailing, nb, TS)
# P -= L @ L.T for TH=16 blocks, unrolled k-loop x4
cholesky_rank16_update_asm:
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

.size cholesky_rank16_update_asm, .-cholesky_rank16_update_asm

# ============================================================================
# cholesky_asm_16x16(L, P)
# 16x16 Cholesky factorization with 4-column blocking
# rdi = L (output), rsi = P (input)
# ============================================================================
    .global cholesky_asm_16x16
    .type cholesky_asm_16x16, @function

cholesky_asm_16x16:
    # Constants for Newton-Raphson rsqrt: inv = rsqrt(x) * (1.5 - 0.5*x*rsqrt(x)^2)
    # We use: inv = 0.5 * rsqrt(x) * (3 - x * rsqrt(x)^2)
    vmovss .LC_half(%rip), %xmm14     # 0.5
    vmovss .LC_three(%rip), %xmm15    # 3.0
    vxorps %ymm13, %ymm13, %ymm13     # Zero register for masking
    
    # =======================================================================
    # STRIP 0: j=0,1,2,3 (no external update needed)
    # =======================================================================
    
    # Load P columns 0-3
    vmovaps (%rsi), %ymm0             # col0_lo
    vmovaps 32(%rsi), %ymm4           # col0_hi
    vmovaps 64(%rsi), %ymm1           # col1_lo
    vmovaps 96(%rsi), %ymm5           # col1_hi
    vmovaps 128(%rsi), %ymm2          # col2_lo
    vmovaps 160(%rsi), %ymm6          # col2_hi
    vmovaps 192(%rsi), %ymm3          # col3_lo
    vmovaps 224(%rsi), %ymm7          # col3_hi
    
    # --- Column 0 ---
    # rsqrt + Newton-Raphson for diagonal
    vmovss (%rsi), %xmm8              # val0 = P[0,0]
    vrsqrtss %xmm8, %xmm8, %xmm9      # y = rsqrt(val0)
    vmulss %xmm8, %xmm9, %xmm10       # x*y
    vmulss %xmm9, %xmm10, %xmm10      # x*y^2
    vmulss %xmm14, %xmm9, %xmm9       # 0.5*y
    vsubss %xmm10, %xmm15, %xmm10     # 3 - x*y^2
    vmulss %xmm10, %xmm9, %xmm8       # inv0 = 0.5*y*(3-x*y^2)
    
    # Scale col0
    vbroadcastss %xmm8, %ymm9
    vmulps %ymm9, %ymm0, %ymm0
    vmulps %ymm9, %ymm4, %ymm4
    # Zero upper part (rows 0-(-1) = none to zero for col0)
    # Store col0
    vmovaps %ymm0, (%rdi)
    vmovaps %ymm4, 32(%rdi)
    vmovss %xmm8, (%rdi)              # Store inv on diagonal
    
    # --- Column 1 ---
    # Update: col1 -= col0 * L[1,0]
    vbroadcastss 4(%rdi), %ymm10      # L[1,0] = L[col0, row1]
    vfnmadd231ps %ymm0, %ymm10, %ymm1
    vfnmadd231ps %ymm4, %ymm10, %ymm5
    # Store temporarily to get diagonal
    vmovaps %ymm1, 64(%rdi)
    vmovaps %ymm5, 96(%rdi)
    
    # rsqrt for col1
    vmovss 68(%rdi), %xmm8            # val1 = L[1,1]
    vrsqrtss %xmm8, %xmm8, %xmm9
    vmulss %xmm8, %xmm9, %xmm10
    vmulss %xmm9, %xmm10, %xmm10
    vmulss %xmm14, %xmm9, %xmm9
    vsubss %xmm10, %xmm15, %xmm10
    vmulss %xmm10, %xmm9, %xmm8       # inv1
    
    # Scale col1
    vbroadcastss %xmm8, %ymm9
    vmulps %ymm9, %ymm1, %ymm1
    vmulps %ymm9, %ymm5, %ymm5
    # Zero row 0 of col1
    # using ymm13 as zero
    vblendps $1, %ymm13, %ymm1, %ymm1
    # Store col1
    vmovaps %ymm1, 64(%rdi)
    vmovaps %ymm5, 96(%rdi)
    vmovss %xmm8, 68(%rdi)
    
    # --- Column 2 ---
    # Update: col2 -= col0*L[2,0] - col1*L[2,1]
    vbroadcastss 8(%rdi), %ymm10      # L[2,0]
    vfnmadd231ps %ymm0, %ymm10, %ymm2
    vfnmadd231ps %ymm4, %ymm10, %ymm6
    vbroadcastss 72(%rdi), %ymm10     # L[2,1]
    vfnmadd231ps %ymm1, %ymm10, %ymm2
    vfnmadd231ps %ymm5, %ymm10, %ymm6
    # Store temporarily
    vmovaps %ymm2, 128(%rdi)
    vmovaps %ymm6, 160(%rdi)
    
    # rsqrt for col2
    vmovss 136(%rdi), %xmm8           # val2 = L[2,2]
    vrsqrtss %xmm8, %xmm8, %xmm9
    vmulss %xmm8, %xmm9, %xmm10
    vmulss %xmm9, %xmm10, %xmm10
    vmulss %xmm14, %xmm9, %xmm9
    vsubss %xmm10, %xmm15, %xmm10
    vmulss %xmm10, %xmm9, %xmm8       # inv2
    
    # Scale col2
    vbroadcastss %xmm8, %ymm9
    vmulps %ymm9, %ymm2, %ymm2
    vmulps %ymm9, %ymm6, %ymm6
    # Zero rows 0,1 of col2
    vblendps $3, %ymm13, %ymm2, %ymm2
    # Store col2
    vmovaps %ymm2, 128(%rdi)
    vmovaps %ymm6, 160(%rdi)
    vmovss %xmm8, 136(%rdi)
    
    # --- Column 3 ---
    # Update: col3 -= col0*L[3,0] - col1*L[3,1] - col2*L[3,2]
    vbroadcastss 12(%rdi), %ymm10     # L[3,0]
    vfnmadd231ps %ymm0, %ymm10, %ymm3
    vfnmadd231ps %ymm4, %ymm10, %ymm7
    vbroadcastss 76(%rdi), %ymm10     # L[3,1]
    vfnmadd231ps %ymm1, %ymm10, %ymm3
    vfnmadd231ps %ymm5, %ymm10, %ymm7
    vbroadcastss 140(%rdi), %ymm10    # L[3,2]
    vfnmadd231ps %ymm2, %ymm10, %ymm3
    vfnmadd231ps %ymm6, %ymm10, %ymm7
    # Store temporarily
    vmovaps %ymm3, 192(%rdi)
    vmovaps %ymm7, 224(%rdi)
    
    # rsqrt for col3
    vmovss 204(%rdi), %xmm8           # val3 = L[3,3]
    vrsqrtss %xmm8, %xmm8, %xmm9
    vmulss %xmm8, %xmm9, %xmm10
    vmulss %xmm9, %xmm10, %xmm10
    vmulss %xmm14, %xmm9, %xmm9
    vsubss %xmm10, %xmm15, %xmm10
    vmulss %xmm10, %xmm9, %xmm8       # inv3
    
    # Scale col3
    vbroadcastss %xmm8, %ymm9
    vmulps %ymm9, %ymm3, %ymm3
    vmulps %ymm9, %ymm7, %ymm7
    # Zero rows 0,1,2 of col3
    # using ymm13 as zero
    vblendps $7, %ymm13, %ymm3, %ymm3
    # Store col3
    vmovaps %ymm3, 192(%rdi)
    vmovaps %ymm7, 224(%rdi)
    vmovss %xmm8, 204(%rdi)
    
    # =======================================================================
    # STRIP 1: j=4,5,6,7 (external update from cols 0-3)
    # =======================================================================
    
    # Load P columns 4-7
    vmovaps 256(%rsi), %ymm0          # col4_lo
    vmovaps 288(%rsi), %ymm4          # col4_hi
    vmovaps 320(%rsi), %ymm1          # col5_lo
    vmovaps 352(%rsi), %ymm5          # col5_hi
    vmovaps 384(%rsi), %ymm2          # col6_lo
    vmovaps 416(%rsi), %ymm6          # col6_hi
    vmovaps 448(%rsi), %ymm3          # col7_lo
    vmovaps 480(%rsi), %ymm7          # col7_hi
    
    # External update from k=0,1,2,3
    # k=0
    vmovaps (%rdi), %ymm8
    vmovaps 32(%rdi), %ymm9
    vbroadcastss 16(%rdi), %ymm10     # L[4,0]
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 20(%rdi), %ymm10     # L[5,0]
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 24(%rdi), %ymm10     # L[6,0]
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 28(%rdi), %ymm10     # L[7,0]
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    # k=1
    vmovaps 64(%rdi), %ymm8
    vmovaps 96(%rdi), %ymm9
    vbroadcastss 80(%rdi), %ymm10     # L[4,1]
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 84(%rdi), %ymm10     # L[5,1]
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 88(%rdi), %ymm10     # L[6,1]
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 92(%rdi), %ymm10     # L[7,1]
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    # k=2
    vmovaps 128(%rdi), %ymm8
    vmovaps 160(%rdi), %ymm9
    vbroadcastss 144(%rdi), %ymm10    # L[4,2]
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 148(%rdi), %ymm10    # L[5,2]
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 152(%rdi), %ymm10    # L[6,2]
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 156(%rdi), %ymm10    # L[7,2]
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    # k=3
    vmovaps 192(%rdi), %ymm8
    vmovaps 224(%rdi), %ymm9
    vbroadcastss 208(%rdi), %ymm10    # L[4,3]
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 212(%rdi), %ymm10    # L[5,3]
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 216(%rdi), %ymm10    # L[6,3]
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 220(%rdi), %ymm10    # L[7,3]
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    # --- Internal factorization for strip 1 (cols 4-7) ---
    # Column 4
    vmovaps %ymm0, 256(%rdi)
    vmovaps %ymm4, 288(%rdi)
    vmovss 272(%rdi), %xmm8           # L[4,4]
    vrsqrtss %xmm8, %xmm8, %xmm9
    vmulss %xmm8, %xmm9, %xmm10
    vmulss %xmm9, %xmm10, %xmm10
    vmulss %xmm14, %xmm9, %xmm9
    vsubss %xmm10, %xmm15, %xmm10
    vmulss %xmm10, %xmm9, %xmm8
    vbroadcastss %xmm8, %ymm9
    vmulps %ymm9, %ymm0, %ymm0
    vmulps %ymm9, %ymm4, %ymm4
    # Zero rows 0-3 of col4
    # using ymm13 as zero
    vblendps $15, %ymm13, %ymm0, %ymm0
    vmovaps %ymm0, 256(%rdi)
    vmovaps %ymm4, 288(%rdi)
    vmovss %xmm8, 272(%rdi)
    
    # Column 5
    vbroadcastss 276(%rdi), %ymm10    # L[5,4]
    vfnmadd231ps %ymm0, %ymm10, %ymm1
    vfnmadd231ps %ymm4, %ymm10, %ymm5
    vmovaps %ymm1, 320(%rdi)
    vmovaps %ymm5, 352(%rdi)
    vmovss 340(%rdi), %xmm8
    vrsqrtss %xmm8, %xmm8, %xmm9
    vmulss %xmm8, %xmm9, %xmm10
    vmulss %xmm9, %xmm10, %xmm10
    vmulss %xmm14, %xmm9, %xmm9
    vsubss %xmm10, %xmm15, %xmm10
    vmulss %xmm10, %xmm9, %xmm8
    vbroadcastss %xmm8, %ymm9
    vmulps %ymm9, %ymm1, %ymm1
    vmulps %ymm9, %ymm5, %ymm5
    # using ymm13 as zero
    vblendps $31, %ymm13, %ymm1, %ymm1
    vmovaps %ymm1, 320(%rdi)
    vmovaps %ymm5, 352(%rdi)
    vmovss %xmm8, 340(%rdi)
    
    # Column 6
    vbroadcastss 280(%rdi), %ymm10    # L[6,4]
    vfnmadd231ps %ymm0, %ymm10, %ymm2
    vfnmadd231ps %ymm4, %ymm10, %ymm6
    vbroadcastss 344(%rdi), %ymm10    # L[6,5]
    vfnmadd231ps %ymm1, %ymm10, %ymm2
    vfnmadd231ps %ymm5, %ymm10, %ymm6
    vmovaps %ymm2, 384(%rdi)
    vmovaps %ymm6, 416(%rdi)
    vmovss 408(%rdi), %xmm8
    vrsqrtss %xmm8, %xmm8, %xmm9
    vmulss %xmm8, %xmm9, %xmm10
    vmulss %xmm9, %xmm10, %xmm10
    vmulss %xmm14, %xmm9, %xmm9
    vsubss %xmm10, %xmm15, %xmm10
    vmulss %xmm10, %xmm9, %xmm8
    vbroadcastss %xmm8, %ymm9
    vmulps %ymm9, %ymm2, %ymm2
    vmulps %ymm9, %ymm6, %ymm6
    # using ymm13 as zero
    vblendps $63, %ymm13, %ymm2, %ymm2
    vmovaps %ymm2, 384(%rdi)
    vmovaps %ymm6, 416(%rdi)
    vmovss %xmm8, 408(%rdi)
    
    # Column 7
    vbroadcastss 284(%rdi), %ymm10    # L[7,4]
    vfnmadd231ps %ymm0, %ymm10, %ymm3
    vfnmadd231ps %ymm4, %ymm10, %ymm7
    vbroadcastss 348(%rdi), %ymm10    # L[7,5]
    vfnmadd231ps %ymm1, %ymm10, %ymm3
    vfnmadd231ps %ymm5, %ymm10, %ymm7
    vbroadcastss 412(%rdi), %ymm10    # L[7,6]
    vfnmadd231ps %ymm2, %ymm10, %ymm3
    vfnmadd231ps %ymm6, %ymm10, %ymm7
    vmovaps %ymm3, 448(%rdi)
    vmovaps %ymm7, 480(%rdi)
    vmovss 476(%rdi), %xmm8
    vrsqrtss %xmm8, %xmm8, %xmm9
    vmulss %xmm8, %xmm9, %xmm10
    vmulss %xmm9, %xmm10, %xmm10
    vmulss %xmm14, %xmm9, %xmm9
    vsubss %xmm10, %xmm15, %xmm10
    vmulss %xmm10, %xmm9, %xmm8
    vbroadcastss %xmm8, %ymm9
    vmulps %ymm9, %ymm3, %ymm3
    vmulps %ymm9, %ymm7, %ymm7
    # using ymm13 as zero
    vblendps $127, %ymm13, %ymm3, %ymm3
    vmovaps %ymm3, 448(%rdi)
    vmovaps %ymm7, 480(%rdi)
    vmovss %xmm8, 476(%rdi)
    
    # =======================================================================
    # STRIP 2: j=8,9,10,11 (external update from cols 0-7)
    # =======================================================================
    
    # Load P columns 8-11
    vmovaps 512(%rsi), %ymm0
    vmovaps 544(%rsi), %ymm4
    vmovaps 576(%rsi), %ymm1
    vmovaps 608(%rsi), %ymm5
    vmovaps 640(%rsi), %ymm2
    vmovaps 672(%rsi), %ymm6
    vmovaps 704(%rsi), %ymm3
    vmovaps 736(%rsi), %ymm7
    
    # External update from k=0..7
    # k=0
    vmovaps (%rdi), %ymm8
    vmovaps 32(%rdi), %ymm9
    vbroadcastss 32(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 36(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 40(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 44(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    # k=1
    vmovaps 64(%rdi), %ymm8
    vmovaps 96(%rdi), %ymm9
    vbroadcastss 96(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 100(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 104(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 108(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    # k=2
    vmovaps 128(%rdi), %ymm8
    vmovaps 160(%rdi), %ymm9
    vbroadcastss 160(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 164(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 168(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 172(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    # k=3
    vmovaps 192(%rdi), %ymm8
    vmovaps 224(%rdi), %ymm9
    vbroadcastss 224(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 228(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 232(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 236(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    # k=4
    vmovaps 256(%rdi), %ymm8
    vmovaps 288(%rdi), %ymm9
    vbroadcastss 288(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 292(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 296(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 300(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    # k=5
    vmovaps 320(%rdi), %ymm8
    vmovaps 352(%rdi), %ymm9
    vbroadcastss 352(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 356(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 360(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 364(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    # k=6
    vmovaps 384(%rdi), %ymm8
    vmovaps 416(%rdi), %ymm9
    vbroadcastss 416(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 420(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 424(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 428(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    # k=7
    vmovaps 448(%rdi), %ymm8
    vmovaps 480(%rdi), %ymm9
    vbroadcastss 480(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 484(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 488(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 492(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    # Internal factorization for strip 2 (cols 8-11)
    # Col 8
    vmovaps %ymm0, 512(%rdi)
    vmovaps %ymm4, 544(%rdi)
    vmovss 544(%rdi), %xmm8
    vrsqrtss %xmm8, %xmm8, %xmm9
    vmulss %xmm8, %xmm9, %xmm10
    vmulss %xmm9, %xmm10, %xmm10
    vmulss %xmm14, %xmm9, %xmm9
    vsubss %xmm10, %xmm15, %xmm10
    vmulss %xmm10, %xmm9, %xmm8
    vbroadcastss %xmm8, %ymm9
    vmulps %ymm9, %ymm0, %ymm0
    vmulps %ymm9, %ymm4, %ymm4
    # using ymm13 as zero
    vmovaps %ymm13, %ymm0     # Zero lo entirely (rows 0-7)
    vblendps $1, %ymm13, %ymm4, %ymm4
    vmovaps %ymm0, 512(%rdi)
    vmovaps %ymm4, 544(%rdi)
    vmovss %xmm8, 544(%rdi)
    
    # Col 9
    vbroadcastss 548(%rdi), %ymm10
    vfnmadd231ps %ymm0, %ymm10, %ymm1
    vfnmadd231ps %ymm4, %ymm10, %ymm5
    vmovaps %ymm1, 576(%rdi)
    vmovaps %ymm5, 608(%rdi)
    vmovss 612(%rdi), %xmm8
    vrsqrtss %xmm8, %xmm8, %xmm9
    vmulss %xmm8, %xmm9, %xmm10
    vmulss %xmm9, %xmm10, %xmm10
    vmulss %xmm14, %xmm9, %xmm9
    vsubss %xmm10, %xmm15, %xmm10
    vmulss %xmm10, %xmm9, %xmm8
    vbroadcastss %xmm8, %ymm9
    vmulps %ymm9, %ymm1, %ymm1
    vmulps %ymm9, %ymm5, %ymm5
    # using ymm13 as zero
    vmovaps %ymm13, %ymm1
    vblendps $3, %ymm13, %ymm5, %ymm5
    vmovaps %ymm1, 576(%rdi)
    vmovaps %ymm5, 608(%rdi)
    vmovss %xmm8, 612(%rdi)
    
    # Col 10
    vbroadcastss 552(%rdi), %ymm10
    vfnmadd231ps %ymm0, %ymm10, %ymm2
    vfnmadd231ps %ymm4, %ymm10, %ymm6
    vbroadcastss 616(%rdi), %ymm10
    vfnmadd231ps %ymm1, %ymm10, %ymm2
    vfnmadd231ps %ymm5, %ymm10, %ymm6
    vmovaps %ymm2, 640(%rdi)
    vmovaps %ymm6, 672(%rdi)
    vmovss 680(%rdi), %xmm8
    vrsqrtss %xmm8, %xmm8, %xmm9
    vmulss %xmm8, %xmm9, %xmm10
    vmulss %xmm9, %xmm10, %xmm10
    vmulss %xmm14, %xmm9, %xmm9
    vsubss %xmm10, %xmm15, %xmm10
    vmulss %xmm10, %xmm9, %xmm8
    vbroadcastss %xmm8, %ymm9
    vmulps %ymm9, %ymm2, %ymm2
    vmulps %ymm9, %ymm6, %ymm6
    # using ymm13 as zero
    vmovaps %ymm13, %ymm2
    vblendps $7, %ymm13, %ymm6, %ymm6
    vmovaps %ymm2, 640(%rdi)
    vmovaps %ymm6, 672(%rdi)
    vmovss %xmm8, 680(%rdi)
    
    # Col 11
    vbroadcastss 556(%rdi), %ymm10
    vfnmadd231ps %ymm0, %ymm10, %ymm3
    vfnmadd231ps %ymm4, %ymm10, %ymm7
    vbroadcastss 620(%rdi), %ymm10
    vfnmadd231ps %ymm1, %ymm10, %ymm3
    vfnmadd231ps %ymm5, %ymm10, %ymm7
    vbroadcastss 684(%rdi), %ymm10
    vfnmadd231ps %ymm2, %ymm10, %ymm3
    vfnmadd231ps %ymm6, %ymm10, %ymm7
    vmovaps %ymm3, 704(%rdi)
    vmovaps %ymm7, 736(%rdi)
    vmovss 748(%rdi), %xmm8
    vrsqrtss %xmm8, %xmm8, %xmm9
    vmulss %xmm8, %xmm9, %xmm10
    vmulss %xmm9, %xmm10, %xmm10
    vmulss %xmm14, %xmm9, %xmm9
    vsubss %xmm10, %xmm15, %xmm10
    vmulss %xmm10, %xmm9, %xmm8
    vbroadcastss %xmm8, %ymm9
    vmulps %ymm9, %ymm3, %ymm3
    vmulps %ymm9, %ymm7, %ymm7
    # using ymm13 as zero
    vmovaps %ymm13, %ymm3
    vblendps $15, %ymm13, %ymm7, %ymm7
    vmovaps %ymm3, 704(%rdi)
    vmovaps %ymm7, 736(%rdi)
    vmovss %xmm8, 748(%rdi)
    
    # =======================================================================
    # STRIP 3: j=12,13,14,15 (external update from cols 0-11)
    # =======================================================================
    
    # Load P columns 12-15
    vmovaps 768(%rsi), %ymm0
    vmovaps 800(%rsi), %ymm4
    vmovaps 832(%rsi), %ymm1
    vmovaps 864(%rsi), %ymm5
    vmovaps 896(%rsi), %ymm2
    vmovaps 928(%rsi), %ymm6
    vmovaps 960(%rsi), %ymm3
    vmovaps 992(%rsi), %ymm7
    
    # External update from k=0..11 (12 iterations)
    # k=0
    vmovaps (%rdi), %ymm8
    vmovaps 32(%rdi), %ymm9
    vbroadcastss 48(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 52(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 56(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 60(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    # k=1..11 (continue pattern)
    vmovaps 64(%rdi), %ymm8
    vmovaps 96(%rdi), %ymm9
    vbroadcastss 112(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 116(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 120(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 124(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    vmovaps 128(%rdi), %ymm8
    vmovaps 160(%rdi), %ymm9
    vbroadcastss 176(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 180(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 184(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 188(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    vmovaps 192(%rdi), %ymm8
    vmovaps 224(%rdi), %ymm9
    vbroadcastss 240(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 244(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 248(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 252(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    vmovaps 256(%rdi), %ymm8
    vmovaps 288(%rdi), %ymm9
    vbroadcastss 304(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 308(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 312(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 316(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    vmovaps 320(%rdi), %ymm8
    vmovaps 352(%rdi), %ymm9
    vbroadcastss 368(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 372(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 376(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 380(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    vmovaps 384(%rdi), %ymm8
    vmovaps 416(%rdi), %ymm9
    vbroadcastss 432(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 436(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 440(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 444(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    vmovaps 448(%rdi), %ymm8
    vmovaps 480(%rdi), %ymm9
    vbroadcastss 496(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 500(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 504(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 508(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    vmovaps 512(%rdi), %ymm8
    vmovaps 544(%rdi), %ymm9
    vbroadcastss 560(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 564(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 568(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 572(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    vmovaps 576(%rdi), %ymm8
    vmovaps 608(%rdi), %ymm9
    vbroadcastss 624(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 628(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 632(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 636(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    vmovaps 640(%rdi), %ymm8
    vmovaps 672(%rdi), %ymm9
    vbroadcastss 688(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 692(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 696(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 700(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    vmovaps 704(%rdi), %ymm8
    vmovaps 736(%rdi), %ymm9
    vbroadcastss 752(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 756(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 760(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 764(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    # Internal factorization for strip 3 (cols 12-15)
    # Col 12
    vmovaps %ymm0, 768(%rdi)
    vmovaps %ymm4, 800(%rdi)
    vmovss 816(%rdi), %xmm8
    vrsqrtss %xmm8, %xmm8, %xmm9
    vmulss %xmm8, %xmm9, %xmm10
    vmulss %xmm9, %xmm10, %xmm10
    vmulss %xmm14, %xmm9, %xmm9
    vsubss %xmm10, %xmm15, %xmm10
    vmulss %xmm10, %xmm9, %xmm8
    vbroadcastss %xmm8, %ymm9
    vmulps %ymm9, %ymm0, %ymm0
    vmulps %ymm9, %ymm4, %ymm4
    # using ymm13 as zero
    vmovaps %ymm13, %ymm0
    vblendps $15, %ymm13, %ymm4, %ymm4
    vmovaps %ymm0, 768(%rdi)
    vmovaps %ymm4, 800(%rdi)
    vmovss %xmm8, 816(%rdi)
    
    # Col 13
    vbroadcastss 820(%rdi), %ymm10
    vfnmadd231ps %ymm0, %ymm10, %ymm1
    vfnmadd231ps %ymm4, %ymm10, %ymm5
    vmovaps %ymm1, 832(%rdi)
    vmovaps %ymm5, 864(%rdi)
    vmovss 884(%rdi), %xmm8
    vrsqrtss %xmm8, %xmm8, %xmm9
    vmulss %xmm8, %xmm9, %xmm10
    vmulss %xmm9, %xmm10, %xmm10
    vmulss %xmm14, %xmm9, %xmm9
    vsubss %xmm10, %xmm15, %xmm10
    vmulss %xmm10, %xmm9, %xmm8
    vbroadcastss %xmm8, %ymm9
    vmulps %ymm9, %ymm1, %ymm1
    vmulps %ymm9, %ymm5, %ymm5
    # using ymm13 as zero
    vmovaps %ymm13, %ymm1
    vblendps $31, %ymm13, %ymm5, %ymm5
    vmovaps %ymm1, 832(%rdi)
    vmovaps %ymm5, 864(%rdi)
    vmovss %xmm8, 884(%rdi)
    
    # Col 14
    vbroadcastss 824(%rdi), %ymm10
    vfnmadd231ps %ymm0, %ymm10, %ymm2
    vfnmadd231ps %ymm4, %ymm10, %ymm6
    vbroadcastss 888(%rdi), %ymm10
    vfnmadd231ps %ymm1, %ymm10, %ymm2
    vfnmadd231ps %ymm5, %ymm10, %ymm6
    vmovaps %ymm2, 896(%rdi)
    vmovaps %ymm6, 928(%rdi)
    vmovss 952(%rdi), %xmm8
    vrsqrtss %xmm8, %xmm8, %xmm9
    vmulss %xmm8, %xmm9, %xmm10
    vmulss %xmm9, %xmm10, %xmm10
    vmulss %xmm14, %xmm9, %xmm9
    vsubss %xmm10, %xmm15, %xmm10
    vmulss %xmm10, %xmm9, %xmm8
    vbroadcastss %xmm8, %ymm9
    vmulps %ymm9, %ymm2, %ymm2
    vmulps %ymm9, %ymm6, %ymm6
    # using ymm13 as zero
    vmovaps %ymm13, %ymm2
    vblendps $63, %ymm13, %ymm6, %ymm6
    vmovaps %ymm2, 896(%rdi)
    vmovaps %ymm6, 928(%rdi)
    vmovss %xmm8, 952(%rdi)
    
    # Col 15
    vbroadcastss 828(%rdi), %ymm10
    vfnmadd231ps %ymm0, %ymm10, %ymm3
    vfnmadd231ps %ymm4, %ymm10, %ymm7
    vbroadcastss 892(%rdi), %ymm10
    vfnmadd231ps %ymm1, %ymm10, %ymm3
    vfnmadd231ps %ymm5, %ymm10, %ymm7
    vbroadcastss 956(%rdi), %ymm10
    vfnmadd231ps %ymm2, %ymm10, %ymm3
    vfnmadd231ps %ymm6, %ymm10, %ymm7
    vmovaps %ymm3, 960(%rdi)
    vmovaps %ymm7, 992(%rdi)
    vmovss 1020(%rdi), %xmm8
    vrsqrtss %xmm8, %xmm8, %xmm9
    vmulss %xmm8, %xmm9, %xmm10
    vmulss %xmm9, %xmm10, %xmm10
    vmulss %xmm14, %xmm9, %xmm9
    vsubss %xmm10, %xmm15, %xmm10
    vmulss %xmm10, %xmm9, %xmm8
    vbroadcastss %xmm8, %ymm9
    vmulps %ymm9, %ymm3, %ymm3
    vmulps %ymm9, %ymm7, %ymm7
    # using ymm13 as zero
    vmovaps %ymm13, %ymm3
    vblendps $127, %ymm13, %ymm7, %ymm7
    vmovaps %ymm3, 960(%rdi)
    vmovaps %ymm7, 992(%rdi)
    vmovss %xmm8, 1020(%rdi)
    
    vzeroupper
    ret

.size cholesky_asm_16x16, .-cholesky_asm_16x16

# ============================================================================
# trsm_asm_cholesky_th16(L_diag, P_panel, L_panel, nb, TS)
# TRSM for TH=16 blocks with 4-column blocking
# rdi = L_diag (diagonal block with inverse diagonals)
# rsi = P_panel (input panel)
# rdx = L_panel (output panel)
# rcx = nb (number of blocks)
# r8 = TS (tile stride in floats)
# ============================================================================
    .global trsm_asm_cholesky_th16
    .type trsm_asm_cholesky_th16, @function

trsm_asm_cholesky_th16:
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    pushq %rbx
    
    movq %rdx, %r12         # L_panel base
    movq %rcx, %r13         # nb
    movq %r8, %r14
    shl $2, %r14            # TS in bytes
    
    xorq %r15, %r15         # b = 0
.trsm_block_loop:
    cmpq %r13, %r15
    jge .trsm_end
    
    # pb = P_panel + b * TS, lb = L_panel + b * TS
    movq %r15, %rax
    imulq %r14, %rax
    leaq (%rsi, %rax, 1), %rbx    # rbx = pb
    leaq (%r12, %rax, 1), %rcx    # rcx = lb
    
    # =======================================================================
    # STRIP 0: j=0,1,2,3 (no external update, just internal solve)
    # =======================================================================
    
    # Load P columns 0-3
    vmovaps (%rbx), %ymm0           # col0_lo
    vmovaps 32(%rbx), %ymm4         # col0_hi
    vmovaps 64(%rbx), %ymm1         # col1_lo
    vmovaps 96(%rbx), %ymm5         # col1_hi
    vmovaps 128(%rbx), %ymm2        # col2_lo
    vmovaps 160(%rbx), %ymm6        # col2_hi
    vmovaps 192(%rbx), %ymm3        # col3_lo
    vmovaps 224(%rbx), %ymm7        # col3_hi
    
    # --- Col 0: Scale by inv[0,0] ---
    vbroadcastss (%rdi), %ymm8      # L_diag[0,0] = inv0
    vmulps %ymm8, %ymm0, %ymm0
    vmulps %ymm8, %ymm4, %ymm4
    
    # --- Col 1: Update from col0, then scale ---
    vbroadcastss 4(%rdi), %ymm8     # L_diag[1,0]
    vfnmadd231ps %ymm0, %ymm8, %ymm1
    vfnmadd231ps %ymm4, %ymm8, %ymm5
    vbroadcastss 68(%rdi), %ymm8    # L_diag[1,1] = inv1
    vmulps %ymm8, %ymm1, %ymm1
    vmulps %ymm8, %ymm5, %ymm5
    
    # --- Col 2: Update from col0,1, then scale ---
    vbroadcastss 8(%rdi), %ymm8     # L_diag[2,0]
    vfnmadd231ps %ymm0, %ymm8, %ymm2
    vfnmadd231ps %ymm4, %ymm8, %ymm6
    vbroadcastss 72(%rdi), %ymm8    # L_diag[2,1]
    vfnmadd231ps %ymm1, %ymm8, %ymm2
    vfnmadd231ps %ymm5, %ymm8, %ymm6
    vbroadcastss 136(%rdi), %ymm8   # L_diag[2,2] = inv2
    vmulps %ymm8, %ymm2, %ymm2
    vmulps %ymm8, %ymm6, %ymm6
    
    # --- Col 3: Update from col0,1,2, then scale ---
    vbroadcastss 12(%rdi), %ymm8    # L_diag[3,0]
    vfnmadd231ps %ymm0, %ymm8, %ymm3
    vfnmadd231ps %ymm4, %ymm8, %ymm7
    vbroadcastss 76(%rdi), %ymm8    # L_diag[3,1]
    vfnmadd231ps %ymm1, %ymm8, %ymm3
    vfnmadd231ps %ymm5, %ymm8, %ymm7
    vbroadcastss 140(%rdi), %ymm8   # L_diag[3,2]
    vfnmadd231ps %ymm2, %ymm8, %ymm3
    vfnmadd231ps %ymm6, %ymm8, %ymm7
    vbroadcastss 204(%rdi), %ymm8   # L_diag[3,3] = inv3
    vmulps %ymm8, %ymm3, %ymm3
    vmulps %ymm8, %ymm7, %ymm7
    
    # Store strip 0
    vmovaps %ymm0, (%rcx)
    vmovaps %ymm4, 32(%rcx)
    vmovaps %ymm1, 64(%rcx)
    vmovaps %ymm5, 96(%rcx)
    vmovaps %ymm2, 128(%rcx)
    vmovaps %ymm6, 160(%rcx)
    vmovaps %ymm3, 192(%rcx)
    vmovaps %ymm7, 224(%rcx)
    
    # =======================================================================
    # STRIP 1: j=4,5,6,7 (external update from cols 0-3)
    # =======================================================================
    
    # Load P columns 4-7
    vmovaps 256(%rbx), %ymm0
    vmovaps 288(%rbx), %ymm4
    vmovaps 320(%rbx), %ymm1
    vmovaps 352(%rbx), %ymm5
    vmovaps 384(%rbx), %ymm2
    vmovaps 416(%rbx), %ymm6
    vmovaps 448(%rbx), %ymm3
    vmovaps 480(%rbx), %ymm7
    
    # External update from k=0,1,2,3 (use lb for source cols)
    # k=0
    vmovaps (%rcx), %ymm8
    vmovaps 32(%rcx), %ymm9
    vbroadcastss 16(%rdi), %ymm10   # L_diag[4,0]
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 20(%rdi), %ymm10   # L_diag[5,0]
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 24(%rdi), %ymm10   # L_diag[6,0]
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 28(%rdi), %ymm10   # L_diag[7,0]
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    # k=1
    vmovaps 64(%rcx), %ymm8
    vmovaps 96(%rcx), %ymm9
    vbroadcastss 80(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 84(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 88(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 92(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    # k=2
    vmovaps 128(%rcx), %ymm8
    vmovaps 160(%rcx), %ymm9
    vbroadcastss 144(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 148(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 152(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 156(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    # k=3
    vmovaps 192(%rcx), %ymm8
    vmovaps 224(%rcx), %ymm9
    vbroadcastss 208(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 212(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 216(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 220(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    # Internal solve for strip 1
    # Col 4
    vbroadcastss 272(%rdi), %ymm8   # inv[4,4]
    vmulps %ymm8, %ymm0, %ymm0
    vmulps %ymm8, %ymm4, %ymm4
    
    # Col 5
    vbroadcastss 276(%rdi), %ymm8   # L[5,4]
    vfnmadd231ps %ymm0, %ymm8, %ymm1
    vfnmadd231ps %ymm4, %ymm8, %ymm5
    vbroadcastss 340(%rdi), %ymm8   # inv[5,5]
    vmulps %ymm8, %ymm1, %ymm1
    vmulps %ymm8, %ymm5, %ymm5
    
    # Col 6
    vbroadcastss 280(%rdi), %ymm8   # L[6,4]
    vfnmadd231ps %ymm0, %ymm8, %ymm2
    vfnmadd231ps %ymm4, %ymm8, %ymm6
    vbroadcastss 344(%rdi), %ymm8   # L[6,5]
    vfnmadd231ps %ymm1, %ymm8, %ymm2
    vfnmadd231ps %ymm5, %ymm8, %ymm6
    vbroadcastss 408(%rdi), %ymm8   # inv[6,6]
    vmulps %ymm8, %ymm2, %ymm2
    vmulps %ymm8, %ymm6, %ymm6
    
    # Col 7
    vbroadcastss 284(%rdi), %ymm8   # L[7,4]
    vfnmadd231ps %ymm0, %ymm8, %ymm3
    vfnmadd231ps %ymm4, %ymm8, %ymm7
    vbroadcastss 348(%rdi), %ymm8   # L[7,5]
    vfnmadd231ps %ymm1, %ymm8, %ymm3
    vfnmadd231ps %ymm5, %ymm8, %ymm7
    vbroadcastss 412(%rdi), %ymm8   # L[7,6]
    vfnmadd231ps %ymm2, %ymm8, %ymm3
    vfnmadd231ps %ymm6, %ymm8, %ymm7
    vbroadcastss 476(%rdi), %ymm8   # inv[7,7]
    vmulps %ymm8, %ymm3, %ymm3
    vmulps %ymm8, %ymm7, %ymm7
    
    # Store strip 1
    vmovaps %ymm0, 256(%rcx)
    vmovaps %ymm4, 288(%rcx)
    vmovaps %ymm1, 320(%rcx)
    vmovaps %ymm5, 352(%rcx)
    vmovaps %ymm2, 384(%rcx)
    vmovaps %ymm6, 416(%rcx)
    vmovaps %ymm3, 448(%rcx)
    vmovaps %ymm7, 480(%rcx)
    
    # =======================================================================
    # STRIP 2: j=8,9,10,11 (external update from cols 0-7)
    # =======================================================================
    
    # Load P columns 8-11
    vmovaps 512(%rbx), %ymm0
    vmovaps 544(%rbx), %ymm4
    vmovaps 576(%rbx), %ymm1
    vmovaps 608(%rbx), %ymm5
    vmovaps 640(%rbx), %ymm2
    vmovaps 672(%rbx), %ymm6
    vmovaps 704(%rbx), %ymm3
    vmovaps 736(%rbx), %ymm7
    
    # External update from k=0..7
    # k=0
    vmovaps (%rcx), %ymm8
    vmovaps 32(%rcx), %ymm9
    vbroadcastss 32(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 36(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 40(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 44(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    # k=1
    vmovaps 64(%rcx), %ymm8
    vmovaps 96(%rcx), %ymm9
    vbroadcastss 96(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 100(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 104(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 108(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    # k=2
    vmovaps 128(%rcx), %ymm8
    vmovaps 160(%rcx), %ymm9
    vbroadcastss 160(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 164(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 168(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 172(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    # k=3
    vmovaps 192(%rcx), %ymm8
    vmovaps 224(%rcx), %ymm9
    vbroadcastss 224(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 228(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 232(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 236(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    # k=4
    vmovaps 256(%rcx), %ymm8
    vmovaps 288(%rcx), %ymm9
    vbroadcastss 288(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 292(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 296(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 300(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    # k=5
    vmovaps 320(%rcx), %ymm8
    vmovaps 352(%rcx), %ymm9
    vbroadcastss 352(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 356(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 360(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 364(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    # k=6
    vmovaps 384(%rcx), %ymm8
    vmovaps 416(%rcx), %ymm9
    vbroadcastss 416(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 420(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 424(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 428(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    # k=7
    vmovaps 448(%rcx), %ymm8
    vmovaps 480(%rcx), %ymm9
    vbroadcastss 480(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 484(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 488(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 492(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    # Internal solve for strip 2
    # Col 8
    vbroadcastss 544(%rdi), %ymm8   # inv[8,8]
    vmulps %ymm8, %ymm0, %ymm0
    vmulps %ymm8, %ymm4, %ymm4
    
    # Col 9
    vbroadcastss 548(%rdi), %ymm8   # L[9,8]
    vfnmadd231ps %ymm0, %ymm8, %ymm1
    vfnmadd231ps %ymm4, %ymm8, %ymm5
    vbroadcastss 612(%rdi), %ymm8   # inv[9,9]
    vmulps %ymm8, %ymm1, %ymm1
    vmulps %ymm8, %ymm5, %ymm5
    
    # Col 10
    vbroadcastss 552(%rdi), %ymm8   # L[10,8]
    vfnmadd231ps %ymm0, %ymm8, %ymm2
    vfnmadd231ps %ymm4, %ymm8, %ymm6
    vbroadcastss 616(%rdi), %ymm8   # L[10,9]
    vfnmadd231ps %ymm1, %ymm8, %ymm2
    vfnmadd231ps %ymm5, %ymm8, %ymm6
    vbroadcastss 680(%rdi), %ymm8   # inv[10,10]
    vmulps %ymm8, %ymm2, %ymm2
    vmulps %ymm8, %ymm6, %ymm6
    
    # Col 11
    vbroadcastss 556(%rdi), %ymm8   # L[11,8]
    vfnmadd231ps %ymm0, %ymm8, %ymm3
    vfnmadd231ps %ymm4, %ymm8, %ymm7
    vbroadcastss 620(%rdi), %ymm8   # L[11,9]
    vfnmadd231ps %ymm1, %ymm8, %ymm3
    vfnmadd231ps %ymm5, %ymm8, %ymm7
    vbroadcastss 684(%rdi), %ymm8   # L[11,10]
    vfnmadd231ps %ymm2, %ymm8, %ymm3
    vfnmadd231ps %ymm6, %ymm8, %ymm7
    vbroadcastss 748(%rdi), %ymm8   # inv[11,11]
    vmulps %ymm8, %ymm3, %ymm3
    vmulps %ymm8, %ymm7, %ymm7
    
    # Store strip 2
    vmovaps %ymm0, 512(%rcx)
    vmovaps %ymm4, 544(%rcx)
    vmovaps %ymm1, 576(%rcx)
    vmovaps %ymm5, 608(%rcx)
    vmovaps %ymm2, 640(%rcx)
    vmovaps %ymm6, 672(%rcx)
    vmovaps %ymm3, 704(%rcx)
    vmovaps %ymm7, 736(%rcx)
    
    # =======================================================================
    # STRIP 3: j=12,13,14,15 (external update from cols 0-11)
    # =======================================================================
    
    # Load P columns 12-15
    vmovaps 768(%rbx), %ymm0
    vmovaps 800(%rbx), %ymm4
    vmovaps 832(%rbx), %ymm1
    vmovaps 864(%rbx), %ymm5
    vmovaps 896(%rbx), %ymm2
    vmovaps 928(%rbx), %ymm6
    vmovaps 960(%rbx), %ymm3
    vmovaps 992(%rbx), %ymm7
    
    # External update from k=0..11 (12 iterations)
    # k=0
    vmovaps (%rcx), %ymm8
    vmovaps 32(%rcx), %ymm9
    vbroadcastss 48(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 52(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 56(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 60(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    # k=1..11 (continue)
    vmovaps 64(%rcx), %ymm8
    vmovaps 96(%rcx), %ymm9
    vbroadcastss 112(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 116(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 120(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 124(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    vmovaps 128(%rcx), %ymm8
    vmovaps 160(%rcx), %ymm9
    vbroadcastss 176(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 180(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 184(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 188(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    vmovaps 192(%rcx), %ymm8
    vmovaps 224(%rcx), %ymm9
    vbroadcastss 240(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 244(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 248(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 252(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    vmovaps 256(%rcx), %ymm8
    vmovaps 288(%rcx), %ymm9
    vbroadcastss 304(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 308(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 312(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 316(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    vmovaps 320(%rcx), %ymm8
    vmovaps 352(%rcx), %ymm9
    vbroadcastss 368(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 372(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 376(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 380(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    vmovaps 384(%rcx), %ymm8
    vmovaps 416(%rcx), %ymm9
    vbroadcastss 432(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 436(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 440(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 444(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    vmovaps 448(%rcx), %ymm8
    vmovaps 480(%rcx), %ymm9
    vbroadcastss 496(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 500(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 504(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 508(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    vmovaps 512(%rcx), %ymm8
    vmovaps 544(%rcx), %ymm9
    vbroadcastss 560(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 564(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 568(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 572(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    vmovaps 576(%rcx), %ymm8
    vmovaps 608(%rcx), %ymm9
    vbroadcastss 624(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 628(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 632(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 636(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    vmovaps 640(%rcx), %ymm8
    vmovaps 672(%rcx), %ymm9
    vbroadcastss 688(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 692(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 696(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 700(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    vmovaps 704(%rcx), %ymm8
    vmovaps 736(%rcx), %ymm9
    vbroadcastss 752(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm0
    vfnmadd231ps %ymm9, %ymm10, %ymm4
    vbroadcastss 756(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm1
    vfnmadd231ps %ymm9, %ymm10, %ymm5
    vbroadcastss 760(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm2
    vfnmadd231ps %ymm9, %ymm10, %ymm6
    vbroadcastss 764(%rdi), %ymm10
    vfnmadd231ps %ymm8, %ymm10, %ymm3
    vfnmadd231ps %ymm9, %ymm10, %ymm7
    
    # Internal solve for strip 3
    # Col 12
    vbroadcastss 816(%rdi), %ymm8   # inv[12,12]
    vmulps %ymm8, %ymm0, %ymm0
    vmulps %ymm8, %ymm4, %ymm4
    
    # Col 13
    vbroadcastss 820(%rdi), %ymm8   # L[13,12]
    vfnmadd231ps %ymm0, %ymm8, %ymm1
    vfnmadd231ps %ymm4, %ymm8, %ymm5
    vbroadcastss 884(%rdi), %ymm8   # inv[13,13]
    vmulps %ymm8, %ymm1, %ymm1
    vmulps %ymm8, %ymm5, %ymm5
    
    # Col 14
    vbroadcastss 824(%rdi), %ymm8   # L[14,12]
    vfnmadd231ps %ymm0, %ymm8, %ymm2
    vfnmadd231ps %ymm4, %ymm8, %ymm6
    vbroadcastss 888(%rdi), %ymm8   # L[14,13]
    vfnmadd231ps %ymm1, %ymm8, %ymm2
    vfnmadd231ps %ymm5, %ymm8, %ymm6
    vbroadcastss 952(%rdi), %ymm8   # inv[14,14]
    vmulps %ymm8, %ymm2, %ymm2
    vmulps %ymm8, %ymm6, %ymm6
    
    # Col 15
    vbroadcastss 828(%rdi), %ymm8   # L[15,12]
    vfnmadd231ps %ymm0, %ymm8, %ymm3
    vfnmadd231ps %ymm4, %ymm8, %ymm7
    vbroadcastss 892(%rdi), %ymm8   # L[15,13]
    vfnmadd231ps %ymm1, %ymm8, %ymm3
    vfnmadd231ps %ymm5, %ymm8, %ymm7
    vbroadcastss 956(%rdi), %ymm8   # L[15,14]
    vfnmadd231ps %ymm2, %ymm8, %ymm3
    vfnmadd231ps %ymm6, %ymm8, %ymm7
    vbroadcastss 1020(%rdi), %ymm8  # inv[15,15]
    vmulps %ymm8, %ymm3, %ymm3
    vmulps %ymm8, %ymm7, %ymm7
    
    # Store strip 3
    vmovaps %ymm0, 768(%rcx)
    vmovaps %ymm4, 800(%rcx)
    vmovaps %ymm1, 832(%rcx)
    vmovaps %ymm5, 864(%rcx)
    vmovaps %ymm2, 896(%rcx)
    vmovaps %ymm6, 928(%rcx)
    vmovaps %ymm3, 960(%rcx)
    vmovaps %ymm7, 992(%rcx)
    
    # Next block
    incq %r15
    jmp .trsm_block_loop
    
.trsm_end:
    popq %rbx
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    vzeroupper
    ret

.size trsm_asm_cholesky_th16, .-trsm_asm_cholesky_th16

# Constants
.section .rodata
.align 4
.LC_half:
    .long 0x3f000000    # 0.5f
.LC_three:
    .long 0x40400000    # 3.0f

.section .note.GNU-stack,"",@progbits

