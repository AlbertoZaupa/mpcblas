.section .rodata
    .align 32
.section .text
    .global s_fma_mv_n_th16_c4
    .global s_fma_mv_t_th16
    .global d_fma_mv_n_th8_c4
    .global d_fma_mv_t_th8

s_fma_mv_n_th16_c4:
    # dst = y + A * x. A is rows x cols, TH=16, rows multiple of 16.
    # Assumption: cols is a multiple of 4.
    # Keeps 4 accumulators per output component (column classes mod 4).
    # rdi=dst, rsi=y, rdx=A, rcx=x, r8=rows, r9=cols

    pushq %rbp

    movq %rsi, %r10
    movq %rdx, %rsi
    movq %rcx, %rdx
    movq %r8, %rcx
    movq %r9, %r8

    # Stride = cols * 64 (bytes)
    movq %r8, %r11
    shl $6, %r11

    testq %rcx, %rcx
    je .L_s_n_th16_c4_Done
    testq %r8, %r8
    je .L_s_n_th16_c4_Edge
    movq %rcx, %rax
    andq $15, %rax
    jne .L_s_n_th16_c4_Edge
    movq %r8, %rax
    andq $3, %rax
    jne .L_s_n_th16_c4_Edge

    # y end pointer
    leaq (%rdi, %rcx, 4), %rax

    .p2align 4
    .L_n_th16_c4_Rloop:
    movq %rsi, %r9
        vmovaps   (%r10), %ymm3
        vmovaps 32(%r10), %ymm7
    vxorps %ymm0, %ymm0, %ymm0
    vxorps %ymm1, %ymm1, %ymm1
    vxorps %ymm2, %ymm2, %ymm2
    vxorps %ymm4, %ymm4, %ymm4
    vxorps %ymm5, %ymm5, %ymm5
    vxorps %ymm6, %ymm6, %ymm6
    xorq %rbp, %rbp

    .p2align 4
    .L_n_th16_c4_ColLoop:
    vbroadcastss   (%rdx, %rbp, 4), %ymm15
    vfmadd231ps   (%r9), %ymm15, %ymm0
    vfmadd231ps 32(%r9), %ymm15, %ymm4
    addq $64, %r9

    vbroadcastss  4(%rdx, %rbp, 4), %ymm15
    vfmadd231ps   (%r9), %ymm15, %ymm1
    vfmadd231ps 32(%r9), %ymm15, %ymm5
    addq $64, %r9

    vbroadcastss  8(%rdx, %rbp, 4), %ymm15
    vfmadd231ps   (%r9), %ymm15, %ymm2
    vfmadd231ps 32(%r9), %ymm15, %ymm6
    addq $64, %r9

    vbroadcastss 12(%rdx, %rbp, 4), %ymm15
    vfmadd231ps   (%r9), %ymm15, %ymm3
    vfmadd231ps 32(%r9), %ymm15, %ymm7
    addq $64, %r9

    addq $4, %rbp
    cmpq %r8, %rbp
    jl .L_n_th16_c4_ColLoop

    # Reduce 4 accumulators per vector
    vaddps %ymm1, %ymm0, %ymm0
    vaddps %ymm3, %ymm2, %ymm2
    vaddps %ymm2, %ymm0, %ymm0
    vaddps %ymm5, %ymm4, %ymm4
    vaddps %ymm7, %ymm6, %ymm6
    vaddps %ymm6, %ymm4, %ymm4

    # Store rows 0..15
    vmovaps %ymm0,    (%rdi)
    vmovaps %ymm4,  32(%rdi)

    addq $64, %rdi
    addq $64, %r10
    addq %r11, %rsi

    cmpq %rax, %rdi
    jl .L_n_th16_c4_Rloop

.L_s_n_th16_c4_Done:
    popq %rbp
    vzeroupper
    ret

.L_s_n_th16_c4_Edge:
    xorq %r9, %r9
    .p2align 4
.L_s_n_th16_c4_EdgeRowLoop:
    cmpq %rcx, %r9
    jae .L_s_n_th16_c4_Done

    vmovss (%r10, %r9, 4), %xmm0
    movq %r9, %rax
    andq $15, %rax
    movq %r9, %rbp
    shrq $4, %rbp
    imulq %r11, %rbp
    addq %rsi, %rbp
    leaq (%rbp, %rax, 4), %rbp
    xorq %rax, %rax

    .p2align 4
.L_s_n_th16_c4_EdgeColLoop:
    cmpq %r8, %rax
    jae .L_s_n_th16_c4_EdgeStore
    vmovss (%rbp), %xmm1
    vmulss (%rdx, %rax, 4), %xmm1, %xmm1
    vaddss %xmm1, %xmm0, %xmm0
    addq $64, %rbp
    incq %rax
    jmp .L_s_n_th16_c4_EdgeColLoop

.L_s_n_th16_c4_EdgeStore:
    vmovss %xmm0, (%rdi, %r9, 4)
    incq %r9
    jmp .L_s_n_th16_c4_EdgeRowLoop

s_fma_mv_t_th16:
    # dst = y + A^T * x.  A is rows x cols, TH=16.
    # rdi=dst, rsi=y, rdx=A, rcx=x, r8=rows, r9=cols
    # Processes 8 output y elements per outer iteration.
    # Inner loop processes 16 rows (1 tile) per iteration.
    # Stride = cols * 64

    pushq %r12
    pushq %r13
    pushq %rbp

    # Remap arguments and keep y source pointer in r13
    movq %rsi, %r13
    movq %rdx, %rsi
    movq %rcx, %rdx
    movq %r8, %rcx
    movq %r9, %r8

    # Stride = cols * 64
    movq %r8, %r12
    shl $6, %r12

    testq %r8, %r8
    je .L_s_t_th16_Done
    testq %rcx, %rcx
    je .L_s_t_th16_Edge
    movq %rcx, %rax
    andq $15, %rax
    jne .L_s_t_th16_Edge
    movq %r8, %rax
    andq $7, %rax
    jne .L_s_t_th16_Edge

    # Y end pointer
    leaq (%rdi, %r8, 4), %rax

    .p2align 4
.L_t_th16_Rloop:
    movq %rsi, %r9
    movq %rdx, %r11
    xorq %r10, %r10

    vxorps %ymm0, %ymm0, %ymm0
    vxorps %ymm1, %ymm1, %ymm1
    vxorps %ymm2, %ymm2, %ymm2
    vxorps %ymm3, %ymm3, %ymm3
    vxorps %ymm4, %ymm4, %ymm4
    vxorps %ymm5, %ymm5, %ymm5
    vxorps %ymm6, %ymm6, %ymm6
    vxorps %ymm7, %ymm7, %ymm7

    .p2align 4
.L_t_th16_Cloop:
    vmovaps   (%r11), %ymm8
    vmovaps 32(%r11), %ymm9

    # Low half FMAs (x[k..k+7] with rows 0-7 of each column)
    vfmadd231ps    (%r9), %ymm8, %ymm0
    vfmadd231ps  64(%r9), %ymm8, %ymm1
    vfmadd231ps 128(%r9), %ymm8, %ymm2
    vfmadd231ps 192(%r9), %ymm8, %ymm3
    vfmadd231ps 256(%r9), %ymm8, %ymm4
    vfmadd231ps 320(%r9), %ymm8, %ymm5
    vfmadd231ps 384(%r9), %ymm8, %ymm6
    vfmadd231ps 448(%r9), %ymm8, %ymm7

    # High half FMAs (x[k+8..k+15] with rows 8-15 of each column)
    vfmadd231ps  32(%r9), %ymm9, %ymm0
    vfmadd231ps  96(%r9), %ymm9, %ymm1
    vfmadd231ps 160(%r9), %ymm9, %ymm2
    vfmadd231ps 224(%r9), %ymm9, %ymm3
    vfmadd231ps 288(%r9), %ymm9, %ymm4
    vfmadd231ps 352(%r9), %ymm9, %ymm5
    vfmadd231ps 416(%r9), %ymm9, %ymm6
    vfmadd231ps 480(%r9), %ymm9, %ymm7

    addq %r12, %r9
    addq $16, %r10
    addq $64, %r11
    cmpq %rcx, %r10
    jl .L_t_th16_Cloop

    # Horizontal reduction: 8 lanes -> 4 lanes
    vextractf128 $1, %ymm0, %xmm8
    vaddps %xmm8, %xmm0, %xmm0
    vextractf128 $1, %ymm1, %xmm9
    vaddps %xmm9, %xmm1, %xmm1
    vextractf128 $1, %ymm2, %xmm10
    vaddps %xmm10, %xmm2, %xmm2
    vextractf128 $1, %ymm3, %xmm11
    vaddps %xmm11, %xmm3, %xmm3
    vextractf128 $1, %ymm4, %xmm12
    vaddps %xmm12, %xmm4, %xmm4
    vextractf128 $1, %ymm5, %xmm13
    vaddps %xmm13, %xmm5, %xmm5
    vextractf128 $1, %ymm6, %xmm14
    vaddps %xmm14, %xmm6, %xmm6
    vextractf128 $1, %ymm7, %xmm15
    vaddps %xmm15, %xmm7, %xmm7
    # 4 lanes -> 2 lanes
    vmovhlps %xmm0, %xmm0, %xmm8
    vaddps %xmm8, %xmm0, %xmm0
    vmovhlps %xmm1, %xmm1, %xmm9
    vaddps %xmm9, %xmm1, %xmm1
    vmovhlps %xmm2, %xmm2, %xmm10
    vaddps %xmm10, %xmm2, %xmm2
    vmovhlps %xmm3, %xmm3, %xmm11
    vaddps %xmm11, %xmm3, %xmm3
    vmovhlps %xmm4, %xmm4, %xmm12
    vaddps %xmm12, %xmm4, %xmm4
    vmovhlps %xmm5, %xmm5, %xmm13
    vaddps %xmm13, %xmm5, %xmm5
    vmovhlps %xmm6, %xmm6, %xmm14
    vaddps %xmm14, %xmm6, %xmm6
    vmovhlps %xmm7, %xmm7, %xmm15
    vaddps %xmm15, %xmm7, %xmm7
    # 2 lanes -> scalar in lane 0
    vshufps $0x55, %xmm0, %xmm0, %xmm8
    vaddss %xmm8, %xmm0, %xmm0
    vshufps $0x55, %xmm1, %xmm1, %xmm9
    vaddss %xmm9, %xmm1, %xmm1
    vshufps $0x55, %xmm2, %xmm2, %xmm10
    vaddss %xmm10, %xmm2, %xmm2
    vshufps $0x55, %xmm3, %xmm3, %xmm11
    vaddss %xmm11, %xmm3, %xmm3
    vshufps $0x55, %xmm4, %xmm4, %xmm12
    vaddss %xmm12, %xmm4, %xmm4
    vshufps $0x55, %xmm5, %xmm5, %xmm13
    vaddss %xmm13, %xmm5, %xmm5
    vshufps $0x55, %xmm6, %xmm6, %xmm14
    vaddss %xmm14, %xmm6, %xmm6
    vshufps $0x55, %xmm7, %xmm7, %xmm15
    vaddss %xmm15, %xmm7, %xmm7

    # Pack scalar results into one ymm, then vector s_add with y and store
    vunpcklps %xmm1, %xmm0, %xmm8
    vunpcklps %xmm3, %xmm2, %xmm9
    vunpcklps %xmm5, %xmm4, %xmm10
    vunpcklps %xmm7, %xmm6, %xmm11
    vmovlhps %xmm9, %xmm8, %xmm12
    vmovlhps %xmm11, %xmm10, %xmm13
    vinsertf128 $1, %xmm13, %ymm12, %ymm14

    vaddps (%r13), %ymm14, %ymm14
    vmovaps %ymm14, (%rdi)
    addq $32, %rdi
    addq $32, %r13
    addq $512, %rsi

    cmpq %rax, %rdi
    jl .L_t_th16_Rloop

.L_s_t_th16_Done:
    popq %rbp
    popq %r13
    popq %r12
    vzeroupper
    ret

.L_s_t_th16_Edge:
    xorq %r9, %r9
    .p2align 4
.L_s_t_th16_EdgeColLoop:
    cmpq %r8, %r9
    jae .L_s_t_th16_Done

    vmovss (%r13, %r9, 4), %xmm0
    movq %r9, %r11
    shlq $6, %r11
    xorq %r10, %r10

    .p2align 4
.L_s_t_th16_EdgeRowLoop:
    cmpq %rcx, %r10
    jae .L_s_t_th16_EdgeStore

    movq %r10, %rax
    andq $15, %rax
    movq %r10, %rbp
    shrq $4, %rbp
    imulq %r12, %rbp
    addq %rsi, %rbp
    addq %r11, %rbp
    vmovss (%rbp, %rax, 4), %xmm1
    vmulss (%rdx, %r10, 4), %xmm1, %xmm1
    vaddss %xmm1, %xmm0, %xmm0
    incq %r10
    jmp .L_s_t_th16_EdgeRowLoop

.L_s_t_th16_EdgeStore:
    vmovss %xmm0, (%rdi, %r9, 4)
    incq %r9
    jmp .L_s_t_th16_EdgeColLoop

d_fma_mv_t_th8:
    # dst = y + A^T * x. A is rows x cols, TH=8, f64.
    # rdi=dst, rsi=y, rdx=A, rcx=x, r8=rows, r9=cols
    # Processes 8 output columns per outer iteration.

    pushq %r12
    pushq %r13
    pushq %rbp

    movq %rsi, %r13
    movq %rdx, %rsi
    movq %rcx, %rdx
    movq %r8, %rcx
    movq %r9, %r8

    # Stride between vertical tiles = cols * TH * sizeof(f64).
    movq %r8, %r12
    shlq $6, %r12

    testq %r8, %r8
    je .L_d_t_th8_Done
    testq %rcx, %rcx
    je .L_d_t_th8_Edge
    movq %rcx, %rax
    andq $7, %rax
    jne .L_d_t_th8_Edge
    movq %r8, %rax
    andq $7, %rax
    jne .L_d_t_th8_Edge

    leaq (%rdi, %r8, 8), %rax

    .p2align 4
.L_d_t_th8_Rloop:
    movq %rsi, %r9
    movq %rdx, %r11
    xorq %r10, %r10

    vxorpd %ymm0, %ymm0, %ymm0
    vxorpd %ymm1, %ymm1, %ymm1
    vxorpd %ymm2, %ymm2, %ymm2
    vxorpd %ymm3, %ymm3, %ymm3
    vxorpd %ymm4, %ymm4, %ymm4
    vxorpd %ymm5, %ymm5, %ymm5
    vxorpd %ymm6, %ymm6, %ymm6
    vxorpd %ymm7, %ymm7, %ymm7

    .p2align 4
.L_d_t_th8_Cloop:
    vmovapd   (%r11), %ymm8
    vmovapd 32(%r11), %ymm9

    vfmadd231pd    (%r9), %ymm8, %ymm0
    vfmadd231pd  32(%r9), %ymm9, %ymm0
    vfmadd231pd  64(%r9), %ymm8, %ymm1
    vfmadd231pd  96(%r9), %ymm9, %ymm1
    vfmadd231pd 128(%r9), %ymm8, %ymm2
    vfmadd231pd 160(%r9), %ymm9, %ymm2
    vfmadd231pd 192(%r9), %ymm8, %ymm3
    vfmadd231pd 224(%r9), %ymm9, %ymm3
    vfmadd231pd 256(%r9), %ymm8, %ymm4
    vfmadd231pd 288(%r9), %ymm9, %ymm4
    vfmadd231pd 320(%r9), %ymm8, %ymm5
    vfmadd231pd 352(%r9), %ymm9, %ymm5
    vfmadd231pd 384(%r9), %ymm8, %ymm6
    vfmadd231pd 416(%r9), %ymm9, %ymm6
    vfmadd231pd 448(%r9), %ymm8, %ymm7
    vfmadd231pd 480(%r9), %ymm9, %ymm7

    addq %r12, %r9
    addq $64, %r11
    addq $8, %r10
    cmpq %rcx, %r10
    jl .L_d_t_th8_Cloop

    # Horizontal reductions, then add y and store 8 scalar outputs.
    vextractf128 $1, %ymm0, %xmm8
    vaddpd %xmm8, %xmm0, %xmm0
    vpermilpd $0x1, %xmm0, %xmm8
    vaddsd %xmm8, %xmm0, %xmm0
    vaddsd   (%r13), %xmm0, %xmm0
    vmovsd %xmm0,   (%rdi)

    vextractf128 $1, %ymm1, %xmm8
    vaddpd %xmm8, %xmm1, %xmm1
    vpermilpd $0x1, %xmm1, %xmm8
    vaddsd %xmm8, %xmm1, %xmm1
    vaddsd  8(%r13), %xmm1, %xmm1
    vmovsd %xmm1,  8(%rdi)

    vextractf128 $1, %ymm2, %xmm8
    vaddpd %xmm8, %xmm2, %xmm2
    vpermilpd $0x1, %xmm2, %xmm8
    vaddsd %xmm8, %xmm2, %xmm2
    vaddsd 16(%r13), %xmm2, %xmm2
    vmovsd %xmm2, 16(%rdi)

    vextractf128 $1, %ymm3, %xmm8
    vaddpd %xmm8, %xmm3, %xmm3
    vpermilpd $0x1, %xmm3, %xmm8
    vaddsd %xmm8, %xmm3, %xmm3
    vaddsd 24(%r13), %xmm3, %xmm3
    vmovsd %xmm3, 24(%rdi)

    vextractf128 $1, %ymm4, %xmm8
    vaddpd %xmm8, %xmm4, %xmm4
    vpermilpd $0x1, %xmm4, %xmm8
    vaddsd %xmm8, %xmm4, %xmm4
    vaddsd 32(%r13), %xmm4, %xmm4
    vmovsd %xmm4, 32(%rdi)

    vextractf128 $1, %ymm5, %xmm8
    vaddpd %xmm8, %xmm5, %xmm5
    vpermilpd $0x1, %xmm5, %xmm8
    vaddsd %xmm8, %xmm5, %xmm5
    vaddsd 40(%r13), %xmm5, %xmm5
    vmovsd %xmm5, 40(%rdi)

    vextractf128 $1, %ymm6, %xmm8
    vaddpd %xmm8, %xmm6, %xmm6
    vpermilpd $0x1, %xmm6, %xmm8
    vaddsd %xmm8, %xmm6, %xmm6
    vaddsd 48(%r13), %xmm6, %xmm6
    vmovsd %xmm6, 48(%rdi)

    vextractf128 $1, %ymm7, %xmm8
    vaddpd %xmm8, %xmm7, %xmm7
    vpermilpd $0x1, %xmm7, %xmm8
    vaddsd %xmm8, %xmm7, %xmm7
    vaddsd 56(%r13), %xmm7, %xmm7
    vmovsd %xmm7, 56(%rdi)

    addq $64, %rdi
    addq $64, %r13
    addq $512, %rsi

    cmpq %rax, %rdi
    jl .L_d_t_th8_Rloop

.L_d_t_th8_Done:
    popq %rbp
    popq %r13
    popq %r12
    vzeroupper
    ret

.L_d_t_th8_Edge:
    xorq %r9, %r9
    .p2align 4
.L_d_t_th8_EdgeColLoop:
    cmpq %r8, %r9
    jae .L_d_t_th8_Done

    vmovsd (%r13, %r9, 8), %xmm0
    movq %r9, %r11
    shlq $6, %r11
    xorq %r10, %r10

    .p2align 4
.L_d_t_th8_EdgeRowLoop:
    cmpq %rcx, %r10
    jae .L_d_t_th8_EdgeStore

    movq %r10, %rax
    andq $7, %rax
    movq %r10, %rbp
    shrq $3, %rbp
    imulq %r12, %rbp
    addq %rsi, %rbp
    addq %r11, %rbp
    vmovsd (%rbp, %rax, 8), %xmm1
    vmulsd (%rdx, %r10, 8), %xmm1, %xmm1
    vaddsd %xmm1, %xmm0, %xmm0
    incq %r10
    jmp .L_d_t_th8_EdgeRowLoop

.L_d_t_th8_EdgeStore:
    vmovsd %xmm0, (%rdi, %r9, 8)
    incq %r9
    jmp .L_d_t_th8_EdgeColLoop

d_fma_mv_n_th8_c4:
    # dst = y + A * x. A is rows x cols, TH=8, f64.
    # Assumption: cols is a multiple of 4.
    # rdi=dst, rsi=y, rdx=A, rcx=x, r8=rows, r9=cols

    pushq %rbp
    pushq %r12
    pushq %r13

    movq %rsi, %r10
    movq %rdx, %rsi
    movq %rcx, %rdx
    movq %r8, %r12
    movq %r9, %r8

    # Stride between row tiles = cols * TH * sizeof(f64).
    movq %r8, %r11
    shlq $6, %r11

    testq %r12, %r12
    je .L_d_n_th8_c4_Done
    testq %r8, %r8
    je .L_d_n_th8_c4_Edge
    movq %r12, %rax
    andq $7, %rax
    jne .L_d_n_th8_c4_Edge
    movq %r8, %rax
    andq $3, %rax
    jne .L_d_n_th8_c4_Edge

    .p2align 4
.L_d_n_th8_c4_Rloop32_check:
    cmpq $32, %r12
    jb .L_d_n_th8_c4_Rloop16_check

    movq %rsi, %r9
    leaq (%rsi, %r11), %rcx
    leaq (%rcx, %r11), %r13
    leaq (%r13, %r11), %rax

    vmovapd     (%r10), %ymm0
    vmovapd   32(%r10), %ymm1
    vmovapd   64(%r10), %ymm2
    vmovapd   96(%r10), %ymm3
    vmovapd  128(%r10), %ymm4
    vmovapd  160(%r10), %ymm5
    vmovapd  192(%r10), %ymm6
    vmovapd  224(%r10), %ymm7

    xorq %rbp, %rbp

    .p2align 4
.L_d_n_th8_c4_Cloop32:
    vbroadcastsd   (%rdx, %rbp, 8), %ymm15

    vfmadd231pd   (%r9), %ymm15, %ymm0
    vfmadd231pd 32(%r9), %ymm15, %ymm1
    vfmadd231pd   (%rcx), %ymm15, %ymm2
    vfmadd231pd 32(%rcx), %ymm15, %ymm3
    vfmadd231pd   (%r13), %ymm15, %ymm4
    vfmadd231pd 32(%r13), %ymm15, %ymm5
    vfmadd231pd   (%rax), %ymm15, %ymm6
    vfmadd231pd 32(%rax), %ymm15, %ymm7

    vbroadcastsd  8(%rdx, %rbp, 8), %ymm15

    vfmadd231pd  64(%r9), %ymm15, %ymm0
    vfmadd231pd  96(%r9), %ymm15, %ymm1
    vfmadd231pd  64(%rcx), %ymm15, %ymm2
    vfmadd231pd  96(%rcx), %ymm15, %ymm3
    vfmadd231pd  64(%r13), %ymm15, %ymm4
    vfmadd231pd  96(%r13), %ymm15, %ymm5
    vfmadd231pd  64(%rax), %ymm15, %ymm6
    vfmadd231pd  96(%rax), %ymm15, %ymm7

    vbroadcastsd 16(%rdx, %rbp, 8), %ymm15

    vfmadd231pd 128(%r9), %ymm15, %ymm0
    vfmadd231pd 160(%r9), %ymm15, %ymm1
    vfmadd231pd 128(%rcx), %ymm15, %ymm2
    vfmadd231pd 160(%rcx), %ymm15, %ymm3
    vfmadd231pd 128(%r13), %ymm15, %ymm4
    vfmadd231pd 160(%r13), %ymm15, %ymm5
    vfmadd231pd 128(%rax), %ymm15, %ymm6
    vfmadd231pd 160(%rax), %ymm15, %ymm7

    vbroadcastsd 24(%rdx, %rbp, 8), %ymm15

    vfmadd231pd 192(%r9), %ymm15, %ymm0
    vfmadd231pd 224(%r9), %ymm15, %ymm1
    vfmadd231pd 192(%rcx), %ymm15, %ymm2
    vfmadd231pd 224(%rcx), %ymm15, %ymm3
    vfmadd231pd 192(%r13), %ymm15, %ymm4
    vfmadd231pd 224(%r13), %ymm15, %ymm5
    vfmadd231pd 192(%rax), %ymm15, %ymm6
    vfmadd231pd 224(%rax), %ymm15, %ymm7

    addq $256, %r9
    addq $256, %rcx
    addq $256, %r13
    addq $256, %rax
    addq $4, %rbp
    cmpq %r8, %rbp
    jl .L_d_n_th8_c4_Cloop32

    vmovapd %ymm0,    (%rdi)
    vmovapd %ymm1,  32(%rdi)
    vmovapd %ymm2,  64(%rdi)
    vmovapd %ymm3,  96(%rdi)
    vmovapd %ymm4, 128(%rdi)
    vmovapd %ymm5, 160(%rdi)
    vmovapd %ymm6, 192(%rdi)
    vmovapd %ymm7, 224(%rdi)

    addq $256, %rdi
    addq $256, %r10
    addq %r11, %rsi
    addq %r11, %rsi
    addq %r11, %rsi
    addq %r11, %rsi
    subq $32, %r12

    jmp .L_d_n_th8_c4_Rloop32_check

    .p2align 4
.L_d_n_th8_c4_Rloop16_check:
    cmpq $16, %r12
    jb .L_d_n_th8_c4_Tail8

    .p2align 4
.L_d_n_th8_c4_Rloop16:
    movq %rsi, %r9
    leaq (%rsi, %r11), %rcx

    vxorpd %ymm0, %ymm0, %ymm0
    vxorpd %ymm1, %ymm1, %ymm1
    vxorpd %ymm4, %ymm4, %ymm4
    vxorpd %ymm5, %ymm5, %ymm5
    vmovapd    (%r10), %ymm2
    vmovapd  32(%r10), %ymm3
    vmovapd  64(%r10), %ymm6
    vmovapd  96(%r10), %ymm7

    xorq %rbp, %rbp

    .p2align 4
.L_d_n_th8_c4_Cloop16:
    vbroadcastsd   (%rdx, %rbp, 8), %ymm15
    vfmadd231pd   (%r9), %ymm15, %ymm0
    vfmadd231pd 32(%r9), %ymm15, %ymm1
    addq $64, %r9
    vfmadd231pd   (%rcx), %ymm15, %ymm4
    vfmadd231pd 32(%rcx), %ymm15, %ymm5
    addq $64, %rcx

    vbroadcastsd 8(%rdx, %rbp, 8), %ymm15
    vfmadd231pd   (%r9), %ymm15, %ymm2
    vfmadd231pd 32(%r9), %ymm15, %ymm3
    addq $64, %r9
    vfmadd231pd   (%rcx), %ymm15, %ymm6
    vfmadd231pd 32(%rcx), %ymm15, %ymm7
    addq $64, %rcx

    addq $2, %rbp
    cmpq %r8, %rbp
    jl .L_d_n_th8_c4_Cloop16

    vaddpd %ymm0, %ymm2, %ymm2
    vaddpd %ymm1, %ymm3, %ymm3
    vaddpd %ymm4, %ymm6, %ymm6
    vaddpd %ymm5, %ymm7, %ymm7

    vmovapd %ymm2,    (%rdi)
    vmovapd %ymm3,  32(%rdi)
    vmovapd %ymm6,  64(%rdi)
    vmovapd %ymm7,  96(%rdi)

    addq $128, %rdi
    addq $128, %r10
    addq %r11, %rsi
    addq %r11, %rsi
    subq $16, %r12

    jmp .L_d_n_th8_c4_Rloop16_check

.L_d_n_th8_c4_Tail8:
    testq %r12, %r12
    je .L_d_n_th8_c4_Done

    movq %rsi, %r9

    vxorpd %ymm0, %ymm0, %ymm0
    vxorpd %ymm1, %ymm1, %ymm1
    vxorpd %ymm2, %ymm2, %ymm2
    vmovapd   (%r10), %ymm3
    vxorpd %ymm4, %ymm4, %ymm4
    vxorpd %ymm5, %ymm5, %ymm5
    vxorpd %ymm6, %ymm6, %ymm6
    vmovapd 32(%r10), %ymm7

    xorq %rbp, %rbp

    .p2align 4
.L_d_n_th8_c4_Cloop8:
    vbroadcastsd   (%rdx, %rbp, 8), %ymm15
    vfmadd231pd   (%r9), %ymm15, %ymm0
    vfmadd231pd 32(%r9), %ymm15, %ymm4
    addq $64, %r9

    vbroadcastsd  8(%rdx, %rbp, 8), %ymm15
    vfmadd231pd   (%r9), %ymm15, %ymm1
    vfmadd231pd 32(%r9), %ymm15, %ymm5
    addq $64, %r9

    vbroadcastsd 16(%rdx, %rbp, 8), %ymm15
    vfmadd231pd   (%r9), %ymm15, %ymm2
    vfmadd231pd 32(%r9), %ymm15, %ymm6
    addq $64, %r9

    vbroadcastsd 24(%rdx, %rbp, 8), %ymm15
    vfmadd231pd   (%r9), %ymm15, %ymm3
    vfmadd231pd 32(%r9), %ymm15, %ymm7
    addq $64, %r9

    addq $4, %rbp
    cmpq %r8, %rbp
    jl .L_d_n_th8_c4_Cloop8

    vaddpd %ymm1, %ymm0, %ymm0
    vaddpd %ymm3, %ymm2, %ymm2
    vaddpd %ymm2, %ymm0, %ymm0
    vaddpd %ymm5, %ymm4, %ymm4
    vaddpd %ymm7, %ymm6, %ymm6
    vaddpd %ymm6, %ymm4, %ymm4

    vmovapd %ymm0,   (%rdi)
    vmovapd %ymm4, 32(%rdi)
    jmp .L_d_n_th8_c4_Done

.L_d_n_th8_c4_Edge:
    xorq %r9, %r9
    .p2align 4
.L_d_n_th8_c4_EdgeRowLoop:
    cmpq %r12, %r9
    jae .L_d_n_th8_c4_Done

    vmovsd (%r10, %r9, 8), %xmm0
    movq %r9, %rax
    andq $7, %rax
    movq %r9, %rbp
    shrq $3, %rbp
    imulq %r11, %rbp
    addq %rsi, %rbp
    leaq (%rbp, %rax, 8), %rbp
    xorq %rax, %rax

    .p2align 4
.L_d_n_th8_c4_EdgeColLoop:
    cmpq %r8, %rax
    jae .L_d_n_th8_c4_EdgeStore
    vmovsd (%rbp), %xmm1
    vmulsd (%rdx, %rax, 8), %xmm1, %xmm1
    vaddsd %xmm1, %xmm0, %xmm0
    addq $64, %rbp
    incq %rax
    jmp .L_d_n_th8_c4_EdgeColLoop

.L_d_n_th8_c4_EdgeStore:
    vmovsd %xmm0, (%rdi, %r9, 8)
    incq %r9
    jmp .L_d_n_th8_c4_EdgeRowLoop

.L_d_n_th8_c4_Done:

    popq %r13
    popq %r12
    popq %rbp
    vzeroupper
    ret

    .section .note.GNU-stack,"",@progbits
