.section .rodata
    .align 32
.L_avx2_f32_mask8:
    .long 0, 0, 0, 0, 0, 0, 0, 0
    .long -1, 0, 0, 0, 0, 0, 0, 0
    .long -1, -1, 0, 0, 0, 0, 0, 0
    .long -1, -1, -1, 0, 0, 0, 0, 0
    .long -1, -1, -1, -1, 0, 0, 0, 0
    .long -1, -1, -1, -1, -1, 0, 0, 0
    .long -1, -1, -1, -1, -1, -1, 0, 0
    .long -1, -1, -1, -1, -1, -1, -1, 0
    .long -1, -1, -1, -1, -1, -1, -1, -1
    .align 32
.L_avx2_f64_mask4:
    .quad 0, 0, 0, 0
    .quad -1, 0, 0, 0
    .quad -1, -1, 0, 0
    .quad -1, -1, -1, 0
    .quad -1, -1, -1, -1
.section .text
    .global s_fma_mv_n_th16_c4
    .global s_fma_mv_t_th16
    .global d_fma_mv_n_th8_c4
    .global d_fms_mv_n_th8_c4
    .global d_fma_mv_t_th8

s_fma_mv_n_th16_c4:
    # dst = y + A * x. A is rows x cols, TH=16.
    # Keeps 4 accumulators per output component (column classes mod 4).
    # rdi=dst, rsi=y, rdx=A, rcx=x, r8=rows, r9=cols

    pushq %rbp
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15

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
    movq %rcx, %r13
    andq $15, %r13
    movq %rcx, %r14
    subq %r13, %r14
    movq %r8, %r15
    andq $-4, %r15

    leaq (%rdi, %r14, 4), %r12
    testq %r14, %r14
    je .L_s_n_th16_c4_TailRows

    .p2align 4
.L_s_n_th16_c4_Rloop:
    movq %rsi, %r9
    vmovups   (%r10), %ymm3
    vmovups 32(%r10), %ymm7
    vxorps %ymm0, %ymm0, %ymm0
    vxorps %ymm1, %ymm1, %ymm1
    vxorps %ymm2, %ymm2, %ymm2
    vxorps %ymm4, %ymm4, %ymm4
    vxorps %ymm5, %ymm5, %ymm5
    vxorps %ymm6, %ymm6, %ymm6
    xorq %rbp, %rbp

    testq %r15, %r15
    je .L_s_n_th16_c4_ColTail

    .p2align 4
.L_s_n_th16_c4_ColLoop:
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
    cmpq %r15, %rbp
    jl .L_s_n_th16_c4_ColLoop

.L_s_n_th16_c4_ColTail:
    cmpq %r8, %rbp
    jae .L_s_n_th16_c4_Reduce

    .p2align 4
.L_s_n_th16_c4_ColTailLoop:
    vbroadcastss (%rdx, %rbp, 4), %ymm15
    vfmadd231ps   (%r9), %ymm15, %ymm3
    vfmadd231ps 32(%r9), %ymm15, %ymm7
    addq $64, %r9
    incq %rbp
    cmpq %r8, %rbp
    jl .L_s_n_th16_c4_ColTailLoop

.L_s_n_th16_c4_Reduce:
    # Reduce 4 accumulators per vector
    vaddps %ymm1, %ymm0, %ymm0
    vaddps %ymm3, %ymm2, %ymm2
    vaddps %ymm2, %ymm0, %ymm0
    vaddps %ymm5, %ymm4, %ymm4
    vaddps %ymm7, %ymm6, %ymm6
    vaddps %ymm6, %ymm4, %ymm4

    # Store rows 0..15
    vmovups %ymm0,    (%rdi)
    vmovups %ymm4,  32(%rdi)

    addq $64, %rdi
    addq $64, %r10
    addq %r11, %rsi

    cmpq %r12, %rdi
    jl .L_s_n_th16_c4_Rloop

.L_s_n_th16_c4_TailRows:
    testq %r13, %r13
    je .L_s_n_th16_c4_Done

    leaq .L_avx2_f32_mask8(%rip), %r12
    movq %r13, %rax
    xorq %r14, %r14
    cmpq $8, %rax
    jbe .L_s_n_th16_c4_TailMasksReady
    leaq -8(%rax), %r14
    movq $8, %rax
.L_s_n_th16_c4_TailMasksReady:
    shlq $5, %rax
    vmovdqa (%r12, %rax), %ymm14
    movq %r14, %rax
    shlq $5, %rax
    vmovdqa (%r12, %rax), %ymm13

    movq %rsi, %r9
    vmaskmovps   (%r10), %ymm14, %ymm3
    vmaskmovps 32(%r10), %ymm13, %ymm7
    vxorps %ymm0, %ymm0, %ymm0
    vxorps %ymm1, %ymm1, %ymm1
    vxorps %ymm2, %ymm2, %ymm2
    vxorps %ymm4, %ymm4, %ymm4
    vxorps %ymm5, %ymm5, %ymm5
    vxorps %ymm6, %ymm6, %ymm6
    xorq %rbp, %rbp

    testq %r15, %r15
    je .L_s_n_th16_c4_TailColTail

    .p2align 4
.L_s_n_th16_c4_TailColLoop:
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
    cmpq %r15, %rbp
    jl .L_s_n_th16_c4_TailColLoop

.L_s_n_th16_c4_TailColTail:
    cmpq %r8, %rbp
    jae .L_s_n_th16_c4_TailReduce

    .p2align 4
.L_s_n_th16_c4_TailColTailLoop:
    vbroadcastss (%rdx, %rbp, 4), %ymm15
    vfmadd231ps   (%r9), %ymm15, %ymm3
    vfmadd231ps 32(%r9), %ymm15, %ymm7
    addq $64, %r9
    incq %rbp
    cmpq %r8, %rbp
    jl .L_s_n_th16_c4_TailColTailLoop

.L_s_n_th16_c4_TailReduce:
    vaddps %ymm1, %ymm0, %ymm0
    vaddps %ymm3, %ymm2, %ymm2
    vaddps %ymm2, %ymm0, %ymm0
    vaddps %ymm5, %ymm4, %ymm4
    vaddps %ymm7, %ymm6, %ymm6
    vaddps %ymm6, %ymm4, %ymm4

    vmaskmovps %ymm0, %ymm14,   (%rdi)
    vmaskmovps %ymm4, %ymm13, 32(%rdi)

.L_s_n_th16_c4_Done:
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbp
    vzeroupper
    ret

s_fma_mv_t_th16:
    # dst = y + A^T * x.  A is rows x cols, TH=16.
    # rdi=dst, rsi=y, rdx=A, rcx=x, r8=rows, r9=cols
    # Processes 8 output y elements per outer iteration.
    # Inner loop processes 16 rows (1 tile) per iteration.
    # Stride = cols * 64

    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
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
    movq %rcx, %r15
    andq $15, %r15
    movq %rcx, %r14
    subq %r15, %r14
    movq %r8, %rbp
    andq $7, %rbp
    movq %r8, %rbx
    subq %rbp, %rbx

    # Y end pointer
    leaq (%rdi, %rbx, 4), %rax
    testq %rbx, %rbx
    je .L_s_t_th16_ColTail

    .p2align 4
.L_s_t_th16_Rloop:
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

    testq %r14, %r14
    je .L_s_t_th16_RowTail

    .p2align 4
.L_s_t_th16_Cloop:
    vmovups   (%r11), %ymm8
    vmovups 32(%r11), %ymm9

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
    cmpq %r14, %r10
    jl .L_s_t_th16_Cloop

.L_s_t_th16_RowTail:
    testq %r15, %r15
    je .L_s_t_th16_Reduce

    leaq .L_avx2_f32_mask8(%rip), %r8
    movq %r15, %r10
    xorq %rcx, %rcx
    cmpq $8, %r10
    jbe .L_s_t_th16_RowTailMasksReady
    leaq -8(%r10), %rcx
    movq $8, %r10
.L_s_t_th16_RowTailMasksReady:
    shlq $5, %r10
    vmovdqa (%r8, %r10), %ymm14
    movq %rcx, %r10
    shlq $5, %r10
    vmovdqa (%r8, %r10), %ymm15
    vmaskmovps   (%r11), %ymm14, %ymm8
    vmaskmovps 32(%r11), %ymm15, %ymm9

    vfmadd231ps    (%r9), %ymm8, %ymm0
    vfmadd231ps  64(%r9), %ymm8, %ymm1
    vfmadd231ps 128(%r9), %ymm8, %ymm2
    vfmadd231ps 192(%r9), %ymm8, %ymm3
    vfmadd231ps 256(%r9), %ymm8, %ymm4
    vfmadd231ps 320(%r9), %ymm8, %ymm5
    vfmadd231ps 384(%r9), %ymm8, %ymm6
    vfmadd231ps 448(%r9), %ymm8, %ymm7

    vfmadd231ps  32(%r9), %ymm9, %ymm0
    vfmadd231ps  96(%r9), %ymm9, %ymm1
    vfmadd231ps 160(%r9), %ymm9, %ymm2
    vfmadd231ps 224(%r9), %ymm9, %ymm3
    vfmadd231ps 288(%r9), %ymm9, %ymm4
    vfmadd231ps 352(%r9), %ymm9, %ymm5
    vfmadd231ps 416(%r9), %ymm9, %ymm6
    vfmadd231ps 480(%r9), %ymm9, %ymm7

.L_s_t_th16_Reduce:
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
    vmovups %ymm14, (%rdi)
    addq $32, %rdi
    addq $32, %r13
    addq $512, %rsi

    cmpq %rax, %rdi
    jl .L_s_t_th16_Rloop

.L_s_t_th16_ColTail:
    testq %rbp, %rbp
    je .L_s_t_th16_Done
    cmpq $4, %rbp
    jb .L_s_t_th16_ColTailLoop

    movq %rsi, %r9
    movq %rdx, %r11
    xorq %r10, %r10
    vxorps %ymm0, %ymm0, %ymm0
    vxorps %ymm1, %ymm1, %ymm1
    vxorps %ymm2, %ymm2, %ymm2
    vxorps %ymm3, %ymm3, %ymm3

    testq %r14, %r14
    je .L_s_t_th16_ColTail4RowTail

    .p2align 4
.L_s_t_th16_ColTail4Cloop:
    vmovups   (%r11), %ymm8
    vmovups 32(%r11), %ymm9
    vfmadd231ps    (%r9), %ymm8, %ymm0
    vfmadd231ps  32(%r9), %ymm9, %ymm0
    vfmadd231ps  64(%r9), %ymm8, %ymm1
    vfmadd231ps  96(%r9), %ymm9, %ymm1
    vfmadd231ps 128(%r9), %ymm8, %ymm2
    vfmadd231ps 160(%r9), %ymm9, %ymm2
    vfmadd231ps 192(%r9), %ymm8, %ymm3
    vfmadd231ps 224(%r9), %ymm9, %ymm3

    addq %r12, %r9
    addq $64, %r11
    addq $16, %r10
    cmpq %r14, %r10
    jl .L_s_t_th16_ColTail4Cloop

.L_s_t_th16_ColTail4RowTail:
    testq %r15, %r15
    je .L_s_t_th16_ColTail4Reduce

    leaq .L_avx2_f32_mask8(%rip), %r8
    movq %r15, %r10
    xorq %rcx, %rcx
    cmpq $8, %r10
    jbe .L_s_t_th16_ColTail4MasksReady
    leaq -8(%r10), %rcx
    movq $8, %r10
.L_s_t_th16_ColTail4MasksReady:
    shlq $5, %r10
    vmovdqa (%r8, %r10), %ymm14
    movq %rcx, %r10
    shlq $5, %r10
    vmovdqa (%r8, %r10), %ymm15
    vmaskmovps   (%r11), %ymm14, %ymm8
    vmaskmovps 32(%r11), %ymm15, %ymm9

    vfmadd231ps    (%r9), %ymm8, %ymm0
    vfmadd231ps  32(%r9), %ymm9, %ymm0
    vfmadd231ps  64(%r9), %ymm8, %ymm1
    vfmadd231ps  96(%r9), %ymm9, %ymm1
    vfmadd231ps 128(%r9), %ymm8, %ymm2
    vfmadd231ps 160(%r9), %ymm9, %ymm2
    vfmadd231ps 192(%r9), %ymm8, %ymm3
    vfmadd231ps 224(%r9), %ymm9, %ymm3

.L_s_t_th16_ColTail4Reduce:
    vextractf128 $1, %ymm0, %xmm8
    vaddps %xmm8, %xmm0, %xmm0
    vmovhlps %xmm0, %xmm0, %xmm8
    vaddps %xmm8, %xmm0, %xmm0
    vshufps $0x55, %xmm0, %xmm0, %xmm8
    vaddss %xmm8, %xmm0, %xmm0
    vaddss   (%r13), %xmm0, %xmm0
    vmovss %xmm0,   (%rdi)

    vextractf128 $1, %ymm1, %xmm8
    vaddps %xmm8, %xmm1, %xmm1
    vmovhlps %xmm1, %xmm1, %xmm8
    vaddps %xmm8, %xmm1, %xmm1
    vshufps $0x55, %xmm1, %xmm1, %xmm8
    vaddss %xmm8, %xmm1, %xmm1
    vaddss  4(%r13), %xmm1, %xmm1
    vmovss %xmm1,  4(%rdi)

    vextractf128 $1, %ymm2, %xmm8
    vaddps %xmm8, %xmm2, %xmm2
    vmovhlps %xmm2, %xmm2, %xmm8
    vaddps %xmm8, %xmm2, %xmm2
    vshufps $0x55, %xmm2, %xmm2, %xmm8
    vaddss %xmm8, %xmm2, %xmm2
    vaddss  8(%r13), %xmm2, %xmm2
    vmovss %xmm2,  8(%rdi)

    vextractf128 $1, %ymm3, %xmm8
    vaddps %xmm8, %xmm3, %xmm3
    vmovhlps %xmm3, %xmm3, %xmm8
    vaddps %xmm8, %xmm3, %xmm3
    vshufps $0x55, %xmm3, %xmm3, %xmm8
    vaddss %xmm8, %xmm3, %xmm3
    vaddss 12(%r13), %xmm3, %xmm3
    vmovss %xmm3, 12(%rdi)

    addq $16, %rdi
    addq $16, %r13
    addq $256, %rsi
    subq $4, %rbp
    je .L_s_t_th16_Done

    .p2align 4
.L_s_t_th16_ColTailLoop:
    movq %rsi, %r9
    movq %rdx, %r11
    xorq %r10, %r10
    vxorps %ymm0, %ymm0, %ymm0

    testq %r14, %r14
    je .L_s_t_th16_ColTailRowTail

    .p2align 4
.L_s_t_th16_ColTailCloop:
    vmovups   (%r11), %ymm8
    vmovups 32(%r11), %ymm9
    vfmadd231ps   (%r9), %ymm8, %ymm0
    vfmadd231ps 32(%r9), %ymm9, %ymm0

    addq %r12, %r9
    addq $64, %r11
    addq $16, %r10
    cmpq %r14, %r10
    jl .L_s_t_th16_ColTailCloop

.L_s_t_th16_ColTailRowTail:
    testq %r15, %r15
    je .L_s_t_th16_ColTailReduce

    leaq .L_avx2_f32_mask8(%rip), %r8
    movq %r15, %r10
    xorq %rcx, %rcx
    cmpq $8, %r10
    jbe .L_s_t_th16_ColTailMasksReady
    leaq -8(%r10), %rcx
    movq $8, %r10
.L_s_t_th16_ColTailMasksReady:
    shlq $5, %r10
    vmovdqa (%r8, %r10), %ymm14
    movq %rcx, %r10
    shlq $5, %r10
    vmovdqa (%r8, %r10), %ymm15
    vmaskmovps   (%r11), %ymm14, %ymm8
    vmaskmovps 32(%r11), %ymm15, %ymm9

    vfmadd231ps   (%r9), %ymm8, %ymm0
    vfmadd231ps 32(%r9), %ymm9, %ymm0

.L_s_t_th16_ColTailReduce:
    vextractf128 $1, %ymm0, %xmm8
    vaddps %xmm8, %xmm0, %xmm0
    vmovhlps %xmm0, %xmm0, %xmm8
    vaddps %xmm8, %xmm0, %xmm0
    vshufps $0x55, %xmm0, %xmm0, %xmm8
    vaddss %xmm8, %xmm0, %xmm0
    vaddss (%r13), %xmm0, %xmm0
    vmovss %xmm0, (%rdi)

    addq $4, %rdi
    addq $4, %r13
    addq $64, %rsi
    decq %rbp
    jne .L_s_t_th16_ColTailLoop

.L_s_t_th16_Done:
    popq %rbp
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbx
    vzeroupper
    ret

d_fma_mv_t_th8:
    # dst = y + A^T * x. A is rows x cols, TH=8, f64.
    # rdi=dst, rsi=y, rdx=A, rcx=x, r8=rows, r9=cols
    # Processes 8 output columns per outer iteration.

    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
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
    movq %rcx, %r15
    andq $7, %r15
    movq %rcx, %r14
    subq %r15, %r14
    movq %r8, %rbp
    andq $7, %rbp
    movq %r8, %rbx
    subq %rbp, %rbx

    leaq (%rdi, %rbx, 8), %rax
    testq %rbx, %rbx
    je .L_d_t_th8_ColTail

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

    testq %r14, %r14
    je .L_d_t_th8_RowTail

    .p2align 4
.L_d_t_th8_Cloop:
    vmovupd   (%r11), %ymm8
    vmovupd 32(%r11), %ymm9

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
    cmpq %r14, %r10
    jl .L_d_t_th8_Cloop

.L_d_t_th8_RowTail:
    testq %r15, %r15
    je .L_d_t_th8_Reduce

    leaq .L_avx2_f64_mask4(%rip), %r8
    movq %r15, %r10
    xorq %rcx, %rcx
    cmpq $4, %r10
    jbe .L_d_t_th8_RowTailMasksReady
    leaq -4(%r10), %rcx
    movq $4, %r10
.L_d_t_th8_RowTailMasksReady:
    shlq $5, %r10
    vmovdqa (%r8, %r10), %ymm14
    movq %rcx, %r10
    shlq $5, %r10
    vmovdqa (%r8, %r10), %ymm15
    vmaskmovpd   (%r11), %ymm14, %ymm8
    vmaskmovpd 32(%r11), %ymm15, %ymm9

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

.L_d_t_th8_Reduce:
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

.L_d_t_th8_ColTail:
    testq %rbp, %rbp
    je .L_d_t_th8_Done
    cmpq $4, %rbp
    jb .L_d_t_th8_ColTailLoop

    movq %rsi, %r9
    movq %rdx, %r11
    xorq %r10, %r10
    vxorpd %ymm0, %ymm0, %ymm0
    vxorpd %ymm1, %ymm1, %ymm1
    vxorpd %ymm2, %ymm2, %ymm2
    vxorpd %ymm3, %ymm3, %ymm3

    testq %r14, %r14
    je .L_d_t_th8_ColTail4RowTail

    .p2align 4
.L_d_t_th8_ColTail4Cloop:
    vmovupd   (%r11), %ymm8
    vmovupd 32(%r11), %ymm9
    vfmadd231pd    (%r9), %ymm8, %ymm0
    vfmadd231pd  32(%r9), %ymm9, %ymm0
    vfmadd231pd  64(%r9), %ymm8, %ymm1
    vfmadd231pd  96(%r9), %ymm9, %ymm1
    vfmadd231pd 128(%r9), %ymm8, %ymm2
    vfmadd231pd 160(%r9), %ymm9, %ymm2
    vfmadd231pd 192(%r9), %ymm8, %ymm3
    vfmadd231pd 224(%r9), %ymm9, %ymm3

    addq %r12, %r9
    addq $64, %r11
    addq $8, %r10
    cmpq %r14, %r10
    jl .L_d_t_th8_ColTail4Cloop

.L_d_t_th8_ColTail4RowTail:
    testq %r15, %r15
    je .L_d_t_th8_ColTail4Reduce

    leaq .L_avx2_f64_mask4(%rip), %r8
    movq %r15, %r10
    xorq %rcx, %rcx
    cmpq $4, %r10
    jbe .L_d_t_th8_ColTail4MasksReady
    leaq -4(%r10), %rcx
    movq $4, %r10
.L_d_t_th8_ColTail4MasksReady:
    shlq $5, %r10
    vmovdqa (%r8, %r10), %ymm14
    movq %rcx, %r10
    shlq $5, %r10
    vmovdqa (%r8, %r10), %ymm15
    vmaskmovpd   (%r11), %ymm14, %ymm8
    vmaskmovpd 32(%r11), %ymm15, %ymm9

    vfmadd231pd    (%r9), %ymm8, %ymm0
    vfmadd231pd  32(%r9), %ymm9, %ymm0
    vfmadd231pd  64(%r9), %ymm8, %ymm1
    vfmadd231pd  96(%r9), %ymm9, %ymm1
    vfmadd231pd 128(%r9), %ymm8, %ymm2
    vfmadd231pd 160(%r9), %ymm9, %ymm2
    vfmadd231pd 192(%r9), %ymm8, %ymm3
    vfmadd231pd 224(%r9), %ymm9, %ymm3

.L_d_t_th8_ColTail4Reduce:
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

    addq $32, %rdi
    addq $32, %r13
    addq $256, %rsi
    subq $4, %rbp
    je .L_d_t_th8_Done

    .p2align 4
.L_d_t_th8_ColTailLoop:
    movq %rsi, %r9
    movq %rdx, %r11
    xorq %r10, %r10
    vxorpd %ymm0, %ymm0, %ymm0

    testq %r14, %r14
    je .L_d_t_th8_ColTailRowTail

    .p2align 4
.L_d_t_th8_ColTailCloop:
    vmovupd   (%r11), %ymm8
    vmovupd 32(%r11), %ymm9
    vfmadd231pd   (%r9), %ymm8, %ymm0
    vfmadd231pd 32(%r9), %ymm9, %ymm0

    addq %r12, %r9
    addq $64, %r11
    addq $8, %r10
    cmpq %r14, %r10
    jl .L_d_t_th8_ColTailCloop

.L_d_t_th8_ColTailRowTail:
    testq %r15, %r15
    je .L_d_t_th8_ColTailReduce

    leaq .L_avx2_f64_mask4(%rip), %r8
    movq %r15, %r10
    xorq %rcx, %rcx
    cmpq $4, %r10
    jbe .L_d_t_th8_ColTailMasksReady
    leaq -4(%r10), %rcx
    movq $4, %r10
.L_d_t_th8_ColTailMasksReady:
    shlq $5, %r10
    vmovdqa (%r8, %r10), %ymm14
    movq %rcx, %r10
    shlq $5, %r10
    vmovdqa (%r8, %r10), %ymm15
    vmaskmovpd   (%r11), %ymm14, %ymm8
    vmaskmovpd 32(%r11), %ymm15, %ymm9
    vfmadd231pd   (%r9), %ymm8, %ymm0
    vfmadd231pd 32(%r9), %ymm9, %ymm0

.L_d_t_th8_ColTailReduce:
    vextractf128 $1, %ymm0, %xmm8
    vaddpd %xmm8, %xmm0, %xmm0
    vpermilpd $0x1, %xmm0, %xmm8
    vaddsd %xmm8, %xmm0, %xmm0
    vaddsd (%r13), %xmm0, %xmm0
    vmovsd %xmm0, (%rdi)

    addq $8, %rdi
    addq $8, %r13
    addq $64, %rsi
    decq %rbp
    jne .L_d_t_th8_ColTailLoop

.L_d_t_th8_Done:
    popq %rbp
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbx
    vzeroupper
    ret

d_fma_mv_n_th8_c4:
    # dst = y + A * x. A is rows x cols, TH=8, f64.
    # rdi=dst, rsi=y, rdx=A, rcx=x, r8=rows, r9=cols

    pushq %rbp
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15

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

    vmovupd     (%r10), %ymm0
    vmovupd   32(%r10), %ymm1
    vmovupd   64(%r10), %ymm2
    vmovupd   96(%r10), %ymm3
    vmovupd  128(%r10), %ymm4
    vmovupd  160(%r10), %ymm5
    vmovupd  192(%r10), %ymm6
    vmovupd  224(%r10), %ymm7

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

    vmovupd %ymm0,    (%rdi)
    vmovupd %ymm1,  32(%rdi)
    vmovupd %ymm2,  64(%rdi)
    vmovupd %ymm3,  96(%rdi)
    vmovupd %ymm4, 128(%rdi)
    vmovupd %ymm5, 160(%rdi)
    vmovupd %ymm6, 192(%rdi)
    vmovupd %ymm7, 224(%rdi)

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
    vmovupd    (%r10), %ymm2
    vmovupd  32(%r10), %ymm3
    vmovupd  64(%r10), %ymm6
    vmovupd  96(%r10), %ymm7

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

    vmovupd %ymm2,    (%rdi)
    vmovupd %ymm3,  32(%rdi)
    vmovupd %ymm6,  64(%rdi)
    vmovupd %ymm7,  96(%rdi)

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
    vmovupd   (%r10), %ymm3
    vxorpd %ymm4, %ymm4, %ymm4
    vxorpd %ymm5, %ymm5, %ymm5
    vxorpd %ymm6, %ymm6, %ymm6
    vmovupd 32(%r10), %ymm7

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

    vmovupd %ymm0,   (%rdi)
    vmovupd %ymm4, 32(%rdi)
    jmp .L_d_n_th8_c4_Done

.L_d_n_th8_c4_Edge:
    movq %r12, %rbx
    andq $7, %rbx
    movq %r12, %r14
    subq %rbx, %r14
    movq %r8, %r15
    andq $-4, %r15

    testq %r14, %r14
    je .L_d_n_th8_c4_EdgeTailRows

    .p2align 4
.L_d_n_th8_c4_EdgeRloop:
    movq %rsi, %r9

    vxorpd %ymm0, %ymm0, %ymm0
    vxorpd %ymm1, %ymm1, %ymm1
    vxorpd %ymm2, %ymm2, %ymm2
    vmovupd   (%r10), %ymm3
    vxorpd %ymm4, %ymm4, %ymm4
    vxorpd %ymm5, %ymm5, %ymm5
    vxorpd %ymm6, %ymm6, %ymm6
    vmovupd 32(%r10), %ymm7
    xorq %rbp, %rbp

    testq %r15, %r15
    je .L_d_n_th8_c4_EdgeColTail

    .p2align 4
.L_d_n_th8_c4_EdgeCloop:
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
    cmpq %r15, %rbp
    jl .L_d_n_th8_c4_EdgeCloop

.L_d_n_th8_c4_EdgeColTail:
    cmpq %r8, %rbp
    jae .L_d_n_th8_c4_EdgeReduce

    .p2align 4
.L_d_n_th8_c4_EdgeColTailLoop:
    vbroadcastsd (%rdx, %rbp, 8), %ymm15
    vfmadd231pd   (%r9), %ymm15, %ymm3
    vfmadd231pd 32(%r9), %ymm15, %ymm7
    addq $64, %r9
    incq %rbp
    cmpq %r8, %rbp
    jl .L_d_n_th8_c4_EdgeColTailLoop

.L_d_n_th8_c4_EdgeReduce:
    vaddpd %ymm1, %ymm0, %ymm0
    vaddpd %ymm3, %ymm2, %ymm2
    vaddpd %ymm2, %ymm0, %ymm0
    vaddpd %ymm5, %ymm4, %ymm4
    vaddpd %ymm7, %ymm6, %ymm6
    vaddpd %ymm6, %ymm4, %ymm4

    vmovupd %ymm0,   (%rdi)
    vmovupd %ymm4, 32(%rdi)

    addq $64, %rdi
    addq $64, %r10
    addq %r11, %rsi
    subq $8, %r14
    jne .L_d_n_th8_c4_EdgeRloop

.L_d_n_th8_c4_EdgeTailRows:
    testq %rbx, %rbx
    je .L_d_n_th8_c4_Done

    leaq .L_avx2_f64_mask4(%rip), %r12
    movq %rbx, %rax
    xorq %r14, %r14
    cmpq $4, %rax
    jbe .L_d_n_th8_c4_EdgeTailMasksReady
    leaq -4(%rax), %r14
    movq $4, %rax
.L_d_n_th8_c4_EdgeTailMasksReady:
    shlq $5, %rax
    vmovdqa (%r12, %rax), %ymm14
    movq %r14, %rax
    shlq $5, %rax
    vmovdqa (%r12, %rax), %ymm13

    movq %rsi, %r9
    vxorpd %ymm0, %ymm0, %ymm0
    vxorpd %ymm1, %ymm1, %ymm1
    vxorpd %ymm2, %ymm2, %ymm2
    vmaskmovpd   (%r10), %ymm14, %ymm3
    vxorpd %ymm4, %ymm4, %ymm4
    vxorpd %ymm5, %ymm5, %ymm5
    vxorpd %ymm6, %ymm6, %ymm6
    vmaskmovpd 32(%r10), %ymm13, %ymm7
    xorq %rbp, %rbp

    testq %r15, %r15
    je .L_d_n_th8_c4_EdgeTailColTail

    .p2align 4
.L_d_n_th8_c4_EdgeTailCloop:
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
    cmpq %r15, %rbp
    jl .L_d_n_th8_c4_EdgeTailCloop

.L_d_n_th8_c4_EdgeTailColTail:
    cmpq %r8, %rbp
    jae .L_d_n_th8_c4_EdgeTailReduce

    .p2align 4
.L_d_n_th8_c4_EdgeTailColTailLoop:
    vbroadcastsd (%rdx, %rbp, 8), %ymm15
    vfmadd231pd   (%r9), %ymm15, %ymm3
    vfmadd231pd 32(%r9), %ymm15, %ymm7
    addq $64, %r9
    incq %rbp
    cmpq %r8, %rbp
    jl .L_d_n_th8_c4_EdgeTailColTailLoop

.L_d_n_th8_c4_EdgeTailReduce:
    vaddpd %ymm1, %ymm0, %ymm0
    vaddpd %ymm3, %ymm2, %ymm2
    vaddpd %ymm2, %ymm0, %ymm0
    vaddpd %ymm5, %ymm4, %ymm4
    vaddpd %ymm7, %ymm6, %ymm6
    vaddpd %ymm6, %ymm4, %ymm4

    vmaskmovpd %ymm0, %ymm14,   (%rdi)
    vmaskmovpd %ymm4, %ymm13, 32(%rdi)

.L_d_n_th8_c4_Done:

    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbx
    popq %rbp
    vzeroupper
    ret

d_fms_mv_n_th8_c4:
    # dst = y - A * x. A is rows x cols, TH=8, f64.
    # rdi=dst, rsi=y, rdx=A, rcx=x, r8=rows, r9=cols

    pushq %rbp
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15

    movq %rsi, %r10
    movq %rdx, %rsi
    movq %rcx, %rdx
    movq %r8, %r12
    movq %r9, %r8

    # Stride between row tiles = cols * TH * sizeof(f64).
    movq %r8, %r11
    shlq $6, %r11

    testq %r12, %r12
    je .L_d_fms_n_th8_c4_Done
    testq %r8, %r8
    je .L_d_fms_n_th8_c4_Edge
    movq %r12, %rax
    andq $7, %rax
    jne .L_d_fms_n_th8_c4_Edge
    movq %r8, %rax
    andq $3, %rax
    jne .L_d_fms_n_th8_c4_Edge

    .p2align 4
.L_d_fms_n_th8_c4_Rloop32_check:
    cmpq $32, %r12
    jb .L_d_fms_n_th8_c4_Rloop16_check

    movq %rsi, %r9
    leaq (%rsi, %r11), %rcx
    leaq (%rcx, %r11), %r13
    leaq (%r13, %r11), %rax

    vmovupd     (%r10), %ymm0
    vmovupd   32(%r10), %ymm1
    vmovupd   64(%r10), %ymm2
    vmovupd   96(%r10), %ymm3
    vmovupd  128(%r10), %ymm4
    vmovupd  160(%r10), %ymm5
    vmovupd  192(%r10), %ymm6
    vmovupd  224(%r10), %ymm7

    xorq %rbp, %rbp

    .p2align 4
.L_d_fms_n_th8_c4_Cloop32:
    vbroadcastsd   (%rdx, %rbp, 8), %ymm15

    vfnmadd231pd   (%r9), %ymm15, %ymm0
    vfnmadd231pd 32(%r9), %ymm15, %ymm1
    vfnmadd231pd   (%rcx), %ymm15, %ymm2
    vfnmadd231pd 32(%rcx), %ymm15, %ymm3
    vfnmadd231pd   (%r13), %ymm15, %ymm4
    vfnmadd231pd 32(%r13), %ymm15, %ymm5
    vfnmadd231pd   (%rax), %ymm15, %ymm6
    vfnmadd231pd 32(%rax), %ymm15, %ymm7

    vbroadcastsd  8(%rdx, %rbp, 8), %ymm15

    vfnmadd231pd  64(%r9), %ymm15, %ymm0
    vfnmadd231pd  96(%r9), %ymm15, %ymm1
    vfnmadd231pd  64(%rcx), %ymm15, %ymm2
    vfnmadd231pd  96(%rcx), %ymm15, %ymm3
    vfnmadd231pd  64(%r13), %ymm15, %ymm4
    vfnmadd231pd  96(%r13), %ymm15, %ymm5
    vfnmadd231pd  64(%rax), %ymm15, %ymm6
    vfnmadd231pd  96(%rax), %ymm15, %ymm7

    vbroadcastsd 16(%rdx, %rbp, 8), %ymm15

    vfnmadd231pd 128(%r9), %ymm15, %ymm0
    vfnmadd231pd 160(%r9), %ymm15, %ymm1
    vfnmadd231pd 128(%rcx), %ymm15, %ymm2
    vfnmadd231pd 160(%rcx), %ymm15, %ymm3
    vfnmadd231pd 128(%r13), %ymm15, %ymm4
    vfnmadd231pd 160(%r13), %ymm15, %ymm5
    vfnmadd231pd 128(%rax), %ymm15, %ymm6
    vfnmadd231pd 160(%rax), %ymm15, %ymm7

    vbroadcastsd 24(%rdx, %rbp, 8), %ymm15

    vfnmadd231pd 192(%r9), %ymm15, %ymm0
    vfnmadd231pd 224(%r9), %ymm15, %ymm1
    vfnmadd231pd 192(%rcx), %ymm15, %ymm2
    vfnmadd231pd 224(%rcx), %ymm15, %ymm3
    vfnmadd231pd 192(%r13), %ymm15, %ymm4
    vfnmadd231pd 224(%r13), %ymm15, %ymm5
    vfnmadd231pd 192(%rax), %ymm15, %ymm6
    vfnmadd231pd 224(%rax), %ymm15, %ymm7

    addq $256, %r9
    addq $256, %rcx
    addq $256, %r13
    addq $256, %rax
    addq $4, %rbp
    cmpq %r8, %rbp
    jl .L_d_fms_n_th8_c4_Cloop32

    vmovupd %ymm0,    (%rdi)
    vmovupd %ymm1,  32(%rdi)
    vmovupd %ymm2,  64(%rdi)
    vmovupd %ymm3,  96(%rdi)
    vmovupd %ymm4, 128(%rdi)
    vmovupd %ymm5, 160(%rdi)
    vmovupd %ymm6, 192(%rdi)
    vmovupd %ymm7, 224(%rdi)

    addq $256, %rdi
    addq $256, %r10
    addq %r11, %rsi
    addq %r11, %rsi
    addq %r11, %rsi
    addq %r11, %rsi
    subq $32, %r12

    jmp .L_d_fms_n_th8_c4_Rloop32_check

    .p2align 4
.L_d_fms_n_th8_c4_Rloop16_check:
    cmpq $16, %r12
    jb .L_d_fms_n_th8_c4_Tail8

    .p2align 4
.L_d_fms_n_th8_c4_Rloop16:
    movq %rsi, %r9
    leaq (%rsi, %r11), %rcx

    vxorpd %ymm0, %ymm0, %ymm0
    vxorpd %ymm1, %ymm1, %ymm1
    vxorpd %ymm4, %ymm4, %ymm4
    vxorpd %ymm5, %ymm5, %ymm5
    vmovupd    (%r10), %ymm2
    vmovupd  32(%r10), %ymm3
    vmovupd  64(%r10), %ymm6
    vmovupd  96(%r10), %ymm7

    xorq %rbp, %rbp

    .p2align 4
.L_d_fms_n_th8_c4_Cloop16:
    vbroadcastsd   (%rdx, %rbp, 8), %ymm15
    vfnmadd231pd   (%r9), %ymm15, %ymm0
    vfnmadd231pd 32(%r9), %ymm15, %ymm1
    addq $64, %r9
    vfnmadd231pd   (%rcx), %ymm15, %ymm4
    vfnmadd231pd 32(%rcx), %ymm15, %ymm5
    addq $64, %rcx

    vbroadcastsd 8(%rdx, %rbp, 8), %ymm15
    vfnmadd231pd   (%r9), %ymm15, %ymm2
    vfnmadd231pd 32(%r9), %ymm15, %ymm3
    addq $64, %r9
    vfnmadd231pd   (%rcx), %ymm15, %ymm6
    vfnmadd231pd 32(%rcx), %ymm15, %ymm7
    addq $64, %rcx

    addq $2, %rbp
    cmpq %r8, %rbp
    jl .L_d_fms_n_th8_c4_Cloop16

    vaddpd %ymm0, %ymm2, %ymm2
    vaddpd %ymm1, %ymm3, %ymm3
    vaddpd %ymm4, %ymm6, %ymm6
    vaddpd %ymm5, %ymm7, %ymm7

    vmovupd %ymm2,    (%rdi)
    vmovupd %ymm3,  32(%rdi)
    vmovupd %ymm6,  64(%rdi)
    vmovupd %ymm7,  96(%rdi)

    addq $128, %rdi
    addq $128, %r10
    addq %r11, %rsi
    addq %r11, %rsi
    subq $16, %r12

    jmp .L_d_fms_n_th8_c4_Rloop16_check

.L_d_fms_n_th8_c4_Tail8:
    testq %r12, %r12
    je .L_d_fms_n_th8_c4_Done

    movq %rsi, %r9

    vxorpd %ymm0, %ymm0, %ymm0
    vxorpd %ymm1, %ymm1, %ymm1
    vxorpd %ymm2, %ymm2, %ymm2
    vmovupd   (%r10), %ymm3
    vxorpd %ymm4, %ymm4, %ymm4
    vxorpd %ymm5, %ymm5, %ymm5
    vxorpd %ymm6, %ymm6, %ymm6
    vmovupd 32(%r10), %ymm7

    xorq %rbp, %rbp

    .p2align 4
.L_d_fms_n_th8_c4_Cloop8:
    vbroadcastsd   (%rdx, %rbp, 8), %ymm15
    vfnmadd231pd   (%r9), %ymm15, %ymm0
    vfnmadd231pd 32(%r9), %ymm15, %ymm4
    addq $64, %r9

    vbroadcastsd  8(%rdx, %rbp, 8), %ymm15
    vfnmadd231pd   (%r9), %ymm15, %ymm1
    vfnmadd231pd 32(%r9), %ymm15, %ymm5
    addq $64, %r9

    vbroadcastsd 16(%rdx, %rbp, 8), %ymm15
    vfnmadd231pd   (%r9), %ymm15, %ymm2
    vfnmadd231pd 32(%r9), %ymm15, %ymm6
    addq $64, %r9

    vbroadcastsd 24(%rdx, %rbp, 8), %ymm15
    vfnmadd231pd   (%r9), %ymm15, %ymm3
    vfnmadd231pd 32(%r9), %ymm15, %ymm7
    addq $64, %r9

    addq $4, %rbp
    cmpq %r8, %rbp
    jl .L_d_fms_n_th8_c4_Cloop8

    vaddpd %ymm1, %ymm0, %ymm0
    vaddpd %ymm3, %ymm2, %ymm2
    vaddpd %ymm2, %ymm0, %ymm0
    vaddpd %ymm5, %ymm4, %ymm4
    vaddpd %ymm7, %ymm6, %ymm6
    vaddpd %ymm6, %ymm4, %ymm4

    vmovupd %ymm0,   (%rdi)
    vmovupd %ymm4, 32(%rdi)
    jmp .L_d_fms_n_th8_c4_Done

.L_d_fms_n_th8_c4_Edge:
    movq %r12, %rbx
    andq $7, %rbx
    movq %r12, %r14
    subq %rbx, %r14
    movq %r8, %r15
    andq $-4, %r15

    testq %r14, %r14
    je .L_d_fms_n_th8_c4_EdgeTailRows

    .p2align 4
.L_d_fms_n_th8_c4_EdgeRloop:
    movq %rsi, %r9

    vxorpd %ymm0, %ymm0, %ymm0
    vxorpd %ymm1, %ymm1, %ymm1
    vxorpd %ymm2, %ymm2, %ymm2
    vmovupd   (%r10), %ymm3
    vxorpd %ymm4, %ymm4, %ymm4
    vxorpd %ymm5, %ymm5, %ymm5
    vxorpd %ymm6, %ymm6, %ymm6
    vmovupd 32(%r10), %ymm7
    xorq %rbp, %rbp

    testq %r15, %r15
    je .L_d_fms_n_th8_c4_EdgeColTail

    .p2align 4
.L_d_fms_n_th8_c4_EdgeCloop:
    vbroadcastsd   (%rdx, %rbp, 8), %ymm15
    vfnmadd231pd   (%r9), %ymm15, %ymm0
    vfnmadd231pd 32(%r9), %ymm15, %ymm4
    addq $64, %r9

    vbroadcastsd  8(%rdx, %rbp, 8), %ymm15
    vfnmadd231pd   (%r9), %ymm15, %ymm1
    vfnmadd231pd 32(%r9), %ymm15, %ymm5
    addq $64, %r9

    vbroadcastsd 16(%rdx, %rbp, 8), %ymm15
    vfnmadd231pd   (%r9), %ymm15, %ymm2
    vfnmadd231pd 32(%r9), %ymm15, %ymm6
    addq $64, %r9

    vbroadcastsd 24(%rdx, %rbp, 8), %ymm15
    vfnmadd231pd   (%r9), %ymm15, %ymm3
    vfnmadd231pd 32(%r9), %ymm15, %ymm7
    addq $64, %r9

    addq $4, %rbp
    cmpq %r15, %rbp
    jl .L_d_fms_n_th8_c4_EdgeCloop

.L_d_fms_n_th8_c4_EdgeColTail:
    cmpq %r8, %rbp
    jae .L_d_fms_n_th8_c4_EdgeReduce

    .p2align 4
.L_d_fms_n_th8_c4_EdgeColTailLoop:
    vbroadcastsd (%rdx, %rbp, 8), %ymm15
    vfnmadd231pd   (%r9), %ymm15, %ymm3
    vfnmadd231pd 32(%r9), %ymm15, %ymm7
    addq $64, %r9
    incq %rbp
    cmpq %r8, %rbp
    jl .L_d_fms_n_th8_c4_EdgeColTailLoop

.L_d_fms_n_th8_c4_EdgeReduce:
    vaddpd %ymm1, %ymm0, %ymm0
    vaddpd %ymm3, %ymm2, %ymm2
    vaddpd %ymm2, %ymm0, %ymm0
    vaddpd %ymm5, %ymm4, %ymm4
    vaddpd %ymm7, %ymm6, %ymm6
    vaddpd %ymm6, %ymm4, %ymm4

    vmovupd %ymm0,   (%rdi)
    vmovupd %ymm4, 32(%rdi)

    addq $64, %rdi
    addq $64, %r10
    addq %r11, %rsi
    subq $8, %r14
    jne .L_d_fms_n_th8_c4_EdgeRloop

.L_d_fms_n_th8_c4_EdgeTailRows:
    testq %rbx, %rbx
    je .L_d_fms_n_th8_c4_Done

    leaq .L_avx2_f64_mask4(%rip), %r12
    movq %rbx, %rax
    xorq %r14, %r14
    cmpq $4, %rax
    jbe .L_d_fms_n_th8_c4_EdgeTailMasksReady
    leaq -4(%rax), %r14
    movq $4, %rax
.L_d_fms_n_th8_c4_EdgeTailMasksReady:
    shlq $5, %rax
    vmovdqa (%r12, %rax), %ymm14
    movq %r14, %rax
    shlq $5, %rax
    vmovdqa (%r12, %rax), %ymm13

    movq %rsi, %r9
    vxorpd %ymm0, %ymm0, %ymm0
    vxorpd %ymm1, %ymm1, %ymm1
    vxorpd %ymm2, %ymm2, %ymm2
    vmaskmovpd   (%r10), %ymm14, %ymm3
    vxorpd %ymm4, %ymm4, %ymm4
    vxorpd %ymm5, %ymm5, %ymm5
    vxorpd %ymm6, %ymm6, %ymm6
    vmaskmovpd 32(%r10), %ymm13, %ymm7
    xorq %rbp, %rbp

    testq %r15, %r15
    je .L_d_fms_n_th8_c4_EdgeTailColTail

    .p2align 4
.L_d_fms_n_th8_c4_EdgeTailCloop:
    vbroadcastsd   (%rdx, %rbp, 8), %ymm15
    vfnmadd231pd   (%r9), %ymm15, %ymm0
    vfnmadd231pd 32(%r9), %ymm15, %ymm4
    addq $64, %r9

    vbroadcastsd  8(%rdx, %rbp, 8), %ymm15
    vfnmadd231pd   (%r9), %ymm15, %ymm1
    vfnmadd231pd 32(%r9), %ymm15, %ymm5
    addq $64, %r9

    vbroadcastsd 16(%rdx, %rbp, 8), %ymm15
    vfnmadd231pd   (%r9), %ymm15, %ymm2
    vfnmadd231pd 32(%r9), %ymm15, %ymm6
    addq $64, %r9

    vbroadcastsd 24(%rdx, %rbp, 8), %ymm15
    vfnmadd231pd   (%r9), %ymm15, %ymm3
    vfnmadd231pd 32(%r9), %ymm15, %ymm7
    addq $64, %r9

    addq $4, %rbp
    cmpq %r15, %rbp
    jl .L_d_fms_n_th8_c4_EdgeTailCloop

.L_d_fms_n_th8_c4_EdgeTailColTail:
    cmpq %r8, %rbp
    jae .L_d_fms_n_th8_c4_EdgeTailReduce

    .p2align 4
.L_d_fms_n_th8_c4_EdgeTailColTailLoop:
    vbroadcastsd (%rdx, %rbp, 8), %ymm15
    vfnmadd231pd   (%r9), %ymm15, %ymm3
    vfnmadd231pd 32(%r9), %ymm15, %ymm7
    addq $64, %r9
    incq %rbp
    cmpq %r8, %rbp
    jl .L_d_fms_n_th8_c4_EdgeTailColTailLoop

.L_d_fms_n_th8_c4_EdgeTailReduce:
    vaddpd %ymm1, %ymm0, %ymm0
    vaddpd %ymm3, %ymm2, %ymm2
    vaddpd %ymm2, %ymm0, %ymm0
    vaddpd %ymm5, %ymm4, %ymm4
    vaddpd %ymm7, %ymm6, %ymm6
    vaddpd %ymm6, %ymm4, %ymm4

    vmaskmovpd %ymm0, %ymm14,   (%rdi)
    vmaskmovpd %ymm4, %ymm13, 32(%rdi)

.L_d_fms_n_th8_c4_Done:

    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbx
    popq %rbp
    vzeroupper
    ret

    .section .note.GNU-stack,"",@progbits
