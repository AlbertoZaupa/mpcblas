.section .rodata
    .align 32
.section .text
    .global s_fma_mv_t_th8_r64
    .global s_fma_mv_n_th64
    .global s_fma_mv_n_th8
    .global s_fma_mv_n_th8_r32
    .global s_fma_mv_n_th8_r24
    .global s_fma_mv_n_th8_r16
    .global s_fma_mv_t_th8
    .global s_fma_mv_n_th16_r32
    .global s_fma_mv_n_th16_r32_c2
    .global s_fma_mv_n_th16_c4
    .global s_fma_mv_t_th16
    .global d_fma_mv_t_th8
    .global d_fma_mv_n_th8_c4

s_fma_mv_t_th8_r64:
    # Arguments: dst, y, A, x, n, m
    # rdi=dst, rsi=y, rdx=A, rcx=x, r8=n, r9=m

s_fma_mv_t_th8_r64:
    # Arguments: dst, y, A, x, n, m
    # rdi=dst, rsi=y, rdx=A, rcx=x, r8=n, r9=m
    
    # Preserve callee-saved r12/r13
    pushq %r12
    pushq %r13

    # Remap arguments to legacy register roles and keep y source pointer in r13
    movq %rsi, %r13
    movq %rdx, %rsi
    movq %rcx, %rdx
    movq %r8, %rcx
    movq %r9, %r8

    # Calculate Stride using r12
    movq %r8, %r12      # r12 = m
    shl $5, %r12        # r12 = Stride = m * 32
    
    # Calculate Y end pointer
    leaq (%rdi, %r8, 4), %rax # rax = y + m * 4 (end of y)

    .p2align 4
.Rloop0:
    movq %rsi, %r9      # r9 = current A pointer
    movq %rdx, %r11     # r11 = X_iter (base)
    xorq %r10, %r10     # row counter = 0
    
    vxorps %ymm0, %ymm0, %ymm0
    vxorps %ymm1, %ymm1, %ymm1
    vxorps %ymm2, %ymm2, %ymm2
    vxorps %ymm3, %ymm3, %ymm3
    vxorps %ymm4, %ymm4, %ymm4
    vxorps %ymm5, %ymm5, %ymm5
    vxorps %ymm6, %ymm6, %ymm6
    vxorps %ymm7, %ymm7, %ymm7
    
    .p2align 4
.Cloop0:
    vmovaps (%r11), %ymm8
    vfmadd231ps   (%r9), %ymm8, %ymm0
    vfmadd231ps  32(%r9), %ymm8, %ymm1
    vfmadd231ps  64(%r9), %ymm8, %ymm2
    vfmadd231ps  96(%r9), %ymm8, %ymm3
    vfmadd231ps 128(%r9), %ymm8, %ymm4
    vfmadd231ps 160(%r9), %ymm8, %ymm5
    vfmadd231ps 192(%r9), %ymm8, %ymm6
    vfmadd231ps 224(%r9), %ymm8, %ymm7
    addq %r12, %r9 # +Stride
    vmovaps 32(%r11), %ymm8
    vfmadd231ps   (%r9), %ymm8, %ymm0
    vfmadd231ps  32(%r9), %ymm8, %ymm1
    vfmadd231ps  64(%r9), %ymm8, %ymm2
    vfmadd231ps  96(%r9), %ymm8, %ymm3
    vfmadd231ps 128(%r9), %ymm8, %ymm4
    vfmadd231ps 160(%r9), %ymm8, %ymm5
    vfmadd231ps 192(%r9), %ymm8, %ymm6
    vfmadd231ps 224(%r9), %ymm8, %ymm7
    addq %r12, %r9 # +Stride
    vmovaps 64(%r11), %ymm8
    vfmadd231ps   (%r9), %ymm8, %ymm0
    vfmadd231ps  32(%r9), %ymm8, %ymm1
    vfmadd231ps  64(%r9), %ymm8, %ymm2
    vfmadd231ps  96(%r9), %ymm8, %ymm3
    vfmadd231ps 128(%r9), %ymm8, %ymm4
    vfmadd231ps 160(%r9), %ymm8, %ymm5
    vfmadd231ps 192(%r9), %ymm8, %ymm6
    vfmadd231ps 224(%r9), %ymm8, %ymm7
    addq %r12, %r9 # +Stride
    vmovaps 96(%r11), %ymm8
    vfmadd231ps   (%r9), %ymm8, %ymm0
    vfmadd231ps  32(%r9), %ymm8, %ymm1
    vfmadd231ps  64(%r9), %ymm8, %ymm2
    vfmadd231ps  96(%r9), %ymm8, %ymm3
    vfmadd231ps 128(%r9), %ymm8, %ymm4
    vfmadd231ps 160(%r9), %ymm8, %ymm5
    vfmadd231ps 192(%r9), %ymm8, %ymm6
    vfmadd231ps 224(%r9), %ymm8, %ymm7
    addq %r12, %r9 # +Stride
    vmovaps 128(%r11), %ymm8
    vfmadd231ps   (%r9), %ymm8, %ymm0
    vfmadd231ps  32(%r9), %ymm8, %ymm1
    vfmadd231ps  64(%r9), %ymm8, %ymm2
    vfmadd231ps  96(%r9), %ymm8, %ymm3
    vfmadd231ps 128(%r9), %ymm8, %ymm4
    vfmadd231ps 160(%r9), %ymm8, %ymm5
    vfmadd231ps 192(%r9), %ymm8, %ymm6
    vfmadd231ps 224(%r9), %ymm8, %ymm7
    addq %r12, %r9 # +Stride
    vmovaps 160(%r11), %ymm8
    vfmadd231ps   (%r9), %ymm8, %ymm0
    vfmadd231ps  32(%r9), %ymm8, %ymm1
    vfmadd231ps  64(%r9), %ymm8, %ymm2
    vfmadd231ps  96(%r9), %ymm8, %ymm3
    vfmadd231ps 128(%r9), %ymm8, %ymm4
    vfmadd231ps 160(%r9), %ymm8, %ymm5
    vfmadd231ps 192(%r9), %ymm8, %ymm6
    vfmadd231ps 224(%r9), %ymm8, %ymm7
    addq %r12, %r9 # +Stride
    vmovaps 192(%r11), %ymm8
    vfmadd231ps   (%r9), %ymm8, %ymm0
    vfmadd231ps  32(%r9), %ymm8, %ymm1
    vfmadd231ps  64(%r9), %ymm8, %ymm2
    vfmadd231ps  96(%r9), %ymm8, %ymm3
    vfmadd231ps 128(%r9), %ymm8, %ymm4
    vfmadd231ps 160(%r9), %ymm8, %ymm5
    vfmadd231ps 192(%r9), %ymm8, %ymm6
    vfmadd231ps 224(%r9), %ymm8, %ymm7
    addq %r12, %r9 # +Stride
    vmovaps 224(%r11), %ymm8
    vfmadd231ps   (%r9), %ymm8, %ymm0
    vfmadd231ps  32(%r9), %ymm8, %ymm1
    vfmadd231ps  64(%r9), %ymm8, %ymm2
    vfmadd231ps  96(%r9), %ymm8, %ymm3
    vfmadd231ps 128(%r9), %ymm8, %ymm4
    vfmadd231ps 160(%r9), %ymm8, %ymm5
    vfmadd231ps 192(%r9), %ymm8, %ymm6
    vfmadd231ps 224(%r9), %ymm8, %ymm7
    addq %r12, %r9 # +Stride
    
    addq $64, %r10 
    addq $256, %r11 
    cmpq %r10, %rcx
    jne .Cloop0 # Wait, cmpq %r10 (count), %rcx (n). if n != count, loop. Correct.

    # Reduction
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
    vshufps $0x55, %xmm0, %xmm0, %xmm8
    vaddss %xmm8, %xmm0, %xmm0
    vaddss (%r13), %xmm0, %xmm0
    vshufps $0x55, %xmm1, %xmm1, %xmm9
    vaddss %xmm9, %xmm1, %xmm1
    vaddss 4(%r13), %xmm1, %xmm1
    vshufps $0x55, %xmm2, %xmm2, %xmm10
    vaddss %xmm10, %xmm2, %xmm2
    vaddss 8(%r13), %xmm2, %xmm2
    vshufps $0x55, %xmm3, %xmm3, %xmm11
    vaddss %xmm11, %xmm3, %xmm3
    vaddss 12(%r13), %xmm3, %xmm3
    vshufps $0x55, %xmm4, %xmm4, %xmm12
    vaddss %xmm12, %xmm4, %xmm4
    vaddss 16(%r13), %xmm4, %xmm4
    vshufps $0x55, %xmm5, %xmm5, %xmm13
    vaddss %xmm13, %xmm5, %xmm5
    vaddss 20(%r13), %xmm5, %xmm5
    vshufps $0x55, %xmm6, %xmm6, %xmm14
    vaddss %xmm14, %xmm6, %xmm6
    vaddss 24(%r13), %xmm6, %xmm6
    vshufps $0x55, %xmm7, %xmm7, %xmm15
    vaddss %xmm15, %xmm7, %xmm7
    vaddss 28(%r13), %xmm7, %xmm7
    vmovss %xmm0, (%rdi)
    vmovss %xmm1, 4(%rdi)
    vmovss %xmm2, 8(%rdi)
    vmovss %xmm3, 12(%rdi)
    vmovss %xmm4, 16(%rdi)
    vmovss %xmm5, 20(%rdi)
    vmovss %xmm6, 24(%rdi)
    vmovss %xmm7, 28(%rdi)
    addq $32, %rdi 
    addq $32, %r13
    addq $256, %rsi
    
    # Check bounds
    cmpq %rax, %rdi
    jl .Rloop0 # Loop if y_ptr < y_end

    # Return if done
    je .End_t_th8
    
    # Just loop until done (assuming multiple of 8)
    jmp .Rloop0
    
.End_t_th8:
    popq %r13
    popq %r12
    vzeroupper
    ret
    



s_fma_mv_n_th64:
    # Arguments: dst, y, A, x, rows, cols
    # rdi=dst, rsi=y, rdx=A, rcx=x, r8=rows, r9=cols
    movq %rsi, %r10
    movq %rdx, %rsi
    movq %rcx, %rdx
    movq %r8, %rcx
    movq %r9, %r8
    movq %rdi, %rax
    movq %rcx, %r9
    shl $2, %r9
    addq %r9, %rax
    .p2align 4
.Rloop1:
    # Pointer to x
    movq %rdx, %r11
    
    # Set column counter to 0
    movq $0, %r9
    
    # load y into the accumulators
    vmovaps (%r10), %ymm0
    vmovaps 32(%r10), %ymm1
    vmovaps 64(%r10), %ymm2
    vmovaps 96(%r10), %ymm3
    vmovaps 128(%r10), %ymm4
    vmovaps 160(%r10), %ymm5
    vmovaps 192(%r10), %ymm6
    vmovaps 224(%r10), %ymm7
    
    # Loop over columns
    .p2align 4
.Cloop1:
    vbroadcastss (%r11), %ymm9
    vfmadd231ps (%rsi), %ymm9, %ymm0
    vfmadd231ps 32(%rsi), %ymm9, %ymm1
    vfmadd231ps 64(%rsi), %ymm9, %ymm2
    vfmadd231ps 96(%rsi), %ymm9, %ymm3
    vfmadd231ps 128(%rsi), %ymm9, %ymm4
    vfmadd231ps 160(%rsi), %ymm9, %ymm5
    vfmadd231ps 192(%rsi), %ymm9, %ymm6
    vfmadd231ps 224(%rsi), %ymm9, %ymm7
    addq $256, %rsi
    vbroadcastss 4(%r11), %ymm9
    vfmadd231ps (%rsi), %ymm9, %ymm0
    vfmadd231ps 32(%rsi), %ymm9, %ymm1
    vfmadd231ps 64(%rsi), %ymm9, %ymm2
    vfmadd231ps 96(%rsi), %ymm9, %ymm3
    vfmadd231ps 128(%rsi), %ymm9, %ymm4
    vfmadd231ps 160(%rsi), %ymm9, %ymm5
    vfmadd231ps 192(%rsi), %ymm9, %ymm6
    vfmadd231ps 224(%rsi), %ymm9, %ymm7
    addq $256, %rsi
    vbroadcastss 8(%r11), %ymm9
    vfmadd231ps (%rsi), %ymm9, %ymm0
    vfmadd231ps 32(%rsi), %ymm9, %ymm1
    vfmadd231ps 64(%rsi), %ymm9, %ymm2
    vfmadd231ps 96(%rsi), %ymm9, %ymm3
    vfmadd231ps 128(%rsi), %ymm9, %ymm4
    vfmadd231ps 160(%rsi), %ymm9, %ymm5
    vfmadd231ps 192(%rsi), %ymm9, %ymm6
    vfmadd231ps 224(%rsi), %ymm9, %ymm7
    addq $256, %rsi
    vbroadcastss 12(%r11), %ymm9
    vfmadd231ps (%rsi), %ymm9, %ymm0
    vfmadd231ps 32(%rsi), %ymm9, %ymm1
    vfmadd231ps 64(%rsi), %ymm9, %ymm2
    vfmadd231ps 96(%rsi), %ymm9, %ymm3
    vfmadd231ps 128(%rsi), %ymm9, %ymm4
    vfmadd231ps 160(%rsi), %ymm9, %ymm5
    vfmadd231ps 192(%rsi), %ymm9, %ymm6
    vfmadd231ps 224(%rsi), %ymm9, %ymm7
    addq $256, %rsi
    vbroadcastss 16(%r11), %ymm9
    vfmadd231ps (%rsi), %ymm9, %ymm0
    vfmadd231ps 32(%rsi), %ymm9, %ymm1
    vfmadd231ps 64(%rsi), %ymm9, %ymm2
    vfmadd231ps 96(%rsi), %ymm9, %ymm3
    vfmadd231ps 128(%rsi), %ymm9, %ymm4
    vfmadd231ps 160(%rsi), %ymm9, %ymm5
    vfmadd231ps 192(%rsi), %ymm9, %ymm6
    vfmadd231ps 224(%rsi), %ymm9, %ymm7
    addq $256, %rsi
    vbroadcastss 20(%r11), %ymm9
    vfmadd231ps (%rsi), %ymm9, %ymm0
    vfmadd231ps 32(%rsi), %ymm9, %ymm1
    vfmadd231ps 64(%rsi), %ymm9, %ymm2
    vfmadd231ps 96(%rsi), %ymm9, %ymm3
    vfmadd231ps 128(%rsi), %ymm9, %ymm4
    vfmadd231ps 160(%rsi), %ymm9, %ymm5
    vfmadd231ps 192(%rsi), %ymm9, %ymm6
    vfmadd231ps 224(%rsi), %ymm9, %ymm7
    addq $256, %rsi
    vbroadcastss 24(%r11), %ymm9
    vfmadd231ps (%rsi), %ymm9, %ymm0
    vfmadd231ps 32(%rsi), %ymm9, %ymm1
    vfmadd231ps 64(%rsi), %ymm9, %ymm2
    vfmadd231ps 96(%rsi), %ymm9, %ymm3
    vfmadd231ps 128(%rsi), %ymm9, %ymm4
    vfmadd231ps 160(%rsi), %ymm9, %ymm5
    vfmadd231ps 192(%rsi), %ymm9, %ymm6
    vfmadd231ps 224(%rsi), %ymm9, %ymm7
    addq $256, %rsi
    vbroadcastss 28(%r11), %ymm9
    vfmadd231ps (%rsi), %ymm9, %ymm0
    vfmadd231ps 32(%rsi), %ymm9, %ymm1
    vfmadd231ps 64(%rsi), %ymm9, %ymm2
    vfmadd231ps 96(%rsi), %ymm9, %ymm3
    vfmadd231ps 128(%rsi), %ymm9, %ymm4
    vfmadd231ps 160(%rsi), %ymm9, %ymm5
    vfmadd231ps 192(%rsi), %ymm9, %ymm6
    vfmadd231ps 224(%rsi), %ymm9, %ymm7
    addq $256, %rsi

    # Increment pointers/counters
    addq $8, %r9 # col_count += 8
    addq $32, %r11 # x_Cloop += 8 * sizeof(f32)
    # Continue iterating if col_counter < cols (r8)
    cmpq %r8, %r9
    jl .Cloop1

.Cloop1_End:

    # Column loop epilogue starts here. 
    vmovaps %ymm0, (%rdi)
    vmovaps %ymm1, 32(%rdi)
    vmovaps %ymm2, 64(%rdi)
    vmovaps %ymm3, 96(%rdi)
    vmovaps %ymm4, 128(%rdi)
    vmovaps %ymm5, 160(%rdi)
    vmovaps %ymm6, 192(%rdi)
    vmovaps %ymm7, 224(%rdi)

    # Increment row counters/pointer
    addq $256, %rdi # y += 64 * sizeof(f32)
    addq $256, %r10
    # Continue iterating if y < y_end (rax)
    cmpq %rax, %rdi
    jl .Rloop1
    vzeroupper
    ret

s_fma_mv_n_th8:
    # Arguments: rdi=dst, rsi=y, rdx=A, rcx=x, r8=rows, r9=cols
    pushq %rbx
    pushq %rbp
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15

    # Remap argument registers; keep additive source pointer in rbx
    movq %rsi, %rbx
    movq %rdx, %rsi
    movq %rcx, %rdx
    movq %r8, %rcx
    movq %r9, %r8

    # Compute Stride = cols * 32
    movq %r8, %r11
    shl $5, %r11

    # y ending pointer
    leaq (%rdi, %rcx, 4), %rax

    .p2align 4
.L_n_th8_RowLoop:
    # Setup pointers for 8 tiles
    # Setup pointers for 8 tiles (Parallelized to break RAW chain)
    # r11 = 1S
    leaq (%r11, %r11), %rcx   # rcx = 2S
    leaq (%rcx, %rcx), %rbp   # rbp = 4S

    movq %rsi, %r9
    addq %r11, %r9            # P1 = P0 + 1S
    leaq (%rsi, %rcx), %r10   # P2 = P0 + 2S
    leaq (%r9, %rcx), %r12    # P3 = P1 + 2S = P0 + 3S
    leaq (%rsi, %rbp), %r13   # P4 = P0 + 4S
    leaq (%r9, %rbp), %r14    # P5 = P1 + 4S = P0 + 5S
    leaq (%r10, %rbp), %r15   # P6 = P2 + 4S = P0 + 6S
    leaq (%r12, %rbp), %rcx   # P7 = P3 + 4S = P0 + 7S

    # Zero accumulators
    vxorps %ymm0, %ymm0, %ymm0
    vxorps %ymm1, %ymm1, %ymm1
    vxorps %ymm2, %ymm2, %ymm2
    vxorps %ymm3, %ymm3, %ymm3
    vxorps %ymm4, %ymm4, %ymm4
    vxorps %ymm5, %ymm5, %ymm5
    vxorps %ymm6, %ymm6, %ymm6
    vxorps %ymm7, %ymm7, %ymm7

    xorq %rbp, %rbp # Col index
    
    .p2align 4
.L_n_th8_ColLoop:
    # 8x8 Blocking: Unroll 8 columns.
    # Load and Broadcast x[k...k+7]
    vbroadcastss   (%rdx, %rbp, 4), %ymm8
    vbroadcastss  4(%rdx, %rbp, 4), %ymm9
    vbroadcastss  8(%rdx, %rbp, 4), %ymm10
    vbroadcastss 12(%rdx, %rbp, 4), %ymm11
    vbroadcastss 16(%rdx, %rbp, 4), %ymm12
    vbroadcastss 20(%rdx, %rbp, 4), %ymm13
    vbroadcastss 24(%rdx, %rbp, 4), %ymm14
    vbroadcastss 28(%rdx, %rbp, 4), %ymm15

    # Tile 0 (ymm0)
    vfmadd231ps   (%rsi), %ymm8, %ymm0
    vfmadd231ps  32(%rsi), %ymm9, %ymm0
    vfmadd231ps  64(%rsi), %ymm10, %ymm0
    vfmadd231ps  96(%rsi), %ymm11, %ymm0
    vfmadd231ps 128(%rsi), %ymm12, %ymm0
    vfmadd231ps 160(%rsi), %ymm13, %ymm0
    vfmadd231ps 192(%rsi), %ymm14, %ymm0
    vfmadd231ps 224(%rsi), %ymm15, %ymm0
    addq $256, %rsi

    # Tile 1 (ymm1)
    vfmadd231ps   (%r9), %ymm8, %ymm1
    vfmadd231ps  32(%r9), %ymm9, %ymm1
    vfmadd231ps  64(%r9), %ymm10, %ymm1
    vfmadd231ps  96(%r9), %ymm11, %ymm1
    vfmadd231ps 128(%r9), %ymm12, %ymm1
    vfmadd231ps 160(%r9), %ymm13, %ymm1
    vfmadd231ps 192(%r9), %ymm14, %ymm1
    vfmadd231ps 224(%r9), %ymm15, %ymm1
    addq $256, %r9

    # Tile 2 (ymm2)
    vfmadd231ps   (%r10), %ymm8, %ymm2
    vfmadd231ps  32(%r10), %ymm9, %ymm2
    vfmadd231ps  64(%r10), %ymm10, %ymm2
    vfmadd231ps  96(%r10), %ymm11, %ymm2
    vfmadd231ps 128(%r10), %ymm12, %ymm2
    vfmadd231ps 160(%r10), %ymm13, %ymm2
    vfmadd231ps 192(%r10), %ymm14, %ymm2
    vfmadd231ps 224(%r10), %ymm15, %ymm2
    addq $256, %r10

    # Tile 3 (ymm3)
    vfmadd231ps   (%r12), %ymm8, %ymm3
    vfmadd231ps  32(%r12), %ymm9, %ymm3
    vfmadd231ps  64(%r12), %ymm10, %ymm3
    vfmadd231ps  96(%r12), %ymm11, %ymm3
    vfmadd231ps 128(%r12), %ymm12, %ymm3
    vfmadd231ps 160(%r12), %ymm13, %ymm3
    vfmadd231ps 192(%r12), %ymm14, %ymm3
    vfmadd231ps 224(%r12), %ymm15, %ymm3
    addq $256, %r12

    # Tile 4 (ymm4)
    vfmadd231ps   (%r13), %ymm8, %ymm4
    vfmadd231ps  32(%r13), %ymm9, %ymm4
    vfmadd231ps  64(%r13), %ymm10, %ymm4
    vfmadd231ps  96(%r13), %ymm11, %ymm4
    vfmadd231ps 128(%r13), %ymm12, %ymm4
    vfmadd231ps 160(%r13), %ymm13, %ymm4
    vfmadd231ps 192(%r13), %ymm14, %ymm4
    vfmadd231ps 224(%r13), %ymm15, %ymm4
    addq $256, %r13

    # Tile 5 (ymm5)
    vfmadd231ps   (%r14), %ymm8, %ymm5
    vfmadd231ps  32(%r14), %ymm9, %ymm5
    vfmadd231ps  64(%r14), %ymm10, %ymm5
    vfmadd231ps  96(%r14), %ymm11, %ymm5
    vfmadd231ps 128(%r14), %ymm12, %ymm5
    vfmadd231ps 160(%r14), %ymm13, %ymm5
    vfmadd231ps 192(%r14), %ymm14, %ymm5
    vfmadd231ps 224(%r14), %ymm15, %ymm5
    addq $256, %r14

    # Tile 6 (ymm6)
    vfmadd231ps   (%r15), %ymm8, %ymm6
    vfmadd231ps  32(%r15), %ymm9, %ymm6
    vfmadd231ps  64(%r15), %ymm10, %ymm6
    vfmadd231ps  96(%r15), %ymm11, %ymm6
    vfmadd231ps 128(%r15), %ymm12, %ymm6
    vfmadd231ps 160(%r15), %ymm13, %ymm6
    vfmadd231ps 192(%r15), %ymm14, %ymm6
    vfmadd231ps 224(%r15), %ymm15, %ymm6
    addq $256, %r15

    # Tile 7 (ymm7)
    vfmadd231ps   (%rcx), %ymm8, %ymm7
    vfmadd231ps  32(%rcx), %ymm9, %ymm7
    vfmadd231ps  64(%rcx), %ymm10, %ymm7
    vfmadd231ps  96(%rcx), %ymm11, %ymm7
    vfmadd231ps 128(%rcx), %ymm12, %ymm7
    vfmadd231ps 160(%rcx), %ymm13, %ymm7
    vfmadd231ps 192(%rcx), %ymm14, %ymm7
    vfmadd231ps 224(%rcx), %ymm15, %ymm7
    addq $256, %rcx

    addq $8, %rbp
    cmpq %r8, %rbp
    jl .L_n_th8_ColLoop

    # Add to y and store
    vaddps (%rbx), %ymm0, %ymm0
    vmovaps %ymm0, (%rdi)
    vaddps 32(%rbx), %ymm1, %ymm1
    vmovaps %ymm1, 32(%rdi)
    vaddps 64(%rbx), %ymm2, %ymm2
    vmovaps %ymm2, 64(%rdi)
    vaddps 96(%rbx), %ymm3, %ymm3
    vmovaps %ymm3, 96(%rdi)
    vaddps 128(%rbx), %ymm4, %ymm4
    vmovaps %ymm4, 128(%rdi)
    vaddps 160(%rbx), %ymm5, %ymm5
    vmovaps %ymm5, 160(%rdi)
    vaddps 192(%rbx), %ymm6, %ymm6
    vmovaps %ymm6, 192(%rdi)
    vaddps 224(%rbx), %ymm7, %ymm7
    vmovaps %ymm7, 224(%rdi)

    addq $256, %rbx

    addq $256, %rdi
    
    # Advance rsi to Tile 8 (next block start)
    # Current rsi = StartOfTile1.
    # We want StartOfTile1 + 7*stride.
    imulq $7, %r11, %r9
    addq %r9, %rsi
    
    cmpq %rax, %rdi
    jl .L_n_th8_RowLoop

    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbp
    popq %rbx
    vzeroupper
    ret

s_fma_mv_n_th8_r32:
    # New ABI:
    # rdi = dst, rsi = y, rdx = A, rcx = x, r8 = rows, r9 = cols
    # No pre-copy: accumulators are loaded from y and stored to dst.

    # 32 rows fixed (4 tiles)
    pushq %rbx
    pushq %rbp
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15

    movq %rsi, %r14
    movq %rdx, %rsi
    movq %rcx, %rdx
    movq %r8, %rcx
    movq %r9, %r8

    movq %r8, %r11
    shl $5, %r11

    leaq (%rdi, %rcx, 4), %rax # y end pointer

    .p2align 4
.L_Rloop_n8_32:
    leaq (%r11, %r11), %rcx   # 2S
    movq %rsi, %r9 
    addq %r11, %r9            # P1
    leaq (%rsi, %rcx), %r10   # P2
    leaq (%r9, %rcx), %r12    # P3 

    vxorps %ymm0, %ymm0, %ymm0
    vxorps %ymm1, %ymm1, %ymm1
    vxorps %ymm2, %ymm2, %ymm2
    vxorps %ymm3, %ymm3, %ymm3

    xorq %rbp, %rbp
    
    .p2align 4
.L_r32_ColLoop:
    vbroadcastss (%rdx, %rbp, 4), %ymm8
    
    vfmadd231ps (%rsi), %ymm8, %ymm0
    addq $32, %rsi
    vfmadd231ps (%r9), %ymm8, %ymm1
    addq $32, %r9
    vfmadd231ps (%r10), %ymm8, %ymm2
    addq $32, %r10
    vfmadd231ps (%r12), %ymm8, %ymm3
    addq $32, %r12

    incq %rbp
    cmpq %r8, %rbp
    jl .L_r32_ColLoop

    vaddps (%r14), %ymm0, %ymm0
    vmovaps %ymm0, (%rdi)
    vaddps 32(%r14), %ymm1, %ymm1
    vmovaps %ymm1, 32(%rdi)
    vaddps 64(%r14), %ymm2, %ymm2
    vmovaps %ymm2, 64(%rdi)
    vaddps 96(%r14), %ymm3, %ymm3
    vmovaps %ymm3, 96(%rdi)

    addq $128, %rdi
    addq $128, %r14
    
    # rsi is now at Tile 1 (Start). We want Tile 4 (Start).
    # Need to s_add 3*Stride. 
    # Stride is in r11. 2*Stride is in rcx (recomputed at top). 
    # But rcx is clobbered inside Rloop setup? Yes.
    # Recompute or use arithmetic.
    lea (%rsi, %r11, 2), %rsi # rsi += 2*Stride -> Tile 3
    addq %r11, %rsi           # rsi += 1*Stride -> Tile 4
    
    cmpq %rax, %rdi
    jl .L_Rloop_n8_32

    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbp
    popq %rbx
    vzeroupper
    ret

s_fma_mv_n_th8_r24:
    # New ABI:
    # rdi = dst, rsi = y, rdx = A, rcx = x, r8 = rows, r9 = cols
    # No pre-copy: accumulators are loaded from y and stored to dst.

    # 24 rows fixed (3 tiles)
    pushq %rbx
    pushq %rbp
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15

    movq %rsi, %r14
    movq %rdx, %rsi
    movq %rcx, %rdx
    movq %r8, %rcx
    movq %r9, %r8

    movq %r8, %r11
    shl $5, %r11

    leaq (%rdi, %rcx, 4), %rax # y end pointer
    
    .p2align 4
.L_Rloop_n8_24:
    movq %rsi, %r9 
    addq %r11, %r9            # P1
    leaq (%rsi, %r11, 2), %r10 # P2 

    vxorps %ymm0, %ymm0, %ymm0
    vxorps %ymm1, %ymm1, %ymm1
    vxorps %ymm2, %ymm2, %ymm2

    xorq %rbp, %rbp
    
    .p2align 4
.L_r24_ColLoop:
    vbroadcastss (%rdx, %rbp, 4), %ymm8
    
    vfmadd231ps (%rsi), %ymm8, %ymm0
    addq $32, %rsi
    vfmadd231ps (%r9), %ymm8, %ymm1
    addq $32, %r9
    vfmadd231ps (%r10), %ymm8, %ymm2
    addq $32, %r10

    incq %rbp
    cmpq %r8, %rbp
    jl .L_r24_ColLoop

    vaddps (%r14), %ymm0, %ymm0
    vmovaps %ymm0, (%rdi)
    vaddps 32(%r14), %ymm1, %ymm1
    vmovaps %ymm1, 32(%rdi)
    vaddps 64(%r14), %ymm2, %ymm2
    vmovaps %ymm2, 64(%rdi)

    addq $96, %rdi
    addq $96, %r14
    # rsi is at Tile 1 (Start). We want Tile 3 (Start).
    # Need +2 Stride.
    lea (%rsi, %r11, 2), %rsi
    
    cmpq %rax, %rdi
    jl .L_Rloop_n8_24

    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbp
    popq %rbx
    vzeroupper
    ret

s_fma_mv_n_th8_r16:
    # New ABI:
    # rdi = dst, rsi = y, rdx = A, rcx = x, r8 = rows, r9 = cols
    # No pre-copy: accumulators are loaded from y and stored to dst.

    # 16 rows fixed (2 tiles)
    pushq %rbx
    pushq %rbp
    # Only need 2 pointers. rsi and r9.
    
    movq %rsi, %rbx
    movq %rdx, %rsi
    movq %rcx, %rdx
    movq %r8, %rcx
    movq %r9, %r8

    movq %r8, %r11
    shl $5, %r11

    movq %rsi, %r9 
    addq %r11, %r9 

    vxorps %ymm0, %ymm0, %ymm0
    vxorps %ymm1, %ymm1, %ymm1

    xorq %rbp, %rbp
    
    .p2align 4
.L_r16_ColLoop:
    vbroadcastss (%rdx, %rbp, 4), %ymm8
    
    vfmadd231ps (%rsi), %ymm8, %ymm0
    addq $32, %rsi
    vfmadd231ps (%r9), %ymm8, %ymm1
    addq $32, %r9

    incq %rbp
    cmpq %r8, %rbp
    jl .L_r16_ColLoop

    vaddps (%rbx), %ymm0, %ymm0
    vmovaps %ymm0, (%rdi)
    vaddps 32(%rbx), %ymm1, %ymm1
    vmovaps %ymm1, 32(%rdi)

    popq %rbp
    popq %rbx
    vzeroupper
    ret

s_fma_mv_t_th8:
    # Arguments: dst, y, A, x, n, m
    # rdi=dst, rsi=y, rdx=A, rcx=x, r8=n, r9=m
    # Assume: m (cols) multiple of 8 (in y/outer loop).
    # Assume: n (rows) multiple of 8 (in x/inner loop).
    
    pushq %r12
    pushq %r13

    # Remap arguments and keep y source pointer in r13
    movq %rsi, %r13
    movq %rdx, %rsi
    movq %rcx, %rdx
    movq %r8, %rcx
    movq %r9, %r8

    # Calculate Stride
    movq %r8, %r12      # r12 = m
    shl $5, %r12        # r12 = Stride = m * 32
    
    # Calculate Y end pointer
    leaq (%rdi, %r8, 4), %rax # rax = y + m * 4

    .p2align 4
.L_t_th8_Rloop:
    movq %rsi, %r9      # A ptr
    movq %rdx, %r11     # x ptr
    xorq %r10, %r10     # counter (0..n)
    
    vxorps %ymm0, %ymm0, %ymm0
    vxorps %ymm1, %ymm1, %ymm1
    vxorps %ymm2, %ymm2, %ymm2
    vxorps %ymm3, %ymm3, %ymm3
    vxorps %ymm4, %ymm4, %ymm4
    vxorps %ymm5, %ymm5, %ymm5
    vxorps %ymm6, %ymm6, %ymm6
    vxorps %ymm7, %ymm7, %ymm7
    
    .p2align 4
.L_t_th8_Cloop:
    # Process 8 rows (1 tile vertically).
    # x loaded into ymm8
    vmovaps (%r11), %ymm8 
    
    vfmadd231ps   (%r9), %ymm8, %ymm0
    vfmadd231ps  32(%r9), %ymm8, %ymm1
    vfmadd231ps  64(%r9), %ymm8, %ymm2
    vfmadd231ps  96(%r9), %ymm8, %ymm3
    vfmadd231ps 128(%r9), %ymm8, %ymm4
    vfmadd231ps 160(%r9), %ymm8, %ymm5
    vfmadd231ps 192(%r9), %ymm8, %ymm6
    vfmadd231ps 224(%r9), %ymm8, %ymm7
    addq %r12, %r9 # +Stride (next tile)
    
    addq $8, %r10
    addq $32, %r11
    cmpq %rcx, %r10
    jl .L_t_th8_Cloop
    
    # Reduction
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
    vshufps $0x55, %xmm0, %xmm0, %xmm8
    vaddss %xmm8, %xmm0, %xmm0
    vaddss (%r13), %xmm0, %xmm0
    vshufps $0x55, %xmm1, %xmm1, %xmm9
    vaddss %xmm9, %xmm1, %xmm1
    vaddss 4(%r13), %xmm1, %xmm1
    vshufps $0x55, %xmm2, %xmm2, %xmm10
    vaddss %xmm10, %xmm2, %xmm2
    vaddss 8(%r13), %xmm2, %xmm2
    vshufps $0x55, %xmm3, %xmm3, %xmm11
    vaddss %xmm11, %xmm3, %xmm3
    vaddss 12(%r13), %xmm3, %xmm3
    vshufps $0x55, %xmm4, %xmm4, %xmm12
    vaddss %xmm12, %xmm4, %xmm4
    vaddss 16(%r13), %xmm4, %xmm4
    vshufps $0x55, %xmm5, %xmm5, %xmm13
    vaddss %xmm13, %xmm5, %xmm5
    vaddss 20(%r13), %xmm5, %xmm5
    vshufps $0x55, %xmm6, %xmm6, %xmm14
    vaddss %xmm14, %xmm6, %xmm6
    vaddss 24(%r13), %xmm6, %xmm6
    vshufps $0x55, %xmm7, %xmm7, %xmm15
    vaddss %xmm15, %xmm7, %xmm7
    vaddss 28(%r13), %xmm7, %xmm7
    vmovss %xmm0, (%rdi)
    vmovss %xmm1, 4(%rdi)
    vmovss %xmm2, 8(%rdi)
    vmovss %xmm3, 12(%rdi)
    vmovss %xmm4, 16(%rdi)
    vmovss %xmm5, 20(%rdi)
    vmovss %xmm6, 24(%rdi)
    vmovss %xmm7, 28(%rdi)
    addq $32, %rdi
    addq $32, %r13
    addq $256, %rsi # Next block of 8 columns
    
    cmpq %rax, %rdi
    jl .L_t_th8_Rloop
    
    popq %r13
    popq %r12
    vzeroupper
    ret

s_fma_mv_n_th16_r32:
    # dst = y + A * x.  A is rows x cols, TH=16.  rows multiple of 32.
    # rdi=dst, rsi=y, rdx=A, rcx=x, r8=rows, r9=cols
    # 2 tiles of TH=16 per row-group (32 rows).
    # Stride = cols * 64 (one tile = TH * cols * 4 bytes)

    pushq %rbp

    movq %rsi, %r10
    movq %rdx, %rsi
    movq %rcx, %rdx
    movq %r8, %rcx
    movq %r9, %r8

    # Compute Stride = cols * 64
    movq %r8, %r11
    shl $6, %r11

    # y end pointer
    leaq (%rdi, %rcx, 4), %rax

    .p2align 4
.L_n_th16_r32_Rloop:
    # P0 = rsi (tile 0), P1 = rsi + Stride (tile 1)
    movq %rsi, %r9
    addq %r11, %r9

    # Preload y into accumulators
    vmovaps   (%r10), %ymm0
    vmovaps  32(%r10), %ymm1
    vmovaps  64(%r10), %ymm2
    vmovaps  96(%r10), %ymm3

    xorq %rbp, %rbp

    .p2align 4
.L_n_th16_r32_ColLoop:
    vbroadcastss (%rdx, %rbp, 4), %ymm8

    vfmadd231ps   (%rsi), %ymm8, %ymm0
    vfmadd231ps 32(%rsi), %ymm8, %ymm1
    addq $64, %rsi
    vfmadd231ps   (%r9), %ymm8, %ymm2
    vfmadd231ps 32(%r9), %ymm8, %ymm3
    addq $64, %r9

    incq %rbp
    cmpq %r8, %rbp
    jl .L_n_th16_r32_ColLoop

    # Store (32 floats = 128 bytes)
    vmovaps %ymm0,    (%rdi)
    vmovaps %ymm1,  32(%rdi)
    vmovaps %ymm2,  64(%rdi)
    vmovaps %ymm3,  96(%rdi)

    addq $128, %rdi
    addq $128, %r10
    # rsi is at tile1_start. Skip over tile 1 to reach tile2_start.
    addq %r11, %rsi

    cmpq %rax, %rdi
    jl .L_n_th16_r32_Rloop

    popq %rbp
    vzeroupper
    ret

s_fma_mv_n_th16_r32_c2:
    # dst = y + A * x. A is rows x cols, TH=16, rows multiple of 32.
    # Assumption: cols is a multiple of 2.
    # Keeps 2 accumulators per output vector (even/odd columns).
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

    # y end pointer
    leaq (%rdi, %rcx, 4), %rax

    .p2align 4
.L_n_th16_r32_c2_Rloop:
    # P0 = tile 0, P1 = tile 1
    movq %rsi, %r9
    leaq (%rsi, %r11), %rcx

    # Zero even accumulators, preload odd accumulators with y
    vxorps %ymm0, %ymm0, %ymm0
    vxorps %ymm1, %ymm1, %ymm1
    vxorps %ymm2, %ymm2, %ymm2
    vxorps %ymm3, %ymm3, %ymm3
    vmovaps   (%r10), %ymm4
    vmovaps  32(%r10), %ymm5
    vmovaps  64(%r10), %ymm6
    vmovaps  96(%r10), %ymm7

    xorq %rbp, %rbp

    .p2align 4
.L_n_th16_r32_c2_ColLoop:
    # Even column
    vbroadcastss (%rdx, %rbp, 4), %ymm15
    vfmadd231ps   (%r9), %ymm15, %ymm0
    vfmadd231ps  32(%r9), %ymm15, %ymm1
    vfmadd231ps  (%rcx), %ymm15, %ymm2
    vfmadd231ps 32(%rcx), %ymm15, %ymm3
    addq $64, %r9
    addq $64, %rcx

    # Odd column
    vbroadcastss 4(%rdx, %rbp, 4), %ymm15
    vfmadd231ps   (%r9), %ymm15, %ymm4
    vfmadd231ps  32(%r9), %ymm15, %ymm5
    vfmadd231ps  (%rcx), %ymm15, %ymm6
    vfmadd231ps 32(%rcx), %ymm15, %ymm7
    addq $64, %r9
    addq $64, %rcx

    addq $2, %rbp
    cmpq %r8, %rbp
    jl .L_n_th16_r32_c2_ColLoop

    # Reduce into preloaded y accumulators and store
    vaddps %ymm0, %ymm4, %ymm4
    vaddps %ymm1, %ymm5, %ymm5
    vaddps %ymm2, %ymm6, %ymm6
    vaddps %ymm3, %ymm7, %ymm7

    vmovaps %ymm4,    (%rdi)
    vmovaps %ymm5,  32(%rdi)
    vmovaps %ymm6,  64(%rdi)
    vmovaps %ymm7,  96(%rdi)

    addq $128, %rdi
    addq $128, %r10
    addq %r11, %rsi
    addq %r11, %rsi

    cmpq %rax, %rdi
    jl .L_n_th16_r32_c2_Rloop

    popq %rbp
    vzeroupper
    ret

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

    popq %rbp
    vzeroupper
    ret

s_fma_mv_t_th16:
    # dst = y + A^T * x.  A is rows x cols, TH=16.
    # rdi=dst, rsi=y, rdx=A, rcx=x, r8=rows, r9=cols
    # Processes 8 output y elements per outer iteration.
    # Inner loop processes 16 rows (1 tile) per iteration.
    # Stride = cols * 64

    pushq %r12
    pushq %r13

    # Remap arguments and keep y source pointer in r13
    movq %rsi, %r13
    movq %rdx, %rsi
    movq %rcx, %rdx
    movq %r8, %rcx
    movq %r9, %r8

    # Stride = cols * 64
    movq %r8, %r12
    shl $6, %r12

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

    popq %r13
    popq %r12
    vzeroupper
    ret

d_fma_mv_t_th8:
    # dst = y + A^T * x. A is rows x cols, TH=8, f64.
    # rdi=dst, rsi=y, rdx=A, rcx=x, r8=rows, r9=cols
    # Processes 8 output columns per outer iteration.

    pushq %r12
    pushq %r13

    movq %rsi, %r13
    movq %rdx, %rsi
    movq %rcx, %rdx
    movq %r8, %rcx
    movq %r9, %r8

    # Stride between vertical tiles = cols * TH * sizeof(f64).
    movq %r8, %r12
    shlq $6, %r12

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

    popq %r13
    popq %r12
    vzeroupper
    ret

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

.L_d_n_th8_c4_Done:

    popq %r13
    popq %r12
    popq %rbp
    vzeroupper
    ret

    .section .note.GNU-stack,"",@progbits
