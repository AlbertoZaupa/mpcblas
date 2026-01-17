.section .rodata
    .align 32
    idx_lane0: .long 0, 0, 0, 0, 0, 0, 0, 0
    idx_lane1: .long 1, 1, 1, 1, 1, 1, 1, 1
    idx_lane2: .long 2, 2, 2, 2, 2, 2, 2, 2
    idx_lane3: .long 3, 3, 3, 3, 3, 3, 3, 3
    idx_lane4: .long 4, 4, 4, 4, 4, 4, 4, 4
    idx_lane5: .long 5, 5, 5, 5, 5, 5, 5, 5
    idx_lane6: .long 6, 6, 6, 6, 6, 6, 6, 6
    idx_lane7: .long 7, 7, 7, 7, 7, 7, 7, 7
.section .text
    .global fma_mv_rpm
    .global fma_mv_cpm
    .type fma_mv_rpm, @function
    .type fma_mv_cpm, @function
fma_mv_rpm:
    # Arguments: y, A, x, n

    # store 256b-wide vertical stride in r8
    movq %rcx, %r8
    shl $5, %r8

    # Store pointer to end of y in rax
    movq %rdi, %rax
    movq %rcx, %r9
    shl $2, %r9
    addq %r9, %rax

    # Loop over rows
    .p2align 4
.Rloop0:
    # Pointer A + row_idx * (8*8 * sizeof(f32))
    movq %rsi, %r9

    # Pointer to x
    movq %rdx, %r11

    # Set column counter to 0
    movq $0, %r10

    # zero out the accumulators
    vxorps %ymm0, %ymm0, %ymm0
    vxorps %ymm1, %ymm1, %ymm1
    vxorps %ymm2, %ymm2, %ymm2
    vxorps %ymm3, %ymm3, %ymm3
    vxorps %ymm4, %ymm4, %ymm4
    vxorps %ymm5, %ymm5, %ymm5
    vxorps %ymm6, %ymm6, %ymm6
    vxorps %ymm7, %ymm7, %ymm7

    # Loop over columns
    .p2align 4
.Cloop0:
    # Load x and tile of A, peform fmas
    # (lightly pipelined due to lack of registers)
    vmovups (%r11), %ymm8
    vfmadd231ps   (%r9), %ymm8, %ymm0
    vfmadd231ps  32(%r9), %ymm8, %ymm1
    vfmadd231ps  64(%r9), %ymm8, %ymm2
    vfmadd231ps  96(%r9), %ymm8, %ymm3
    vfmadd231ps 128(%r9), %ymm8, %ymm4
    vfmadd231ps 160(%r9), %ymm8, %ymm5
    vfmadd231ps 192(%r9), %ymm8, %ymm6
    vfmadd231ps 224(%r9), %ymm8, %ymm7
    addq %r8, %r9 # A_Cloop +=  n * (8*8 * sizeof(f32))

    vmovups 32(%r11), %ymm8
    vfmadd231ps   (%r9), %ymm8, %ymm0
    vfmadd231ps  32(%r9), %ymm8, %ymm1
    vfmadd231ps  64(%r9), %ymm8, %ymm2
    vfmadd231ps  96(%r9), %ymm8, %ymm3
    vfmadd231ps 128(%r9), %ymm8, %ymm4
    vfmadd231ps 160(%r9), %ymm8, %ymm5
    vfmadd231ps 192(%r9), %ymm8, %ymm6
    vfmadd231ps 224(%r9), %ymm8, %ymm7
    addq %r8, %r9 # A_Cloop +=  n * (8*8 * sizeof(f32))

    vmovups 64(%r11), %ymm8
    vfmadd231ps   (%r9), %ymm8, %ymm0
    vfmadd231ps  32(%r9), %ymm8, %ymm1
    vfmadd231ps  64(%r9), %ymm8, %ymm2
    vfmadd231ps  96(%r9), %ymm8, %ymm3
    vfmadd231ps 128(%r9), %ymm8, %ymm4
    vfmadd231ps 160(%r9), %ymm8, %ymm5
    vfmadd231ps 192(%r9), %ymm8, %ymm6
    vfmadd231ps 224(%r9), %ymm8, %ymm7
    addq %r8, %r9 # A_Cloop +=  n * (8*8 * sizeof(f32))

    vmovups 96(%r11), %ymm8
    vfmadd231ps   (%r9), %ymm8, %ymm0
    vfmadd231ps  32(%r9), %ymm8, %ymm1
    vfmadd231ps  64(%r9), %ymm8, %ymm2
    vfmadd231ps  96(%r9), %ymm8, %ymm3
    vfmadd231ps 128(%r9), %ymm8, %ymm4
    vfmadd231ps 160(%r9), %ymm8, %ymm5
    vfmadd231ps 192(%r9), %ymm8, %ymm6
    vfmadd231ps 224(%r9), %ymm8, %ymm7
    addq %r8, %r9 # A_Cloop +=  n * (8*8 * sizeof(f32))

    vmovups 128(%r11), %ymm8
    vfmadd231ps   (%r9), %ymm8, %ymm0
    vfmadd231ps  32(%r9), %ymm8, %ymm1
    vfmadd231ps  64(%r9), %ymm8, %ymm2
    vfmadd231ps  96(%r9), %ymm8, %ymm3
    vfmadd231ps 128(%r9), %ymm8, %ymm4
    vfmadd231ps 160(%r9), %ymm8, %ymm5
    vfmadd231ps 192(%r9), %ymm8, %ymm6
    vfmadd231ps 224(%r9), %ymm8, %ymm7
    addq %r8, %r9 # A_Cloop +=  n * (8*8 * sizeof(f32))

    vmovups 160(%r11), %ymm8
    vfmadd231ps   (%r9), %ymm8, %ymm0
    vfmadd231ps  32(%r9), %ymm8, %ymm1
    vfmadd231ps  64(%r9), %ymm8, %ymm2
    vfmadd231ps  96(%r9), %ymm8, %ymm3
    vfmadd231ps 128(%r9), %ymm8, %ymm4
    vfmadd231ps 160(%r9), %ymm8, %ymm5
    vfmadd231ps 192(%r9), %ymm8, %ymm6
    vfmadd231ps 224(%r9), %ymm8, %ymm7
    addq %r8, %r9 # A_Cloop +=  n * (8*8 * sizeof(f32))

    vmovups 192(%r11), %ymm8
    vfmadd231ps   (%r9), %ymm8, %ymm0
    vfmadd231ps  32(%r9), %ymm8, %ymm1
    vfmadd231ps  64(%r9), %ymm8, %ymm2
    vfmadd231ps  96(%r9), %ymm8, %ymm3
    vfmadd231ps 128(%r9), %ymm8, %ymm4
    vfmadd231ps 160(%r9), %ymm8, %ymm5
    vfmadd231ps 192(%r9), %ymm8, %ymm6
    vfmadd231ps 224(%r9), %ymm8, %ymm7
    addq %r8, %r9 # A_Cloop +=  n * (8*8 * sizeof(f32))

    vmovups 224(%r11), %ymm8
    vfmadd231ps   (%r9), %ymm8, %ymm0
    vfmadd231ps  32(%r9), %ymm8, %ymm1
    vfmadd231ps  64(%r9), %ymm8, %ymm2
    vfmadd231ps  96(%r9), %ymm8, %ymm3
    vfmadd231ps 128(%r9), %ymm8, %ymm4
    vfmadd231ps 160(%r9), %ymm8, %ymm5
    vfmadd231ps 192(%r9), %ymm8, %ymm6
    vfmadd231ps 224(%r9), %ymm8, %ymm7
    addq %r8, %r9 # A_Cloop +=  n * (8*8 * sizeof(f32))

    # Increment pointers/counters
    addq $64, %r10 # col_count += 8
    addq $256, %r11 # x_Cloop += 8 * sizeof(f32)
    # Continue iterating if col_counter < n
    cmpq %r10, %rcx
    jne .Cloop0

    # Column loop epilogue starts here. 
    # Perform reduction
    # 128 bit red.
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
 
    # 64 bit red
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

    # Final 32 bit red (pipelined loads)
    vshufps $0x55, %xmm0, %xmm0, %xmm8
    vaddss %xmm8, %xmm0, %xmm0
    vmovss (%rdi), %xmm8
    vshufps $0x55, %xmm1, %xmm1, %xmm9
    vaddss %xmm9, %xmm1, %xmm1
    vmovss 4(%rdi), %xmm9
    vshufps $0x55, %xmm2, %xmm2, %xmm10
    vaddss %xmm10, %xmm2, %xmm2
    vmovss 8(%rdi), %xmm10
    vshufps $0x55, %xmm3, %xmm3, %xmm11
    vaddss %xmm11, %xmm3, %xmm3
    vmovss 12(%rdi), %xmm11
    vshufps $0x55, %xmm4, %xmm4, %xmm12
    vaddss %xmm12, %xmm4, %xmm4
    vmovss 16(%rdi), %xmm12
    vshufps $0x55, %xmm5, %xmm5, %xmm13
    vaddss %xmm13, %xmm5, %xmm5
    vmovss 20(%rdi), %xmm13
    vshufps $0x55, %xmm6, %xmm6, %xmm14
    vaddss %xmm14, %xmm6, %xmm6
    vmovss 24(%rdi), %xmm14
    vshufps $0x55, %xmm7, %xmm7, %xmm15
    vaddss %xmm15, %xmm7, %xmm7
    vmovss 28(%rdi), %xmm15
 
    # Add and store in y 
    vaddss %xmm8, %xmm0, %xmm0
    vaddss %xmm9, %xmm1, %xmm1
    vaddss %xmm10, %xmm2, %xmm2
    vaddss %xmm11, %xmm3, %xmm3
    vaddss %xmm12, %xmm4, %xmm4
    vaddss %xmm13, %xmm5, %xmm5
    vaddss %xmm14, %xmm6, %xmm6
    vaddss %xmm15, %xmm7, %xmm7

    vmovss %xmm0, (%rdi)
    vmovss %xmm1, 4(%rdi)
    vmovss %xmm2, 8(%rdi)
    vmovss %xmm3, 12(%rdi)
    vmovss %xmm4, 16(%rdi)
    vmovss %xmm5, 20(%rdi)
    vmovss %xmm6, 24(%rdi)
    vmovss %xmm7, 28(%rdi)

    # Increment row counters/pointer
    addq $32, %rdi # y += 8 * sizeof(f32)
    addq $256, %rsi # A += 8*8 * sizeof(f32)
    # Continue iterating if y < y_end
    cmpq %rdi, %rax
    jne .Rloop0
    ret

fma_mv_cpm:
    # Arguments: y, A, x, n

    # Store pointer to end of y in rax
    movq %rdi, %rax
    movq %rcx, %r9
    shl $2, %r9
    addq %r9, %rax

    # Loop over rows
    .p2align 4
.Rloop1:
    # Pointer to x
    movq %rdx, %r11

    # Set column counter to 0
    movq $0, %r10

    # load y into the accumulators
    vmovups (%rdi), %ymm0
    vmovups 32(%rdi), %ymm1
    vmovups 64(%rdi), %ymm2
    vmovups 96(%rdi), %ymm3
    vmovups 128(%rdi), %ymm4
    vmovups 160(%rdi), %ymm5
    vmovups 192(%rdi), %ymm6
    vmovups 224(%rdi), %ymm7

    # Loop over columns
    .p2align 4
.Cloop1:
    # 0-th lane of x is loaded from memory and broadcasted.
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

    # 1-th lane of x is loaded from memory and broadcasted.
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

    # 2-th lane of x is loaded from memory and broadcasted.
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

    # 3-th lane of x is loaded from memory and broadcasted.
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

    # 4-th lane of x is loaded from memory and broadcasted.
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

    # 5-th lane of x is loaded from memory and broadcasted.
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

    # 6-th lane of x is loaded from memory and broadcasted.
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

    # 7-th lane of x is loaded from memory and broadcasted.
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
    addq $8, %r10 # col_count += 8
    addq $32, %r11 # x_Cloop += 8 * sizeof(f32)
    # Continue iterating if col_counter < n
    cmpq %r10, %rcx
    jne .Cloop1

    # Column loop epilogue starts here. 
    vmovups %ymm0, (%rdi)
    vmovups %ymm1, 32(%rdi)
    vmovups %ymm2, 64(%rdi)
    vmovups %ymm3, 96(%rdi)
    vmovups %ymm4, 128(%rdi)
    vmovups %ymm5, 160(%rdi)
    vmovups %ymm6, 192(%rdi)
    vmovups %ymm7, 224(%rdi)

    # Increment row counters/pointer
    addq $256, %rdi # y += 64 * sizeof(f32)
    # Continue iterating if y < y_end
    cmpq %rdi, %rax
    jne .Rloop1
    ret

    .size fma_mv_rpm, .-fma_mv_rpm
    .size fma_mv_cmp, .-fma_mv_cpm
    .section .note.GNU-stack,"",@progbits
