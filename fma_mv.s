.section .text
    .global fma_mv_rpm 
    .type fma_mv_rpm, @function
fma_mv_rpm_minimal_sw_pipeline:
    @ y, A, x, n
    @ store 256b-wide vertical stride in r8
    movq rcx, r8
    shl r8, 8 
    @ Store pointer to end of y in rax
    movq rdi, rax
    addq r8, rax
    .p2align 4

    @ Loop over rows
.Rloop:
    @ Pointer to the horizontal tile of A
    movq rsi, r9

    @ Pointer to x
    movq rdx, r11

    @ Set column counter to 0
    movq $0, r10

    @ zero out the accumulators
    vxorps %ymm0, %ymm0, %ymm0
    vxorps %ymm1, %ymm1, %ymm1
    vxorps %ymm2, %ymm2, %ymm2
    vxorps %ymm3, %ymm3, %ymm3
    vxorps %ymm4, %ymm4, %ymm4
    vxorps %ymm5, %ymm5, %ymm5
    vxorps %ymm6, %ymm6, %ymm6
    vxorps %ymm7, %ymm7, %ymm7

    @ Loop over columns
.Cloop:
    @ Load x and tile of A 
    @ (pipelined due to lack of registers)
    vmovups (%r11), %ymm8
    vmovups (%r9), %ymm9
    vmovups 32(%r9), %ymm10
    vmovups 64(%r9), %ymm11
    vmovups 96(%r9), %ymm12

    @ Compute (accumulate 8-wide)
    vfmadd231ps %ymm0, %ymm8, %ymm9
    vfmadd231ps %ymm1, %ymm8, %ymm10
    vfmadd231ps %ymm2, %ymm8, %ymm11
    vfmadd231ps %ymm3, %ymm8, %ymm12

    @ Continue loading
    vmovups 128(%r9), %ymm9
    vmovups 160(%r9), %ymm10
    vmovups 192(%r9), %ymm11
    vmovups 224(%r9), %ymm12

    @ Compute (accumulate 8-wide)
    vfmadd231ps %ymm4, %ymm8, %ymm9
    vfmadd231ps %ymm5, %ymm8, %ymm10
    vfmadd231ps %ymm6, %ymm8, %ymm11
    vfmadd231ps %ymm7, %ymm8, %ymm12

    @ Increment pointers/counters
    addq r8, r9
    addq $1, r10
    addq $32, r11
    @ Continue iterating if col_counter < n
    cmpq %r10, %rcx
    jne .Cloop

    @ Column loop epilogue starts here. 
    @ Perform reduction
    @ 128 bit red.
    vextractf128 %ymm8, %ymm0, 1
    vaddps %ymm0, %ymm0, %ymm8
    vextractf128 %ymm9, %ymm1, 1
    vaddps %ymm1, %ymm1, %ymm9
    vextractf128 %ymm10, %ymm2, 1
    vaddps %ymm2, %ymm2, %ymm10
    vextractf128 %ymm11, %ymm3, 1
    vaddps %ymm3, %ymm3, %ymm11
    vextractf128 %ymm12, %ymm4, 1
    vaddps %ymm4, %ymm4, %ymm12
    vextractf128 %ymm13, %ymm5, 1
    vaddps %ymm5, %ymm5, %ymm13
    vextractf128 %ymm14, %ymm6, 1
    vaddps %ymm6, %ymm6, %ymm14
    vextractf128 %ymm15, %ymm7, 1
    vaddps %ymm7, %ymm7, %ymm15
 
    @ 64 bit red
    vmovhlps %xmm8, %xmm8, %xmm0
    vaddps %xmm0, %xmm0, %xmm8
    vmovhlps %xmm9, %xmm9, %xmm1
    vaddps %xmm1, %xmm1, %xmm9
    vmovhlps %xmm10, %xmm10, %xmm2
    vaddps %xmm2, %xmm2, %xmm10
    vmovhlps %xmm11, %xmm11, %xmm3
    vaddps %xmm3, %xmm3, %xmm11
    vmovhlps %xmm12, %xmm12, %xmm4
    vaddps %xmm4, %xmm4, %xmm12
    vmovhlps %xmm13, %xmm13, %xmm5
    vaddps %xmm5, %xmm5, %xmm13
    vmovhlps %xmm14, %xmm14, %xmm6
    vaddps %xmm6, %xmm6, %xmm14
    vmovhlps %xmm15, %xmm15, %xmm7
    vaddps %xmm7, %xmm7, %xmm15

    @ Final 32 bit red (pipelined loads)
    vshufps %xmm8, %xmm0, %xmm0, @0x55
    vaddss %xmm0, %xmm0, %xmm8
    vmovuss (%rdi), %xmm8
    vshufps %xmm9, %xmm1, %xmm1, @0x55
    vaddss %xmm1, %xmm1, %xmm9
    vmovuss 4(%rdi), %xmm9
    vshufps %xmm10, %xmm2, %xmm2, @0x55
    vaddss %xmm2, %xmm2, %xmm10
    vmovuss 8(%rdi), %xmm10
    vshufps %xmm11, %xmm3, %xmm3, @0x55
    vaddss %xmm3, %xmm3, %xmm11
    vmovuss 12(%rdi), %xmm11
    vshufps %xmm12, %xmm4, %xmm4, @0x55
    vaddss %xmm4, %xmm4, %xmm12
    vmovuss 16(%rdi), %xmm12
    vshufps xmm13, %xmm5, %xmm5, @0x55
    vaddss %xmm5, %xmm5, %xmm13
    vmovuss 20(%rdi), %xmm13
    vshufps %xmm14, %xmm6, %xmm6, @0x55
    vaddss %xmm6, %xmm6, %xmm14
    vmovuss 24(%rdi), %xmm14
    vshufps %xmm15, %xmm7, %xmm7, @0x55
    vaddss %xmm7, %xmm7, %xmm15
    vmovuss 28(%rdi), %xmm15
 
    @ Add and store in y 
    vaddss %xmm0, %xmm0, %xmm8
    vaddss %xmm1, %xmm1, %xmm9
    vaddss %xmm2, %xmm2, %xmm10
    vaddss %xmm3, %xmm3, %xmm11
    vaddss %xmm4, %xmm4, %xmm12
    vaddss %xmm5, %xmm5, %xmm13
    vaddss %xmm6, %xmm6, %xmm14
    vaddss %xmm7, %xmm7, %xmm15

    vmovuss %xmm0, (%rdi)
    vmovuss %xmm1, 4(%rdi)
    vmovuss %xmm2, 8(%rdi)
    vmovuss %xmm3, 12(%rdi)
    vmovuss %xmm4, 16(%rdi)
    vmovuss %xmm5, 20(%rdi)
    vmovuss %xmm6, 24(%rdi)
    vmovuss %xmm7, 28(%rdi)

    @ Increment row counters/pointer
    addq $32, rdi @ y += 8 * sizeof(f32)
    addq $256, rsi @ A += 8x8 * sizeof(f32)
    @ Continue iterating if y < y_end
    cmpq %rdi, %rax
    jne .Rloop
    ret
    .size fma_mv_rpm, .-fma_mv_rpm
    .section .note.GNU-stack,"",@progbits