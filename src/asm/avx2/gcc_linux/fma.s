.section .text
    .global crunchaway 
    .type crunchaway, @function
crunchaway:
    movq $0, %rsi
    # Zero all 16 YMM registers
    vxorps %ymm0, %ymm0, %ymm0
    vxorps %ymm1, %ymm1, %ymm1
    vxorps %ymm2, %ymm2, %ymm2
    vxorps %ymm3, %ymm3, %ymm3
    vxorps %ymm4, %ymm4, %ymm4
    vxorps %ymm5, %ymm5, %ymm5
    vxorps %ymm6, %ymm6, %ymm6
    vxorps %ymm7, %ymm7, %ymm7
    vxorps %ymm8, %ymm8, %ymm8
    vxorps %ymm9, %ymm9, %ymm9
    vxorps %ymm10, %ymm10, %ymm10
    vxorps %ymm11, %ymm11, %ymm11
    vxorps %ymm12, %ymm12, %ymm12
    vxorps %ymm13, %ymm13, %ymm13
    vxorps %ymm14, %ymm14, %ymm14
    vxorps %ymm15, %ymm15, %ymm15
    .p2align 4
.Lloop:
    # 16 independent FMAs
    vfmadd231ps %ymm0, %ymm0, %ymm0
    vfmadd231ps %ymm1, %ymm1, %ymm1
    vfmadd231ps %ymm2, %ymm2, %ymm2
    vfmadd231ps %ymm3, %ymm3, %ymm3
    vfmadd231ps %ymm4, %ymm4, %ymm4
    vfmadd231ps %ymm5, %ymm5, %ymm5
    vfmadd231ps %ymm6, %ymm6, %ymm6
    vfmadd231ps %ymm7, %ymm7, %ymm7
    vfmadd231ps %ymm8, %ymm8, %ymm8
    vfmadd231ps %ymm9, %ymm9, %ymm9
    vfmadd231ps %ymm10, %ymm10, %ymm10
    vfmadd231ps %ymm11, %ymm11, %ymm11
    vfmadd231ps %ymm12, %ymm12, %ymm12
    vfmadd231ps %ymm13, %ymm13, %ymm13
    vfmadd231ps %ymm14, %ymm14, %ymm14
    vfmadd231ps %ymm15, %ymm15, %ymm15
    
    addq    $128, %rsi      # 16 FMAs * 8 = 128 scalar FMAs
    cmpq    %rsi, %rdi
    jne     .Lloop
    vzeroupper
    ret
    .size crunchaway, .-crunchaway
    .section .note.GNU-stack,"",@progbits
