.section .text
    .global memread
    .type memread, @function

memread:
    addq    %rdi, %rsi
    .p2align 4
.Lloop:
    vmovups (%rdi), %ymm0
    vmovups 32(%rdi), %ymm0
    vmovups 64(%rdi), %ymm0
    vmovups 96(%rdi), %ymm0
    vmovups 128(%rdi), %ymm0
    vmovups 160(%rdi), %ymm0
    vmovups 192(%rdi), %ymm0
    vmovups 224(%rdi), %ymm0
    addq    $256, %rdi
    cmpq    %rsi, %rdi
    jne     .Lloop
    vzeroupper
    ret
    .size memread, .-memread
    .section .note.GNU-stack,"",@progbits
