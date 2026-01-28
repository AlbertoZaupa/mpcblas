.section .text
.global cholesky_asm_8x8
.global cholesky_rank8_update
.type cholesky_asm_8x8, @function
.type cholesky_rank8_update, @function

cholesky_asm_8x8:
	endbr64
	vmovss	(%rsi), %xmm0
	vmovss	.LC0(%rip), %xmm3
	vmovss	.LC1(%rip), %xmm2
	vmovups	32(%rsi), %ymm6
	vrsqrtss	%xmm0, %xmm0, %xmm4
	vmovups	64(%rsi), %ymm9
	vmovups	96(%rsi), %ymm8
	vmovups	128(%rsi), %ymm10
	vmovups	160(%rsi), %ymm11
	vmovups	192(%rsi), %ymm12
	vmovups	224(%rsi), %ymm5
	vmulss	%xmm0, %xmm4, %xmm1
	vmulss	%xmm2, %xmm4, %xmm7
	vfmadd132ss	%xmm4, %xmm3, %xmm1
	vmulss	%xmm7, %xmm1, %xmm13
	vbroadcastss	%xmm13, %ymm14
	vmulps	(%rsi), %ymm14, %ymm15
	vpermilps	$85, %ymm15, %ymm0
	vmovups	%ymm15, (%rdi)
	vperm2f128	$0, %ymm0, %ymm0, %ymm7
	vmovss	%xmm13, (%rdi)
	vfnmadd132ps	%ymm15, %ymm6, %ymm7
	vpermilps	$170, %ymm15, %ymm6
	vperm2f128	$0, %ymm6, %ymm6, %ymm13
	vfnmadd132ps	%ymm15, %ymm9, %ymm13
	vpermilps	$255, %ymm15, %ymm9
	vperm2f128	$0, %ymm9, %ymm9, %ymm14
	vfnmadd132ps	%ymm15, %ymm8, %ymm14
	vpermilps	$0, %ymm15, %ymm8
	vshufps	$85, %xmm7, %xmm7, %xmm1
	vrsqrtss	%xmm1, %xmm1, %xmm6
	vperm2f128	$17, %ymm8, %ymm8, %ymm0
	vfnmadd132ps	%ymm15, %ymm10, %ymm0
	vpermilps	$85, %ymm15, %ymm10
	vperm2f128	$17, %ymm10, %ymm10, %ymm10
	vmulss	%xmm1, %xmm6, %xmm9
	vfnmadd132ps	%ymm15, %ymm11, %ymm10
	vpermilps	$170, %ymm15, %ymm11
	vmulss	%xmm2, %xmm6, %xmm8
	vperm2f128	$17, %ymm11, %ymm11, %ymm11
	vfnmadd132ps	%ymm15, %ymm12, %ymm11
	vpermilps	$255, %ymm15, %ymm12
	vperm2f128	$17, %ymm12, %ymm12, %ymm4
	vfnmadd132ps	%ymm4, %ymm5, %ymm15
	vfmadd132ss	%xmm6, %xmm3, %xmm9
	vmulss	%xmm8, %xmm9, %xmm12
	vbroadcastss	%xmm12, %ymm4
	vmulps	%ymm7, %ymm4, %ymm1
	vpermilps	$170, %ymm1, %ymm7
	vmovups	%ymm1, 32(%rdi)
	vmovss	%xmm12, 36(%rdi)
	vperm2f128	$0, %ymm7, %ymm7, %ymm12
	vfnmadd132ps	%ymm1, %ymm13, %ymm12
	vpermilps	$255, %ymm1, %ymm13
	vperm2f128	$0, %ymm13, %ymm13, %ymm6
	vfnmadd132ps	%ymm1, %ymm14, %ymm6
	vpermilps	$0, %ymm1, %ymm14
	vperm2f128	$17, %ymm14, %ymm14, %ymm9
	vfnmadd132ps	%ymm1, %ymm0, %ymm9
	vpermilps	$85, %ymm1, %ymm0
	vunpckhps	%xmm12, %xmm12, %xmm4
	vperm2f128	$17, %ymm0, %ymm0, %ymm8
	vrsqrtss	%xmm4, %xmm4, %xmm7
	vfnmadd132ps	%ymm1, %ymm10, %ymm8
	vpermilps	$170, %ymm1, %ymm10
	vperm2f128	$17, %ymm10, %ymm10, %ymm13
	vfnmadd132ps	%ymm1, %ymm11, %ymm13
	vpermilps	$255, %ymm1, %ymm11
	vmulss	%xmm4, %xmm7, %xmm14
	vperm2f128	$17, %ymm11, %ymm11, %ymm5
	vmulss	%xmm2, %xmm7, %xmm0
	vfnmadd132ps	%ymm5, %ymm15, %ymm1
	vfmadd132ss	%xmm7, %xmm3, %xmm14
	vmulss	%xmm0, %xmm14, %xmm10
	vbroadcastss	%xmm10, %ymm11
	vmulps	%ymm12, %ymm11, %ymm12
	vpermilps	$255, %ymm12, %ymm5
	vmovups	%ymm12, 64(%rdi)
	vperm2f128	$0, %ymm5, %ymm5, %ymm15
	vmovss	%xmm10, 72(%rdi)
	vfnmadd132ps	%ymm12, %ymm6, %ymm15
	vpermilps	$0, %ymm12, %ymm6
	vperm2f128	$17, %ymm6, %ymm6, %ymm14
	vfnmadd132ps	%ymm12, %ymm9, %ymm14
	vpermilps	$85, %ymm12, %ymm9
	vperm2f128	$17, %ymm9, %ymm9, %ymm0
	vfnmadd132ps	%ymm12, %ymm8, %ymm0
	vpermilps	$170, %ymm12, %ymm8
	vshufps	$255, %xmm15, %xmm15, %xmm7
	vrsqrtss	%xmm7, %xmm7, %xmm11
	vperm2f128	$17, %ymm8, %ymm8, %ymm10
	vfnmadd132ps	%ymm12, %ymm13, %ymm10
	vpermilps	$255, %ymm12, %ymm13
	vperm2f128	$17, %ymm13, %ymm13, %ymm4
	vmulss	%xmm7, %xmm11, %xmm6
	vfnmadd132ps	%ymm4, %ymm1, %ymm12
	vmulss	%xmm2, %xmm11, %xmm5
	vfmadd132ss	%xmm11, %xmm3, %xmm6
	vmulss	%xmm5, %xmm6, %xmm9
	vbroadcastss	%xmm9, %ymm8
	vmulps	%ymm15, %ymm8, %ymm15
	vpermilps	$0, %ymm15, %ymm13
	vmovups	%ymm15, 96(%rdi)
	vperm2f128	$17, %ymm13, %ymm13, %ymm1
	vmovss	%xmm9, 108(%rdi)
	vfnmadd132ps	%ymm15, %ymm14, %ymm1
	vpermilps	$85, %ymm15, %ymm14
	vperm2f128	$17, %ymm14, %ymm14, %ymm11
	vfnmadd132ps	%ymm15, %ymm0, %ymm11
	vpermilps	$170, %ymm15, %ymm0
	vperm2f128	$17, %ymm0, %ymm0, %ymm5
	vfnmadd132ps	%ymm15, %ymm10, %ymm5
	vpermilps	$255, %ymm15, %ymm10
	vperm2f128	$17, %ymm10, %ymm10, %ymm4
	vfnmadd132ps	%ymm4, %ymm12, %ymm15
	vextractf128	$0x1, %ymm1, %xmm12
	vrsqrtss	%xmm12, %xmm12, %xmm7
	vmulss	%xmm12, %xmm7, %xmm6
	vmulss	%xmm2, %xmm7, %xmm9
	vfmadd132ss	%xmm7, %xmm3, %xmm6
	vmulss	%xmm9, %xmm6, %xmm8
	vbroadcastss	%xmm8, %ymm13
	vmulps	%ymm1, %ymm13, %ymm14
	vpermilps	$85, %ymm14, %ymm1
	vpermilps	$255, %ymm14, %ymm0
	vmovups	%ymm14, 128(%rdi)
	vperm2f128	$17, %ymm1, %ymm1, %ymm10
	vmovss	%xmm8, 144(%rdi)
	vfnmadd132ps	%ymm14, %ymm11, %ymm10
	vpermilps	$170, %ymm14, %ymm11
	vperm2f128	$17, %ymm11, %ymm11, %ymm4
	vfnmadd132ps	%ymm14, %ymm5, %ymm4
	vperm2f128	$17, %ymm0, %ymm0, %ymm5
	vfnmadd132ps	%ymm5, %ymm15, %ymm14
	vextractf128	$0x1, %ymm10, %xmm15
	vshufps	$85, %xmm15, %xmm15, %xmm12
	vrsqrtss	%xmm12, %xmm12, %xmm7
	vmulss	%xmm12, %xmm7, %xmm6
	vmulss	%xmm2, %xmm7, %xmm9
	vfmadd132ss	%xmm7, %xmm3, %xmm6
	vmulss	%xmm9, %xmm6, %xmm8
	vbroadcastss	%xmm8, %ymm13
	vmulps	%ymm10, %ymm13, %ymm1
	vpermilps	$170, %ymm1, %ymm10
	vmovups	%ymm1, 160(%rdi)
	vperm2f128	$17, %ymm10, %ymm10, %ymm11
	vmovss	%xmm8, 180(%rdi)
	vfnmadd132ps	%ymm1, %ymm4, %ymm11
	vpermilps	$255, %ymm1, %ymm4
	vperm2f128	$17, %ymm4, %ymm4, %ymm0
	vfnmadd132ps	%ymm0, %ymm14, %ymm1
	vextractf128	$0x1, %ymm11, %xmm14
	vunpckhps	%xmm14, %xmm14, %xmm5
	vrsqrtss	%xmm5, %xmm5, %xmm15
	vmulss	%xmm5, %xmm15, %xmm12
	vmulss	%xmm2, %xmm15, %xmm7
	vfmadd132ss	%xmm15, %xmm3, %xmm12
	vmulss	%xmm7, %xmm12, %xmm6
	vbroadcastss	%xmm6, %ymm9
	vmulps	%ymm11, %ymm9, %ymm8
	vpermilps	$255, %ymm8, %ymm13
	vmovups	%ymm8, 192(%rdi)
	vperm2f128	$17, %ymm13, %ymm13, %ymm10
	vmovss	%xmm6, 216(%rdi)
	vfnmadd132ps	%ymm10, %ymm1, %ymm8
	vextractf128	$0x1, %ymm8, %xmm1
	vshufps	$255, %xmm1, %xmm1, %xmm11
	vrsqrtss	%xmm11, %xmm11, %xmm4
	vmulss	%xmm11, %xmm4, %xmm0
	vfmadd132ss	%xmm4, %xmm3, %xmm0
	vmulss	%xmm2, %xmm4, %xmm3
	vmulss	%xmm3, %xmm0, %xmm2
	vbroadcastss	%xmm2, %ymm14
	vmulps	%ymm8, %ymm14, %ymm5
	vmovups	%ymm5, 224(%rdi)
	vmovss	%xmm2, 252(%rdi)
	vzeroupper
	ret

.size cholesky_asm_8x8, .-cholesky_asm_8x8

.section .rodata.cst4,"aM",@progbits,4
.align 4
.LC0:
	.long	-1069547520
.align 4
.LC1:
	.long	-1090519040

.section .text
cholesky_rank8_update:
    # Arguments:
    # rdi = L_start, rsi = P_start, rdx = nb, rcx = stride
    shl $2, %rcx          
    mov %rdi, %rax
    mov %rax, %r10        
    mov %rsi, %r11
    xor %r8, %r8          # j = 0
.Loop_j:
    cmp %rdx, %r8
    jge .End
    mov %rax, %rsi        # rsi = L_k pointer
    mov %r11, %rdi        # rdi = P_j,k pointer
    xor %r9, %r9          # k = 0
.Loop_k:
    cmp %r8, %r9
    jg .End_k

    # Load 8x8 block of P_j,k
    vmovaps (%rdi), %ymm0
    vmovaps 32(%rdi), %ymm1
    vmovaps 64(%rdi), %ymm2
    vmovaps 96(%rdi), %ymm3
    vmovaps 128(%rdi), %ymm4
    vmovaps 160(%rdi), %ymm5
    vmovaps 192(%rdi), %ymm6
    vmovaps 224(%rdi), %ymm7

    # Rank-8 Update Loop
    # z = 0
    vmovaps (%r10), %ymm8
    vbroadcastss (%rsi), %ymm9;      vfnmadd231ps %ymm8, %ymm9, %ymm0
    vbroadcastss 4(%rsi), %ymm9;     vfnmadd231ps %ymm8, %ymm9, %ymm1
    vbroadcastss 8(%rsi), %ymm9;     vfnmadd231ps %ymm8, %ymm9, %ymm2
    vbroadcastss 12(%rsi), %ymm9;    vfnmadd231ps %ymm8, %ymm9, %ymm3
    vbroadcastss 16(%rsi), %ymm9;    vfnmadd231ps %ymm8, %ymm9, %ymm4
    vbroadcastss 20(%rsi), %ymm9;    vfnmadd231ps %ymm8, %ymm9, %ymm5
    vbroadcastss 24(%rsi), %ymm9;    vfnmadd231ps %ymm8, %ymm9, %ymm6
    vbroadcastss 28(%rsi), %ymm9;    vfnmadd231ps %ymm8, %ymm9, %ymm7

    # z = 1 (offset 32)
    vmovaps 32(%r10), %ymm8
    vbroadcastss 32(%rsi), %ymm9;    vfnmadd231ps %ymm8, %ymm9, %ymm0
    vbroadcastss 36(%rsi), %ymm9;    vfnmadd231ps %ymm8, %ymm9, %ymm1
    vbroadcastss 40(%rsi), %ymm9;    vfnmadd231ps %ymm8, %ymm9, %ymm2
    vbroadcastss 44(%rsi), %ymm9;    vfnmadd231ps %ymm8, %ymm9, %ymm3
    vbroadcastss 48(%rsi), %ymm9;    vfnmadd231ps %ymm8, %ymm9, %ymm4
    vbroadcastss 52(%rsi), %ymm9;    vfnmadd231ps %ymm8, %ymm9, %ymm5
    vbroadcastss 56(%rsi), %ymm9;    vfnmadd231ps %ymm8, %ymm9, %ymm6
    vbroadcastss 60(%rsi), %ymm9;    vfnmadd231ps %ymm8, %ymm9, %ymm7

    # z = 2
    vmovaps 64(%r10), %ymm8
    vbroadcastss 64(%rsi), %ymm9;    vfnmadd231ps %ymm8, %ymm9, %ymm0
    vbroadcastss 68(%rsi), %ymm9;    vfnmadd231ps %ymm8, %ymm9, %ymm1
    vbroadcastss 72(%rsi), %ymm9;    vfnmadd231ps %ymm8, %ymm9, %ymm2
    vbroadcastss 76(%rsi), %ymm9;    vfnmadd231ps %ymm8, %ymm9, %ymm3
    vbroadcastss 80(%rsi), %ymm9;    vfnmadd231ps %ymm8, %ymm9, %ymm4
    vbroadcastss 84(%rsi), %ymm9;    vfnmadd231ps %ymm8, %ymm9, %ymm5
    vbroadcastss 88(%rsi), %ymm9;    vfnmadd231ps %ymm8, %ymm9, %ymm6
    vbroadcastss 92(%rsi), %ymm9;    vfnmadd231ps %ymm8, %ymm9, %ymm7

    # z = 3
    vmovaps 96(%r10), %ymm8
    vbroadcastss 96(%rsi), %ymm9;    vfnmadd231ps %ymm8, %ymm9, %ymm0
    vbroadcastss 100(%rsi), %ymm9;   vfnmadd231ps %ymm8, %ymm9, %ymm1
    vbroadcastss 104(%rsi), %ymm9;   vfnmadd231ps %ymm8, %ymm9, %ymm2
    vbroadcastss 108(%rsi), %ymm9;   vfnmadd231ps %ymm8, %ymm9, %ymm3
    vbroadcastss 112(%rsi), %ymm9;   vfnmadd231ps %ymm8, %ymm9, %ymm4
    vbroadcastss 116(%rsi), %ymm9;   vfnmadd231ps %ymm8, %ymm9, %ymm5
    vbroadcastss 120(%rsi), %ymm9;   vfnmadd231ps %ymm8, %ymm9, %ymm6
    vbroadcastss 124(%rsi), %ymm9;   vfnmadd231ps %ymm8, %ymm9, %ymm7

    # z = 4
    vmovaps 128(%r10), %ymm8
    vbroadcastss 128(%rsi), %ymm9;   vfnmadd231ps %ymm8, %ymm9, %ymm0
    vbroadcastss 132(%rsi), %ymm9;   vfnmadd231ps %ymm8, %ymm9, %ymm1
    vbroadcastss 136(%rsi), %ymm9;   vfnmadd231ps %ymm8, %ymm9, %ymm2
    vbroadcastss 140(%rsi), %ymm9;   vfnmadd231ps %ymm8, %ymm9, %ymm3
    vbroadcastss 144(%rsi), %ymm9;   vfnmadd231ps %ymm8, %ymm9, %ymm4
    vbroadcastss 148(%rsi), %ymm9;   vfnmadd231ps %ymm8, %ymm9, %ymm5
    vbroadcastss 152(%rsi), %ymm9;   vfnmadd231ps %ymm8, %ymm9, %ymm6
    vbroadcastss 156(%rsi), %ymm9;   vfnmadd231ps %ymm8, %ymm9, %ymm7

    # z = 5
    vmovaps 160(%r10), %ymm8
    vbroadcastss 160(%rsi), %ymm9;   vfnmadd231ps %ymm8, %ymm9, %ymm0
    vbroadcastss 164(%rsi), %ymm9;   vfnmadd231ps %ymm8, %ymm9, %ymm1
    vbroadcastss 168(%rsi), %ymm9;   vfnmadd231ps %ymm8, %ymm9, %ymm2
    vbroadcastss 172(%rsi), %ymm9;   vfnmadd231ps %ymm8, %ymm9, %ymm3
    vbroadcastss 176(%rsi), %ymm9;   vfnmadd231ps %ymm8, %ymm9, %ymm4
    vbroadcastss 180(%rsi), %ymm9;   vfnmadd231ps %ymm8, %ymm9, %ymm5
    vbroadcastss 184(%rsi), %ymm9;   vfnmadd231ps %ymm8, %ymm9, %ymm6
    vbroadcastss 188(%rsi), %ymm9;   vfnmadd231ps %ymm8, %ymm9, %ymm7

    # z = 6
    vmovaps 192(%r10), %ymm8
    vbroadcastss 192(%rsi), %ymm9;   vfnmadd231ps %ymm8, %ymm9, %ymm0
    vbroadcastss 196(%rsi), %ymm9;   vfnmadd231ps %ymm8, %ymm9, %ymm1
    vbroadcastss 200(%rsi), %ymm9;   vfnmadd231ps %ymm8, %ymm9, %ymm2
    vbroadcastss 204(%rsi), %ymm9;   vfnmadd231ps %ymm8, %ymm9, %ymm3
    vbroadcastss 208(%rsi), %ymm9;   vfnmadd231ps %ymm8, %ymm9, %ymm4
    vbroadcastss 212(%rsi), %ymm9;   vfnmadd231ps %ymm8, %ymm9, %ymm5
    vbroadcastss 216(%rsi), %ymm9;   vfnmadd231ps %ymm8, %ymm9, %ymm6
    vbroadcastss 220(%rsi), %ymm9;   vfnmadd231ps %ymm8, %ymm9, %ymm7

    # z = 7
    vmovaps 224(%r10), %ymm8
    vbroadcastss 224(%rsi), %ymm9;   vfnmadd231ps %ymm8, %ymm9, %ymm0
    vbroadcastss 228(%rsi), %ymm9;   vfnmadd231ps %ymm8, %ymm9, %ymm1
    vbroadcastss 232(%rsi), %ymm9;   vfnmadd231ps %ymm8, %ymm9, %ymm2
    vbroadcastss 236(%rsi), %ymm9;   vfnmadd231ps %ymm8, %ymm9, %ymm3
    vbroadcastss 240(%rsi), %ymm9;   vfnmadd231ps %ymm8, %ymm9, %ymm4
    vbroadcastss 244(%rsi), %ymm9;   vfnmadd231ps %ymm8, %ymm9, %ymm5
    vbroadcastss 248(%rsi), %ymm9;   vfnmadd231ps %ymm8, %ymm9, %ymm6
    vbroadcastss 252(%rsi), %ymm9;   vfnmadd231ps %ymm8, %ymm9, %ymm7

    # Store updated P block
    vmovaps %ymm0, (%rdi)
    vmovaps %ymm1, 32(%rdi)
    vmovaps %ymm2, 64(%rdi)
    vmovaps %ymm3, 96(%rdi)
    vmovaps %ymm4, 128(%rdi)
    vmovaps %ymm5, 160(%rdi)
    vmovaps %ymm6, 192(%rdi)
    vmovaps %ymm7, 224(%rdi)

    # Advance
    add %rcx, %rsi
    add $256, %rdi
    inc %r9
    jmp .Loop_k

.End_k:
    add %rcx, %r10
    add %rcx, %r11
    inc %r8
    jmp .Loop_j

.End:
    vzeroupper
    ret

.size cholesky_rank8_update, .-cholesky_rank8_update
.section .note.GNU-stack,"",@progbits
