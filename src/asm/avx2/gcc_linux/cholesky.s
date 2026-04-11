.section .text
.global s_cholesky_asm_8x8
.global s_cholesky_rank8_update
.type s_cholesky_asm_8x8, @function
.type s_cholesky_rank8_update, @function

s_cholesky_asm_8x8:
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

.size s_cholesky_asm_8x8, .-s_cholesky_asm_8x8

.section .rodata.cst4,"aM",@progbits,4
.align 4
.LC0:
	.long	-1069547520
.align 4
.LC1:
	.long	-1090519040

.section .text
s_cholesky_rank8_update:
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

.section .text
    .global s_cholesky_rank16_update
    .type s_cholesky_rank16_update, @function

# s_cholesky_rank16_update(L_panel, P_trailing, nb, TS)
# P -= L @ L.T for TH=16 blocks, unrolled k-loop x4
s_cholesky_rank16_update:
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

.size s_cholesky_rank16_update, .-s_cholesky_rank16_update

.macro DCHOL_RANK8_UPDATE_4COLS coff, boff
    vmovapd \coff(%rsi), %ymm0
    vmovapd \coff+32(%rsi), %ymm1
    vmovapd \coff+64(%rsi), %ymm2
    vmovapd \coff+96(%rsi), %ymm3
    vmovapd \coff+128(%rsi), %ymm4
    vmovapd \coff+160(%rsi), %ymm5
    vmovapd \coff+192(%rsi), %ymm6
    vmovapd \coff+224(%rsi), %ymm7

    vmovapd 0(%r8), %ymm8
    vmovapd 32(%r8), %ymm9
    vbroadcastsd \boff(%r11), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm0
    vfnmadd231pd %ymm9, %ymm10, %ymm1
    vbroadcastsd \boff+8(%r11), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm2
    vfnmadd231pd %ymm9, %ymm10, %ymm3
    vbroadcastsd \boff+16(%r11), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm4
    vfnmadd231pd %ymm9, %ymm10, %ymm5
    vbroadcastsd \boff+24(%r11), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm6
    vfnmadd231pd %ymm9, %ymm10, %ymm7

    vmovapd 64(%r8), %ymm8
    vmovapd 96(%r8), %ymm9
    vbroadcastsd \boff+64(%r11), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm0
    vfnmadd231pd %ymm9, %ymm10, %ymm1
    vbroadcastsd \boff+72(%r11), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm2
    vfnmadd231pd %ymm9, %ymm10, %ymm3
    vbroadcastsd \boff+80(%r11), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm4
    vfnmadd231pd %ymm9, %ymm10, %ymm5
    vbroadcastsd \boff+88(%r11), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm6
    vfnmadd231pd %ymm9, %ymm10, %ymm7

    vmovapd 128(%r8), %ymm8
    vmovapd 160(%r8), %ymm9
    vbroadcastsd \boff+128(%r11), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm0
    vfnmadd231pd %ymm9, %ymm10, %ymm1
    vbroadcastsd \boff+136(%r11), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm2
    vfnmadd231pd %ymm9, %ymm10, %ymm3
    vbroadcastsd \boff+144(%r11), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm4
    vfnmadd231pd %ymm9, %ymm10, %ymm5
    vbroadcastsd \boff+152(%r11), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm6
    vfnmadd231pd %ymm9, %ymm10, %ymm7

    vmovapd 192(%r8), %ymm8
    vmovapd 224(%r8), %ymm9
    vbroadcastsd \boff+192(%r11), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm0
    vfnmadd231pd %ymm9, %ymm10, %ymm1
    vbroadcastsd \boff+200(%r11), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm2
    vfnmadd231pd %ymm9, %ymm10, %ymm3
    vbroadcastsd \boff+208(%r11), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm4
    vfnmadd231pd %ymm9, %ymm10, %ymm5
    vbroadcastsd \boff+216(%r11), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm6
    vfnmadd231pd %ymm9, %ymm10, %ymm7

    vmovapd 256(%r8), %ymm8
    vmovapd 288(%r8), %ymm9
    vbroadcastsd \boff+256(%r11), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm0
    vfnmadd231pd %ymm9, %ymm10, %ymm1
    vbroadcastsd \boff+264(%r11), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm2
    vfnmadd231pd %ymm9, %ymm10, %ymm3
    vbroadcastsd \boff+272(%r11), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm4
    vfnmadd231pd %ymm9, %ymm10, %ymm5
    vbroadcastsd \boff+280(%r11), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm6
    vfnmadd231pd %ymm9, %ymm10, %ymm7

    vmovapd 320(%r8), %ymm8
    vmovapd 352(%r8), %ymm9
    vbroadcastsd \boff+320(%r11), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm0
    vfnmadd231pd %ymm9, %ymm10, %ymm1
    vbroadcastsd \boff+328(%r11), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm2
    vfnmadd231pd %ymm9, %ymm10, %ymm3
    vbroadcastsd \boff+336(%r11), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm4
    vfnmadd231pd %ymm9, %ymm10, %ymm5
    vbroadcastsd \boff+344(%r11), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm6
    vfnmadd231pd %ymm9, %ymm10, %ymm7

    vmovapd 384(%r8), %ymm8
    vmovapd 416(%r8), %ymm9
    vbroadcastsd \boff+384(%r11), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm0
    vfnmadd231pd %ymm9, %ymm10, %ymm1
    vbroadcastsd \boff+392(%r11), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm2
    vfnmadd231pd %ymm9, %ymm10, %ymm3
    vbroadcastsd \boff+400(%r11), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm4
    vfnmadd231pd %ymm9, %ymm10, %ymm5
    vbroadcastsd \boff+408(%r11), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm6
    vfnmadd231pd %ymm9, %ymm10, %ymm7

    vmovapd 448(%r8), %ymm8
    vmovapd 480(%r8), %ymm9
    vbroadcastsd \boff+448(%r11), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm0
    vfnmadd231pd %ymm9, %ymm10, %ymm1
    vbroadcastsd \boff+456(%r11), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm2
    vfnmadd231pd %ymm9, %ymm10, %ymm3
    vbroadcastsd \boff+464(%r11), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm4
    vfnmadd231pd %ymm9, %ymm10, %ymm5
    vbroadcastsd \boff+472(%r11), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm6
    vfnmadd231pd %ymm9, %ymm10, %ymm7

    vmovapd %ymm0, \coff(%rsi)
    vmovapd %ymm1, \coff+32(%rsi)
    vmovapd %ymm2, \coff+64(%rsi)
    vmovapd %ymm3, \coff+96(%rsi)
    vmovapd %ymm4, \coff+128(%rsi)
    vmovapd %ymm5, \coff+160(%rsi)
    vmovapd %ymm6, \coff+192(%rsi)
    vmovapd %ymm7, \coff+224(%rsi)
.endm

    .global d_cholesky_rank8_update
    .type d_cholesky_rank8_update, @function
d_cholesky_rank8_update:
    # rdi = L_panel base, rsi = P_trailing base, rdx = nb, rcx = TS elements
    shl $3, %rcx
    mov %rdi, %rax
    mov %rdi, %r8
    mov %rsi, %r9
    xor %r10, %r10
.Ldchol_rank8_j:
    cmp %rdx, %r10
    jge .Ldchol_rank8_end

    mov %rax, %r11
    mov %r9, %rsi
    xor %rdi, %rdi
.Ldchol_rank8_k:
    cmp %r10, %rdi
    jg .Ldchol_rank8_next_j

    DCHOL_RANK8_UPDATE_4COLS 0, 0
    DCHOL_RANK8_UPDATE_4COLS 256, 32

    add %rcx, %r11
    add $512, %rsi
    inc %rdi
    jmp .Ldchol_rank8_k

.Ldchol_rank8_next_j:
    add %rcx, %r8
    add %rcx, %r9
    inc %r10
    jmp .Ldchol_rank8_j

.Ldchol_rank8_end:
    vzeroupper
    ret
    .size d_cholesky_rank8_update, .-d_cholesky_rank8_update

.size s_cholesky_rank8_update, .-s_cholesky_rank8_update
.section .note.GNU-stack,"",@progbits
