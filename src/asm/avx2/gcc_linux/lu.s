# Static LU for H + H' positive definite, TH=8, f64, System V ABI.
# U is stored transposed; both factors store reciprocal diagonals.
.section .text

# Transpose a 4x4 register block (columns a..d -> rows a..d).
.macro DLU_TRANSPOSE4 a, b, c, d, t0, t1, t2, t3
    vunpcklpd %ymm\b, %ymm\a, %ymm\t0
    vunpckhpd %ymm\b, %ymm\a, %ymm\t1
    vunpcklpd %ymm\d, %ymm\c, %ymm\t2
    vunpckhpd %ymm\d, %ymm\c, %ymm\t3
    vperm2f128 $0x20, %ymm\t2, %ymm\t0, %ymm\a
    vperm2f128 $0x20, %ymm\t3, %ymm\t1, %ymm\b
    vperm2f128 $0x31, %ymm\t2, %ymm\t0, %ymm\c
    vperm2f128 $0x31, %ymm\t3, %ymm\t1, %ymm\d
.endm

# Factor a 4x4 diagonal block in ymm0..3 and its transpose in ymm4..7.
# xmm15 = 1.0. Store reciprocal pivots separately from the scaled columns,
# so the rank-one updates can keep using their off-diagonal register lanes.
.macro DLU_FACTOR4 base
    vpermpd $0, %ymm0, %ymm8
    vsqrtsd %xmm8, %xmm8, %xmm8
    vdivsd %xmm8, %xmm15, %xmm8
    vbroadcastsd %xmm8, %ymm9
    vmulpd %ymm9, %ymm0, %ymm0
    vmulpd %ymm9, %ymm4, %ymm4
    vmovupd %ymm0, \base+0(%rdi)
    vmovupd %ymm4, \base+0(%rsi)
    vmovsd %xmm8, \base+0(%rdi)
    vmovsd %xmm8, \base+0(%rsi)
    vpermpd $85, %ymm4, %ymm8
    vfnmadd231pd %ymm0, %ymm8, %ymm1
    vpermpd $85, %ymm0, %ymm8
    vfnmadd231pd %ymm4, %ymm8, %ymm5
    vpermpd $170, %ymm4, %ymm8
    vfnmadd231pd %ymm0, %ymm8, %ymm2
    vpermpd $170, %ymm0, %ymm8
    vfnmadd231pd %ymm4, %ymm8, %ymm6
    vpermpd $255, %ymm4, %ymm8
    vfnmadd231pd %ymm0, %ymm8, %ymm3
    vpermpd $255, %ymm0, %ymm8
    vfnmadd231pd %ymm4, %ymm8, %ymm7
    vpermpd $85, %ymm1, %ymm8
    vsqrtsd %xmm8, %xmm8, %xmm8
    vdivsd %xmm8, %xmm15, %xmm8
    vbroadcastsd %xmm8, %ymm9
    vmulpd %ymm9, %ymm1, %ymm1
    vmulpd %ymm9, %ymm5, %ymm5
    vmovupd %ymm1, \base+64(%rdi)
    vmovupd %ymm5, \base+64(%rsi)
    vmovsd %xmm8, \base+72(%rdi)
    vmovsd %xmm8, \base+72(%rsi)
    vpermpd $170, %ymm5, %ymm8
    vfnmadd231pd %ymm1, %ymm8, %ymm2
    vpermpd $170, %ymm1, %ymm8
    vfnmadd231pd %ymm5, %ymm8, %ymm6
    vpermpd $255, %ymm5, %ymm8
    vfnmadd231pd %ymm1, %ymm8, %ymm3
    vpermpd $255, %ymm1, %ymm8
    vfnmadd231pd %ymm5, %ymm8, %ymm7
    vpermpd $170, %ymm2, %ymm8
    vsqrtsd %xmm8, %xmm8, %xmm8
    vdivsd %xmm8, %xmm15, %xmm8
    vbroadcastsd %xmm8, %ymm9
    vmulpd %ymm9, %ymm2, %ymm2
    vmulpd %ymm9, %ymm6, %ymm6
    vmovupd %ymm2, \base+128(%rdi)
    vmovupd %ymm6, \base+128(%rsi)
    vmovsd %xmm8, \base+144(%rdi)
    vmovsd %xmm8, \base+144(%rsi)
    vpermpd $255, %ymm6, %ymm8
    vfnmadd231pd %ymm2, %ymm8, %ymm3
    vpermpd $255, %ymm2, %ymm8
    vfnmadd231pd %ymm6, %ymm8, %ymm7
    vpermpd $255, %ymm3, %ymm8
    vsqrtsd %xmm8, %xmm8, %xmm8
    vdivsd %xmm8, %xmm15, %xmm8
    vbroadcastsd %xmm8, %ymm9
    vmulpd %ymm9, %ymm3, %ymm3
    vmulpd %ymm9, %ymm7, %ymm7
    vmovupd %ymm3, \base+192(%rdi)
    vmovupd %ymm7, \base+192(%rsi)
    vmovsd %xmm8, \base+216(%rdi)
    vmovsd %xmm8, \base+216(%rsi)
.endm

.p2align 4
.globl d_lu_spd_kernel_8x8
.type d_lu_spd_kernel_8x8, @function
# (L, U_transposed, H), with U initially containing H'. L may alias H.
d_lu_spd_kernel_8x8:
    vmovsd .Ldlu_one(%rip), %xmm15
    vmovupd 0(%rdx), %ymm0
    vmovupd 0(%rsi), %ymm4
    vmovupd 64(%rdx), %ymm1
    vmovupd 64(%rsi), %ymm5
    vmovupd 128(%rdx), %ymm2
    vmovupd 128(%rsi), %ymm6
    vmovupd 192(%rdx), %ymm3
    vmovupd 192(%rsi), %ymm7
    DLU_FACTOR4 0

    # Solve L21 U11 = H21 and U12' L11' = H12'.
    vmovupd 32(%rdx), %ymm0
    vmovupd 32(%rsi), %ymm4
    vmovupd 96(%rdx), %ymm1
    vmovupd 96(%rsi), %ymm5
    vmovupd 160(%rdx), %ymm2
    vmovupd 160(%rsi), %ymm6
    vmovupd 224(%rdx), %ymm3
    vmovupd 224(%rsi), %ymm7
    vbroadcastsd 0(%rsi), %ymm8
    vmulpd %ymm8, %ymm0, %ymm0
    vbroadcastsd 0(%rdi), %ymm8
    vmulpd %ymm8, %ymm4, %ymm4
    vbroadcastsd 8(%rsi), %ymm8
    vfnmadd231pd %ymm0, %ymm8, %ymm1
    vbroadcastsd 8(%rdi), %ymm8
    vfnmadd231pd %ymm4, %ymm8, %ymm5
    vbroadcastsd 16(%rsi), %ymm8
    vfnmadd231pd %ymm0, %ymm8, %ymm2
    vbroadcastsd 16(%rdi), %ymm8
    vfnmadd231pd %ymm4, %ymm8, %ymm6
    vbroadcastsd 24(%rsi), %ymm8
    vfnmadd231pd %ymm0, %ymm8, %ymm3
    vbroadcastsd 24(%rdi), %ymm8
    vfnmadd231pd %ymm4, %ymm8, %ymm7
    vbroadcastsd 72(%rsi), %ymm8
    vmulpd %ymm8, %ymm1, %ymm1
    vbroadcastsd 72(%rdi), %ymm8
    vmulpd %ymm8, %ymm5, %ymm5
    vbroadcastsd 80(%rsi), %ymm8
    vfnmadd231pd %ymm1, %ymm8, %ymm2
    vbroadcastsd 80(%rdi), %ymm8
    vfnmadd231pd %ymm5, %ymm8, %ymm6
    vbroadcastsd 88(%rsi), %ymm8
    vfnmadd231pd %ymm1, %ymm8, %ymm3
    vbroadcastsd 88(%rdi), %ymm8
    vfnmadd231pd %ymm5, %ymm8, %ymm7
    vbroadcastsd 144(%rsi), %ymm8
    vmulpd %ymm8, %ymm2, %ymm2
    vbroadcastsd 144(%rdi), %ymm8
    vmulpd %ymm8, %ymm6, %ymm6
    vbroadcastsd 152(%rsi), %ymm8
    vfnmadd231pd %ymm2, %ymm8, %ymm3
    vbroadcastsd 152(%rdi), %ymm8
    vfnmadd231pd %ymm6, %ymm8, %ymm7
    vbroadcastsd 216(%rsi), %ymm8
    vmulpd %ymm8, %ymm3, %ymm3
    vbroadcastsd 216(%rdi), %ymm8
    vmulpd %ymm8, %ymm7, %ymm7

    # H22 -= L21 U12. Keep four columns in registers.
    vmovupd 288(%rdx), %ymm8
    vmovupd 352(%rdx), %ymm9
    vmovupd 416(%rdx), %ymm10
    vmovupd 480(%rdx), %ymm11
    vpermpd $0, %ymm4, %ymm12
    vfnmadd231pd %ymm0, %ymm12, %ymm8
    vpermpd $85, %ymm4, %ymm12
    vfnmadd231pd %ymm0, %ymm12, %ymm9
    vpermpd $170, %ymm4, %ymm12
    vfnmadd231pd %ymm0, %ymm12, %ymm10
    vpermpd $255, %ymm4, %ymm12
    vfnmadd231pd %ymm0, %ymm12, %ymm11
    vpermpd $0, %ymm5, %ymm12
    vfnmadd231pd %ymm1, %ymm12, %ymm8
    vpermpd $85, %ymm5, %ymm12
    vfnmadd231pd %ymm1, %ymm12, %ymm9
    vpermpd $170, %ymm5, %ymm12
    vfnmadd231pd %ymm1, %ymm12, %ymm10
    vpermpd $255, %ymm5, %ymm12
    vfnmadd231pd %ymm1, %ymm12, %ymm11
    vpermpd $0, %ymm6, %ymm12
    vfnmadd231pd %ymm2, %ymm12, %ymm8
    vpermpd $85, %ymm6, %ymm12
    vfnmadd231pd %ymm2, %ymm12, %ymm9
    vpermpd $170, %ymm6, %ymm12
    vfnmadd231pd %ymm2, %ymm12, %ymm10
    vpermpd $255, %ymm6, %ymm12
    vfnmadd231pd %ymm2, %ymm12, %ymm11
    vpermpd $0, %ymm7, %ymm12
    vfnmadd231pd %ymm3, %ymm12, %ymm8
    vpermpd $85, %ymm7, %ymm12
    vfnmadd231pd %ymm3, %ymm12, %ymm9
    vpermpd $170, %ymm7, %ymm12
    vfnmadd231pd %ymm3, %ymm12, %ymm10
    vpermpd $255, %ymm7, %ymm12
    vfnmadd231pd %ymm3, %ymm12, %ymm11
    vmovupd %ymm0, 32(%rdi)
    vmovupd %ymm4, 32(%rsi)
    vmovupd %ymm1, 96(%rdi)
    vmovupd %ymm5, 96(%rsi)
    vmovupd %ymm2, 160(%rdi)
    vmovupd %ymm6, 160(%rsi)
    vmovupd %ymm3, 224(%rdi)
    vmovupd %ymm7, 224(%rsi)
    vmovapd %ymm8, %ymm0
    vmovapd %ymm8, %ymm4
    vmovapd %ymm9, %ymm1
    vmovapd %ymm9, %ymm5
    vmovapd %ymm10, %ymm2
    vmovapd %ymm10, %ymm6
    vmovapd %ymm11, %ymm3
    vmovapd %ymm11, %ymm7
    DLU_TRANSPOSE4 4, 5, 6, 7, 8, 9, 10, 11
    DLU_FACTOR4 288
    vzeroupper
    ret
.size d_lu_spd_kernel_8x8, .-d_lu_spd_kernel_8x8

# A four-column, eight-row Schur update. Eight independent accumulators
# hide FMA latency; each L vector is reused across four columns.
.macro DLU_UPDATE4 coff, boff
    vmovupd \coff+0(%rdi), %ymm0
    vmovupd \coff+32(%rdi), %ymm1
    vmovupd \coff+64(%rdi), %ymm2
    vmovupd \coff+96(%rdi), %ymm3
    vmovupd \coff+128(%rdi), %ymm4
    vmovupd \coff+160(%rdi), %ymm5
    vmovupd \coff+192(%rdi), %ymm6
    vmovupd \coff+224(%rdi), %ymm7
    vmovupd 0(%rsi), %ymm8
    vmovupd 32(%rsi), %ymm9
    vbroadcastsd \boff+0(%r9), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm0
    vfnmadd231pd %ymm9, %ymm10, %ymm1
    vbroadcastsd \boff+8(%r9), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm2
    vfnmadd231pd %ymm9, %ymm10, %ymm3
    vbroadcastsd \boff+16(%r9), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm4
    vfnmadd231pd %ymm9, %ymm10, %ymm5
    vbroadcastsd \boff+24(%r9), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm6
    vfnmadd231pd %ymm9, %ymm10, %ymm7
    vmovupd 64(%rsi), %ymm8
    vmovupd 96(%rsi), %ymm9
    vbroadcastsd \boff+64(%r9), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm0
    vfnmadd231pd %ymm9, %ymm10, %ymm1
    vbroadcastsd \boff+72(%r9), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm2
    vfnmadd231pd %ymm9, %ymm10, %ymm3
    vbroadcastsd \boff+80(%r9), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm4
    vfnmadd231pd %ymm9, %ymm10, %ymm5
    vbroadcastsd \boff+88(%r9), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm6
    vfnmadd231pd %ymm9, %ymm10, %ymm7
    vmovupd 128(%rsi), %ymm8
    vmovupd 160(%rsi), %ymm9
    vbroadcastsd \boff+128(%r9), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm0
    vfnmadd231pd %ymm9, %ymm10, %ymm1
    vbroadcastsd \boff+136(%r9), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm2
    vfnmadd231pd %ymm9, %ymm10, %ymm3
    vbroadcastsd \boff+144(%r9), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm4
    vfnmadd231pd %ymm9, %ymm10, %ymm5
    vbroadcastsd \boff+152(%r9), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm6
    vfnmadd231pd %ymm9, %ymm10, %ymm7
    vmovupd 192(%rsi), %ymm8
    vmovupd 224(%rsi), %ymm9
    vbroadcastsd \boff+192(%r9), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm0
    vfnmadd231pd %ymm9, %ymm10, %ymm1
    vbroadcastsd \boff+200(%r9), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm2
    vfnmadd231pd %ymm9, %ymm10, %ymm3
    vbroadcastsd \boff+208(%r9), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm4
    vfnmadd231pd %ymm9, %ymm10, %ymm5
    vbroadcastsd \boff+216(%r9), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm6
    vfnmadd231pd %ymm9, %ymm10, %ymm7
    vmovupd 256(%rsi), %ymm8
    vmovupd 288(%rsi), %ymm9
    vbroadcastsd \boff+256(%r9), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm0
    vfnmadd231pd %ymm9, %ymm10, %ymm1
    vbroadcastsd \boff+264(%r9), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm2
    vfnmadd231pd %ymm9, %ymm10, %ymm3
    vbroadcastsd \boff+272(%r9), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm4
    vfnmadd231pd %ymm9, %ymm10, %ymm5
    vbroadcastsd \boff+280(%r9), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm6
    vfnmadd231pd %ymm9, %ymm10, %ymm7
    vmovupd 320(%rsi), %ymm8
    vmovupd 352(%rsi), %ymm9
    vbroadcastsd \boff+320(%r9), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm0
    vfnmadd231pd %ymm9, %ymm10, %ymm1
    vbroadcastsd \boff+328(%r9), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm2
    vfnmadd231pd %ymm9, %ymm10, %ymm3
    vbroadcastsd \boff+336(%r9), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm4
    vfnmadd231pd %ymm9, %ymm10, %ymm5
    vbroadcastsd \boff+344(%r9), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm6
    vfnmadd231pd %ymm9, %ymm10, %ymm7
    vmovupd 384(%rsi), %ymm8
    vmovupd 416(%rsi), %ymm9
    vbroadcastsd \boff+384(%r9), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm0
    vfnmadd231pd %ymm9, %ymm10, %ymm1
    vbroadcastsd \boff+392(%r9), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm2
    vfnmadd231pd %ymm9, %ymm10, %ymm3
    vbroadcastsd \boff+400(%r9), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm4
    vfnmadd231pd %ymm9, %ymm10, %ymm5
    vbroadcastsd \boff+408(%r9), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm6
    vfnmadd231pd %ymm9, %ymm10, %ymm7
    vmovupd 448(%rsi), %ymm8
    vmovupd 480(%rsi), %ymm9
    vbroadcastsd \boff+448(%r9), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm0
    vfnmadd231pd %ymm9, %ymm10, %ymm1
    vbroadcastsd \boff+456(%r9), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm2
    vfnmadd231pd %ymm9, %ymm10, %ymm3
    vbroadcastsd \boff+464(%r9), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm4
    vfnmadd231pd %ymm9, %ymm10, %ymm5
    vbroadcastsd \boff+472(%r9), %ymm10
    vfnmadd231pd %ymm8, %ymm10, %ymm6
    vfnmadd231pd %ymm9, %ymm10, %ymm7
    vmovupd %ymm0, \coff+0(%rdi)
    vmovupd %ymm1, \coff+32(%rdi)
    vmovupd %ymm2, \coff+64(%rdi)
    vmovupd %ymm3, \coff+96(%rdi)
    vmovupd %ymm4, \coff+128(%rdi)
    vmovupd %ymm5, \coff+160(%rdi)
    vmovupd %ymm6, \coff+192(%rdi)
    vmovupd %ymm7, \coff+224(%rdi)
.endm

.p2align 4
.globl d_lu_rank8_update
.type d_lu_rank8_update, @function
# (H_trailing, L_panel, U_panel, nb, TS_elements)
d_lu_rank8_update:
    test %rcx, %rcx
    jz .Ldlu_update_end
    shl $3, %r8
    mov %rdi, %rax
    mov %rcx, %r11
.Ldlu_update_row:
    mov %rax, %rdi
    mov %rdx, %r9
    mov %rcx, %r10
.Ldlu_update_col:
    DLU_UPDATE4 0, 0
    DLU_UPDATE4 256, 32
    add %r8, %r9
    add $512, %rdi
    dec %r10
    jnz .Ldlu_update_col
    add %r8, %rsi
    add %r8, %rax
    dec %r11
    jnz .Ldlu_update_row
.Ldlu_update_end:
    vzeroupper
    ret
.size d_lu_rank8_update, .-d_lu_rank8_update

# Transpose TH=8 tiles into a destination with an explicit tile stride.
# (dst, src, nrows, ncols, dst_stride_elements); nrows is a multiple of 8.
.macro DLU_TRANSPOSE_MEM soff, doff
    vmovupd \soff+0(%rsi), %ymm0
    vmovupd \soff+64(%rsi), %ymm1
    vmovupd \soff+128(%rsi), %ymm2
    vmovupd \soff+192(%rsi), %ymm3
    DLU_TRANSPOSE4 0, 1, 2, 3, 4, 5, 6, 7
    vmovupd %ymm0, \doff+0(%rdi)
    vmovupd %ymm1, \doff+64(%rdi)
    vmovupd %ymm2, \doff+128(%rdi)
    vmovupd %ymm3, \doff+192(%rdi)
.endm

.p2align 4
.globl d_transpose_dst_strided_th8
.type d_transpose_dst_strided_th8, @function
d_transpose_dst_strided_th8:
    test %rdx, %rdx
    jz .Ldlu_transpose_end
    test %rcx, %rcx
    jz .Ldlu_transpose_end
    push %r12
    push %r13
    push %r14
    mov %rdi, %r12
    mov %rsi, %r13
    mov %rcx, %r14
    shl $3, %r8
.Ldlu_transpose_row:
    mov %r12, %rdi
    mov %r13, %rsi
    mov %r14, %rcx
.Ldlu_transpose_tile:
    cmp $8, %rcx
    jb .Ldlu_transpose_tail
    DLU_TRANSPOSE_MEM 0, 0
    DLU_TRANSPOSE_MEM 32, 256
    DLU_TRANSPOSE_MEM 256, 32
    DLU_TRANSPOSE_MEM 288, 288
    add $512, %rsi
    add %r8, %rdi
    sub $8, %rcx
    jmp .Ldlu_transpose_tile
.Ldlu_transpose_tail:
    # Only load actual source columns. Destination rows have TH padding.
    test %rcx, %rcx
    jz .Ldlu_transpose_next_row
    xor %r9, %r9
.Ldlu_transpose_tail_col:
    vmovsd 0(%rsi), %xmm0
    vmovsd %xmm0, 0(%rdi,%r9,8)
    vmovsd 8(%rsi), %xmm0
    vmovsd %xmm0, 64(%rdi,%r9,8)
    vmovsd 16(%rsi), %xmm0
    vmovsd %xmm0, 128(%rdi,%r9,8)
    vmovsd 24(%rsi), %xmm0
    vmovsd %xmm0, 192(%rdi,%r9,8)
    vmovsd 32(%rsi), %xmm0
    vmovsd %xmm0, 256(%rdi,%r9,8)
    vmovsd 40(%rsi), %xmm0
    vmovsd %xmm0, 320(%rdi,%r9,8)
    vmovsd 48(%rsi), %xmm0
    vmovsd %xmm0, 384(%rdi,%r9,8)
    vmovsd 56(%rsi), %xmm0
    vmovsd %xmm0, 448(%rdi,%r9,8)
    add $64, %rsi
    inc %r9
    cmp %rcx, %r9
    jb .Ldlu_transpose_tail_col
.Ldlu_transpose_next_row:
    mov %r14, %rax
    shl $6, %rax
    add %rax, %r13
    add $512, %r12
    sub $8, %rdx
    jnz .Ldlu_transpose_row
    pop %r14
    pop %r13
    pop %r12
.Ldlu_transpose_end:
    vzeroupper
    ret
.size d_transpose_dst_strided_th8, .-d_transpose_dst_strided_th8

.section .rodata
.p2align 3
.Ldlu_one:
    .double 1.0
.section .note.GNU-stack,"",@progbits
