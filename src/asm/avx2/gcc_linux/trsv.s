.section .text

# ============================================================================
# s_trsv_lt_th16(y, x, L, n)
# Solves L^T x = y for TH=16.
#
# Inputs:
#   rdi = y (updated in place)
#   rsi = x (output)
#   rdx = L (lower triangular matrix, tiled format with TH=16)
#   rcx = n (multiple of 16)
# ============================================================================
    .global s_trsv_lt_th16
    .type s_trsv_lt_th16, @function

    # Scalar fallback used only when n is not a multiple of TH.
    # The fast full-tile paths below are left unchanged for aligned sizes.
    .macro X86_TRSV_LN_SCALAR nreg, yreg, xreg, lreg, scale, tileshift, cshift, mask, stride_shift, movop, fmaop, mulop
        movq \nreg, %r9
        shlq $\stride_shift, %r9
        xorq %r8, %r8
1:
        cmpq \nreg, %r8
        jae 4f

        \movop (\yreg,%r8,\scale), %xmm0
        movq %r8, %rax
        shrq $\tileshift, %rax
        imulq %r9, %rax
        leaq (\lreg,%rax), %r10
        movq %r8, %rcx
        andq $\mask, %rcx

        xorq %r11, %r11
2:
        cmpq %r8, %r11
        jae 3f
        \movop (\xreg,%r11,\scale), %xmm2
        movq %r11, %rax
        shlq $\cshift, %rax
        addq %r10, %rax
        \movop (%rax,%rcx,\scale), %xmm1
        \fmaop %xmm1, %xmm2, %xmm0
        incq %r11
        jmp 2b

3:
        movq %r8, %rax
        shlq $\cshift, %rax
        addq %r10, %rax
        \movop (%rax,%rcx,\scale), %xmm1
        \mulop %xmm1, %xmm0, %xmm0
        \movop %xmm0, (\xreg,%r8,\scale)

        incq %r8
        jmp 1b
4:
    .endm

    .macro X86_TRSV_LT_SCALAR nreg, yreg, xreg, lreg, scale, tileshift, cshift, mask, stride_shift, movop, fmaop, mulop
        movq \nreg, %r9
        shlq $\stride_shift, %r9
        movq \nreg, %r8
1:
        testq %r8, %r8
        je 5f
        decq %r8

        \movop (\yreg,%r8,\scale), %xmm0
        movq %r8, %r11
        incq %r11
2:
        cmpq \nreg, %r11
        jae 3f
        \movop (\xreg,%r11,\scale), %xmm2

        movq %r11, %rax
        shrq $\tileshift, %rax
        imulq %r9, %rax
        leaq (\lreg,%rax), %r10
        movq %r11, %rcx
        andq $\mask, %rcx

        movq %r8, %rax
        shlq $\cshift, %rax
        addq %r10, %rax
        \movop (%rax,%rcx,\scale), %xmm1
        \fmaop %xmm1, %xmm2, %xmm0

        incq %r11
        jmp 2b

3:
        movq %r8, %rax
        shrq $\tileshift, %rax
        imulq %r9, %rax
        leaq (\lreg,%rax), %r10
        movq %r8, %rcx
        andq $\mask, %rcx

        movq %r8, %rax
        shlq $\cshift, %rax
        addq %r10, %rax
        \movop (%rax,%rcx,\scale), %xmm1
        \mulop %xmm1, %xmm0, %xmm0
        \movop %xmm0, (\xreg,%r8,\scale)
        jmp 1b
5:
    .endm

    .macro X86_TRSV_LN_EDGE_SCALAR nreg, tilesreg, yreg, xreg, lreg, scale, thlog, cshift, mask, stride_shift, movop, fmaop, mulop
        movq \tilesreg, %r8
        shlq $\thlog, %r8
        cmpq \nreg, %r8
        jae 5f

        movq \nreg, %r9
        shlq $\stride_shift, %r9
        movq \tilesreg, %rax
        imulq %r9, %rax
        leaq (\lreg,%rax), %r10

        movq %r8, %r11
1:
        cmpq \nreg, %r11
        jae 5f

        \movop (\yreg,%r11,\scale), %xmm0
        movq %r11, %rcx
        andq $\mask, %rcx
        xorq %rbx, %rbx
2:
        cmpq %r11, %rbx
        jae 3f
        \movop (\xreg,%rbx,\scale), %xmm2
        movq %rbx, %rax
        shlq $\cshift, %rax
        addq %r10, %rax
        \movop (%rax,%rcx,\scale), %xmm1
        \fmaop %xmm1, %xmm2, %xmm0
        incq %rbx
        jmp 2b

3:
        movq %r11, %rax
        shlq $\cshift, %rax
        addq %r10, %rax
        \movop (%rax,%rcx,\scale), %xmm1
        \mulop %xmm1, %xmm0, %xmm0
        \movop %xmm0, (\xreg,%r11,\scale)

        incq %r11
        jmp 1b
5:
    .endm

    .macro X86_TRSV_LT_EDGE_SCALAR nreg, tilesreg, xreg, lreg, scale, thlog, cshift, mask, stride_shift, movop, fmaop, mulop
        movq \tilesreg, %r8
        shlq $\thlog, %r8
        cmpq \nreg, %r8
        jae 9f

        movq \nreg, %r9
        shlq $\stride_shift, %r9
        movq \tilesreg, %rax
        imulq %r9, %rax
        leaq (\lreg,%rax), %r10

        movq \nreg, %r11
1:
        cmpq %r8, %r11
        jbe 4f
        decq %r11

        \movop (\xreg,%r11,\scale), %xmm0
        movq %r11, %rbx
        incq %rbx
2:
        cmpq \nreg, %rbx
        jae 3f
        \movop (\xreg,%rbx,\scale), %xmm2
        movq %rbx, %rcx
        andq $\mask, %rcx
        movq %r11, %rax
        shlq $\cshift, %rax
        addq %r10, %rax
        \movop (%rax,%rcx,\scale), %xmm1
        \fmaop %xmm1, %xmm2, %xmm0
        incq %rbx
        jmp 2b

3:
        movq %r11, %rcx
        andq $\mask, %rcx
        movq %r11, %rax
        shlq $\cshift, %rax
        addq %r10, %rax
        \movop (%rax,%rcx,\scale), %xmm1
        \mulop %xmm1, %xmm0, %xmm0
        \movop %xmm0, (\xreg,%r11,\scale)
        jmp 1b

4:
        testq %r8, %r8
        jz 9f
        xorq %r11, %r11
5:
        cmpq %r8, %r11
        jae 9f
        \movop (\xreg,%r11,\scale), %xmm0
        movq %r8, %rbx
6:
        cmpq \nreg, %rbx
        jae 7f
        \movop (\xreg,%rbx,\scale), %xmm2
        movq %rbx, %rcx
        andq $\mask, %rcx
        movq %r11, %rax
        shlq $\cshift, %rax
        addq %r10, %rax
        \movop (%rax,%rcx,\scale), %xmm1
        \fmaop %xmm1, %xmm2, %xmm0
        incq %rbx
        jmp 6b

7:
        \movop %xmm0, (\xreg,%r11,\scale)
        incq %r11
        jmp 5b
9:
    .endm

    .macro TRSV16_DIAG_STEP_16 k
        vmovss ((\k)*4)(%rdx), %xmm0
        .set __j, (\k)+1
        .rept 16-((\k)+1)
            vmovss ((\k)*64 + (__j)*4)(%r11), %xmm1
            vmovss ((__j)*4)(%rdx), %xmm2
            vfnmadd231ss %xmm1, %xmm2, %xmm0
            .set __j, __j+1
        .endr
        vmovss ((\k)*64 + (\k)*4)(%r11), %xmm1
        vmulss %xmm1, %xmm0, %xmm0
        vmovss %xmm0, ((\k)*4)(%rdx)
    .endm

    .macro TRSV16_DIAG_STEP_8_FROM_Z k
        vmovss ((\k)*4)(%rdx), %xmm0
        .set __j, (\k)+1
        .rept 8-((\k)+1)
            vmovss ((\k)*64 + (__j)*4)(%r11), %xmm1
            vmovss ((__j)*4)(%rdx), %xmm2
            vfnmadd231ss %xmm1, %xmm2, %xmm0
            .set __j, __j+1
        .endr
        vmovss ((\k)*64 + (\k)*4)(%r11), %xmm1
        vmulss %xmm1, %xmm0, %xmm0
        vmovss %xmm0, ((\k)*4)(%rdx)
    .endm

    .macro TRSV16_BRIDGE_PAIR row0, row1, yoff0, yoff1
        vmovups (32 + (\row0)*64)(%r11), %ymm9
        vmovups (32 + (\row1)*64)(%r11), %ymm12
        vmulps %ymm8, %ymm9, %ymm10
        vmulps %ymm8, %ymm12, %ymm13

        vhaddps %ymm10, %ymm10, %ymm10
        vhaddps %ymm13, %ymm13, %ymm13
        vhaddps %ymm10, %ymm10, %ymm10
        vhaddps %ymm13, %ymm13, %ymm13
        vextractf128 $1, %ymm10, %xmm11
        vextractf128 $1, %ymm13, %xmm14
        vaddss %xmm11, %xmm10, %xmm10
        vaddss %xmm14, %xmm13, %xmm13

        vmovss (\yoff0)(%rcx), %xmm0
        vmovss (\yoff1)(%rcx), %xmm1
        vsubss %xmm10, %xmm0, %xmm0
        vsubss %xmm13, %xmm1, %xmm1
        vmovss %xmm0, (\yoff0)(%rdx)
        vmovss %xmm1, (\yoff1)(%rdx)
    .endm

    .macro TRSV16_BRIDGE_MATVEC_8X8
        # Load rows r0..r7 of bridge block B = A[0:8,8:16] (row-major, 8 floats each)
        vmovups 32(%r11), %ymm0
        vmovups 96(%r11), %ymm1
        vmovups 160(%r11), %ymm2
        vmovups 224(%r11), %ymm3
        vmovups 288(%r11), %ymm4
        vmovups 352(%r11), %ymm5
        vmovups 416(%r11), %ymm6
        vmovups 480(%r11), %ymm7

        # 8x8 transpose in registers: build columns c0..c7 in ymm8..ymm15
        vunpcklps %ymm1, %ymm0, %ymm8
        vunpckhps %ymm1, %ymm0, %ymm9
        vunpcklps %ymm3, %ymm2, %ymm10
        vunpckhps %ymm3, %ymm2, %ymm11
        vunpcklps %ymm5, %ymm4, %ymm12
        vunpckhps %ymm5, %ymm4, %ymm13
        vunpcklps %ymm7, %ymm6, %ymm14
        vunpckhps %ymm7, %ymm6, %ymm15

        vshufps $0x44, %ymm10, %ymm8, %ymm0
        vshufps $0xEE, %ymm10, %ymm8, %ymm1
        vshufps $0x44, %ymm11, %ymm9, %ymm2
        vshufps $0xEE, %ymm11, %ymm9, %ymm3
        vshufps $0x44, %ymm14, %ymm12, %ymm4
        vshufps $0xEE, %ymm14, %ymm12, %ymm5
        vshufps $0x44, %ymm15, %ymm13, %ymm6
        vshufps $0xEE, %ymm15, %ymm13, %ymm7

        vperm2f128 $0x20, %ymm4, %ymm0, %ymm8
        vperm2f128 $0x20, %ymm5, %ymm1, %ymm9
        vperm2f128 $0x20, %ymm6, %ymm2, %ymm10
        vperm2f128 $0x20, %ymm7, %ymm3, %ymm11
        vperm2f128 $0x31, %ymm4, %ymm0, %ymm12
        vperm2f128 $0x31, %ymm5, %ymm1, %ymm13
        vperm2f128 $0x31, %ymm6, %ymm2, %ymm14
        vperm2f128 $0x31, %ymm7, %ymm3, %ymm15

        # z_top = y_top - B * x_bot, with x_bot = x[8:16] at 32(%rdx)
        vbroadcastss 32(%rdx), %ymm0
        vmulps %ymm8, %ymm0, %ymm0
        vbroadcastss 36(%rdx), %ymm1
        vfmadd231ps %ymm9, %ymm1, %ymm0
        vbroadcastss 40(%rdx), %ymm1
        vfmadd231ps %ymm10, %ymm1, %ymm0
        vbroadcastss 44(%rdx), %ymm1
        vfmadd231ps %ymm11, %ymm1, %ymm0
        vbroadcastss 48(%rdx), %ymm1
        vfmadd231ps %ymm12, %ymm1, %ymm0
        vbroadcastss 52(%rdx), %ymm1
        vfmadd231ps %ymm13, %ymm1, %ymm0
        vbroadcastss 56(%rdx), %ymm1
        vfmadd231ps %ymm14, %ymm1, %ymm0
        vbroadcastss 60(%rdx), %ymm1
        vfmadd231ps %ymm15, %ymm1, %ymm0

        vmovups (%rdx), %ymm1
        vsubps %ymm0, %ymm1, %ymm0
        vmovups %ymm0, (%rdx)
    .endm

    .macro TRSV8T_DIAG_STEP k
        vmovss ((\k)*4)(%rdx), %xmm0
        .set __j, (\k)+1
        .rept 8-((\k)+1)
            vmovss ((\k)*32 + (__j)*4)(%rsi), %xmm1
            vmovss ((__j)*4)(%rdx), %xmm2
            vfnmadd231ss %xmm1, %xmm2, %xmm0
            .set __j, __j+1
        .endr
        vmovss ((\k)*32 + (\k)*4)(%rsi), %xmm1
        vmulss %xmm1, %xmm0, %xmm0
        vmovss %xmm0, ((\k)*4)(%rdx)
    .endm

    .macro TRSV16N_MID_UPDATE j
        vbroadcastss ((\j)*4)(%rdx), %ymm1
        vmovups (32 + (\j)*64)(%r10), %ymm2
        vfnmadd231ps %ymm2, %ymm1, %ymm0
    .endm

    .macro TRSV16N_DIAG_TOP_STEP k
        vmovss ((\k)*4)(%rdx), %xmm0
        .set __j, 0
        .rept (\k)
            vmovss ((__j)*64 + (\k)*4)(%r10), %xmm1
            vmovss ((__j)*4)(%rdx), %xmm2
            vfnmadd231ss %xmm1, %xmm2, %xmm0
            .set __j, __j+1
        .endr
        vmovss ((\k)*64 + (\k)*4)(%r10), %xmm1
        vmulss %xmm1, %xmm0, %xmm0
        vmovss %xmm0, ((\k)*4)(%rdx)
    .endm

    .macro TRSV16N_DIAG_BOT_STEP k
        vmovss ((\k)*4)(%rdx), %xmm0
        .set __j, 8
        .rept (\k)-8
            vmovss ((__j)*64 + (\k)*4)(%r10), %xmm1
            vmovss ((__j)*4)(%rdx), %xmm2
            vfnmadd231ss %xmm1, %xmm2, %xmm0
            .set __j, __j+1
        .endr
        vmovss ((\k)*64 + (\k)*4)(%r10), %xmm1
        vmulss %xmm1, %xmm0, %xmm0
        vmovss %xmm0, ((\k)*4)(%rdx)
    .endm

    .macro TRSV8N_DIAG_STEP k
        vmovss ((\k)*4)(%rdx), %xmm0
        .set __j, 0
        .rept (\k)
            vmovss ((__j)*32 + (\k)*4)(%r10), %xmm1
            vmovss ((__j)*4)(%rdx), %xmm2
            vfnmadd231ss %xmm1, %xmm2, %xmm0
            .set __j, __j+1
        .endr
        vmovss ((\k)*32 + (\k)*4)(%r10), %xmm1
        vmulss %xmm1, %xmm0, %xmm0
        vmovss %xmm0, ((\k)*4)(%rdx)
    .endm

    .macro TRSV8_UPDATE_TOP_MATVEC_8X8
        # Panel: 8 rows x 8 cols, row-major, one row every 32 bytes.
        vmovups 0(%rax), %ymm0
        vmovups 32(%rax), %ymm1
        vmovups 64(%rax), %ymm2
        vmovups 96(%rax), %ymm3
        vmovups 128(%rax), %ymm4
        vmovups 160(%rax), %ymm5
        vmovups 192(%rax), %ymm6
        vmovups 224(%rax), %ymm7

        vunpcklps %ymm1, %ymm0, %ymm8
        vunpckhps %ymm1, %ymm0, %ymm9
        vunpcklps %ymm3, %ymm2, %ymm10
        vunpckhps %ymm3, %ymm2, %ymm11
        vunpcklps %ymm5, %ymm4, %ymm12
        vunpckhps %ymm5, %ymm4, %ymm13
        vunpcklps %ymm7, %ymm6, %ymm14
        vunpckhps %ymm7, %ymm6, %ymm15

        vshufps $0x44, %ymm10, %ymm8, %ymm0
        vshufps $0xEE, %ymm10, %ymm8, %ymm1
        vshufps $0x44, %ymm11, %ymm9, %ymm2
        vshufps $0xEE, %ymm11, %ymm9, %ymm3
        vshufps $0x44, %ymm14, %ymm12, %ymm4
        vshufps $0xEE, %ymm14, %ymm12, %ymm5
        vshufps $0x44, %ymm15, %ymm13, %ymm6
        vshufps $0xEE, %ymm15, %ymm13, %ymm7

        vperm2f128 $0x20, %ymm4, %ymm0, %ymm8
        vperm2f128 $0x20, %ymm5, %ymm1, %ymm9
        vperm2f128 $0x20, %ymm6, %ymm2, %ymm10
        vperm2f128 $0x20, %ymm7, %ymm3, %ymm11
        vperm2f128 $0x31, %ymm4, %ymm0, %ymm12
        vperm2f128 $0x31, %ymm5, %ymm1, %ymm13
        vperm2f128 $0x31, %ymm6, %ymm2, %ymm14
        vperm2f128 $0x31, %ymm7, %ymm3, %ymm15

        vbroadcastss 0(%rdx), %ymm0
        vmulps %ymm8, %ymm0, %ymm0
        vbroadcastss 4(%rdx), %ymm1
        vfmadd231ps %ymm9, %ymm1, %ymm0
        vbroadcastss 8(%rdx), %ymm1
        vfmadd231ps %ymm10, %ymm1, %ymm0
        vbroadcastss 12(%rdx), %ymm1
        vfmadd231ps %ymm11, %ymm1, %ymm0
        vbroadcastss 16(%rdx), %ymm1
        vfmadd231ps %ymm12, %ymm1, %ymm0
        vbroadcastss 20(%rdx), %ymm1
        vfmadd231ps %ymm13, %ymm1, %ymm0
        vbroadcastss 24(%rdx), %ymm1
        vfmadd231ps %ymm14, %ymm1, %ymm0
        vbroadcastss 28(%rdx), %ymm1
        vfmadd231ps %ymm15, %ymm1, %ymm0

        vmovups (%rdi), %ymm1
        vsubps %ymm0, %ymm1, %ymm1
        vmovups %ymm1, (%rdi)
    .endm

    .macro TRSV16_UPDATE_TOP_MATVEC_8X16
        # --- First half (cols 0..7) of an 8x16 panel ---
        vmovups 0(%rdx), %ymm0
        vmovups 64(%rdx), %ymm1
        vmovups 128(%rdx), %ymm2
        vmovups 192(%rdx), %ymm3
        vmovups 256(%rdx), %ymm4
        vmovups 320(%rdx), %ymm5
        vmovups 384(%rdx), %ymm6
        vmovups 448(%rdx), %ymm7

        vunpcklps %ymm1, %ymm0, %ymm8
        vunpckhps %ymm1, %ymm0, %ymm9
        vunpcklps %ymm3, %ymm2, %ymm10
        vunpckhps %ymm3, %ymm2, %ymm11
        vunpcklps %ymm5, %ymm4, %ymm12
        vunpckhps %ymm5, %ymm4, %ymm13
        vunpcklps %ymm7, %ymm6, %ymm14
        vunpckhps %ymm7, %ymm6, %ymm15

        vshufps $0x44, %ymm10, %ymm8, %ymm0
        vshufps $0xEE, %ymm10, %ymm8, %ymm1
        vshufps $0x44, %ymm11, %ymm9, %ymm2
        vshufps $0xEE, %ymm11, %ymm9, %ymm3
        vshufps $0x44, %ymm14, %ymm12, %ymm4
        vshufps $0xEE, %ymm14, %ymm12, %ymm5
        vshufps $0x44, %ymm15, %ymm13, %ymm6
        vshufps $0xEE, %ymm15, %ymm13, %ymm7

        vperm2f128 $0x20, %ymm4, %ymm0, %ymm8
        vperm2f128 $0x20, %ymm5, %ymm1, %ymm9
        vperm2f128 $0x20, %ymm6, %ymm2, %ymm10
        vperm2f128 $0x20, %ymm7, %ymm3, %ymm11
        vperm2f128 $0x31, %ymm4, %ymm0, %ymm12
        vperm2f128 $0x31, %ymm5, %ymm1, %ymm13
        vperm2f128 $0x31, %ymm6, %ymm2, %ymm14
        vperm2f128 $0x31, %ymm7, %ymm3, %ymm15

        vbroadcastss 0(%rcx), %ymm0
        vmulps %ymm8, %ymm0, %ymm0
        vbroadcastss 4(%rcx), %ymm1
        vfmadd231ps %ymm9, %ymm1, %ymm0
        vbroadcastss 8(%rcx), %ymm1
        vfmadd231ps %ymm10, %ymm1, %ymm0
        vbroadcastss 12(%rcx), %ymm1
        vfmadd231ps %ymm11, %ymm1, %ymm0
        vbroadcastss 16(%rcx), %ymm1
        vfmadd231ps %ymm12, %ymm1, %ymm0
        vbroadcastss 20(%rcx), %ymm1
        vfmadd231ps %ymm13, %ymm1, %ymm0
        vbroadcastss 24(%rcx), %ymm1
        vfmadd231ps %ymm14, %ymm1, %ymm0
        vbroadcastss 28(%rcx), %ymm1
        vfmadd231ps %ymm15, %ymm1, %ymm0

        # --- Second half (cols 8..15) of the same 8x16 panel ---
        vmovups 32(%rdx), %ymm2
        vmovups 96(%rdx), %ymm3
        vmovups 160(%rdx), %ymm4
        vmovups 224(%rdx), %ymm5
        vmovups 288(%rdx), %ymm6
        vmovups 352(%rdx), %ymm7
        vmovups 416(%rdx), %ymm8
        vmovups 480(%rdx), %ymm9

        vunpcklps %ymm3, %ymm2, %ymm10
        vunpckhps %ymm3, %ymm2, %ymm11
        vunpcklps %ymm5, %ymm4, %ymm12
        vunpckhps %ymm5, %ymm4, %ymm13
        vunpcklps %ymm7, %ymm6, %ymm14
        vunpckhps %ymm7, %ymm6, %ymm15
        vunpcklps %ymm9, %ymm8, %ymm2
        vunpckhps %ymm9, %ymm8, %ymm3

        vshufps $0x44, %ymm12, %ymm10, %ymm4
        vshufps $0xEE, %ymm12, %ymm10, %ymm5
        vshufps $0x44, %ymm13, %ymm11, %ymm6
        vshufps $0xEE, %ymm13, %ymm11, %ymm7
        vshufps $0x44, %ymm2, %ymm14, %ymm8
        vshufps $0xEE, %ymm2, %ymm14, %ymm9
        vshufps $0x44, %ymm3, %ymm15, %ymm10
        vshufps $0xEE, %ymm3, %ymm15, %ymm11

        vperm2f128 $0x20, %ymm8, %ymm4, %ymm12
        vperm2f128 $0x20, %ymm9, %ymm5, %ymm13
        vperm2f128 $0x20, %ymm10, %ymm6, %ymm14
        vperm2f128 $0x20, %ymm11, %ymm7, %ymm15
        vperm2f128 $0x31, %ymm8, %ymm4, %ymm2
        vperm2f128 $0x31, %ymm9, %ymm5, %ymm3
        vperm2f128 $0x31, %ymm10, %ymm6, %ymm4
        vperm2f128 $0x31, %ymm11, %ymm7, %ymm5

        vbroadcastss 32(%rcx), %ymm1
        vfmadd231ps %ymm12, %ymm1, %ymm0
        vbroadcastss 36(%rcx), %ymm1
        vfmadd231ps %ymm13, %ymm1, %ymm0
        vbroadcastss 40(%rcx), %ymm1
        vfmadd231ps %ymm14, %ymm1, %ymm0
        vbroadcastss 44(%rcx), %ymm1
        vfmadd231ps %ymm15, %ymm1, %ymm0
        vbroadcastss 48(%rcx), %ymm1
        vfmadd231ps %ymm2, %ymm1, %ymm0
        vbroadcastss 52(%rcx), %ymm1
        vfmadd231ps %ymm3, %ymm1, %ymm0
        vbroadcastss 56(%rcx), %ymm1
        vfmadd231ps %ymm4, %ymm1, %ymm0
        vbroadcastss 60(%rcx), %ymm1
        vfmadd231ps %ymm5, %ymm1, %ymm0

        vmovups (%rdi), %ymm1
        vsubps %ymm0, %ymm1, %ymm1
        vmovups %ymm1, (%rdi)
    .endm

    .macro TRSV16_SUB4_FROM_X16
        vmovups (%rdx), %ymm0
        vmovups 32(%rdx), %ymm1
        vmulps %ymm8, %ymm0, %ymm2
        vfmadd231ps %ymm9, %ymm1, %ymm2

        vmovups 64(%rdx), %ymm3
        vmovups 96(%rdx), %ymm4
        vmulps %ymm8, %ymm3, %ymm5
        vfmadd231ps %ymm9, %ymm4, %ymm5

        vmovups 128(%rdx), %ymm10
        vmovups 160(%rdx), %ymm11
        vmulps %ymm8, %ymm10, %ymm12
        vfmadd231ps %ymm9, %ymm11, %ymm12

        vmovups 192(%rdx), %ymm13
        vmovups 224(%rdx), %ymm14
        vmulps %ymm8, %ymm13, %ymm15
        vfmadd231ps %ymm9, %ymm14, %ymm15

        vextractf128 $1, %ymm2, %xmm6
        vaddps %xmm6, %xmm2, %xmm2
        vmovhlps %xmm2, %xmm2, %xmm6
        vaddps %xmm6, %xmm2, %xmm2
        vshufps $0x55, %xmm2, %xmm2, %xmm6
        vaddss %xmm6, %xmm2, %xmm2

        vextractf128 $1, %ymm5, %xmm7
        vaddps %xmm7, %xmm5, %xmm5
        vmovhlps %xmm5, %xmm5, %xmm7
        vaddps %xmm7, %xmm5, %xmm5
        vshufps $0x55, %xmm5, %xmm5, %xmm7
        vaddss %xmm7, %xmm5, %xmm5

        vextractf128 $1, %ymm12, %xmm10
        vaddps %xmm10, %xmm12, %xmm12
        vmovhlps %xmm12, %xmm12, %xmm10
        vaddps %xmm10, %xmm12, %xmm12
        vshufps $0x55, %xmm12, %xmm12, %xmm10
        vaddss %xmm10, %xmm12, %xmm12

        vextractf128 $1, %ymm15, %xmm11
        vaddps %xmm11, %xmm15, %xmm15
        vmovhlps %xmm15, %xmm15, %xmm11
        vaddps %xmm11, %xmm15, %xmm15
        vshufps $0x55, %xmm15, %xmm15, %xmm11
        vaddss %xmm11, %xmm15, %xmm15

        vmovss (%rdi), %xmm3
        vsubss %xmm2, %xmm3, %xmm3
        vmovss %xmm3, (%rdi)

        vmovss 4(%rdi), %xmm4
        vsubss %xmm5, %xmm4, %xmm4
        vmovss %xmm4, 4(%rdi)

        vmovss 8(%rdi), %xmm13
        vsubss %xmm12, %xmm13, %xmm13
        vmovss %xmm13, 8(%rdi)

        vmovss 12(%rdi), %xmm14
        vsubss %xmm15, %xmm14, %xmm14
        vmovss %xmm14, 12(%rdi)
    .endm

    # Solve an 8x8 lower-triangular block (in LT form) embedded in a 16x16 row-major tile.
    # - Base pointer to 8x8 block is in r11
    # - Row stride is 64 bytes
    # - Inverse diagonal is read from the matrix diagonal entries
    # - x RHS/solution vector memory operand passed as macro argument (8 floats)
    .macro TRSV8_SOLVE_STRIDE64 xmem
        vmovups \xmem, %ymm0

        vxorps %ymm14, %ymm14, %ymm14

        vmovaps 0(%r11), %ymm12
        vblendps $0x01, %ymm14, %ymm12, %ymm12
        vmovaps 64(%r11), %ymm13
        vblendps $0x03, %ymm14, %ymm13, %ymm13
        vunpcklps %ymm13, %ymm12, %ymm8
        vunpckhps %ymm13, %ymm12, %ymm9

        vmovaps 128(%r11), %ymm12
        vblendps $0x07, %ymm14, %ymm12, %ymm12
        vmovaps 192(%r11), %ymm13
        vblendps $0x0f, %ymm14, %ymm13, %ymm13
        vunpcklps %ymm13, %ymm12, %ymm10
        vunpckhps %ymm13, %ymm12, %ymm11

        vshufps $0x44, %ymm10, %ymm8, %ymm7
        vshufps $0xee, %ymm10, %ymm8, %ymm4
        vshufps $0x44, %ymm11, %ymm9, %ymm5
        vshufps $0xee, %ymm11, %ymm9, %ymm6
        vextractf128 $0x1, %ymm7, %xmm7
        vextractf128 $0x1, %ymm4, %xmm8
        vextractf128 $0x1, %ymm5, %xmm9
        vextractf128 $0x1, %ymm6, %xmm10

        vmovaps 272(%r11), %xmm12
        vblendps $0x01, %xmm14, %xmm12, %xmm12
        vmovaps 336(%r11), %xmm13
        vblendps $0x03, %xmm14, %xmm13, %xmm13
        vunpcklps %xmm13, %xmm12, %xmm1
        vunpckhps %xmm13, %xmm12, %xmm2

        vmovaps 400(%r11), %xmm12
        vblendps $0x07, %xmm14, %xmm12, %xmm12
        vmovaps 464(%r11), %xmm13
        vblendps $0x0f, %xmm14, %xmm13, %xmm13
        vunpcklps %xmm13, %xmm12, %xmm3
        vunpckhps %xmm13, %xmm12, %xmm15

        vshufps $0xee, %xmm3, %xmm1, %xmm11
        vshufps $0x44, %xmm15, %xmm2, %xmm12
        vshufps $0xee, %xmm15, %xmm2, %xmm13

        vxorps %ymm14, %ymm14, %ymm14
        vextractf128 $0x1, %ymm0, %xmm1

        vshufps $0xff, %xmm1, %xmm1, %xmm2
        vbroadcastss 476(%r11), %xmm15
        vmulps %xmm2, %xmm15, %xmm2
        vblendps $0x08, %xmm2, %xmm1, %xmm1
        vmulps %xmm10, %xmm2, %xmm15
        vsubps %xmm15, %xmm0, %xmm0
        vmulps %xmm13, %xmm2, %xmm15
        vsubps %xmm15, %xmm1, %xmm1

        vshufps $0xaa, %xmm1, %xmm1, %xmm2
        vbroadcastss 408(%r11), %xmm15
        vmulps %xmm2, %xmm15, %xmm2
        vblendps $0x04, %xmm2, %xmm1, %xmm1
        vmulps %xmm9, %xmm2, %xmm15
        vsubps %xmm15, %xmm0, %xmm0
        vmulps %xmm12, %xmm2, %xmm15
        vsubps %xmm15, %xmm1, %xmm1

        vshufps $0x55, %xmm1, %xmm1, %xmm2
        vbroadcastss 340(%r11), %xmm15
        vmulps %xmm2, %xmm15, %xmm2
        vblendps $0x02, %xmm2, %xmm1, %xmm1
        vmulps %xmm8, %xmm2, %xmm15
        vsubps %xmm15, %xmm0, %xmm0
        vmulps %xmm11, %xmm2, %xmm15
        vsubps %xmm15, %xmm1, %xmm1

        vshufps $0x00, %xmm1, %xmm1, %xmm2
        vbroadcastss 272(%r11), %xmm15
        vmulps %xmm2, %xmm15, %xmm2
        vblendps $0x01, %xmm2, %xmm1, %xmm1
        vmulps %xmm7, %xmm2, %xmm15
        vsubps %xmm15, %xmm0, %xmm0

        vshufps $0xff, %xmm0, %xmm0, %xmm2
        vbroadcastss 204(%r11), %xmm15
        vmulps %xmm2, %xmm15, %xmm2
        vblendps $0x08, %xmm2, %xmm0, %xmm0
        vmulps %xmm6, %xmm2, %xmm15
        vsubps %xmm15, %xmm0, %xmm0

        vshufps $0xaa, %xmm0, %xmm0, %xmm2
        vbroadcastss 136(%r11), %xmm15
        vmulps %xmm2, %xmm15, %xmm2
        vblendps $0x04, %xmm2, %xmm0, %xmm0
        vmulps %xmm5, %xmm2, %xmm15
        vsubps %xmm15, %xmm0, %xmm0

        vshufps $0x55, %xmm0, %xmm0, %xmm2
        vbroadcastss 68(%r11), %xmm15
        vmulps %xmm2, %xmm15, %xmm2
        vblendps $0x02, %xmm2, %xmm0, %xmm0
        vmulps %xmm4, %xmm2, %xmm15
        vsubps %xmm15, %xmm0, %xmm0

        vshufps $0x00, %xmm0, %xmm0, %xmm2
        vbroadcastss 0(%r11), %xmm15
        vmulps %xmm2, %xmm15, %xmm2
        vblendps $0x01, %xmm2, %xmm0, %xmm0

        vinsertf128 $0x1, %xmm1, %ymm0, %ymm0
        vmovups %ymm0, \xmem
    .endm

    .macro X86_TRSV_LN_EDGE8_TH16 nreg, tilesreg, yreg, xreg, lreg
        movq \tilesreg, %r8
        shlq $4, %r8
        cmpq \nreg, %r8
        jae 9f

        movq \nreg, %r9
        shlq $6, %r9
        movq \tilesreg, %rax
        imulq %r9, %rax
        leaq (\lreg,%rax), %r10      # final tile base
        movq %r10, %rbx

        leaq (\xreg,%r8,4), %rdx     # x edge
        leaq (\yreg,%r8,4), %rcx     # y edge
        vmovups (%rcx), %ymm0

        testq %r8, %r8
        jz 2f
        xorq %r11, %r11
1:
        vbroadcastss (\xreg,%r11,4), %ymm1
        movq %r11, %rax
        shlq $6, %rax
        vmovups (%r10,%rax), %ymm2
        vfnmadd231ps %ymm2, %ymm1, %ymm0
        incq %r11
        cmpq %r8, %r11
        jb 1b

2:
        vmovups %ymm0, (%rdx)
        movq %r8, %rax
        shlq $6, %rax
        addq %rax, %r10              # diagonal block base

        TRSV16N_DIAG_TOP_STEP 0
        TRSV16N_DIAG_TOP_STEP 1
        TRSV16N_DIAG_TOP_STEP 2
        TRSV16N_DIAG_TOP_STEP 3
        TRSV16N_DIAG_TOP_STEP 4
        TRSV16N_DIAG_TOP_STEP 5
        TRSV16N_DIAG_TOP_STEP 6
        TRSV16N_DIAG_TOP_STEP 7

        movq %r8, %r11
        addq $8, %r11
3:
        cmpq \nreg, %r11
        jae 9f

        vmovss (\yreg,%r11,4), %xmm0
        movq %r11, %r9
        andq $15, %r9
        xorq %rcx, %rcx
4:
        cmpq %r11, %rcx
        jae 5f
        vmovss (\xreg,%rcx,4), %xmm2
        movq %rcx, %rax
        shlq $6, %rax
        addq %rbx, %rax
        vmovss (%rax,%r9,4), %xmm1
        vfnmadd231ss %xmm1, %xmm2, %xmm0
        incq %rcx
        jmp 4b

5:
        movq %r11, %rax
        shlq $6, %rax
        addq %rbx, %rax
        vmovss (%rax,%r9,4), %xmm1
        vmulss %xmm1, %xmm0, %xmm0
        vmovss %xmm0, (\xreg,%r11,4)
        incq %r11
        jmp 3b
9:
    .endm

    .macro X86_TRSV_LT_EDGE8_TH16 nreg, tilesreg, xreg, lreg
        movq \tilesreg, %r8
        shlq $4, %r8
        cmpq \nreg, %r8
        jae 13f

        movq \nreg, %r9
        shlq $6, %r9
        movq \tilesreg, %rax
        imulq %r9, %rax
        leaq (\lreg,%rax), %r10      # final tile base
        movq %r10, %rbx

        leaq (\xreg,%r8,4), %rdx     # x edge
        movq %r8, %rdi
        addq $8, %rdi                # first scalar tail row

        movq \nreg, %r11
1:
        cmpq %rdi, %r11
        jbe 4f
        decq %r11

        vmovss (\xreg,%r11,4), %xmm0
        movq %r11, %rcx
        incq %rcx
2:
        cmpq \nreg, %rcx
        jae 3f
        vmovss (\xreg,%rcx,4), %xmm2
        movq %rcx, %r9
        andq $15, %r9
        movq %r11, %rax
        shlq $6, %rax
        addq %rbx, %rax
        vmovss (%rax,%r9,4), %xmm1
        vfnmadd231ss %xmm1, %xmm2, %xmm0
        incq %rcx
        jmp 2b

3:
        movq %r11, %r9
        andq $15, %r9
        movq %r11, %rax
        shlq $6, %rax
        addq %rbx, %rax
        vmovss (%rax,%r9,4), %xmm1
        vmulss %xmm1, %xmm0, %xmm0
        vmovss %xmm0, (\xreg,%r11,4)
        jmp 1b

4:
        movq %rdi, %r11
5:
        cmpq \nreg, %r11
        jae 8f
        vmovss (\xreg,%r11,4), %xmm2
        movq %r11, %r9
        andq $15, %r9
        xorq %rcx, %rcx
6:
        cmpq $8, %rcx
        jae 7f
        vmovss (%rdx,%rcx,4), %xmm0
        movq %r8, %rax
        addq %rcx, %rax
        shlq $6, %rax
        addq %rbx, %rax
        vmovss (%rax,%r9,4), %xmm1
        vfnmadd231ss %xmm1, %xmm2, %xmm0
        vmovss %xmm0, (%rdx,%rcx,4)
        incq %rcx
        jmp 6b

7:
        incq %r11
        jmp 5b

8:
        movq %r8, %rax
        shlq $6, %rax
        leaq (%rbx,%rax), %r11       # diagonal block base
        TRSV8_SOLVE_STRIDE64 (%rdx)

        testq %r8, %r8
        jz 13f

        vmovups (%rdx), %ymm8
        xorq %r11, %r11
9:
        cmpq %r8, %r11
        jae 13f

        movq %r11, %rax
        shlq $6, %rax
        leaq (%rbx,%rax), %r10
        vmovups (%r10), %ymm0
        vmulps %ymm8, %ymm0, %ymm0
        vhaddps %ymm0, %ymm0, %ymm0
        vhaddps %ymm0, %ymm0, %ymm0
        vextractf128 $1, %ymm0, %xmm1
        vaddss %xmm1, %xmm0, %xmm0

        vmovss (\xreg,%r11,4), %xmm2
        vsubss %xmm0, %xmm2, %xmm2

        movq %rdi, %rcx
10:
        cmpq \nreg, %rcx
        jae 11f
        vmovss (\xreg,%rcx,4), %xmm4
        movq %rcx, %r9
        andq $15, %r9
        vmovss (%r10,%r9,4), %xmm3
        vfnmadd231ss %xmm3, %xmm4, %xmm2
        incq %rcx
        jmp 10b

11:
        vmovss %xmm2, (\xreg,%r11,4)
        incq %r11
        jmp 9b
13:
    .endm

s_trsv_lt_th16:
    pushq %rbx
    pushq %rbp
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15

    movq %rcx, %r12              # n
    movq %rdi, %r13              # y
    movq %rsi, %r14              # x
    movq %rdx, %r15              # L

    testq %r12, %r12
    je .Ltrsv16_done

    # x <- y
    movq %r12, %rax
    shrq $3, %rax
    movq %r13, %rsi
    movq %r14, %rdi
.Ltrsv16_copy_loop:
    testq %rax, %rax
    jz .Ltrsv16_copy_done
    vmovups (%rsi), %ymm0
    vmovups %ymm0, (%rdi)
    addq $32, %rsi
    addq $32, %rdi
    decq %rax
    jmp .Ltrsv16_copy_loop

.Ltrsv16_copy_done:
    movq %r12, %rax
    andq $7, %rax
    jz .Ltrsv16_copy_tail_done
.Ltrsv16_copy_tail_loop:
    vmovss (%rsi), %xmm0
    vmovss %xmm0, (%rdi)
    addq $4, %rsi
    addq $4, %rdi
    decq %rax
    jnz .Ltrsv16_copy_tail_loop

.Ltrsv16_copy_tail_done:
    movq %r12, %rbx
    shrq $4, %rbx                # ntiles
    movq %r12, %rax
    andq $15, %rax
    jz .Ltrsv16_no_edge
    cmpq $8, %rax
    jb .Ltrsv16_scalar_edge
    X86_TRSV_LT_EDGE8_TH16 %r12, %rbx, %r14, %r15
    jmp .Ltrsv16_no_edge

.Ltrsv16_scalar_edge:
    X86_TRSV_LT_EDGE_SCALAR %r12, %rbx, %r14, %r15, 4, 4, 6, 15, 6, vmovss, vfnmadd231ss, vmulss

.Ltrsv16_no_edge:
    movq %r12, %rbx
    shrq $4, %rbx                # ntiles
    testq %rbx, %rbx
    jz .Ltrsv16_done
    decq %rbx                    # last block index
    movq %rbx, %rbp              # b = last..0

    movq %r12, %r9
    shlq $6, %r9                 # strip stride bytes = n*64

.Ltrsv16_block_loop:
    movq %rbp, %r8
    shlq $4, %r8                 # start = b*16

    movq %rbp, %rax
    imulq %r9, %rax
    leaq (%r15, %rax), %r10      # strip base (n x 16, row-major view)

    movq %r8, %rax
    shlq $6, %rax
    leaq (%r10, %rax), %r11      # diagonal 16x16 base

    leaq (%r14, %r8, 4), %rdx    # x_local (in/out)

    # Solve bottom-right 8x8, then bridge update, then top-left 8x8.
    leaq 544(%r11), %rax
    movq %rax, %r11
    TRSV8_SOLVE_STRIDE64 32(%rdx)
    subq $544, %r11

    vmovups 32(%rdx), %ymm8
    TRSV16_BRIDGE_MATVEC_8X8

    TRSV8_SOLVE_STRIDE64 (%rdx)

    testq %r8, %r8
    jz .Ltrsv16_next_block

    # Update prefix blocks in x using solved x_local.
    movq %r10, %rdx
    movq %r14, %rdi
    leaq (%r14, %r8, 4), %rcx    # x_local

    movq %r8, %rax
    shrq $4, %rax                 # number of 16-row prefix panels

.Ltrsv16_update_top_loop:
    TRSV16_UPDATE_TOP_MATVEC_8X16
    addq $512, %rdx
    addq $32, %rdi
    TRSV16_UPDATE_TOP_MATVEC_8X16
    addq $512, %rdx
    addq $32, %rdi
    decq %rax
    jnz .Ltrsv16_update_top_loop

.Ltrsv16_next_block:
    decq %rbp
    jns .Ltrsv16_block_loop
    jmp .Ltrsv16_done

.Ltrsv16_scalar:
    X86_TRSV_LT_SCALAR %r12, %r13, %r14, %r15, 4, 4, 6, 15, 6, vmovss, vfnmadd231ss, vmulss

.Ltrsv16_done:
    vzeroupper
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbp
    popq %rbx
    ret
    .size s_trsv_lt_th16, .-s_trsv_lt_th16

# ============================================================================
# s_trsv_ln_th16(y, x, L, n)
# Solves L x = y for TH=16.
# ============================================================================
    .global s_trsv_ln_th16
    .type s_trsv_ln_th16, @function
s_trsv_ln_th16:
    pushq %rbx
    pushq %rbp
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15

    movq %rcx, %r12              # n
    movq %rdi, %r13              # y
    movq %rsi, %r14              # x
    movq %rdx, %r15              # L

    testq %r12, %r12
    je .Ltrsvn16_done

    movq %r12, %rbp
    shrq $4, %rbp                # ntiles

    movq %r12, %r9
    shlq $6, %r9                 # row-strip stride bytes = n*64

    xorq %rbx, %rbx              # b = 0
.Ltrsvn16_block_loop:
    cmpq %rbp, %rbx
    jge .Ltrsvn16_after_full

    movq %rbx, %r8
    shlq $4, %r8                 # start = b*16

    leaq (%r14, %r8, 4), %rdx    # x_local
    leaq (%r13, %r8, 4), %rcx    # y_local

    vmovups (%rcx), %ymm0
    vmovups 32(%rcx), %ymm1

    testq %r8, %r8
    jz .Ltrsvn16_skip_prev

    movq %rbx, %rax
    imulq %r9, %rax
    leaq (%r15, %rax), %r10      # block-row base (16 x n view)

    xorq %r11, %r11              # c = 0
    movq %r8, %rcx
    shrq $1, %rcx                # previous columns are even for TH=16
    jz .Ltrsvn16_skip_prev
.Ltrsvn16_prev_loop:
    vbroadcastss (%r14, %r11, 4), %ymm2
    movq %r11, %rax
    shlq $6, %rax
    vmovups (%r10, %rax), %ymm3
    vmovups 32(%r10, %rax), %ymm4
    vfnmadd231ps %ymm3, %ymm2, %ymm0
    vfnmadd231ps %ymm4, %ymm2, %ymm1

    vbroadcastss 4(%r14, %r11, 4), %ymm2
    vmovups 64(%r10, %rax), %ymm3
    vmovups 96(%r10, %rax), %ymm4
    vfnmadd231ps %ymm3, %ymm2, %ymm0
    vfnmadd231ps %ymm4, %ymm2, %ymm1

    addq $2, %r11
    decq %rcx
    jnz .Ltrsvn16_prev_loop

.Ltrsvn16_skip_prev:
    vmovups %ymm0, (%rdx)
    vmovups %ymm1, 32(%rdx)

    # Diagonal block pointer
    movq %rbx, %rax
    imulq %r9, %rax
    leaq (%r15, %rax), %r10
    movq %r8, %rax
    shlq $6, %rax
    addq %rax, %r10

    # --------------------------------------------------------------------
    # Diagonal 16x16 solve split in 8x8 + vector update + 8x8
    # --------------------------------------------------------------------

    # Step 1: solve upper-left 8x8 (k=0..7)
    TRSV16N_DIAG_TOP_STEP 0
    TRSV16N_DIAG_TOP_STEP 1
    TRSV16N_DIAG_TOP_STEP 2
    TRSV16N_DIAG_TOP_STEP 3
    TRSV16N_DIAG_TOP_STEP 4
    TRSV16N_DIAG_TOP_STEP 5
    TRSV16N_DIAG_TOP_STEP 6
    TRSV16N_DIAG_TOP_STEP 7

    # Step 2: vectorized update of lower half (rows 8..15) with cols 0..7
.Ltrsvn16_diag_mid_update:
    vmovups 32(%rdx), %ymm0
    TRSV16N_MID_UPDATE 0
    TRSV16N_MID_UPDATE 1
    TRSV16N_MID_UPDATE 2
    TRSV16N_MID_UPDATE 3
    TRSV16N_MID_UPDATE 4
    TRSV16N_MID_UPDATE 5
    TRSV16N_MID_UPDATE 6
    TRSV16N_MID_UPDATE 7

.Ltrsvn16_diag_mid_store:
    vmovups %ymm0, 32(%rdx)

    # Step 3: solve lower-right 8x8 (k=8..15)
    TRSV16N_DIAG_BOT_STEP 8
    TRSV16N_DIAG_BOT_STEP 9
    TRSV16N_DIAG_BOT_STEP 10
    TRSV16N_DIAG_BOT_STEP 11
    TRSV16N_DIAG_BOT_STEP 12
    TRSV16N_DIAG_BOT_STEP 13
    TRSV16N_DIAG_BOT_STEP 14
    TRSV16N_DIAG_BOT_STEP 15

.Ltrsvn16_next_block:
    incq %rbx
    jmp .Ltrsvn16_block_loop

.Ltrsvn16_after_full:
    movq %r12, %rax
    andq $15, %rax
    jz .Ltrsvn16_done
    cmpq $8, %rax
    jb .Ltrsvn16_scalar_edge
    X86_TRSV_LN_EDGE8_TH16 %r12, %rbp, %r13, %r14, %r15
    jmp .Ltrsvn16_done

.Ltrsvn16_scalar_edge:
    X86_TRSV_LN_EDGE_SCALAR %r12, %rbp, %r13, %r14, %r15, 4, 4, 6, 15, 6, vmovss, vfnmadd231ss, vmulss
    jmp .Ltrsvn16_done

.Ltrsvn16_scalar:
    X86_TRSV_LN_SCALAR %r12, %r13, %r14, %r15, 4, 4, 6, 15, 6, vmovss, vfnmadd231ss, vmulss

.Ltrsvn16_done:
    vzeroupper
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbp
    popq %rbx
    ret
    .size s_trsv_ln_th16, .-s_trsv_ln_th16

# ============================================================================
# kernel_strsv_lt_inv_8_noedge(k, A, sda, z)
# BLASFEO-style LT TRSV microkernel for full 8x8 blocks.
# Inverse diagonal is read from A diagonal entries.
# ============================================================================
    .type kernel_strsv_lt_inv_8_noedge, @function
kernel_strsv_lt_inv_8_noedge:
    # args:
    #   rdi = k
    #   rsi = A
    #   rdx = sda
    #   rcx = z (also x and y, in-place)

    vxorps %ymm0, %ymm0, %ymm0
    vmovaps %ymm0, %ymm1
    vmovaps %ymm0, %ymm2
    vmovaps %ymm0, %ymm3
    vmovaps %ymm0, %ymm4
    vmovaps %ymm0, %ymm5
    vmovaps %ymm0, %ymm6
    vmovaps %ymm0, %ymm7

    # inner_kernel_gemv_add_t_8_lib8 (no edge)
    movq %rdi, %r10
    subl $8, %r10d
    movq %rsi, %r11
    movq %rdx, %r9
    sall $5, %r9d                # 8*sda*sizeof(float)
    addq %r9, %r11               # A + 8*sda
    leaq 32(%rcx), %rax          # x + 8

    cmpl $0, %r10d
    jle .Lk8i_gemv_done

    .p2align 3
.Lk8i_gemv_loop:
    vmovups 0(%rax), %ymm12

    vmovaps 0(%r11), %ymm8
    vmulps %ymm8, %ymm12, %ymm15
    vaddps %ymm0, %ymm15, %ymm0

    vmovaps 32(%r11), %ymm8
    vmulps %ymm8, %ymm12, %ymm15
    vaddps %ymm1, %ymm15, %ymm1

    vmovaps 64(%r11), %ymm8
    vmulps %ymm8, %ymm12, %ymm15
    vaddps %ymm2, %ymm15, %ymm2

    vmovaps 96(%r11), %ymm8
    vmulps %ymm8, %ymm12, %ymm15
    vaddps %ymm3, %ymm15, %ymm3

    vmovaps 128(%r11), %ymm8
    vmulps %ymm8, %ymm12, %ymm15
    vaddps %ymm4, %ymm15, %ymm4

    vmovaps 160(%r11), %ymm8
    vmulps %ymm8, %ymm12, %ymm15
    vaddps %ymm5, %ymm15, %ymm5

    vmovaps 192(%r11), %ymm8
    vmulps %ymm8, %ymm12, %ymm15
    vaddps %ymm6, %ymm15, %ymm6

    vmovaps 224(%r11), %ymm8
    vmulps %ymm8, %ymm12, %ymm15
    vaddps %ymm7, %ymm15, %ymm7

    addq %r9, %r11
    addq $32, %rax
    subl $8, %r10d
    cmpl $7, %r10d
    jg .Lk8i_gemv_loop

.Lk8i_gemv_done:
    # inner_blend_t_scale_m11_8_lib8
    vhaddps %ymm1, %ymm0, %ymm0
    vhaddps %ymm3, %ymm2, %ymm2
    vhaddps %ymm5, %ymm4, %ymm4
    vhaddps %ymm7, %ymm6, %ymm6

    vhaddps %ymm2, %ymm0, %ymm0
    vhaddps %ymm6, %ymm4, %ymm4

    vperm2f128 $0x20, %ymm4, %ymm0, %ymm1
    vperm2f128 $0x13, %ymm0, %ymm4, %ymm0
    vaddps %ymm0, %ymm1, %ymm0

    vmovups 0(%rcx), %ymm14
    vsubps %ymm0, %ymm14, %ymm0

    # inner_edge_trsv_lt_inv_8_lib8 (full-block path only)
    movq %rsi, %r10              # A

    vxorps %ymm14, %ymm14, %ymm14

    vmovaps 0(%r10), %ymm12
    vblendps $0x01, %ymm14, %ymm12, %ymm12
    vmovaps 32(%r10), %ymm13
    vblendps $0x03, %ymm14, %ymm13, %ymm13
    vunpcklps %ymm13, %ymm12, %ymm8
    vunpckhps %ymm13, %ymm12, %ymm9

    vmovaps 64(%r10), %ymm12
    vblendps $0x07, %ymm14, %ymm12, %ymm12
    vmovaps 96(%r10), %ymm13
    vblendps $0x0f, %ymm14, %ymm13, %ymm13
    vunpcklps %ymm13, %ymm12, %ymm10
    vunpckhps %ymm13, %ymm12, %ymm11

    vshufps $0x44, %ymm10, %ymm8, %ymm7
    vshufps $0xee, %ymm10, %ymm8, %ymm4
    vshufps $0x44, %ymm11, %ymm9, %ymm5
    vshufps $0xee, %ymm11, %ymm9, %ymm6
    vextractf128 $0x1, %ymm7, %xmm7
    vextractf128 $0x1, %ymm4, %xmm8
    vextractf128 $0x1, %ymm5, %xmm9
    vextractf128 $0x1, %ymm6, %xmm10

    vmovaps 144(%r10), %xmm12
    vblendps $0x01, %xmm14, %xmm12, %xmm12
    vmovaps 176(%r10), %xmm13
    vblendps $0x03, %xmm14, %xmm13, %xmm13
    vunpcklps %xmm13, %xmm12, %xmm1
    vunpckhps %xmm13, %xmm12, %xmm2

    vmovaps 208(%r10), %xmm12
    vblendps $0x07, %xmm14, %xmm12, %xmm12
    vmovaps 240(%r10), %xmm13
    vblendps $0x0f, %xmm14, %xmm13, %xmm13
    vunpcklps %xmm13, %xmm12, %xmm3
    vunpckhps %xmm13, %xmm12, %xmm15

    vshufps $0xee, %xmm3, %xmm1, %xmm11
    vshufps $0x44, %xmm15, %xmm2, %xmm12
    vshufps $0xee, %xmm15, %xmm2, %xmm13

    vxorps %ymm14, %ymm14, %ymm14
    vextractf128 $0x1, %ymm0, %xmm1

    vshufps $0xff, %xmm1, %xmm1, %xmm2
    vbroadcastss 252(%r10), %xmm15
    vmulps %xmm2, %xmm15, %xmm2
    vblendps $0x08, %xmm2, %xmm1, %xmm1
    vmulps %xmm10, %xmm2, %xmm15
    vsubps %xmm15, %xmm0, %xmm0
    vmulps %xmm13, %xmm2, %xmm15
    vsubps %xmm15, %xmm1, %xmm1

    vshufps $0xaa, %xmm1, %xmm1, %xmm2
    vbroadcastss 216(%r10), %xmm15
    vmulps %xmm2, %xmm15, %xmm2
    vblendps $0x04, %xmm2, %xmm1, %xmm1
    vmulps %xmm9, %xmm2, %xmm15
    vsubps %xmm15, %xmm0, %xmm0
    vmulps %xmm12, %xmm2, %xmm15
    vsubps %xmm15, %xmm1, %xmm1

    vshufps $0x55, %xmm1, %xmm1, %xmm2
    vbroadcastss 180(%r10), %xmm15
    vmulps %xmm2, %xmm15, %xmm2
    vblendps $0x02, %xmm2, %xmm1, %xmm1
    vmulps %xmm8, %xmm2, %xmm15
    vsubps %xmm15, %xmm0, %xmm0
    vmulps %xmm11, %xmm2, %xmm15
    vsubps %xmm15, %xmm1, %xmm1

    vshufps $0x00, %xmm1, %xmm1, %xmm2
    vbroadcastss 144(%r10), %xmm15
    vmulps %xmm2, %xmm15, %xmm2
    vblendps $0x01, %xmm2, %xmm1, %xmm1
    vmulps %xmm7, %xmm2, %xmm15
    vsubps %xmm15, %xmm0, %xmm0

    vshufps $0xff, %xmm0, %xmm0, %xmm2
    vbroadcastss 108(%r10), %xmm15
    vmulps %xmm2, %xmm15, %xmm2
    vblendps $0x08, %xmm2, %xmm0, %xmm0
    vmulps %xmm6, %xmm2, %xmm15
    vsubps %xmm15, %xmm0, %xmm0

    vshufps $0xaa, %xmm0, %xmm0, %xmm2
    vbroadcastss 72(%r10), %xmm15
    vmulps %xmm2, %xmm15, %xmm2
    vblendps $0x04, %xmm2, %xmm0, %xmm0
    vmulps %xmm5, %xmm2, %xmm15
    vsubps %xmm15, %xmm0, %xmm0

    vshufps $0x55, %xmm0, %xmm0, %xmm2
    vbroadcastss 36(%r10), %xmm15
    vmulps %xmm2, %xmm15, %xmm2
    vblendps $0x02, %xmm2, %xmm0, %xmm0
    vmulps %xmm4, %xmm2, %xmm15
    vsubps %xmm15, %xmm0, %xmm0

    vshufps $0x00, %xmm0, %xmm0, %xmm2
    vbroadcastss 0(%r10), %xmm15
    vmulps %xmm2, %xmm15, %xmm2
    vblendps $0x01, %xmm2, %xmm0, %xmm0

    vinsertf128 $0x1, %xmm1, %ymm0, %ymm0
    vmovups %ymm0, 0(%rcx)
    ret
    .size kernel_strsv_lt_inv_8_noedge, .-kernel_strsv_lt_inv_8_noedge

# ============================================================================
# s_trsv_lt_th8(y, x, L, n)
# BLASFEO-like TH8 path; inverse diagonal is read from L diagonal entries.
# ============================================================================
    .global s_trsv_lt_th8
    .type s_trsv_lt_th8, @function
s_trsv_lt_th8:
    pushq %rbp
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    subq $8, %rsp

    movq %rdi, %r12              # y
    movq %rsi, %r13              # x
    movq %rdx, %r14              # L
    movq %rcx, %rbp              # n

    testq %rbp, %rbp
    je .Ltrsvt8blk_done

    # x <- y
    movq %rbp, %r11
    shrq $3, %r11
    movq %r12, %r9
    movq %r13, %r10
.Ltrsvt8blk_copy_loop:
    testq %r11, %r11
    jz .Ltrsvt8blk_copy_done
    vmovups 0(%r9), %ymm0
    vmovups %ymm0, 0(%r10)
    addq $32, %r9
    addq $32, %r10
    decq %r11
    jmp .Ltrsvt8blk_copy_loop

.Ltrsvt8blk_copy_done:
    movq %rbp, %rax
    andq $7, %rax
    jz .Ltrsvt8blk_copy_tail_done
.Ltrsvt8blk_copy_tail_loop:
    vmovss 0(%r9), %xmm0
    vmovss %xmm0, 0(%r10)
    addq $4, %r9
    addq $4, %r10
    decq %rax
    jnz .Ltrsvt8blk_copy_tail_loop

.Ltrsvt8blk_copy_tail_done:
    movq %rbp, %r15
    shrq $3, %r15                # full tiles
    movq %rbp, %rax
    andq $7, %rax
    jz .Ltrsvt8blk_no_edge
    X86_TRSV_LT_EDGE_SCALAR %rbp, %r15, %r13, %r14, 4, 3, 5, 7, 5, vmovss, vfnmadd231ss, vmulss

.Ltrsvt8blk_no_edge:
    shlq $3, %r15                # rows covered by full tiles
    testq %r15, %r15
    jz .Ltrsvt8blk_done
    xorq %rbx, %rbx              # i = 0

.Ltrsvt8blk_loop:
    movq %r15, %rax
    subq %rbx, %rax
    subq $8, %rax                # idx = n - i - 8

    movq %rax, %rdx
    shrq $3, %rdx                # idx/8
    movq %rbp, %r11
    shlq $5, %r11                # strip stride bytes = n*32
    imulq %r11, %rdx             # (idx/8) * 8*n*sizeof(float)
    leaq (%r14, %rdx), %rsi
    movq %rax, %rdx
    shlq $5, %rdx                # idx*8*sizeof(float)
    addq %rdx, %rsi              # A pointer

    leaq (%r13, %rax, 4), %rcx   # x/y/z + idx
    leaq 8(%rbx), %rdi           # k = i + 8
    movq %rbp, %rdx              # sda = n
    call kernel_strsv_lt_inv_8_noedge

    addq $8, %rbx
    cmpq %r15, %rbx
    jb .Ltrsvt8blk_loop
    jmp .Ltrsvt8blk_done

.Ltrsvt8blk_scalar:
    X86_TRSV_LT_SCALAR %rbp, %r12, %r13, %r14, 4, 3, 5, 7, 5, vmovss, vfnmadd231ss, vmulss

.Ltrsvt8blk_done:
    vzeroupper
    addq $8, %rsp
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbx
    popq %rbp
    ret
    .size s_trsv_lt_th8, .-s_trsv_lt_th8

# ============================================================================
# s_trsv_ln_th8(y, x, L, n)
# Solves L x = y for TH=8.
# ============================================================================
    .global s_trsv_ln_th8
    .type s_trsv_ln_th8, @function
s_trsv_ln_th8:
    pushq %rbx
    pushq %rbp
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15

    movq %rcx, %r12              # n
    movq %rdi, %r13              # y
    movq %rsi, %r14              # x
    movq %rdx, %r15              # L

    testq %r12, %r12
    je .Ltrsvn8_done

    movq %r12, %rbp
    shrq $3, %rbp                # ntiles

    movq %r12, %r9
    shlq $5, %r9                 # row-strip stride bytes = n*32

    xorq %rbx, %rbx              # b = 0
.Ltrsvn8_block_loop:
    cmpq %rbp, %rbx
    jge .Ltrsvn8_after_full

    movq %rbx, %r8
    shlq $3, %r8                 # start = b*8

    leaq (%r14, %r8, 4), %rdx    # x_local
    leaq (%r13, %r8, 4), %rcx    # y_local
    vmovups (%rcx), %ymm0

    testq %r8, %r8
    jz .Ltrsvn8_skip_prev

    movq %rbx, %rax
    imulq %r9, %rax
    leaq (%r15, %rax), %r10      # block-row base (8 x n view)

    xorq %r11, %r11              # c = 0
    movq %r8, %rcx
    shrq $1, %rcx                # previous columns are even for TH=8
    jz .Ltrsvn8_skip_prev
.Ltrsvn8_prev_loop:
    vbroadcastss (%r14, %r11, 4), %ymm2
    movq %r11, %rax
    shlq $5, %rax
    vmovups (%r10, %rax), %ymm3
    vfnmadd231ps %ymm3, %ymm2, %ymm0

    vbroadcastss 4(%r14, %r11, 4), %ymm2
    vmovups 32(%r10, %rax), %ymm3
    vfnmadd231ps %ymm3, %ymm2, %ymm0

    addq $2, %r11
    decq %rcx
    jnz .Ltrsvn8_prev_loop

.Ltrsvn8_skip_prev:
    vmovups %ymm0, (%rdx)

    # Diagonal block pointer
    movq %rbx, %rax
    imulq %r9, %rax
    leaq (%r15, %rax), %r10
    movq %r8, %rax
    shlq $5, %rax
    addq %rax, %r10

    TRSV8N_DIAG_STEP 0
    TRSV8N_DIAG_STEP 1
    TRSV8N_DIAG_STEP 2
    TRSV8N_DIAG_STEP 3
    TRSV8N_DIAG_STEP 4
    TRSV8N_DIAG_STEP 5
    TRSV8N_DIAG_STEP 6
    TRSV8N_DIAG_STEP 7

.Ltrsvn8_next_block:
    incq %rbx
    jmp .Ltrsvn8_block_loop

.Ltrsvn8_after_full:
    movq %r12, %rax
    andq $7, %rax
    jz .Ltrsvn8_done
    X86_TRSV_LN_EDGE_SCALAR %r12, %rbp, %r13, %r14, %r15, 4, 3, 5, 7, 5, vmovss, vfnmadd231ss, vmulss
    jmp .Ltrsvn8_done

.Ltrsvn8_scalar:
    X86_TRSV_LN_SCALAR %r12, %r13, %r14, %r15, 4, 3, 5, 7, 5, vmovss, vfnmadd231ss, vmulss

.Ltrsvn8_done:
    vzeroupper
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbp
    popq %rbx
    ret
    .size s_trsv_ln_th8, .-s_trsv_ln_th8

# ============================================================================
# d_trsv_ln_th8(y, x, L, n)
# Solves L x = y for TH=8.
# ============================================================================
    .macro DTRSV8N_DIAG_STEP k
        vmovsd ((\k)*8)(%rdx), %xmm0
        .set __j, 0
        .rept (\k)
            vmovsd ((__j)*64 + (\k)*8)(%r10), %xmm1
            vmovsd ((__j)*8)(%rdx), %xmm2
            vfnmadd231sd %xmm1, %xmm2, %xmm0
            .set __j, __j+1
        .endr
        vmovsd ((\k)*64 + (\k)*8)(%r10), %xmm1
        vmulsd %xmm1, %xmm0, %xmm0
        vmovsd %xmm0, ((\k)*8)(%rdx)
    .endm

    .global d_trsv_ln_th8
    .type d_trsv_ln_th8, @function
d_trsv_ln_th8:
    pushq %rbx
    pushq %rbp
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15

    movq %rcx, %r12              # n
    movq %rdi, %r13              # y
    movq %rsi, %r14              # x
    movq %rdx, %r15              # L

    testq %r12, %r12
    je .Ldtrsvn8_done

    movq %r12, %rbp
    shrq $3, %rbp                # ntiles

    movq %r12, %r9
    shlq $6, %r9                 # row-strip stride bytes = n*64

    xorq %rbx, %rbx              # b = 0
.Ldtrsvn8_block_loop:
    cmpq %rbp, %rbx
    jge .Ldtrsvn8_after_full

    movq %rbx, %r8
    shlq $3, %r8                 # start = b*8

    leaq (%r14, %r8, 8), %rdx    # x_local
    leaq (%r13, %r8, 8), %rcx    # y_local
    vmovupd 0(%rcx), %ymm0
    vmovupd 32(%rcx), %ymm1

    testq %r8, %r8
    jz .Ldtrsvn8_skip_prev

    movq %rbx, %rax
    imulq %r9, %rax
    leaq (%r15, %rax), %r10      # block-row base (8 x n view)

    xorq %r11, %r11              # c = 0
    movq %r8, %rcx
    shrq $1, %rcx                # previous columns are even for TH=8
    jz .Ldtrsvn8_skip_prev

    .p2align 4
.Ldtrsvn8_prev_loop:
    vbroadcastsd 0(%r14, %r11, 8), %ymm2
    movq %r11, %rax
    shlq $6, %rax
    vmovupd 0(%r10, %rax), %ymm3
    vmovupd 32(%r10, %rax), %ymm4
    vfnmadd231pd %ymm3, %ymm2, %ymm0
    vfnmadd231pd %ymm4, %ymm2, %ymm1

    vbroadcastsd 8(%r14, %r11, 8), %ymm2
    vmovupd 64(%r10, %rax), %ymm3
    vmovupd 96(%r10, %rax), %ymm4
    vfnmadd231pd %ymm3, %ymm2, %ymm0
    vfnmadd231pd %ymm4, %ymm2, %ymm1

    addq $2, %r11
    decq %rcx
    jnz .Ldtrsvn8_prev_loop

.Ldtrsvn8_skip_prev:
    vmovupd %ymm0, 0(%rdx)
    vmovupd %ymm1, 32(%rdx)

    # Diagonal block pointer
    movq %rbx, %rax
    imulq %r9, %rax
    leaq (%r15, %rax), %r10
    movq %r8, %rax
    shlq $6, %rax
    addq %rax, %r10

    DTRSV8N_DIAG_STEP 0
    DTRSV8N_DIAG_STEP 1
    DTRSV8N_DIAG_STEP 2
    DTRSV8N_DIAG_STEP 3
    DTRSV8N_DIAG_STEP 4
    DTRSV8N_DIAG_STEP 5
    DTRSV8N_DIAG_STEP 6
    DTRSV8N_DIAG_STEP 7

.Ldtrsvn8_next_block:
    incq %rbx
    jmp .Ldtrsvn8_block_loop

.Ldtrsvn8_after_full:
    movq %r12, %rax
    andq $7, %rax
    jz .Ldtrsvn8_done
    X86_TRSV_LN_EDGE_SCALAR %r12, %rbp, %r13, %r14, %r15, 8, 3, 6, 7, 6, vmovsd, vfnmadd231sd, vmulsd
    jmp .Ldtrsvn8_done

.Ldtrsvn8_scalar:
    X86_TRSV_LN_SCALAR %r12, %r13, %r14, %r15, 8, 3, 6, 7, 6, vmovsd, vfnmadd231sd, vmulsd

.Ldtrsvn8_done:
    vzeroupper
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbp
    popq %rbx
    ret
    .size d_trsv_ln_th8, .-d_trsv_ln_th8

# ============================================================================
# d_trsv_lt_th8(y, x, L, n)
# Solves L^T x = y for TH=8.
# ============================================================================
    .macro DTRSV8T_DIAG_STEP k
        vmovsd ((\k)*8)(%rdx), %xmm0
        .set __j, (\k)+1
        .rept 8-((\k)+1)
            vmovsd ((\k)*64 + (__j)*8)(%r10), %xmm1
            vmovsd ((__j)*8)(%rdx), %xmm2
            vfnmadd231sd %xmm1, %xmm2, %xmm0
            .set __j, __j+1
        .endr
        vmovsd ((\k)*64 + (\k)*8)(%r10), %xmm1
        vmulsd %xmm1, %xmm0, %xmm0
        vmovsd %xmm0, ((\k)*8)(%rdx)
    .endm

    .type kernel_dtrsv_lt_inv_8_noedge, @function
kernel_dtrsv_lt_inv_8_noedge:
    # args:
    #   rdi = k
    #   rsi = A
    #   rdx = sda
    #   rcx = z (also x and y, in-place)

    vxorpd %ymm0, %ymm0, %ymm0
    vmovapd %ymm0, %ymm1
    vmovapd %ymm0, %ymm2
    vmovapd %ymm0, %ymm3
    vmovapd %ymm0, %ymm4
    vmovapd %ymm0, %ymm5
    vmovapd %ymm0, %ymm6
    vmovapd %ymm0, %ymm7

    # Accumulate the contribution from already solved trailing blocks.
    movq %rdi, %r10
    subq $8, %r10
    movq %rsi, %r11
    movq %rdx, %r9
    shlq $6, %r9                 # 8*sda*sizeof(double)
    addq %r9, %r11               # A + 8*sda
    leaq 64(%rcx), %rax          # x + 8

    cmpq $0, %r10
    jle .Ldk8i_gemv_done

    .p2align 4
.Ldk8i_gemv_loop:
    vmovupd 0(%rax), %ymm12
    vmovupd 32(%rax), %ymm13

    vmovupd 0(%r11), %ymm14
    vmulpd %ymm12, %ymm14, %ymm14
    vmovupd 32(%r11), %ymm15
    vfmadd231pd %ymm13, %ymm15, %ymm14
    vaddpd %ymm14, %ymm0, %ymm0

    vmovupd 64(%r11), %ymm14
    vmulpd %ymm12, %ymm14, %ymm14
    vmovupd 96(%r11), %ymm15
    vfmadd231pd %ymm13, %ymm15, %ymm14
    vaddpd %ymm14, %ymm1, %ymm1

    vmovupd 128(%r11), %ymm14
    vmulpd %ymm12, %ymm14, %ymm14
    vmovupd 160(%r11), %ymm15
    vfmadd231pd %ymm13, %ymm15, %ymm14
    vaddpd %ymm14, %ymm2, %ymm2

    vmovupd 192(%r11), %ymm14
    vmulpd %ymm12, %ymm14, %ymm14
    vmovupd 224(%r11), %ymm15
    vfmadd231pd %ymm13, %ymm15, %ymm14
    vaddpd %ymm14, %ymm3, %ymm3

    vmovupd 256(%r11), %ymm14
    vmulpd %ymm12, %ymm14, %ymm14
    vmovupd 288(%r11), %ymm15
    vfmadd231pd %ymm13, %ymm15, %ymm14
    vaddpd %ymm14, %ymm4, %ymm4

    vmovupd 320(%r11), %ymm14
    vmulpd %ymm12, %ymm14, %ymm14
    vmovupd 352(%r11), %ymm15
    vfmadd231pd %ymm13, %ymm15, %ymm14
    vaddpd %ymm14, %ymm5, %ymm5

    vmovupd 384(%r11), %ymm14
    vmulpd %ymm12, %ymm14, %ymm14
    vmovupd 416(%r11), %ymm15
    vfmadd231pd %ymm13, %ymm15, %ymm14
    vaddpd %ymm14, %ymm6, %ymm6

    vmovupd 448(%r11), %ymm14
    vmulpd %ymm12, %ymm14, %ymm14
    vmovupd 480(%r11), %ymm15
    vfmadd231pd %ymm13, %ymm15, %ymm14
    vaddpd %ymm14, %ymm7, %ymm7

    addq %r9, %r11
    addq $64, %rax
    subq $8, %r10
    cmpq $7, %r10
    jg .Ldk8i_gemv_loop

.Ldk8i_gemv_done:
    # Horizontally reduce the eight accumulators and subtract from z.
    vextractf128 $1, %ymm0, %xmm14
    vaddpd %xmm14, %xmm0, %xmm0
    vhaddpd %xmm0, %xmm0, %xmm0
    vextractf128 $1, %ymm1, %xmm14
    vaddpd %xmm14, %xmm1, %xmm1
    vhaddpd %xmm1, %xmm1, %xmm1
    vextractf128 $1, %ymm2, %xmm14
    vaddpd %xmm14, %xmm2, %xmm2
    vhaddpd %xmm2, %xmm2, %xmm2
    vextractf128 $1, %ymm3, %xmm14
    vaddpd %xmm14, %xmm3, %xmm3
    vhaddpd %xmm3, %xmm3, %xmm3

    vunpcklpd %xmm1, %xmm0, %xmm8
    vunpcklpd %xmm3, %xmm2, %xmm9
    vinsertf128 $1, %xmm9, %ymm8, %ymm8
    vmovupd 0(%rcx), %ymm10
    vsubpd %ymm8, %ymm10, %ymm10
    vmovupd %ymm10, 0(%rcx)

    vextractf128 $1, %ymm4, %xmm14
    vaddpd %xmm14, %xmm4, %xmm4
    vhaddpd %xmm4, %xmm4, %xmm4
    vextractf128 $1, %ymm5, %xmm14
    vaddpd %xmm14, %xmm5, %xmm5
    vhaddpd %xmm5, %xmm5, %xmm5
    vextractf128 $1, %ymm6, %xmm14
    vaddpd %xmm14, %xmm6, %xmm6
    vhaddpd %xmm6, %xmm6, %xmm6
    vextractf128 $1, %ymm7, %xmm14
    vaddpd %xmm14, %xmm7, %xmm7
    vhaddpd %xmm7, %xmm7, %xmm7

    vunpcklpd %xmm5, %xmm4, %xmm8
    vunpcklpd %xmm7, %xmm6, %xmm9
    vinsertf128 $1, %xmm9, %ymm8, %ymm8
    vmovupd 32(%rcx), %ymm10
    vsubpd %ymm8, %ymm10, %ymm10
    vmovupd %ymm10, 32(%rcx)

    movq %rsi, %r10              # A
    movq %rcx, %rdx              # z
    DTRSV8T_DIAG_STEP 7
    DTRSV8T_DIAG_STEP 6
    DTRSV8T_DIAG_STEP 5
    DTRSV8T_DIAG_STEP 4
    DTRSV8T_DIAG_STEP 3
    DTRSV8T_DIAG_STEP 2
    DTRSV8T_DIAG_STEP 1
    DTRSV8T_DIAG_STEP 0
    ret
    .size kernel_dtrsv_lt_inv_8_noedge, .-kernel_dtrsv_lt_inv_8_noedge

    .global d_trsv_lt_th8
    .type d_trsv_lt_th8, @function
d_trsv_lt_th8:
    pushq %rbp
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    subq $8, %rsp

    movq %rdi, %r12              # y
    movq %rsi, %r13              # x
    movq %rdx, %r14              # L
    movq %rcx, %rbp              # n

    testq %rbp, %rbp
    je .Ldtrsvt8blk_done

    # x <- y
    movq %rbp, %r11
    shrq $2, %r11
    movq %r12, %r9
    movq %r13, %r10
.Ldtrsvt8blk_copy_loop:
    testq %r11, %r11
    jz .Ldtrsvt8blk_copy_done
    vmovupd 0(%r9), %ymm0
    vmovupd %ymm0, 0(%r10)
    addq $32, %r9
    addq $32, %r10
    decq %r11
    jmp .Ldtrsvt8blk_copy_loop

.Ldtrsvt8blk_copy_done:
    movq %rbp, %rax
    andq $3, %rax
    jz .Ldtrsvt8blk_copy_tail_done
.Ldtrsvt8blk_copy_tail_loop:
    vmovsd 0(%r9), %xmm0
    vmovsd %xmm0, 0(%r10)
    addq $8, %r9
    addq $8, %r10
    decq %rax
    jnz .Ldtrsvt8blk_copy_tail_loop

.Ldtrsvt8blk_copy_tail_done:
    movq %rbp, %r15
    shrq $3, %r15                # full tiles
    movq %rbp, %rax
    andq $7, %rax
    jz .Ldtrsvt8blk_no_edge
    X86_TRSV_LT_EDGE_SCALAR %rbp, %r15, %r13, %r14, 8, 3, 6, 7, 6, vmovsd, vfnmadd231sd, vmulsd

.Ldtrsvt8blk_no_edge:
    shlq $3, %r15                # rows covered by full tiles
    testq %r15, %r15
    jz .Ldtrsvt8blk_done
    xorq %rbx, %rbx              # i = 0

.Ldtrsvt8blk_loop:
    movq %r15, %rax
    subq %rbx, %rax
    subq $8, %rax                # idx = n - i - 8

    movq %rax, %rdx
    shrq $3, %rdx                # idx/8
    movq %rbp, %r11
    shlq $6, %r11                # strip stride bytes = n*64
    imulq %r11, %rdx             # (idx/8) * 8*n*sizeof(double)
    leaq (%r14, %rdx), %rsi
    movq %rax, %rdx
    shlq $6, %rdx                # idx*8*sizeof(double)
    addq %rdx, %rsi              # A pointer

    leaq (%r13, %rax, 8), %rcx   # x/y/z + idx
    leaq 8(%rbx), %rdi           # k = i + 8
    movq %rbp, %rdx              # sda = n
    call kernel_dtrsv_lt_inv_8_noedge

    addq $8, %rbx
    cmpq %r15, %rbx
    jb .Ldtrsvt8blk_loop
    jmp .Ldtrsvt8blk_done

.Ldtrsvt8blk_scalar:
    X86_TRSV_LT_SCALAR %rbp, %r12, %r13, %r14, 8, 3, 6, 7, 6, vmovsd, vfnmadd231sd, vmulsd

.Ldtrsvt8blk_done:
    vzeroupper
    addq $8, %rsp
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbx
    popq %rbp
    ret
    .size d_trsv_lt_th8, .-d_trsv_lt_th8

.section .note.GNU-stack,"",@progbits
