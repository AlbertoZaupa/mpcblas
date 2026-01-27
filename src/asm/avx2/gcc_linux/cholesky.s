.section .text
.global cholesky_rank8_update
.type cholesky_rank8_update, @function

cholesky_rank8_update:
    # Arguments:
    # rdi = L_start (pointer to the first block of the L column)
    # rsi = P_start (pointer to the submatrix of P to be updated)
    # rdx = m (number of blocks in the column)
    # rcx = stride in floats (8 * n)
    
    # Convert float stride to byte stride
    shl $2, %rcx          

    # Save L_start into rax so we can reuse rdi for inner-loop indexing
    mov %rdi, %rax

    # Initialize outer loop pointers
    # r10 will track L_j (starts at L_start)
    # r11 will track P_j,0 (starts at P_start)
    mov %rax, %r10        
    mov %rsi, %r11
    xor %r8, %r8          # j = 0

.Loop_j:
    cmp %rdx, %r8
    jge .End

    # Initialize inner loop pointers
    mov %rax, %rsi        # rsi = L_k pointer (starts at L_start)
    mov %r11, %rdi        # rdi = P_j,k pointer (starts at P_j,0)
    xor %r9, %r9          # k = 0

.Loop_k:
    # We only update the lower triangular part, so loop until k > j
    cmp %r8, %r9
    jg .End_k

    # --- Load 8x8 block of P_j,k into registers ---
    vmovaps (%rdi), %ymm0
    vmovaps 32(%rdi), %ymm1
    vmovaps 64(%rdi), %ymm2
    vmovaps 96(%rdi), %ymm3
    vmovaps 128(%rdi), %ymm4
    vmovaps 160(%rdi), %ymm5
    vmovaps 192(%rdi), %ymm6
    vmovaps 224(%rdi), %ymm7

    # --- Rank-8 Update: P_j,k -= L_j * L_k' ---
    # Unrolled loop over z = 0..7
    # ymm8 loads columns of L_j (from r10)
    # ymm9 broadcasts elements of L_k (from rsi)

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

    # z = 1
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

    # --- Store updated 8x8 block back to P_j,k ---
    vmovaps %ymm0, (%rdi)
    vmovaps %ymm1, 32(%rdi)
    vmovaps %ymm2, 64(%rdi)
    vmovaps %ymm3, 96(%rdi)
    vmovaps %ymm4, 128(%rdi)
    vmovaps %ymm5, 160(%rdi)
    vmovaps %ymm6, 192(%rdi)
    vmovaps %ymm7, 224(%rdi)

    # --- Advance inner-loop (k) pointers ---
    add %rcx, %rsi  # L_k moves down the L column (+= stride)
    add $256, %rdi  # P_j,k moves right in the P block-row (+= 256 bytes)
    inc %r9
    jmp .Loop_k

.End_k:
    # --- Advance outer-loop (j) pointers ---
    add %rcx, %r10  # L_j moves down the L column (+= stride)
    add %rcx, %r11  # P_j,0 moves down to the next P block-row (+= stride)
    inc %r8
    jmp .Loop_j

.End:
    vzeroupper
    ret

.size cholesky_rank8_update, .-cholesky_rank8_update
.section .note.GNU-stack,"",@progbits
