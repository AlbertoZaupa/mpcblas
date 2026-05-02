# Porting Checklist

## Contract First

- Match the public C signature in `include/*.h`; exported assembly symbols must use the same routine name after applying the platform naming convention.
- Decode the routine name before porting: precision prefix, operation, transpose flags, tile height, row/column divisibility labels, and microkernel block size.
- Preserve tiled matrix layout. A tile is `TH x ncols`, stored column-major; dimensions are usually multiples of `TH`.
- Preserve transposed-input behavior. Routines that compute with `A'` still receive `A`; the algorithm must interpret the tiled input according to the repository convention rather than explicitly transposing.
- Preserve triangular conventions. Stored triangular factors keep the inverse of diagonal elements where the existing routine contract expects it.
- Preserve accumulation and aliasing semantics. Many kernels compute `dst = y + ...` or update an existing buffer; do not silently change whether the previous destination or source vector is read.

## ABI And Syntax

ARMv8 clang macOS:

- External symbols are normally prefixed with `_`, for example `_s_zero`.
- Arguments use `x0` through `x7` and vector/scalar FP arguments use `v0`, `s0`, or `d0` according to the ABI.
- Save and restore callee-saved general registers such as `x19` through `x28` when used.
- Existing files use `.globl`, `.p2align`, labels without leading dots, and NEON registers `v0` through `v31`.

ARMv8 gcc Linux:

- External symbols normally have no leading underscore.
- Arguments use the AArch64 ABI registers `x0` through `x7`.
- Existing files use `.globl` or `.global` and `.align`/`.p2align`; match the nearby file.

AVX2 gcc Linux:

- Use System V x86-64 argument registers: `rdi`, `rsi`, `rdx`, `rcx`, `r8`, `r9`, then stack.
- Preserve callee-saved registers `rbx`, `rbp`, and `r12` through `r15` when used.
- Existing AVX2 assembly uses AT&T syntax: source operands before destination operands, percent-prefixed registers, and memory forms like `32(%rdi)`.
- Add `vzeroupper` before returning from AVX code that uses YMM registers.
- Prefer `.global`, `.type <symbol>, @function`, and `.size <symbol>, .-<symbol>` in GCC Linux assembly when adding new functions.

## Vector Porting

- NEON `q`/`v*.4s` maps to 128-bit chunks; AVX2 `ymm` handles eight `f32` or four `f64` lanes. Recompute byte strides, loop increments, and horizontal reductions rather than translating one instruction at a time.
- For FMA, check operand order. NEON `fmla dst, a, b` accumulates into `dst`; AVX2 has forms such as `vfmadd231ps src1, src2, dst` where the encoded operand order matters.
- Use `vmovups` unless the code proves alignment at that access. The mempool often returns 64-byte aligned bases, but offsets and tile traversal still need checking.
- Keep enough independent accumulators to hide latency, but stay within the destination register file and ABI constraints.
- Recalculate tile byte sizes explicitly: `TH * cols * sizeof(element)` for tile strides, and `TH * TH * sizeof(element)` for square tile blocks.

## Integration

- Add the new symbol to the appropriate destination `src/asm/<target>/<toolchain>/<group>.s` file; do not create a new assembly file unless the makefile will build it.
- Add or update declarations in `include/*.h` only when the routine is newly exposed.
- If a C dispatcher or wrapper selects among specialized kernels, update the corresponding `src/*.c` path.
- If an existing test omits the new routine, extend the narrowest relevant `test/*.cpp` or `test/testrunner.cpp` check.
- Keep unrelated worktree changes intact. Read modified files before editing them and avoid broad formatting churn.

## Validation Ladder

1. Build the affected target with the destination tuple passed on the command line, for example:

```bash
make TARGET=avx2 TOOLCHAIN=gcc_linux CC=gcc CXX=g++ TARGET_CFLAGS="-mavx2 -mfma" fma_mv
```

2. Run the matching correctness executable, for example `./build/fma_mv.out`. Inspect the driver source before adding arguments.
3. Run `make ... testrunner && ./build/testrunner.out` when the routine affects shared utilities or multiple algorithms.
4. Run algorithm-level tests for shared kernels: `cholesky`, `trsm`, `spdinv`, `syrk`, `trmm`, `trsv`, `transpose`, or OCP timing/tests as relevant.
5. Compare performance against the source or existing destination kernel at `n=m=32`, `64`, and `128`. Use enough repetitions for stable small-matrix timings; follow the driver source for argument meaning.
