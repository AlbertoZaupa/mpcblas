---
name: arch-port
description: Port handwritten assembly and intrinsics routines between CPU architectures and toolchains such as armv8 clang_macos, armv8 gcc_linux, and avx2 gcc_linux. Use when Codex is asked about porting, translating, adapting, implementing, or reviewing low-level kernels across architecture/toolchain directories under src/asm or src/intrins, including symbol naming, ABI details, tiled matrix assumptions, register blocking, build integration, correctness tests, and performance checks.
---

# Arch Port

## General Principles

When you are given the task of "porting" a certain routine from one architecture + toolchain combination to a different one (let's say routine x for architecture, toolchain pair (y, z)), you should always keep in mind the following, unless otherwise specified:
- your goal is always maximum performance, and this principle should inform all your decisions.
- if x is implemented in assembly in (y, z), the same should be the case for (y', z'). Likewise, if x is implemented through intrinsics for y, it should also be implemented through intrinsics for y'.
- when you generate assembly code, make sure you are complying with the ABI of (y', z'). For example the MacOS, armv8 ABI requires that vector registers v8 through v15 are saved by the callee. Therefore you should generally prioritize using other vector registers, or push to the stack.
- when translating between armv8 and avx2 (in whatever direction), you should strictly adhere to the "high-level" structure of the code/algorithm found in the source code of the original routine. However, you will also need to account for architectural differences, like for example:
    - on armv8 simd registers are 128 bits wide, instead of the 256 on avx2. However 32 simd registers are available instead of the 16 of avx2, and therefore when porting from avx2 to armv8 you can maintain the same blocking patterns of the avx2 implementation, while using roughly double the registers. Instead when porting from armv8 to avx2 you can adapt blocking patterns by simply using half the registers and storing more data in a single register.
    - armv8 greatly simplifies broadcasting logic, because it allows you to index into specific lanes of vector registers. Therefore shuffle+broadcast or load+broadcast programming patterns should be avoided when porting from avx2 to armv8, instead just rely on indexing. When porting in the other direction, you will instead need to introduce shuffle+broadcast or load+broadcast patterns. You should generally find examples in the code of which approach to shuffling should be prefered for a given family of routines.

For an actual implementation or review, read `references/porting-checklist.md`.

## Repository Map

- Assembly sources live in `src/asm/<target>/<toolchain>/<routine-group>.s`, for example `src/asm/armv8/clang_macos/fma_mv.s` and `src/asm/avx2/gcc_linux/fma_mv.s`.
- Intrinsics sources live in `src/intrins/<target>/*.c`.
- Public routine declarations live in `include/*.h`; `include/linalg.h` aggregates the linear algebra headers.
- C support code and wrappers live in `src/*.c`; OCP solver users live in `src/ocp`.
- Correctness and timing drivers live in `test/*.cpp`, `test/probe/*.cpp`, and `test/ocp`.
- The build selects sources using `TARGET`, `TOOLCHAIN`, `CC`, `CXX`, and `TARGET_CFLAGS`; prefer passing these to `make` over editing `config.mk` unless the user asks.

## Validation

Use the smallest build surface that exercises the port:

```bash
make TARGET=avx2 TOOLCHAIN=gcc_linux CC=gcc CXX=g++ TARGET_CFLAGS="-mavx2 -mfma" fma_mv
./build/fma_mv.out
```

Replace `fma_mv` with the affected target, such as `fma_mm`, `syrk`, `trmm`, `trsm`, `trsv`, `cholesky`, `spdinv`, `transpose`, or `testrunner`. Read the relevant `test/*.cpp` source before choosing runtime arguments because some drivers use log2-domain arguments.

When timing, emphasize matrix sizes that fit the project goals: 32, 64, and 128, with enough repetitions to keep measurements stable.
