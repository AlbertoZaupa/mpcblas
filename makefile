# ==========================================
# Variables and Settings
# ==========================================

# Include local configuration if it exists
-include config.mk

# Detect defaults while preserving config.mk and command-line overrides.
SYSTEM := $(shell uname -s)
MACHINE := $(shell uname -m)

ifneq ($(filter arm64 aarch64,$(MACHINE)),)
TARGET ?= armv8
else
TARGET ?= avx2
endif

ifeq ($(SYSTEM),Darwin)
TOOLCHAIN ?= clang_macos
else ifeq ($(SYSTEM),Linux)
TOOLCHAIN ?= gcc_linux
else
$(error Only macOS and Linux are supported)
endif

# Directories
C_SRC_DIR        := src
ASM_SRC_DIR      := src/asm/$(TARGET)/$(TOOLCHAIN)
INTRINS_SRC_DIR  := src/intrins/$(TARGET)
INC_DIR          := include
BUILD_DIR        := build
LIB_DIR          := lib

# Compiler settings
CC       ?= clang
CXX      ?= clang++

# Compiler Flags
# -I$(INC_DIR) tells the compiler to look in the 'include' folder for header files
CFLAGS        := -I$(INC_DIR) -O3 -funroll-loops -ffast-math -fPIC 
ifeq ($(TARGET),avx2)
TARGET_CFLAGS ?= -mavx2 -mfma
else
TARGET_CFLAGS ?=
endif
CXXFLAGS      := -std=c++17 -I$(INC_DIR) $(TARGET_CFLAGS)

# Shared-library object groups
LINALG_OBJS := \
	$(BUILD_DIR)/spdinv.o \
	$(BUILD_DIR)/asm_spdinv.o \
	$(BUILD_DIR)/asm_fma_mm.o \
	$(BUILD_DIR)/asm_fma_mv.o \
	$(BUILD_DIR)/asm_syrk.o \
	$(BUILD_DIR)/asm_trmm.o \
	$(BUILD_DIR)/asm_trsv.o \
	$(BUILD_DIR)/utils.o \
	$(BUILD_DIR)/cholesky.o \
	$(BUILD_DIR)/asm_cholesky.o \
	$(BUILD_DIR)/lu.o \
	$(BUILD_DIR)/asm_lu.o \
	$(BUILD_DIR)/asm_trsm.o \
	$(BUILD_DIR)/trsm.o \
	$(BUILD_DIR)/intrins_cholesky.o \
	$(BUILD_DIR)/intrins_trsm.o \
	$(BUILD_DIR)/misc.o \
	$(BUILD_DIR)/asm_misc.o

OCP_OBJS := \
	$(BUILD_DIR)/ocp/riccati.o \
	$(BUILD_DIR)/ocp/lqr.o \
	$(BUILD_DIR)/ocp/riccati_double.o \
	$(BUILD_DIR)/ocp/lqr_double.o

# ==========================================
# Targets (Executables)
# ==========================================

# The default target when you just run 'make'
all: membw fptp fma_mv fma_mm syrk trmm cholesky lu libcholesky testrunner trsm trsv spdinv_UUt spdinv transpose right_diag time_riccati time_lqr libocp linalg.so linalg.a

# Rule 1: membw (Depends on membw.cpp and membw.o from src)
membw: test/probe/membw.cpp $(BUILD_DIR)/asm_membw.o $(BUILD_DIR)/utils.o
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $^ -o $(BUILD_DIR)/$@.out

# Rule 2: fptp (Depends on fptp.cpp and fma.o from src)
fptp: test/probe/fptp.cpp $(BUILD_DIR)/asm_fma.o $(BUILD_DIR)/utils.o
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $^ -o $(BUILD_DIR)/$@.out

# Rule 3: fma_mv (Depends on fma_mv.cpp and fma_mv.o from src)
fma_mv: test/fma_mv.cpp $(BUILD_DIR)/asm_fma_mv.o $(BUILD_DIR)/utils.o $(BUILD_DIR)/misc.o
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I test $^ -o $(BUILD_DIR)/$@.out

# Rule 4: fma_mm (Depends on fma_mm.cpp and fma_mm.o from src)
fma_mm: test/fma_mm.cpp $(BUILD_DIR)/asm_fma_mm.o $(BUILD_DIR)/utils.o $(BUILD_DIR)/misc.o
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I test $^ -o $(BUILD_DIR)/$@.out

# Paired benchmarks and guarded correctness checks for the Linux AVX2 variants.
ifeq ($(TARGET)/$(TOOLCHAIN),avx2/gcc_linux)
fma_mm_compare: test/fma_mm_compare.cpp $(BUILD_DIR)/asm_fma_mm.o
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -O3 $^ -o $(BUILD_DIR)/$@.out
endif

# Rule 4b: syrk (symmetric rank-k update benchmark)
syrk: test/syrk.cpp $(BUILD_DIR)/asm_syrk.o $(BUILD_DIR)/asm_fma_mm.o $(BUILD_DIR)/utils.o $(BUILD_DIR)/misc.o $(BUILD_DIR)/asm_misc.o
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I test $^ -o $(BUILD_DIR)/$@.out

# Rule 4c: trmm (triangular matrix-matrix product benchmark)
trmm: test/trmm.cpp $(BUILD_DIR)/asm_trmm.o $(BUILD_DIR)/asm_fma_mm.o $(BUILD_DIR)/utils.o $(BUILD_DIR)/misc.o $(BUILD_DIR)/asm_misc.o
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I test $^ -o $(BUILD_DIR)/$@.out

# Rule 5: cholesky
cholesky: test/cholesky.cpp $(BUILD_DIR)/cholesky.o $(BUILD_DIR)/utils.o $(BUILD_DIR)/asm_trsm.o $(BUILD_DIR)/asm_cholesky.o $(BUILD_DIR)/asm_fma_mm.o $(BUILD_DIR)/intrins_cholesky.o $(BUILD_DIR)/misc.o $(BUILD_DIR)/asm_misc.o
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I test $^ -o $(BUILD_DIR)/$@.out

lu: test/lu.cpp $(BUILD_DIR)/cholesky.o $(BUILD_DIR)/lu.o $(BUILD_DIR)/utils.o $(BUILD_DIR)/asm_trsm.o $(BUILD_DIR)/asm_cholesky.o $(BUILD_DIR)/asm_lu.o $(BUILD_DIR)/asm_fma_mm.o $(BUILD_DIR)/intrins_cholesky.o $(BUILD_DIR)/misc.o $(BUILD_DIR)/asm_misc.o
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I test $^ -o $(BUILD_DIR)/$@.out

# Rule 6: cholesky shared object file
libcholesky: $(BUILD_DIR)/cholesky.o $(BUILD_DIR)/utils.o $(BUILD_DIR)/asm_trsm.o $(BUILD_DIR)/asm_cholesky.o $(BUILD_DIR)/intrins_cholesky.o $(BUILD_DIR)/misc.o
	@mkdir -p $(LIB_DIR)
	$(CC) -shared -o $(LIB_DIR)/libcholesky.so $^

# Rule 8: testrunner
testrunner: test/testrunner.cpp $(LINALG_OBJS)
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $^ -o $(BUILD_DIR)/$@.out

# Rule 9: trsm (X L' = B benchmark)
trsm: test/trsm.cpp $(BUILD_DIR)/trsm.o $(BUILD_DIR)/cholesky.o $(BUILD_DIR)/utils.o $(BUILD_DIR)/asm_trsm.o $(BUILD_DIR)/asm_cholesky.o $(BUILD_DIR)/asm_fma_mm.o $(BUILD_DIR)/intrins_cholesky.o $(BUILD_DIR)/intrins_trsm.o $(BUILD_DIR)/misc.o $(BUILD_DIR)/asm_misc.o
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I test $^ -o $(BUILD_DIR)/$@.out

# Rule 9b: trsv (L' x = y benchmark)
trsv: test/trsv.cpp $(BUILD_DIR)/asm_trsv.o $(BUILD_DIR)/utils.o $(BUILD_DIR)/misc.o
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I test $^ -o $(BUILD_DIR)/$@.out

# Rule 10: spdinv_UUt (U*U' benchmark)
spdinv_UUt: test/spdinv_UUt.cpp $(BUILD_DIR)/spdinv.o $(BUILD_DIR)/asm_spdinv.o $(BUILD_DIR)/asm_fma_mm.o $(BUILD_DIR)/utils.o $(BUILD_DIR)/cholesky.o $(BUILD_DIR)/asm_cholesky.o $(BUILD_DIR)/asm_trsm.o $(BUILD_DIR)/trsm.o $(BUILD_DIR)/intrins_cholesky.o $(BUILD_DIR)/intrins_trsm.o $(BUILD_DIR)/misc.o $(BUILD_DIR)/asm_misc.o
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I test $^ -o $(BUILD_DIR)/$@.out

# Rule 11: spdinv (full matrix inverse benchmark)
spdinv: test/spdinv.cpp $(BUILD_DIR)/spdinv.o $(BUILD_DIR)/asm_spdinv.o $(BUILD_DIR)/asm_fma_mm.o $(BUILD_DIR)/utils.o $(BUILD_DIR)/cholesky.o $(BUILD_DIR)/asm_cholesky.o $(BUILD_DIR)/asm_trsm.o $(BUILD_DIR)/trsm.o $(BUILD_DIR)/intrins_cholesky.o $(BUILD_DIR)/intrins_trsm.o $(BUILD_DIR)/misc.o $(BUILD_DIR)/asm_misc.o
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I test $^ -o $(BUILD_DIR)/$@.out

# Rule 12: transpose benchmark
transpose: test/transpose.cpp $(BUILD_DIR)/asm_misc.o $(BUILD_DIR)/utils.o $(BUILD_DIR)/misc.o
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I test $^ -o $(BUILD_DIR)/$@.out

# Rule 12b: right diagonal multiply benchmark
right_diag: test/right_diag.cpp $(BUILD_DIR)/asm_misc.o $(BUILD_DIR)/utils.o $(BUILD_DIR)/misc.o
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I test $^ -o $(BUILD_DIR)/$@.out

# Rule 13: time_riccati (OCP Riccati recursion benchmark)
time_riccati: test/ocp/time_riccati.cpp $(BUILD_DIR)/ocp/riccati.o $(BUILD_DIR)/ocp/riccati_double.o $(BUILD_DIR)/spdinv.o $(BUILD_DIR)/asm_spdinv.o $(BUILD_DIR)/asm_fma_mm.o $(BUILD_DIR)/utils.o $(BUILD_DIR)/cholesky.o $(BUILD_DIR)/asm_cholesky.o $(BUILD_DIR)/asm_trsm.o $(BUILD_DIR)/trsm.o $(BUILD_DIR)/intrins_cholesky.o $(BUILD_DIR)/intrins_trsm.o $(BUILD_DIR)/misc.o $(BUILD_DIR)/asm_misc.o $(BUILD_DIR)/asm_syrk.o $(BUILD_DIR)/asm_fma_mv.o $(BUILD_DIR)/asm_trsv.o $(BUILD_DIR)/asm_trmm.o
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I test $^ -o $(BUILD_DIR)/$@.out

# Rule 14: time_lqr (OCP LQR solve benchmark)
time_lqr: test/ocp/time_lqr.cpp $(OCP_OBJS) $(BUILD_DIR)/spdinv.o $(BUILD_DIR)/asm_spdinv.o $(BUILD_DIR)/asm_fma_mm.o $(BUILD_DIR)/asm_fma_mv.o $(BUILD_DIR)/utils.o $(BUILD_DIR)/cholesky.o $(BUILD_DIR)/asm_cholesky.o $(BUILD_DIR)/asm_trsm.o $(BUILD_DIR)/trsm.o $(BUILD_DIR)/intrins_cholesky.o $(BUILD_DIR)/intrins_trsm.o $(BUILD_DIR)/misc.o $(BUILD_DIR)/asm_misc.o $(BUILD_DIR)/asm_syrk.o $(BUILD_DIR)/asm_trsv.o $(BUILD_DIR)/asm_trmm.o
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -I test $^ -o $(BUILD_DIR)/$@.out

# Rule 15: libocp shared library for OCP Python wrapper
libocp: $(OCP_OBJS) $(LINALG_OBJS)
	@mkdir -p $(LIB_DIR)
	$(CC) -shared -o $(LIB_DIR)/libocp.so $^

# Rule 16: shared library for linear algebra + OCP routines
ifeq ($(SYSTEM),Darwin)
LINALG_SHARED_FLAGS := -Wl,-install_name,@rpath/liblinalg.so
else
LINALG_SHARED_FLAGS := -Wl,-soname,liblinalg.so
endif

linalg.so: $(LINALG_OBJS) $(OCP_OBJS)
	@mkdir -p $(LIB_DIR)
	$(CC) $(LDFLAGS) $(LINALG_SHARED_FLAGS) -shared -o $(LIB_DIR)/liblinalg.so $^

# Rule 17: static library for linear algebra + OCP routines
linalg.a: $(LINALG_OBJS) $(OCP_OBJS)
	@mkdir -p $(LIB_DIR)
	ar rcs $(LIB_DIR)/liblinalg.a $^

# ==========================================
# Pattern Rules (Compiling Objects)
# ==========================================

# Compile Assembly (.s) files
$(BUILD_DIR)/asm_%.o: $(ASM_SRC_DIR)/%.s
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(TARGET_CFLAGS) -c $< -o $@

# Compile C (.c) files
$(BUILD_DIR)/ocp/riccati_double.o: src/ocp/riccati.c
$(BUILD_DIR)/ocp/lqr_double.o: src/ocp/lqr.c

$(BUILD_DIR)/%.o: $(C_SRC_DIR)/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(TARGET_CFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: $(C_SRC_DIR)/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Compile Intrinsics
$(BUILD_DIR)/intrins_%.o: $(INTRINS_SRC_DIR)/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(TARGET_CFLAGS) -c $< -o $@

# ==========================================
# Utilities
# ==========================================

# Clean up build artifacts
clean:
	rm -rf $(BUILD_DIR)/*

.PHONY: all clean
