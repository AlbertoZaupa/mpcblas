# ==========================================
# Variables and Settings
# ==========================================

# Include local configuration if it exists
-include config.mk

# Target architecture and compiler
# Target architecture and compiler
TARGET    ?= armv8
TOOLCHAIN ?= clang_macos

# Directories
C_SRC_DIR   := src
ASM_SRC_DIR := src/asm/$(TARGET)/$(TOOLCHAIN)
INC_DIR     := include
BUILD_DIR   := build
LIB_DIR     := lib

# Compiler settings
CC       ?= clang
CXX      ?= clang++

# Compiler Flags
# -I$(INC_DIR) tells the compiler to look in the 'include' folder for header files
CFLAGS   := -I$(INC_DIR) -O3 -funroll-loops -ffast-math -fPIC -mavx2 -mfma
CXXFLAGS := -std=c++17 -I$(INC_DIR)

# ==========================================
# Targets (Executables)
# ==========================================

# The default target when you just run 'make'
all: membw fptp fma_mv fma_mm cholesky libcholesky

# Rule 1: membw (Depends on membw.cpp and membw.o from src)
membw: membw.cpp $(BUILD_DIR)/asm_membw.o $(BUILD_DIR)/utils.o
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $^ -o $(BUILD_DIR)/$@.out

# Rule 2: fptp (Depends on fptp.cpp and fma.o from src)
fptp: fptp.cpp $(BUILD_DIR)/asm_fma.o $(BUILD_DIR)/utils.o
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $^ -o $(BUILD_DIR)/$@.out

# Rule 3: fma_mv (Depends on fma_mv.cpp and fma_mv.o from src)
fma_mv: fma_mv.cpp $(BUILD_DIR)/asm_fma_mv.o $(BUILD_DIR)/baselines.o $(BUILD_DIR)/utils.o
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $^ -o $(BUILD_DIR)/$@.out

# Rule 4: fma_mm (Depends on fma_mm.cpp and fma_mm.o from src)
fma_mm: fma_mm.cpp $(BUILD_DIR)/asm_fma_mm.o $(BUILD_DIR)/baselines.o $(BUILD_DIR)/utils.o
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $^ -o $(BUILD_DIR)/$@.out

# Rule 5: cholesky (Depends on cholesky_test.cpp and util objects)
cholesky: cholesky.cpp $(BUILD_DIR)/cholesky.o $(BUILD_DIR)/utils.o $(BUILD_DIR)/asm_trsm.o $(BUILD_DIR)/asm_cholesky.o $(BUILD_DIR)/asm_cholesky_16.o $(BUILD_DIR)/asm_fma_mm.o $(BUILD_DIR)/baselines.o $(BUILD_DIR)/intrins_cholesky_16.o
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $^ -o $(BUILD_DIR)/$@.out

# Rule 6: cholesky shared object file
libcholesky: $(BUILD_DIR)/cholesky.o $(BUILD_DIR)/utils.o $(BUILD_DIR)/asm_trsm.o $(BUILD_DIR)/asm_cholesky.o $(BUILD_DIR)/asm_cholesky_16.o $(BUILD_DIR)/baselines.o $(BUILD_DIR)/intrins_cholesky_16.o
	@mkdir -p $(LIB_DIR)
	$(CC) -shared -o $(LIB_DIR)/libcholesky.so $^

# ==========================================
# Pattern Rules (Compiling Objects)
# ==========================================

# Compile Assembly (.s) files
$(BUILD_DIR)/asm_%.o: $(ASM_SRC_DIR)/%.s
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

# Compile C (.c) files
$(BUILD_DIR)/%.o: $(C_SRC_DIR)/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/%.o: $(C_SRC_DIR)/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Compile AVX2 Intrinsics
$(BUILD_DIR)/intrins_%.o: src/intrins/avx2/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

# ==========================================
# Utilities
# ==========================================

# Clean up build artifacts
clean:
	rm -rf $(BUILD_DIR)/*

.PHONY: all clean
