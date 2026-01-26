# ==========================================
# Variables and Settings
# ==========================================

# Target architecture and compiler
TARGET    := avx2
TOOLCHAIN := gcc_linux

# Directories
C_SRC_DIR   := src
ASM_SRC_DIR := src/asm/$(TARGET)/$(TOOLCHAIN)
INC_DIR     := include
BUILD_DIR   := build

# Compiler settings
CC       := gcc
CXX      := g++

# Compiler Flags
# -I$(INC_DIR) tells the compiler to look in the 'include' folder for header files
CFLAGS   := -I$(INC_DIR)
CXXFLAGS := -std=c++17 -I$(INC_DIR)

# ==========================================
# Targets (Executables)
# ==========================================

# The default target when you just run 'make'
all: membw fptp fma_mv fma_mm

# Rule 1: membw (Depends on membw.cpp and membw.o from src)
membw: membw.cpp $(BUILD_DIR)/membw.o
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $^ -o $(BUILD_DIR)/$@.out

# Rule 2: fptp (Depends on fptp.cpp and fma.o from src)
fptp: fptp.cpp $(BUILD_DIR)/fma.o
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $^ -o $(BUILD_DIR)/$@.out

# Rule 3: fma_mv (Depends on fma_mv.cpp and fma_mv.o from src)
fma_mv: fma_mv.cpp $(BUILD_DIR)/fma_mv.o $(BUILD_DIR)/baselines.o
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $^ -o $(BUILD_DIR)/$@.out

# Rule 4: fma_mm (Depends on fma_mm.cpp and fma_mm.o from src)
fma_mm: fma_mm.cpp $(BUILD_DIR)/fma_mm.o $(BUILD_DIR)/baselines.o
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $^ -o $(BUILD_DIR)/$@.out

# ==========================================
# Pattern Rules (Compiling Objects)
# ==========================================

# Compile Assembly (.s) files from src/ to build/
$(BUILD_DIR)/%.o: $(ASM_SRC_DIR)/%.s
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

# Compile C (.c) files from src/ to build/
$(BUILD_DIR)/%.o: $(C_SRC_DIR)/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

# Compile C++ (.cpp) files from src/ to build/
$(BUILD_DIR)/%.o: $(C_SRC_DIR)/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# ==========================================
# Utilities
# ==========================================

# Clean up build artifacts
clean:
	rm -rf $(BUILD_DIR)/*

.PHONY: all clean