# ==========================================
# Variables and Settings
# ==========================================

# Directories
SRC_DIR     := src
INC_DIR     := include
BUILD_DIR   := build

# Compiler settings
CC       := gcc
CXX      := g++

# Compiler Flags
# -I$(INC_DIR) tells the compiler to look in the 'include' folder for header files
CFLAGS   := -Wall -I$(INC_DIR)
CXXFLAGS := -std=c++17 -Wall -I$(INC_DIR)

# ==========================================
# Targets (Executables)
# ==========================================

# The default target when you just run 'make'
all: $(BUILD_DIR)/membw.out $(BUILD_DIR)/fptp.out $(BUILD_DIR)/fma_mv.out

# Rule 1: membw (Depends on membw.cpp and membw.o from src)
$(BUILD_DIR)/membw.out: membw.cpp $(BUILD_DIR)/membw.o
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $^ -o $@

# Rule 2: fptp (Depends on fptp.cpp and fma.o from src)
$(BUILD_DIR)/fptp.out: fptp.cpp $(BUILD_DIR)/fma.o
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $^ -o $@

# Rule 3: fma_mv (Depends on fma_mv.cpp and fma_mv.o from src)
$(BUILD_DIR)/fma_mv.out: fma_mv.cpp $(BUILD_DIR)/fma_mv.o
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $^ -o $@

# ==========================================
# Pattern Rules (Compiling Objects)
# ==========================================

# Compile Assembly (.s) files from src/ to build/
$(BUILD_DIR)/%.o: $(SRC_DIR)/%.s
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

# Compile C (.c) files from src/ to build/
$(BUILD_DIR)/%.o: $(SRC_DIR)/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

# Compile C++ (.cpp) files from src/ to build/
$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# ==========================================
# Utilities
# ==========================================

# Clean up build artifacts
clean:
	rm -rf $(BUILD_DIR)

.PHONY: all clean