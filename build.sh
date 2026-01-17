mkdir -p build && mkdir -p build/asm && mkdir -p build/c
gcc -c membw.s -o build/asm/membw.o
gcc -c fma.s -o build/asm/fma.o
gcc -c fma_mv.s -o build/asm/fma_mv.o
g++ -std=c++17 build/asm/membw.o membw.cpp -o build/membw.out
g++ -std=c++17 build/asm/fma.o fptp.cpp -o build/fptp.out
g++ -std=c++17 build/asm/fma_mv.o fma_mv.cpp -o build/fma_mv.out
