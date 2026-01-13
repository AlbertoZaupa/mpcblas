mkdir -p build && mkdir -p build/asm && mkdir -p build/c
gcc -c membw.s -o build/asm/membw.o
gcc -c fma.s -o build/asm/fma.o
g++ -std=c++17 build/asm/membw.o membw.cpp -o build/membw.out
g++ -std=c++17 build/asm/fma.o fptp.cpp -o build/fptp.out
