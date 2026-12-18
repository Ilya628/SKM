MPICC = mpicc
CFLAGS = -std=c11 -O3 -Wall -Wextra -Wpedantic -fopenmp

.PHONY: all
all: build/poisson_hybrid

build/poisson_hybrid: src/poisson_hybrid.c
	mkdir -p build
	$(MPICC) $(CFLAGS) $< -o $@ -lm
