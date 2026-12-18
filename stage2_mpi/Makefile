MPICC = mpicc
CFLAGS = -std=c11 -O3 -Wall -Wextra -Wpedantic

.PHONY: all
all: build/poisson_mpi

build/poisson_mpi: src/poisson_mpi.c
	mkdir -p build
	$(MPICC) $(CFLAGS) $< -o $@ -lm
