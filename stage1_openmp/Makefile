CC = gcc
CFLAGS = -std=c11 -O3 -Wall -Wextra -Wpedantic
LDLIBS = -lm

.PHONY: all check
all: build/poisson build/poisson_omp

build/poisson: src/poisson.c
	mkdir -p build
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)

build/check_openmp: tests/check_openmp.c
	mkdir -p build
	$(CC) $(CFLAGS) -fopenmp $< -o $@ -fopenmp

build/poisson_omp: src/poisson.c
	mkdir -p build
	$(CC) $(CFLAGS) -fopenmp $< -o $@ $(LDLIBS)

check: build/poisson
	./build/poisson --nx 20 --ny 20

check-openmp: build/check_openmp
	./build/check_openmp 1
	./build/check_openmp 4
	./build/check_openmp 16
