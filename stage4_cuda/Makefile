NVCC = nvcc
ARCH = sm_60
HOST_COMP = mpicc
NVCCFLAGS = -std=c++11 -O3

.PHONY: all
all: build/poisson_cuda

build/poisson_cuda: src/poisson_cuda.cu
	mkdir -p build
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) -ccbin $(HOST_COMP) $< -o $@ -lm
