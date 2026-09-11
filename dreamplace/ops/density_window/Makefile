# Standalone build of the route-A operators (no full DREAMPlace configure).
#
# Layout:
#   src/     C++/CUDA math — W6.1 integral, C_j / C_j^T, residual, gradient
#   *.py     bindings / dispatch only
#   Makefile this file; the DREAMPlace tree uses CMakeLists.txt
# CUDA 12.x cannot emit sm_120 (RTX 5090). Prefer the CUDA 13 toolkit.

CXX ?= g++
NVCC ?= /usr/local/cuda-13.0/bin/nvcc
CXXFLAGS ?= -O2 -std=c++17 -I src
NVCCFLAGS ?= -O2 -std=c++17 -I src --expt-relaxed-constexpr -arch=sm_120

CPU_SRC = src/density_window_cpu.cpp
IO_SRC = src/density_window_io.cpp
SELFTEST_SRC = src/density_window_selftest.cpp
EVAL_SRC = src/density_window_eval.cpp

.PHONY: all selftest cuda-smoke eval test clean

all: selftest eval

selftest: density_window_selftest

density_window_selftest: $(SELFTEST_SRC) $(CPU_SRC) src/density_window_common.h src/density_window_cpu.h
	$(CXX) $(CXXFLAGS) -o $@ $(SELFTEST_SRC) $(CPU_SRC)

cuda-smoke: density_window_cuda_smoke

density_window_cuda_smoke: src/density_window_cuda_smoke.cpp src/density_window_cuda.cpp src/density_window_cuda_kernel.cu $(CPU_SRC)
	$(NVCC) $(NVCCFLAGS) -DDW_ENABLE_CUDA -o $@ \
		src/density_window_cuda_smoke.cpp src/density_window_cuda.cpp \
		src/density_window_cuda_kernel.cu $(CPU_SRC)

eval: density_window_eval

density_window_eval: $(EVAL_SRC) $(IO_SRC) $(CPU_SRC) src/density_window_io.h src/density_window_cpu.h
	$(CXX) $(CXXFLAGS) -o $@ $(EVAL_SRC) $(IO_SRC) $(CPU_SRC)

test: selftest
	./density_window_selftest

clean:
	rm -f density_window_selftest density_window_cuda_smoke density_window_eval
