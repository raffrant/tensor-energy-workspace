NVCC ?= nvcc
TARGETS := gpu_lab advanced_lab quantum_xyz device_info
NVCCFLAGS := -O3 -std=c++17 -lineinfo

.PHONY: all clean debug

all: $(TARGETS)

gpu_lab: gpu_lab.cu
	$(NVCC) $(NVCCFLAGS) $< -o $@

advanced_lab: advanced_lab.cu
	$(NVCC) $(NVCCFLAGS) $< -o $@

quantum_xyz: quantum_xyz.cu
	$(NVCC) $(NVCCFLAGS) $< -o $@

device_info: device_info.cu
	$(NVCC) $(NVCCFLAGS) $< -o $@

debug:
	$(NVCC) -O0 -g -G -std=c++17 -lineinfo gpu_lab.cu -o gpu_lab

clean:
	$(RM) $(TARGETS)
