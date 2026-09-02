// Print the hardware limits that determine legal and efficient launch shapes.
#include <cuda_runtime.h>

#include <cstdlib>
#include <iostream>

#define CUDA_CHECK(call)                                                        \
  do {                                                                          \
    cudaError_t e = (call);                                                      \
    if (e != cudaSuccess) {                                                      \
      std::cerr << cudaGetErrorString(e) << std::endl;                           \
      std::exit(EXIT_FAILURE);                                                   \
    }                                                                           \
  } while (0)

int main() {
  int count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&count));
  for (int index = 0; index < count; ++index) {
    cudaDeviceProp p{};
    CUDA_CHECK(cudaGetDeviceProperties(&p, index));
    std::cout
        << "{"
        << "\"index\":" << index << ","
        << "\"name\":\"" << p.name << "\","
        << "\"compute_capability\":\"" << p.major << "." << p.minor << "\","
        << "\"sms\":" << p.multiProcessorCount << ","
        << "\"warp_size\":" << p.warpSize << ","
        << "\"max_threads_per_block\":" << p.maxThreadsPerBlock << ","
        << "\"max_threads_per_sm\":" << p.maxThreadsPerMultiProcessor << ","
        << "\"registers_per_block\":" << p.regsPerBlock << ","
        << "\"shared_memory_per_block\":" << p.sharedMemPerBlock << ","
        << "\"l2_bytes\":" << p.l2CacheSize << ","
        << "\"global_memory_bytes\":" << p.totalGlobalMem << ","
        << "\"memory_clock_khz\":" << p.memoryClockRate << ","
        << "\"memory_bus_bits\":" << p.memoryBusWidth << ","
        << "\"async_engines\":" << p.asyncEngineCount << ","
        << "\"concurrent_kernels\":" << (p.concurrentKernels ? "true" : "false")
        << "}" << std::endl;
  }
}
