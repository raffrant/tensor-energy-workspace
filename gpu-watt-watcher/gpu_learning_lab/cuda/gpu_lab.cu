// Progressive CUDA lab: launch, memory, access pattern, fusion, reduction, GEMM.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                        \
  do {                                                                          \
    cudaError_t error_ = (call);                                                 \
    if (error_ != cudaSuccess) {                                                 \
      std::cerr << "CUDA error " << cudaGetErrorString(error_) << " at "         \
                << __FILE__ << ":" << __LINE__ << std::endl;                     \
      std::exit(EXIT_FAILURE);                                                   \
    }                                                                           \
  } while (0)

struct Options {
  std::string experiment = "all";
  size_t elements = 1u << 24;
  int repetitions = 100;
  int warmup = 10;
  int block = 256;
  int matrix_size = 1024;
};

struct Metrics {
  std::string experiment;
  std::string variant;
  double elapsed_s;
  double latency_us;
  double operations;
  double minimum_bytes;
  double arithmetic_intensity;
  double gops_s;
  double bandwidth_gbps;
  bool correct;
  std::string note;
};

__global__ void fill_kernel(float *x, size_t n, float base) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = base + static_cast<float>(i % 251) * 0.001f;
}

__global__ void empty_kernel() {}

__global__ void vector_add(const float *a, const float *b, float *c, size_t n) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

__global__ void strided_gather(const float *input, float *output, size_t output_n,
                               int stride) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < output_n) output[i] = input[i * stride];
}

__global__ void multiply(const float *b, const float *c, float *temporary,
                         size_t n) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) temporary[i] = b[i] * c[i];
}

__global__ void add(const float *a, const float *temporary, float *output,
                    size_t n) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) output[i] = a[i] + temporary[i];
}

__global__ void fused_add_multiply(const float *a, const float *b,
                                   const float *c, float *output, size_t n) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) output[i] = a[i] + b[i] * c[i];
}

__global__ void reduce_atomic(const float *input, float *output, size_t n) {
  extern __shared__ float partial[];
  unsigned int tid = threadIdx.x;
  size_t i = blockIdx.x * blockDim.x * 2 + tid;
  float value = 0.0f;
  if (i < n) value += input[i];
  if (i + blockDim.x < n) value += input[i + blockDim.x];
  partial[tid] = value;
  __syncthreads();
  for (unsigned int offset = blockDim.x / 2; offset; offset >>= 1) {
    if (tid < offset) partial[tid] += partial[tid + offset];
    __syncthreads();
  }
  if (tid == 0) atomicAdd(output, partial[0]);
}

constexpr int TILE = 16;
__global__ void tiled_matmul(const float *a, const float *b, float *c, int n) {
  __shared__ float as[TILE][TILE];
  __shared__ float bs[TILE][TILE];
  int row = blockIdx.y * TILE + threadIdx.y;
  int col = blockIdx.x * TILE + threadIdx.x;
  float sum = 0.0f;
  for (int tile = 0; tile < (n + TILE - 1) / TILE; ++tile) {
    int a_col = tile * TILE + threadIdx.x;
    int b_row = tile * TILE + threadIdx.y;
    as[threadIdx.y][threadIdx.x] =
        (row < n && a_col < n) ? a[row * n + a_col] : 0.0f;
    bs[threadIdx.y][threadIdx.x] =
        (b_row < n && col < n) ? b[b_row * n + col] : 0.0f;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < TILE; ++k) sum += as[threadIdx.y][k] * bs[k][threadIdx.x];
    __syncthreads();
  }
  if (row < n && col < n) c[row * n + col] = sum;
}

double time_cuda(const std::function<void()> &operation, int warmup,
                 int repetitions) {
  for (int i = 0; i < warmup; ++i) operation();
  CUDA_CHECK(cudaDeviceSynchronize());
  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  CUDA_CHECK(cudaEventRecord(start));
  for (int i = 0; i < repetitions; ++i) operation();
  CUDA_CHECK(cudaEventRecord(stop));
  CUDA_CHECK(cudaEventSynchronize(stop));
  float elapsed_ms = 0.0f;
  CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaGetLastError());
  return elapsed_ms / 1000.0;
}

Metrics metrics(std::string experiment, std::string variant, double elapsed,
                int repetitions, double operations_per_run,
                double bytes_per_run, bool correct, std::string note) {
  double operations = operations_per_run * repetitions;
  double bytes = bytes_per_run * repetitions;
  return {experiment,
          variant,
          elapsed,
          elapsed / repetitions * 1e6,
          operations,
          bytes,
          bytes_per_run ? operations_per_run / bytes_per_run : INFINITY,
          elapsed ? operations / elapsed / 1e9 : 0.0,
          elapsed ? bytes / elapsed / 1e9 : 0.0,
          correct,
          note};
}

void print_json(const Metrics &m) {
  std::cout << std::setprecision(10)
            << "{\"experiment\":\"" << m.experiment << "\","
            << "\"variant\":\"" << m.variant << "\","
            << "\"elapsed_s\":" << m.elapsed_s << ","
            << "\"latency_us\":" << m.latency_us << ","
            << "\"operations\":" << m.operations << ","
            << "\"minimum_bytes\":" << m.minimum_bytes << ","
            << "\"arithmetic_intensity\":" << m.arithmetic_intensity << ","
            << "\"gops_s\":" << m.gops_s << ","
            << "\"bandwidth_gbps\":" << m.bandwidth_gbps << ","
            << "\"correct\":" << (m.correct ? "true" : "false") << ","
            << "\"note\":\"" << m.note << "\"}" << std::endl;
}

bool check_sample(const float *device, size_t n,
                  const std::function<float(size_t)> &expected,
                  double tolerance = 1e-5) {
  size_t count = std::min<size_t>(n, 4096);
  std::vector<float> host(count);
  CUDA_CHECK(cudaMemcpy(host.data(), device, count * sizeof(float),
                        cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < count; ++i)
    if (std::abs(host[i] - expected(i)) > tolerance) return false;
  return true;
}

Options parse(int argc, char **argv) {
  Options options;
  for (int i = 1; i < argc; ++i) {
    std::string key = argv[i];
    auto value = [&]() -> std::string {
      if (++i >= argc) throw std::runtime_error("Missing value for " + key);
      return argv[i];
    };
    if (key == "--experiment") options.experiment = value();
    else if (key == "--elements") options.elements = std::stoull(value());
    else if (key == "--repetitions") options.repetitions = std::stoi(value());
    else if (key == "--warmup") options.warmup = std::stoi(value());
    else if (key == "--block") options.block = std::stoi(value());
    else if (key == "--matrix-size") options.matrix_size = std::stoi(value());
    else if (key == "--help") {
      std::cout << "--experiment all|launch|copy|vector|stride|fusion|reduction|matmul "
                   "--elements N --repetitions N --warmup N --block N --matrix-size N\n";
      std::exit(0);
    } else throw std::runtime_error("Unknown argument: " + key);
  }
  return options;
}

int main(int argc, char **argv) {
  try {
    Options o = parse(argc, argv);
    int device = 0;
    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
    std::cerr << "GPU: " << properties.name << ", SMs=" << properties.multiProcessorCount
              << ", warp=" << properties.warpSize << std::endl;

    size_t bytes = o.elements * sizeof(float);
    float *a, *b, *c, *output, *temporary;
    CUDA_CHECK(cudaMalloc(&a, bytes));
    CUDA_CHECK(cudaMalloc(&b, bytes));
    CUDA_CHECK(cudaMalloc(&c, bytes));
    CUDA_CHECK(cudaMalloc(&output, bytes));
    CUDA_CHECK(cudaMalloc(&temporary, bytes));
    int blocks = static_cast<int>((o.elements + o.block - 1) / o.block);
    fill_kernel<<<blocks, o.block>>>(a, o.elements, 1.0f);
    fill_kernel<<<blocks, o.block>>>(b, o.elements, 2.0f);
    fill_kernel<<<blocks, o.block>>>(c, o.elements, 3.0f);
    CUDA_CHECK(cudaDeviceSynchronize());

    auto selected = [&](const std::string &name) {
      return o.experiment == "all" || o.experiment == name;
    };

    if (selected("launch")) {
      double t = time_cuda([] { empty_kernel<<<1, 1>>>(); }, o.warmup, o.repetitions);
      print_json(metrics("launch", "empty_kernel", t, o.repetitions, 0, 0, true,
                         "Measures launch cost; no useful work."));
    }
    if (selected("copy")) {
      double t = time_cuda(
          [&] { CUDA_CHECK(cudaMemcpy(output, a, bytes, cudaMemcpyDeviceToDevice)); },
          o.warmup, o.repetitions);
      bool ok = check_sample(output, o.elements,
                             [](size_t i) { return 1.0f + (i % 251) * 0.001f; });
      print_json(metrics("copy", "device_to_device", t, o.repetitions, 0,
                         2.0 * bytes, ok, "One read and one write."));
    }
    if (selected("vector")) {
      double t = time_cuda(
          [&] { vector_add<<<blocks, o.block>>>(a, b, output, o.elements); },
          o.warmup, o.repetitions);
      bool ok = check_sample(output, o.elements, [](size_t i) {
        return 3.0f + 2.0f * (i % 251) * 0.001f;
      });
      print_json(metrics("vector", "add", t, o.repetitions, o.elements,
                         3.0 * bytes, ok, "Two reads and one write."));
    }
    if (selected("stride")) {
      for (int stride : {1, 4, 16, 64}) {
        size_t n = (o.elements + stride - 1) / stride;
        int stride_blocks = static_cast<int>((n + o.block - 1) / o.block);
        double t = time_cuda(
            [&] { strided_gather<<<stride_blocks, o.block>>>(a, output, n, stride); },
            o.warmup, o.repetitions);
        bool ok = check_sample(output, n, [stride](size_t i) {
          return 1.0f + ((i * stride) % 251) * 0.001f;
        });
        print_json(metrics("stride", "stride_" + std::to_string(stride), t,
                           o.repetitions, 0, 2.0 * n * sizeof(float), ok,
                           "Useful bytes; physical sectors can be higher."));
      }
    }
    if (selected("fusion")) {
      double unfused = time_cuda(
          [&] {
            multiply<<<blocks, o.block>>>(b, c, temporary, o.elements);
            add<<<blocks, o.block>>>(a, temporary, output, o.elements);
          },
          o.warmup, o.repetitions);
      bool ok1 = check_sample(output, o.elements, [](size_t i) {
        float x = (i % 251) * 0.001f;
        return (1.0f + x) + (2.0f + x) * (3.0f + x);
      }, 1e-4);
      print_json(metrics("fusion", "unfused", unfused, o.repetitions,
                         2.0 * o.elements, 6.0 * bytes, ok1,
                         "Two launches and temporary DRAM traffic."));
      double fused = time_cuda(
          [&] { fused_add_multiply<<<blocks, o.block>>>(a, b, c, output, o.elements); },
          o.warmup, o.repetitions);
      bool ok2 = check_sample(output, o.elements, [](size_t i) {
        float x = (i % 251) * 0.001f;
        return (1.0f + x) + (2.0f + x) * (3.0f + x);
      }, 1e-4);
      print_json(metrics("fusion", "fused", fused, o.repetitions,
                         2.0 * o.elements, 4.0 * bytes, ok2,
                         "One launch; intermediate eliminated."));
    }
    if (selected("reduction")) {
      float *sum;
      CUDA_CHECK(cudaMalloc(&sum, sizeof(float)));
      int reduction_blocks =
          static_cast<int>((o.elements + 2 * o.block - 1) / (2 * o.block));
      double t = time_cuda(
          [&] {
            CUDA_CHECK(cudaMemsetAsync(sum, 0, sizeof(float)));
            reduce_atomic<<<reduction_blocks, o.block, o.block * sizeof(float)>>>(
                a, sum, o.elements);
          },
          o.warmup, o.repetitions);
      float actual;
      CUDA_CHECK(cudaMemcpy(&actual, sum, sizeof(float), cudaMemcpyDeviceToHost));
      double expected = 0.0;
      for (size_t i = 0; i < o.elements; ++i)
        expected += 1.0 + (i % 251) * 0.001;
      bool ok = std::abs(actual - expected) / expected < 2e-4;
      print_json(metrics("reduction", "shared_atomic", t, o.repetitions,
                         o.elements - 1, bytes, ok,
                         "Block reduction plus one atomic per block."));
      CUDA_CHECK(cudaFree(sum));
    }
    if (selected("matmul")) {
      int n = o.matrix_size;
      size_t matrix_elements = static_cast<size_t>(n) * n;
      size_t matrix_bytes = matrix_elements * sizeof(float);
      float *ma, *mb, *mc;
      CUDA_CHECK(cudaMalloc(&ma, matrix_bytes));
      CUDA_CHECK(cudaMalloc(&mb, matrix_bytes));
      CUDA_CHECK(cudaMalloc(&mc, matrix_bytes));
      int matrix_blocks = static_cast<int>((matrix_elements + o.block - 1) / o.block);
      fill_kernel<<<matrix_blocks, o.block>>>(ma, matrix_elements, 1.0f);
      CUDA_CHECK(cudaMemset(mb, 0, matrix_bytes));
      // Identity B gives a cheap, exact golden check while the kernel still executes N^3 work.
      std::vector<float> identity(matrix_elements, 0.0f);
      for (int i = 0; i < n; ++i) identity[static_cast<size_t>(i) * n + i] = 1.0f;
      CUDA_CHECK(cudaMemcpy(mb, identity.data(), matrix_bytes, cudaMemcpyHostToDevice));
      dim3 threads(TILE, TILE);
      dim3 grid((n + TILE - 1) / TILE, (n + TILE - 1) / TILE);
      double t = time_cuda(
          [&] { tiled_matmul<<<grid, threads>>>(ma, mb, mc, n); },
          o.warmup, o.repetitions);
      bool ok = check_sample(mc, matrix_elements, [](size_t i) {
        return 1.0f + (i % 251) * 0.001f;
      }, 2e-4);
      print_json(metrics("matmul", "shared_tiled_16", t, o.repetitions,
                         2.0 * n * n * n, 3.0 * matrix_bytes, ok,
                         "Shared-memory tiling increases data reuse."));
      CUDA_CHECK(cudaFree(ma));
      CUDA_CHECK(cudaFree(mb));
      CUDA_CHECK(cudaFree(mc));
    }

    CUDA_CHECK(cudaFree(a));
    CUDA_CHECK(cudaFree(b));
    CUDA_CHECK(cudaFree(c));
    CUDA_CHECK(cudaFree(output));
    CUDA_CHECK(cudaFree(temporary));
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << std::endl;
    return 2;
  }
}
