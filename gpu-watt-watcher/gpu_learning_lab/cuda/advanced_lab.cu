// Advanced GPU lab: launch strategies, divergence, cache latency, precision,
// and host-device transfer. Each line on stdout is one JSON measurement.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                        \
  do {                                                                          \
    cudaError_t e_ = (call);                                                     \
    if (e_ != cudaSuccess) {                                                     \
      std::cerr << "CUDA error: " << cudaGetErrorString(e_) << " at "            \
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
  int trace_loops = 16;
};

struct Row {
  std::string experiment, variant;
  double elapsed_s, latency_us, work, throughput, minimum_bytes;
  bool correct;
  std::string note;
  std::string unit = "operations";
};

void emit(const Row &r) {
  std::string unit = r.unit;
  if (r.experiment == "transfer") unit = "bytes";
  else if (r.experiment == "cache") unit = "dependent_loads";
  else if (r.experiment == "launch") unit = "integer_operations";
  std::cout << std::setprecision(10)
            << "{\"experiment\":\"" << r.experiment << "\","
            << "\"variant\":\"" << r.variant << "\","
            << "\"elapsed_s\":" << r.elapsed_s << ","
            << "\"latency_us\":" << r.latency_us << ","
            << "\"work\":" << r.work << ","
            << "\"work_unit\":\"" << unit << "\","
            << "\"throughput_per_s\":" << r.throughput << ","
            << "\"minimum_bytes\":" << r.minimum_bytes << ","
            << "\"correct\":" << (r.correct ? "true" : "false") << ","
            << "\"note\":\"" << r.note << "\"}" << std::endl;
}

double time_events(const std::function<void()> &fn, int warmup, int repetitions,
                   cudaStream_t stream = nullptr) {
  for (int i = 0; i < warmup; ++i) fn();
  CUDA_CHECK(cudaDeviceSynchronize());
  cudaEvent_t begin, end;
  CUDA_CHECK(cudaEventCreate(&begin));
  CUDA_CHECK(cudaEventCreate(&end));
  CUDA_CHECK(cudaEventRecord(begin, stream));
  for (int i = 0; i < repetitions; ++i) fn();
  CUDA_CHECK(cudaEventRecord(end, stream));
  CUDA_CHECK(cudaEventSynchronize(end));
  float milliseconds = 0;
  CUDA_CHECK(cudaEventElapsedTime(&milliseconds, begin, end));
  CUDA_CHECK(cudaEventDestroy(begin));
  CUDA_CHECK(cudaEventDestroy(end));
  CUDA_CHECK(cudaGetLastError());
  return milliseconds / 1000.0;
}

__host__ __device__ __forceinline__ uint8_t alu(uint8_t a, uint8_t b, int op) {
  if (op == 0) return static_cast<uint8_t>(a + b);
  if (op == 1) return static_cast<uint8_t>(a - b);
  if (op == 2) return static_cast<uint8_t>(a & b);
  return static_cast<uint8_t>(a ^ b);
}

__global__ void initialize_u8(uint8_t *a, uint8_t *b, uint8_t *acc, size_t n) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    a[i] = static_cast<uint8_t>(i * 17 + 3);
    b[i] = static_cast<uint8_t>(i * 29 + 5);
    acc[i] = 0;
  }
}

__global__ void alu_step(const uint8_t *a, const uint8_t *b, uint8_t *acc,
                         size_t n, int op) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) acc[i] ^= alu(a[i], b[i], op);
}

__global__ void persistent_trace(const uint8_t *a, const uint8_t *b,
                                 uint8_t *acc, size_t n, int trace_loops) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    uint8_t value = acc[i];
    for (int loop = 0; loop < trace_loops; ++loop)
#pragma unroll
      for (int op = 0; op < 4; ++op) value ^= alu(a[i], b[i], op);
    acc[i] = value;
  }
}

uint8_t expected_trace(size_t i, int loops) {
  uint8_t a = static_cast<uint8_t>(i * 17 + 3);
  uint8_t b = static_cast<uint8_t>(i * 29 + 5);
  uint8_t value = 0;
  for (int loop = 0; loop < loops; ++loop)
    for (int op = 0; op < 4; ++op) value ^= alu(a, b, op);
  return value;
}

bool check_u8(uint8_t *device, int loops, size_t elements) {
  std::vector<uint8_t> host(std::min<size_t>(elements, 4096));
  CUDA_CHECK(cudaMemcpy(host.data(), device, host.size(), cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < host.size(); ++i)
    if (host[i] != expected_trace(i, loops)) return false;
  return true;
}

bool check_float(float *device, size_t count,
                 const std::function<float(size_t)> &expected,
                 float tolerance = 1e-5f) {
  count = std::min<size_t>(count, 4096);
  std::vector<float> host(count);
  CUDA_CHECK(cudaMemcpy(host.data(), device, count * sizeof(float),
                        cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < count; ++i)
    if (std::abs(host[i] - expected(i)) > tolerance) return false;
  return true;
}

__global__ void branch_uniform(const float *x, float *y, size_t n, int branch) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = branch ? x[i] * 1.01f + 2.0f : x[i] * 0.99f - 2.0f;
}

__global__ void branch_divergent(const float *x, float *y, size_t n) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = (threadIdx.x & 1) ? x[i] * 1.01f + 2.0f
                                      : x[i] * 0.99f - 2.0f;
}

__global__ void initialize_float(float *x, size_t n) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) x[i] = static_cast<float>(i % 127) / 127.0f;
}

__global__ void chase(const uint32_t *next, uint32_t *sink, int steps) {
  uint32_t index = 0;
  for (int i = 0; i < steps; ++i) index = next[index];
  if (threadIdx.x == 0 && blockIdx.x == 0) *sink = index;
}

__global__ void fma_float(const float *x, const float *y, float *out, size_t n) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = fmaf(x[i], y[i], 1.0f);
}

__global__ void fma_half(const half *x, const half *y, half *out, size_t n) {
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    out[i] = __float2half(__half2float(x[i]) * __half2float(y[i]) + 1.0f);
}

Options parse(int argc, char **argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    std::string key = argv[i];
    auto value = [&] {
      if (++i >= argc) throw std::runtime_error("Missing value for " + key);
      return std::string(argv[i]);
    };
    if (key == "--experiment") o.experiment = value();
    else if (key == "--elements") o.elements = std::stoull(value());
    else if (key == "--repetitions") o.repetitions = std::stoi(value());
    else if (key == "--warmup") o.warmup = std::stoi(value());
    else if (key == "--block") o.block = std::stoi(value());
    else if (key == "--trace-loops") o.trace_loops = std::stoi(value());
    else if (key == "--help") {
      std::cout << "--experiment all|launch|divergence|cache|precision|transfer "
                   "--elements N --repetitions N --warmup N --block N --trace-loops N\n";
      std::exit(0);
    } else throw std::runtime_error("Unknown argument: " + key);
  }
  return o;
}

int main(int argc, char **argv) {
  try {
    Options o = parse(argc, argv);
    auto selected = [&](const char *name) {
      return o.experiment == "all" || o.experiment == name;
    };
    int blocks = static_cast<int>((o.elements + o.block - 1) / o.block);

    if (selected("launch")) {
      uint8_t *a, *b, *acc;
      CUDA_CHECK(cudaMalloc(&a, o.elements));
      CUDA_CHECK(cudaMalloc(&b, o.elements));
      CUDA_CHECK(cudaMalloc(&acc, o.elements));
      initialize_u8<<<blocks, o.block>>>(a, b, acc, o.elements);
      CUDA_CHECK(cudaDeviceSynchronize());
      auto reset = [&] { CUDA_CHECK(cudaMemset(acc, 0, o.elements)); };
      auto eager = [&] {
        for (int loop = 0; loop < o.trace_loops; ++loop)
          for (int op = 0; op < 4; ++op)
            alu_step<<<blocks, o.block>>>(a, b, acc, o.elements, op);
      };
      reset();
      double eager_time = time_events(eager, o.warmup, o.repetitions);
      // Warmup repeats alter XOR state; reset and execute once for validation.
      reset(); eager(); CUDA_CHECK(cudaDeviceSynchronize());
      emit({"launch", "eager", eager_time, eager_time / o.repetitions * 1e6,
            static_cast<double>(o.elements) * 4 * o.trace_loops * o.repetitions,
            static_cast<double>(o.elements) * 4 * o.trace_loops * o.repetitions / eager_time,
            static_cast<double>(o.elements) * 4 * 4 * o.trace_loops * o.repetitions,
            check_u8(acc, o.trace_loops, o.elements), "Four launches per trace loop."});

      cudaStream_t stream;
      cudaGraph_t graph;
      cudaGraphExec_t executable;
      CUDA_CHECK(cudaStreamCreate(&stream));
      CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
      for (int loop = 0; loop < o.trace_loops; ++loop)
        for (int op = 0; op < 4; ++op)
          alu_step<<<blocks, o.block, 0, stream>>>(a, b, acc, o.elements, op);
      CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
      CUDA_CHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
      auto graph_launch = [&] { CUDA_CHECK(cudaGraphLaunch(executable, stream)); };
      reset();
      double graph_time = time_events(graph_launch, o.warmup, o.repetitions, stream);
      reset(); graph_launch(); CUDA_CHECK(cudaStreamSynchronize(stream));
      emit({"launch", "cuda_graph", graph_time, graph_time / o.repetitions * 1e6,
            static_cast<double>(o.elements) * 4 * o.trace_loops * o.repetitions,
            static_cast<double>(o.elements) * 4 * o.trace_loops * o.repetitions / graph_time,
            static_cast<double>(o.elements) * 4 * 4 * o.trace_loops * o.repetitions,
            check_u8(acc, o.trace_loops, o.elements), "Graph instantiation excluded from timing."});

      auto persistent = [&] {
        persistent_trace<<<blocks, o.block>>>(a, b, acc, o.elements, o.trace_loops);
      };
      reset();
      double persistent_time = time_events(persistent, o.warmup, o.repetitions);
      reset(); persistent(); CUDA_CHECK(cudaDeviceSynchronize());
      emit({"launch", "persistent_fused", persistent_time,
            persistent_time / o.repetitions * 1e6,
            static_cast<double>(o.elements) * 4 * o.trace_loops * o.repetitions,
            static_cast<double>(o.elements) * 4 * o.trace_loops * o.repetitions / persistent_time,
            static_cast<double>(o.elements) * 3 * o.repetitions,
            check_u8(acc, o.trace_loops, o.elements),
            "One launch and one global read/write set."});
      CUDA_CHECK(cudaGraphExecDestroy(executable));
      CUDA_CHECK(cudaGraphDestroy(graph));
      CUDA_CHECK(cudaStreamDestroy(stream));
      CUDA_CHECK(cudaFree(a)); CUDA_CHECK(cudaFree(b)); CUDA_CHECK(cudaFree(acc));
    }

    if (selected("divergence")) {
      float *x, *y;
      size_t bytes = o.elements * sizeof(float);
      CUDA_CHECK(cudaMalloc(&x, bytes)); CUDA_CHECK(cudaMalloc(&y, bytes));
      initialize_float<<<blocks, o.block>>>(x, o.elements);
      auto uniform = [&] { branch_uniform<<<blocks, o.block>>>(x, y, o.elements, 1); };
      auto divergent = [&] { branch_divergent<<<blocks, o.block>>>(x, y, o.elements); };
      double a = time_events(uniform, o.warmup, o.repetitions);
      uniform(); CUDA_CHECK(cudaDeviceSynchronize());
      bool uniform_ok = check_float(y, o.elements, [](size_t i) {
        float value = static_cast<float>(i % 127) / 127.0f;
        return value * 1.01f + 2.0f;
      });
      double b = time_events(divergent, o.warmup, o.repetitions);
      divergent(); CUDA_CHECK(cudaDeviceSynchronize());
      bool divergent_ok = check_float(y, o.elements, [](size_t i) {
        float value = static_cast<float>(i % 127) / 127.0f;
        return (i & 1) ? value * 1.01f + 2.0f : value * 0.99f - 2.0f;
      });
      double work = 2.0 * o.elements * o.repetitions;
      double traffic = 2.0 * bytes * o.repetitions;
      emit({"divergence", "uniform", a, a / o.repetitions * 1e6, work,
            work / a, traffic, uniform_ok, "All lanes take one path."});
      emit({"divergence", "alternating_lanes", b, b / o.repetitions * 1e6, work,
            work / b, traffic, divergent_ok, "Adjacent lanes take opposite paths."});
      CUDA_CHECK(cudaFree(x)); CUDA_CHECK(cudaFree(y));
    }

    if (selected("cache")) {
      uint32_t *next_device, *sink;
      CUDA_CHECK(cudaMalloc(&sink, sizeof(uint32_t)));
      for (size_t bytes : {4u << 10, 32u << 10, 256u << 10, 4u << 20, 32u << 20}) {
        size_t n = bytes / sizeof(uint32_t);
        std::vector<uint32_t> permutation(n);
        std::iota(permutation.begin(), permutation.end(), 0);
        std::mt19937 generator(42);
        std::shuffle(permutation.begin(), permutation.end(), generator);
        std::vector<uint32_t> chain(n);
        for (size_t i = 0; i < n; ++i)
          chain[permutation[i]] = permutation[(i + 1) % n];
        CUDA_CHECK(cudaMalloc(&next_device, bytes));
        CUDA_CHECK(cudaMemcpy(next_device, chain.data(), bytes, cudaMemcpyHostToDevice));
        int steps = 1 << 20;
        auto fn = [&] { chase<<<1, 1>>>(next_device, sink, steps); };
        double elapsed = time_events(fn, 2, 10);
        fn(); CUDA_CHECK(cudaDeviceSynchronize());
        uint32_t actual = 0, expected = 0;
        CUDA_CHECK(cudaMemcpy(&actual, sink, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        for (int i = 0; i < steps; ++i) expected = chain[expected];
        double loads = static_cast<double>(steps) * 10;
        emit({"cache", "working_set_" + std::to_string(bytes), elapsed,
              elapsed / 10 * 1e6, loads, loads / elapsed, loads * sizeof(uint32_t),
              actual == expected,
              "Dependent random loads expose cache/DRAM latency cliffs."});
        CUDA_CHECK(cudaFree(next_device));
      }
      CUDA_CHECK(cudaFree(sink));
    }

    if (selected("precision")) {
      size_t float_bytes = o.elements * sizeof(float);
      size_t half_bytes = o.elements * sizeof(half);
      float *fx, *fy, *fo;
      half *hx, *hy, *ho;
      CUDA_CHECK(cudaMalloc(&fx, float_bytes)); CUDA_CHECK(cudaMalloc(&fy, float_bytes));
      CUDA_CHECK(cudaMalloc(&fo, float_bytes)); CUDA_CHECK(cudaMalloc(&hx, half_bytes));
      CUDA_CHECK(cudaMalloc(&hy, half_bytes)); CUDA_CHECK(cudaMalloc(&ho, half_bytes));
      initialize_float<<<blocks, o.block>>>(fx, o.elements);
      initialize_float<<<blocks, o.block>>>(fy, o.elements);
      std::vector<half> half_input(o.elements, __float2half(0.5f));
      CUDA_CHECK(cudaMemcpy(hx, half_input.data(), half_bytes, cudaMemcpyHostToDevice));
      CUDA_CHECK(cudaMemcpy(hy, half_input.data(), half_bytes, cudaMemcpyHostToDevice));
      double f = time_events([&] { fma_float<<<blocks, o.block>>>(fx, fy, fo, o.elements); },
                             o.warmup, o.repetitions);
      double h = time_events([&] { fma_half<<<blocks, o.block>>>(hx, hy, ho, o.elements); },
                             o.warmup, o.repetitions);
      fma_float<<<blocks, o.block>>>(fx, fy, fo, o.elements);
      CUDA_CHECK(cudaDeviceSynchronize());
      bool float_ok = check_float(fo, o.elements, [](size_t i) {
        float value = static_cast<float>(i % 127) / 127.0f;
        return value * value + 1.0f;
      });
      std::vector<half> half_output(std::min<size_t>(o.elements, 4096));
      CUDA_CHECK(cudaMemcpy(half_output.data(), ho, half_output.size() * sizeof(half),
                            cudaMemcpyDeviceToHost));
      bool half_ok = true;
      for (half value : half_output)
        half_ok &= std::abs(__half2float(value) - 1.25f) < 1e-3f;
      double ops = 2.0 * o.elements * o.repetitions;
      emit({"precision", "fp32", f, f / o.repetitions * 1e6, ops, ops / f,
            3.0 * float_bytes * o.repetitions, float_ok, "Scalar FP32 FMA."});
      emit({"precision", "fp16", h, h / o.repetitions * 1e6, ops, ops / h,
            3.0 * half_bytes * o.repetitions, half_ok,
            "FP16 storage with scalar conversion; not a tensor-core benchmark."});
      CUDA_CHECK(cudaFree(fx)); CUDA_CHECK(cudaFree(fy)); CUDA_CHECK(cudaFree(fo));
      CUDA_CHECK(cudaFree(hx)); CUDA_CHECK(cudaFree(hy)); CUDA_CHECK(cudaFree(ho));
    }

    if (selected("transfer")) {
      size_t bytes = o.elements * sizeof(float);
      void *device;
      CUDA_CHECK(cudaMalloc(&device, bytes));
      std::vector<float> pageable(o.elements, 1.0f);
      void *pinned;
      CUDA_CHECK(cudaMallocHost(&pinned, bytes));
      std::memcpy(pinned, pageable.data(), bytes);
      double pageable_time = time_events(
          [&] { CUDA_CHECK(cudaMemcpy(device, pageable.data(), bytes, cudaMemcpyHostToDevice)); },
          o.warmup, o.repetitions);
      cudaStream_t stream;
      CUDA_CHECK(cudaStreamCreate(&stream));
      double pinned_time = time_events(
          [&] { CUDA_CHECK(cudaMemcpyAsync(device, pinned, bytes, cudaMemcpyHostToDevice, stream)); },
          o.warmup, o.repetitions, stream);
      double total = static_cast<double>(bytes) * o.repetitions;
      float transferred = 0.0f;
      CUDA_CHECK(cudaMemcpy(&transferred, device, sizeof(float), cudaMemcpyDeviceToHost));
      bool transfer_ok = transferred == 1.0f;
      emit({"transfer", "pageable_h2d", pageable_time,
            pageable_time / o.repetitions * 1e6, total, total / pageable_time,
            total, transfer_ok, "Blocking host-to-device transfer."});
      emit({"transfer", "pinned_async_h2d", pinned_time,
            pinned_time / o.repetitions * 1e6, total, total / pinned_time,
            total, transfer_ok, "Pinned asynchronous transfer measured on its stream."});
      CUDA_CHECK(cudaStreamSynchronize(stream));
      CUDA_CHECK(cudaStreamDestroy(stream));
      CUDA_CHECK(cudaFreeHost(pinned)); CUDA_CHECK(cudaFree(device));
    }
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 2;
  }
}
