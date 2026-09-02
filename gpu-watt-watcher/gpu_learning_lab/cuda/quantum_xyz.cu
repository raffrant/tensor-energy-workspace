// Native CUDA state-vector simulation for Trotterized XYZ dynamics.
#include <cuComplex.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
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

using Complex = std::complex<float>;
using Matrix = std::vector<Complex>;
constexpr float PI = 3.14159265358979323846f;

struct Options {
  int qubits = 16, steps = 8, order = 2, repetitions = 3, warmup = 1;
  float total_time = 1.0f, jx = 1.0f, jy = 0.8f, jz = 1.2f, hz = 0.3f;
  bool periodic = false, random_middle = false;
  std::string initial = "plus";
  uint32_t seed = 2026;
};

Matrix identity(int n) {
  Matrix result(n * n);
  for (int i = 0; i < n; ++i) result[i * n + i] = 1.0f;
  return result;
}

Matrix multiply(const Matrix &a, const Matrix &b, int n) {
  Matrix c(n * n);
  for (int row = 0; row < n; ++row)
    for (int col = 0; col < n; ++col)
      for (int k = 0; k < n; ++k)
        c[row * n + col] += a[row * n + k] * b[k * n + col];
  return c;
}

Matrix kron2(const Matrix &a, const Matrix &b) {
  Matrix result(16);
  for (int ar = 0; ar < 2; ++ar)
    for (int ac = 0; ac < 2; ++ac)
      for (int br = 0; br < 2; ++br)
        for (int bc = 0; bc < 2; ++bc)
          result[(2 * ar + br) * 4 + (2 * ac + bc)] =
              a[ar * 2 + ac] * b[br * 2 + bc];
  return result;
}

Matrix exp_pauli(const Matrix &pauli, float theta) {
  int n = static_cast<int>(std::sqrt(pauli.size()));
  Matrix result = identity(n);
  Complex factor(0.0f, -std::sin(theta));
  float cosine = std::cos(theta);
  for (size_t i = 0; i < result.size(); ++i)
    result[i] = cosine * result[i] + factor * pauli[i];
  return result;
}

std::vector<Matrix> paulis() {
  Complex i(0, 1);
  return {
      {1, 0, 0, 1},
      {0, 1, 1, 0},
      {0, -i, i, 0},
      {1, 0, 0, -1},
  };
}

Matrix xyz_gate(float jx, float jy, float jz, float dt) {
  auto p = paulis();
  Matrix result = identity(4);
  // XX, YY and ZZ commute on one bond.
  result = multiply(exp_pauli(kron2(p[1], p[1]), jx * dt), result, 4);
  result = multiply(exp_pauli(kron2(p[2], p[2]), jy * dt), result, 4);
  result = multiply(exp_pauli(kron2(p[3], p[3]), jz * dt), result, 4);
  return result;
}

Matrix field_gate(float hz, float dt) {
  return exp_pauli(paulis()[3], hz * dt);
}

uint32_t lcg(uint32_t &state) {
  state = 1664525u * state + 1013904223u;
  return state;
}

Matrix random_unitary(uint32_t seed) {
  auto p = paulis();
  Matrix result = identity(4);
  uint32_t state = seed;
  for (int layer = 0; layer < 6; ++layer) {
    int first = lcg(state) % 4;
    int second = lcg(state) % 4;
    if (first == 0 && second == 0) second = 3;
    float angle = static_cast<float>((lcg(state) >> 8) & 0xffffu)
                  / 65535.0f * 2.0f * PI;
    result = multiply(exp_pauli(kron2(p[first], p[second]), angle), result, 4);
  }
  return result;
}

std::vector<cuFloatComplex> device_values(const Matrix &matrix) {
  std::vector<cuFloatComplex> result(matrix.size());
  for (size_t i = 0; i < matrix.size(); ++i)
    result[i] = make_cuFloatComplex(matrix[i].real(), matrix[i].imag());
  return result;
}

cuFloatComplex *copy_gate(const Matrix &matrix) {
  auto host = device_values(matrix);
  cuFloatComplex *device;
  CUDA_CHECK(cudaMalloc(&device, host.size() * sizeof(cuFloatComplex)));
  CUDA_CHECK(cudaMemcpy(device, host.data(), host.size() * sizeof(cuFloatComplex),
                        cudaMemcpyHostToDevice));
  return device;
}

__global__ void initialize_state(cuFloatComplex *state, uint64_t dimension,
                                 int kind) {
  uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= dimension) return;
  cuFloatComplex value = make_cuFloatComplex(0, 0);
  if (kind == 1) {
    value = make_cuFloatComplex(rsqrtf(static_cast<float>(dimension)), 0);
  } else if (kind == 2 && (i == 0 || i == dimension - 1)) {
    value = make_cuFloatComplex(0.7071067811865475f, 0);
  } else if (kind == 0 && i == 0) {
    value = make_cuFloatComplex(1, 0);
  }
  state[i] = value;
}

__device__ __forceinline__ uint64_t insert_zero(uint64_t value, int bit) {
  uint64_t low_mask = (uint64_t(1) << bit) - 1;
  return (value & low_mask) | ((value & ~low_mask) << 1);
}

__global__ void apply_one(cuFloatComplex *state, uint64_t dimension,
                          int bit, const cuFloatComplex *gate) {
  uint64_t compact = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (compact >= dimension / 2) return;
  uint64_t base = insert_zero(compact, bit);
  uint64_t one = base | (uint64_t(1) << bit);
  cuFloatComplex a = state[base], b = state[one];
  state[base] = cuCaddf(cuCmulf(gate[0], a), cuCmulf(gate[1], b));
  state[one] = cuCaddf(cuCmulf(gate[2], a), cuCmulf(gate[3], b));
}

__global__ void apply_two(cuFloatComplex *state, uint64_t dimension,
                          int first_bit, int second_bit,
                          const cuFloatComplex *gate) {
  uint64_t compact = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (compact >= dimension / 4) return;
  int low = min(first_bit, second_bit);
  int high = max(first_bit, second_bit);
  uint64_t base = insert_zero(insert_zero(compact, low), high);
  uint64_t first_mask = uint64_t(1) << first_bit;
  uint64_t second_mask = uint64_t(1) << second_bit;
  uint64_t indices[4] = {
      base, base | second_mask, base | first_mask,
      base | first_mask | second_mask,
  };
  cuFloatComplex input[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) input[i] = state[indices[i]];
#pragma unroll
  for (int row = 0; row < 4; ++row) {
    cuFloatComplex value = make_cuFloatComplex(0, 0);
#pragma unroll
    for (int col = 0; col < 4; ++col)
      value = cuCaddf(value, cuCmulf(gate[row * 4 + col], input[col]));
    state[indices[row]] = value;
  }
}

Options parse(int argc, char **argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    std::string key = argv[i];
    auto value = [&] {
      if (++i >= argc) throw std::runtime_error("Missing value for " + key);
      return std::string(argv[i]);
    };
    if (key == "--qubits") o.qubits = std::stoi(value());
    else if (key == "--steps") o.steps = std::stoi(value());
    else if (key == "--total-time") o.total_time = std::stof(value());
    else if (key == "--jx") o.jx = std::stof(value());
    else if (key == "--jy") o.jy = std::stof(value());
    else if (key == "--jz") o.jz = std::stof(value());
    else if (key == "--hz") o.hz = std::stof(value());
    else if (key == "--order") o.order = std::stoi(value());
    else if (key == "--initial") o.initial = value();
    else if (key == "--repetitions") o.repetitions = std::stoi(value());
    else if (key == "--warmup") o.warmup = std::stoi(value());
    else if (key == "--seed") o.seed = std::stoul(value());
    else if (key == "--periodic") o.periodic = true;
    else if (key == "--random-middle") o.random_middle = true;
    else if (key == "--help") {
      std::cout << "--qubits N --steps N --total-time T --jx X --jy Y --jz Z "
                   "--hz H --order 1|2 --initial zero|plus|ghz "
                   "--repetitions N --warmup N [--periodic] [--random-middle]\n";
      std::exit(0);
    } else throw std::runtime_error("Unknown argument: " + key);
  }
  if (o.qubits < 2 || o.qubits > 28) throw std::runtime_error("qubits must be 2..28");
  if (o.steps < 1 || (o.order != 1 && o.order != 2))
    throw std::runtime_error("invalid steps/order");
  if (o.initial != "zero" && o.initial != "plus" && o.initial != "ghz")
    throw std::runtime_error("native initial state must be zero, plus, or ghz");
  return o;
}

int main(int argc, char **argv) {
  try {
    Options o = parse(argc, argv);
    uint64_t dimension = uint64_t(1) << o.qubits;
    size_t bytes = dimension * sizeof(cuFloatComplex);
    size_t free_bytes = 0, total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    if (2.0 * bytes > 0.8 * free_bytes)
      throw std::runtime_error(
          "initial+working states exceed 80% of currently free VRAM");
    cuFloatComplex *initial, *state;
    CUDA_CHECK(cudaMalloc(&initial, bytes));
    CUDA_CHECK(cudaMalloc(&state, bytes));
    int threads = 256;
    int state_blocks = static_cast<int>((dimension + threads - 1) / threads);
    int kind = o.initial == "zero" ? 0 : (o.initial == "plus" ? 1 : 2);
    initialize_state<<<state_blocks, threads>>>(initial, dimension, kind);

    float dt = o.total_time / o.steps;
    cuFloatComplex *bond_full = copy_gate(xyz_gate(o.jx, o.jy, o.jz, dt));
    cuFloatComplex *bond_half = copy_gate(xyz_gate(o.jx, o.jy, o.jz, dt / 2));
    cuFloatComplex *field_full = copy_gate(field_gate(o.hz, dt));
    cuFloatComplex *field_half = copy_gate(field_gate(o.hz, dt / 2));
    std::vector<std::pair<int, int>> bonds;
    for (int q = 0; q < o.qubits - 1; ++q) bonds.push_back({q, q + 1});
    if (o.periodic && o.qubits > 2) bonds.push_back({o.qubits - 1, 0});
    std::vector<std::pair<int, int>> random_pairs;
    if (o.qubits >= 2)
      random_pairs.push_back({std::max(0, o.qubits / 3 - 1), std::max(1, o.qubits / 3)});
    if (o.qubits >= 6)
      random_pairs.push_back({2 * o.qubits / 3 - 1, 2 * o.qubits / 3});
    std::vector<cuFloatComplex *> random_gates;
    for (size_t i = 0; i < random_pairs.size(); ++i)
      random_gates.push_back(copy_gate(random_unitary(o.seed + i)));

    int one_blocks = static_cast<int>((dimension / 2 + threads - 1) / threads);
    int two_blocks = static_cast<int>((dimension / 4 + threads - 1) / threads);
    auto one = [&](int qubit, cuFloatComplex *gate) {
      apply_one<<<one_blocks, threads>>>(
          state, dimension, o.qubits - 1 - qubit, gate);
    };
    auto two = [&](std::pair<int, int> pair, cuFloatComplex *gate) {
      apply_two<<<two_blocks, threads>>>(
          state, dimension, o.qubits - 1 - pair.first,
          o.qubits - 1 - pair.second, gate);
    };
    auto evolve = [&] {
      CUDA_CHECK(cudaMemcpy(state, initial, bytes, cudaMemcpyDeviceToDevice));
      for (int step = 0; step < o.steps; ++step) {
        if (o.order == 1) {
          for (int q = 0; q < o.qubits; ++q) one(q, field_full);
          for (size_t i = 0; i < bonds.size(); i += 2) two(bonds[i], bond_full);
          for (size_t i = 1; i < bonds.size(); i += 2) two(bonds[i], bond_full);
        } else {
          for (int q = 0; q < o.qubits; ++q) one(q, field_half);
          for (size_t i = 0; i < bonds.size(); i += 2) two(bonds[i], bond_half);
          for (size_t i = 1; i < bonds.size(); i += 2) two(bonds[i], bond_full);
          for (int i = static_cast<int>((bonds.size() - 1) / 2) * 2;
               i >= 0; i -= 2)
            if (i < static_cast<int>(bonds.size())) two(bonds[i], bond_half);
          for (int q = 0; q < o.qubits; ++q) one(q, field_half);
        }
        if (o.random_middle && step == o.steps / 2 - 1)
          for (size_t i = 0; i < random_pairs.size(); ++i)
            two(random_pairs[i], random_gates[i]);
      }
    };

    for (int i = 0; i < o.warmup; ++i) evolve();
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t begin, end;
    CUDA_CHECK(cudaEventCreate(&begin)); CUDA_CHECK(cudaEventCreate(&end));
    CUDA_CHECK(cudaEventRecord(begin));
    for (int i = 0; i < o.repetitions; ++i) evolve();
    CUDA_CHECK(cudaEventRecord(end)); CUDA_CHECK(cudaEventSynchronize(end));
    float elapsed_ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, begin, end));

    std::vector<cuFloatComplex> host(dimension);
    CUDA_CHECK(cudaMemcpy(host.data(), state, bytes, cudaMemcpyDeviceToHost));
    double norm2 = 0;
    Complex checksum = 0;
    for (uint64_t i = 0; i < dimension; ++i) {
      Complex value(cuCrealf(host[i]), cuCimagf(host[i]));
      norm2 += std::norm(value);
      checksum += value;
    }
    int bond_count = static_cast<int>(bonds.size());
    int gates_per_step = o.order == 1
        ? o.qubits + bond_count
        : 2 * o.qubits + 2 * ((bond_count + 1) / 2) + bond_count / 2;
    int random_count = o.random_middle ? random_pairs.size() : 0;
    int gates = o.steps * gates_per_step + random_count;
    double elapsed_s = elapsed_ms / 1000.0;
    double minimum_bytes = 2.0 * bytes * gates * o.repetitions;
    double norm = std::sqrt(norm2);
    std::cout << std::setprecision(10)
              << "{\"qubits\":" << o.qubits
              << ",\"trotter_steps\":" << o.steps
              << ",\"dt\":" << dt
              << ",\"order\":" << o.order
              << ",\"periodic\":" << (o.periodic ? "true" : "false")
              << ",\"random_middle\":" << (o.random_middle ? "true" : "false")
              << ",\"state_bytes\":" << bytes
              << ",\"gate_applications_per_run\":" << gates
              << ",\"elapsed_s\":" << elapsed_s
              << ",\"latency_s_per_run\":" << elapsed_s / o.repetitions
              << ",\"minimum_bytes\":" << minimum_bytes
              << ",\"effective_state_bandwidth_gbps\":"
              << minimum_bytes / elapsed_s / 1e9
              << ",\"state_norm\":" << norm
              << ",\"norm_error\":" << std::abs(norm - 1.0)
              << ",\"checksum_real\":" << checksum.real()
              << ",\"checksum_imag\":" << checksum.imag()
              << ",\"correct\":" << (std::abs(norm - 1.0) < 1e-3 ? "true" : "false")
              << "}" << std::endl;

    CUDA_CHECK(cudaEventDestroy(begin)); CUDA_CHECK(cudaEventDestroy(end));
    for (auto gate : random_gates) CUDA_CHECK(cudaFree(gate));
    CUDA_CHECK(cudaFree(bond_full)); CUDA_CHECK(cudaFree(bond_half));
    CUDA_CHECK(cudaFree(field_full)); CUDA_CHECK(cudaFree(field_half));
    CUDA_CHECK(cudaFree(initial)); CUDA_CHECK(cudaFree(state));
    return std::abs(norm - 1.0) < 1e-3 ? 0 : 3;
  } catch (const std::exception &error) {
    std::cerr << error.what() << std::endl;
    return 2;
  }
}
