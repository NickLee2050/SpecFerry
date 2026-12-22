#pragma once

#include "rknn3_api.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace specferry::rk1828 {

// The SDK exposes binary16 tensors as untyped storage. Avoid dereferencing
// an unaligned or aliased __fp16 pointer in host-side fixtures.
inline std::uint16_t float_to_fp16(float number) {
  const auto value = static_cast<__fp16>(number);
  std::uint16_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

inline float fp16_to_float(std::uint16_t bits) {
  __fp16 value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

template <class T>
std::vector<T> read_tensor(const std::filesystem::path &path, std::size_t elements) {
  static_assert(std::is_trivially_copyable_v<T>);
  if (!elements || elements > std::numeric_limits<std::streamsize>::max() / sizeof(T) ||
      std::filesystem::file_size(path) != elements * sizeof(T)) {
    throw std::invalid_argument("Unexpected tensor size in " + path.string());
  }
  std::ifstream input(path, std::ios::binary);
  input.exceptions(std::ios::badbit | std::ios::failbit);
  std::vector<T> data(elements);
  input.read(reinterpret_cast<char *>(data.data()), elements * sizeof(T));
  return data;
}

inline void write_tensor(const std::filesystem::path &path, const void *data, std::size_t bytes) {
  if (!data || !bytes || bytes > std::size_t(std::numeric_limits<std::streamsize>::max())) {
    throw std::invalid_argument("Invalid tensor payload for " + path.string());
  }
  std::ofstream output(path, std::ios::binary);
  output.exceptions(std::ios::failbit | std::ios::badbit);
  output.write(static_cast<const char *>(data), bytes);
  output.close();
}

// Only accept dense, unquantized activations. SDK padding after a tensor
// is fine, padding between two non-singleton rows is not.
inline void require_port(const rknn3_tensor &port, std::size_t elements, rknn3_tensor_type type) {
  if (!port.attr || !port.mem || !port.mem->virt_addr || !elements ||
      (type != RKNN3_TENSOR_FLOAT16 && type != RKNN3_TENSOR_FLOAT32 &&
       type != RKNN3_TENSOR_INT32)) {
    throw std::invalid_argument("Invalid RK1828 tensor binding or scalar type");
  }
  const auto &a = *port.attr;
  const auto bytes = type == RKNN3_TENSOR_FLOAT16 ? 2U : 4U;
  if (a.n_elems != elements || a.dtype != type || a.qnt_type != RKNN3_TENSOR_QNT_NONE ||
      !a.n_dims || a.n_dims > RKNN3_MAX_DIMS || a.n_stride > RKNN3_MAX_STRIDE_DIMS ||
      (a.n_stride && a.n_stride < a.n_dims) || elements > port.mem->size / bytes) {
    throw std::runtime_error("Unexpected RK1828 tensor contract for " + std::string(a.name));
  }
  std::size_t stride = 1;
  for (unsigned i = a.n_dims; i > 0; --i) {
    const auto extent = a.shape[i - 1];
    if (!extent || extent > elements / stride ||
        (extent > 1 && a.n_stride && a.stride[a.n_stride - a.n_dims + i - 1] != stride)) {
      throw std::runtime_error("Expected dense tensor " + std::string(a.name));
    }
    stride *= extent;
  }
  if (stride != elements) {
    throw std::runtime_error("Unexpected RK1828 tensor shape for " + std::string(a.name));
  }
}

} // namespace specferry::rk1828
