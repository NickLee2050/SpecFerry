#pragma once

#include "devices/rk1828/graph/graph.hpp"
#include "devices/rk1828/tensor_io.hpp"
#include "rknn3_api.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace specferry::rk1828 {
inline void upload_fp16(Graph &graph, const char *name, const std::uint16_t *values,
                        std::size_t count) {
  if (!values) {
    throw std::invalid_argument("Missing FP16 upload data");
  }
  auto &tensor = graph.input(name);
  require_port(tensor, count, RKNN3_TENSOR_FLOAT16);
  std::memcpy(tensor.mem->virt_addr, values, count * sizeof(std::uint16_t));
  graph.sync(tensor, RKNN3_MEMORY_SYNC_TO_DEVICE);
}

inline void download_fp16(Graph &graph, const char *name, std::uint16_t *values,
                          std::size_t count) {
  if (!values) {
    throw std::invalid_argument("Missing FP16 download buffer");
  }
  auto &tensor = graph.output(name);
  require_port(tensor, count, RKNN3_TENSOR_FLOAT16);
  graph.sync(tensor, RKNN3_MEMORY_SYNC_FROM_DEVICE);
  std::memcpy(values, tensor.mem->virt_addr, count * sizeof(std::uint16_t));
}

template <class Row> void upload_fp16(Graph &graph, const char *name, const Row &data) {
  upload_fp16(graph, name, data.data(), data.size());
}

template <class Row> void download_fp16(Graph &graph, const char *name, Row &data) {
  download_fp16(graph, name, data.data(), data.size());
}
} // namespace specferry::rk1828
