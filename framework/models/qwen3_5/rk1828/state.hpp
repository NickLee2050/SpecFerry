#pragma once

#include "devices/rk1828/graph/graph.hpp"
#include "devices/rk1828/tensor_io.hpp"
#include "rknn3_api.h"

#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace specferry::rk1828::qwen35 {
// Both packed and mixed graphs use the same named past/present pairs.
// These non-owning references require the graph and its fixed bindings to outlive them.
struct State {
  Graph &graph;
  rknn3_tensor &past;
  rknn3_tensor &present;

  State(Graph &owner, const std::string &prefix, const std::string &key, unsigned count,
        rknn3_tensor_type type)
      : graph(owner), past(owner.input(prefix + "past_" + key)),
        present(owner.output(prefix + "present_" + key)) {
    require_port(past, count, type);
    require_port(present, count, type);
    if (past.mem == present.mem || past.mem->size != present.mem->size ||
        past.attr->core_id != present.attr->core_id || past.mem->core_id != present.mem->core_id ||
        past.mem->mem_type != present.mem->mem_type) {
      throw std::runtime_error("Incompatible state buffers for " + prefix + key);
    }
  }

  void reset() {
    std::memset(past.mem->virt_addr, 0, past.mem->size);
    graph.sync(past, RKNN3_MEMORY_SYNC_TO_DEVICE);
  }

  // Both allocations are owned by the same graph. Port roles remain stable.
  void advance() { std::swap(past.mem, present.mem); }

  void read() { graph.sync(past, RKNN3_MEMORY_SYNC_FROM_DEVICE); }
};

} // namespace specferry::rk1828::qwen35
