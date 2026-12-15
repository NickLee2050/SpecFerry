#include "devices/rk1828/bridge_error.hpp"
#include "devices/rk1828/graph.hpp"
#include "devices/rk1828/graph_c_api.h"
#include "rknn3_api.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

using specferry::rk1828::Graph;
using specferry::rk1828::invoke_bridge;

struct SpecFerryRk1828Graph {
  Graph graph;
};

namespace {
size_t fp16_row_bytes(const rknn3_tensor &tensor) {
  const auto &attr = *tensor.attr;
  const size_t bytes = static_cast<size_t>(attr.n_elems) * 2;
  if (attr.dtype != RKNN3_TENSOR_FLOAT16 || attr.n_dims == 0 || attr.n_dims > RKNN3_MAX_DIMS ||
      attr.shape[attr.n_dims - 1] != attr.n_elems || attr.n_stride == 0 ||
      attr.n_stride > RKNN3_MAX_STRIDE_DIMS || attr.stride[attr.n_stride - 1] != 1 ||
      bytes > attr.aligned_size || bytes > tensor.mem->size) {
    return 0;
  }
  return bytes;
}

rknn3_tensor &checked_row(SpecFerryRk1828Port port, size_t bytes) {
  auto &tensor = *static_cast<rknn3_tensor *>(port.binding);
  if (bytes == 0 || bytes != fp16_row_bytes(tensor)) {
    throw std::invalid_argument("Unexpected FP16 row size");
  }
  return tensor;
}

bool same_tensor_shape(const rknn3_tensor_attr &source, const rknn3_tensor_attr &target) {
  return source.dtype == target.dtype && source.layout == target.layout &&
         source.qnt_type == RKNN3_TENSOR_QNT_NONE && target.qnt_type == RKNN3_TENSOR_QNT_NONE &&
         source.n_dims > 0 && source.n_dims <= RKNN3_MAX_DIMS && source.n_dims == target.n_dims &&
         std::equal(source.shape, source.shape + source.n_dims, target.shape);
}

bool same_tensor_layout(const rknn3_tensor_attr &source, const rknn3_tensor_attr &target) {
  return same_tensor_shape(source, target) && source.n_stride > 0 &&
         source.n_stride <= RKNN3_MAX_STRIDE_DIMS && source.n_stride == target.n_stride &&
         std::equal(source.stride, source.stride + source.n_stride, target.stride);
}

void copy_tensor(Graph &source, rknn3_tensor &output, Graph &target, rknn3_tensor &input,
                 size_t bytes) {
  source.sync(output, RKNN3_MEMORY_SYNC_FROM_DEVICE);
  std::memcpy(input.mem->virt_addr, output.mem->virt_addr, bytes);
  target.sync(input, RKNN3_MEMORY_SYNC_TO_DEVICE);
}

bool is_compact(const rknn3_tensor_attr &attr, unsigned rank, rknn3_tensor_type dtype,
                size_t element_bytes) {
  if (rank == 0 || rank > RKNN3_MAX_DIMS || attr.dtype != dtype ||
      attr.qnt_type != RKNN3_TENSOR_QNT_NONE || attr.n_dims != rank || attr.n_stride != rank) {
    return false;
  }
  const size_t capacity = attr.aligned_size / element_bytes;
  size_t elements = 1;
  for (unsigned index = rank; index > 0; --index) {
    const size_t extent = attr.shape[index - 1];
    if (extent == 0 || attr.stride[index - 1] != elements || elements > capacity / extent) {
      return false;
    }
    elements *= extent;
  }
  return elements == attr.n_elems;
}

rknn3_tensor &checked_fp16(SpecFerryRk1828Port port, size_t bytes) {
  auto &tensor = *static_cast<rknn3_tensor *>(port.binding);
  const auto &attr = *tensor.attr;
  if (!is_compact(attr, attr.n_dims, RKNN3_TENSOR_FLOAT16, 2) ||
      bytes != static_cast<size_t>(attr.n_elems) * 2) {
    throw std::invalid_argument("Unexpected compact FP16 tensor size");
  }
  return tensor;
}

rknn3_tensor &checked_fp16_range(SpecFerryRk1828Port port, size_t offset, size_t bytes) {
  auto &tensor = *static_cast<rknn3_tensor *>(port.binding);
  const auto &attr = *tensor.attr;
  const size_t limit =
      std::min(static_cast<size_t>(attr.n_elems) * 2, static_cast<size_t>(tensor.mem->size));
  if (!is_compact(attr, attr.n_dims, RKNN3_TENSOR_FLOAT16, 2) || offset % 2 || bytes % 2 ||
      !bytes || offset > limit || bytes > limit - offset) {
    throw std::invalid_argument("Invalid compact FP16 tensor range");
  }
  return tensor;
}

bool pack_recurrent_state(Graph &graph, rknn3_tensor &from, rknn3_tensor &to) {
  const auto &source = *from.attr;
  const auto &target = *to.attr;
  if (source.layout != RKNN3_TENSOR_NCHW || target.layout != RKNN3_TENSOR_NC1HWC2 ||
      !is_compact(source, 4, RKNN3_TENSOR_FLOAT32, sizeof(float)) ||
      !is_compact(target, 5, RKNN3_TENSOR_FLOAT32, sizeof(float))) {
    return false;
  }
  const size_t batches = source.shape[0];
  const size_t channels = source.shape[1];
  const size_t groups = target.shape[1];
  const size_t lanes = target.shape[4];
  if (target.shape[0] != batches || target.shape[2] != source.shape[2] ||
      target.shape[3] != source.shape[3] || groups * lanes != channels) {
    return false;
  }
  const size_t plane = static_cast<size_t>(source.shape[2]) * source.shape[3];
  constexpr size_t bytes = sizeof(float);
  graph.sync(from, RKNN3_MEMORY_SYNC_FROM_DEVICE);
  const auto *input = static_cast<const unsigned char *>(from.mem->virt_addr);
  auto *output = static_cast<unsigned char *>(to.mem->virt_addr);
  // NCHW keeps each channel contiguous. NC1HWC2 interleaves lanes of a channel group.
  for (size_t group = 0; group < batches * groups; ++group) {
    for (size_t pixel = 0; pixel < plane; ++pixel) {
      for (size_t lane = 0; lane < lanes; ++lane) {
        const size_t source_index = (group * lanes + lane) * plane + pixel;
        const size_t target_index = (group * plane + pixel) * lanes + lane;
        std::memcpy(output + target_index * bytes, input + source_index * bytes, bytes);
      }
    }
  }
  graph.sync(to, RKNN3_MEMORY_SYNC_TO_DEVICE);
  return true;
}
} // namespace

// Borrowed row descriptors stay on the stack for one synchronous run.
// State exchanges keep both dedicated allocations owned by the same graph.
class Graph::RowRunner {
public:
  static void run(Graph &target, const SpecFerryRk1828RowLink *links, size_t count) {
    if (!links || !count || count > target.input_count()) {
      throw std::invalid_argument("Invalid RK1828 borrowed input list");
    }
    std::array<rknn3_tensor, max_ports> bindings;
    const auto &inputs = target.inputs_.bindings;
    std::copy(inputs.begin(), inputs.end(), bindings.begin());
    for (size_t index = 0; index < count; ++index) {
      bind(target, links[index], bindings);
    }
    target.run(bindings.data());
  }

  static void swap_state(Graph &graph, SpecFerryRk1828Port output, SpecFerryRk1828Port input) {
    if (!graph.open_ || !graph.core_mask_ || (graph.core_mask_ & (graph.core_mask_ - 1))) {
      throw std::invalid_argument("State exchange requires a live single-core RK1828 graph");
    }
    auto &from = state_port(graph.outputs_, output);
    auto &to = state_port(graph.inputs_, input);
    const auto &source = *from.attr;
    const auto &target = *to.attr;
    if (!same_tensor_layout(source, target) || source.layout != RKNN3_TENSOR_UNDEFINED ||
        !is_compact(source, 3, RKNN3_TENSOR_FLOAT16, 2) ||
        !is_compact(target, 3, RKNN3_TENSOR_FLOAT16, 2) ||
        source.aligned_size != static_cast<size_t>(source.n_elems) * 2 ||
        source.aligned_size != target.aligned_size || from.mem->size != to.mem->size ||
        from.mem->size < source.aligned_size) {
      throw std::invalid_argument("State exchange requires matching compact FP16 allocations");
    }
    if (source.core_id != target.core_id || from.mem->core_id != to.mem->core_id ||
        from.mem->mem_type != to.mem->mem_type) {
      throw std::invalid_argument("Incompatible RK1828 state placement or memory type");
    }
    if (!exclusive(graph, from.mem) || !exclusive(graph, to.mem)) {
      throw std::invalid_argument("State exchange requires two dedicated RK1828 allocations");
    }
    // Keep the port addresses, attributes and allocation ownership list intact.
    // The next synchronous run receives the updated pair of memory descriptors.
    std::swap(from.mem, to.mem);
  }

private:
  static rknn3_tensor &state_port(Ports &ports, SpecFerryRk1828Port port) {
    // Do not dereference a caller-supplied binding until its owner and direction are known.
    auto found = std::find_if(ports.bindings.begin(), ports.bindings.end(),
                              [port](const auto &tensor) { return &tensor == port.binding; });
    if (found == ports.bindings.end() || !found->attr || !found->mem || !found->mem->virt_addr) {
      throw std::invalid_argument("State exchange expects an output and input of the same graph");
    }
    return *found;
  }

  static bool exclusive(const Graph &graph, const rknn3_tensor_mem *memory) {
    const auto references = [memory](const Ports &ports) {
      return std::count_if(ports.bindings.begin(), ports.bindings.end(),
                           [memory](const auto &tensor) { return tensor.mem == memory; });
    };
    if (references(graph.inputs_) + references(graph.outputs_) != 1 ||
        std::count(graph.allocations_.begin(), graph.allocations_.end(), memory) != 1) {
      return false;
    }
    const auto address = reinterpret_cast<std::uintptr_t>(memory->virt_addr);
    for (const auto *other : graph.allocations_) {
      if (other == memory) {
        continue;
      }
      const auto base = reinterpret_cast<std::uintptr_t>(other->virt_addr);
      if ((address >= base ? address - base < other->size : base - address < memory->size) ||
          (memory->buffer_id != 0 && memory->buffer_id == other->buffer_id)) {
        return false;
      }
    }
    return true;
  }

  static void bind(const Graph &target, const SpecFerryRk1828RowLink &link,
                   std::array<rknn3_tensor, max_ports> &bindings) {
    if (!link.source || link.from.fp16_row_bytes != link.to.fp16_row_bytes) {
      throw std::invalid_argument("Missing source or mismatched borrowed row size");
    }
    const auto &source = link.source->graph;
    const auto *from = static_cast<const rknn3_tensor *>(link.from.binding);
    const auto *to = static_cast<const rknn3_tensor *>(link.to.binding);
    // Verify port ownership before dereferencing caller-supplied descriptors.
    if ((target.core_mask_ & (target.core_mask_ - 1)) != 0 || &source == &target || !source.open_ ||
        !target.open_ || source.device_.empty() || source.device_ != target.device_ ||
        source.core_mask_ != target.core_mask_) {
      throw std::invalid_argument("Borrowing requires separate graphs on the same device and core");
    }
    auto owns_source = [from](const Ports &ports) {
      return std::any_of(ports.bindings.begin(), ports.bindings.end(),
                         [from](const auto &tensor) { return &tensor == from; });
    };
    const auto &inputs = target.inputs_.bindings;
    const auto slot = std::find_if(inputs.begin(), inputs.end(),
                                   [to](const auto &tensor) { return &tensor == to; });
    if (slot == inputs.end() || (!owns_source(source.outputs_) && !owns_source(source.inputs_))) {
      throw std::invalid_argument(
          "Expected a producer output or original input and a consumer input");
    }
    auto &binding = bindings[slot - inputs.begin()];
    if (binding.mem != to->mem) {
      throw std::invalid_argument("Duplicate borrowed input");
    }
    if (from->attr->core_id != to->attr->core_id || from->mem->core_id != to->mem->core_id ||
        from->mem->mem_type != to->mem->mem_type || from->mem->size < to->attr->aligned_size) {
      throw std::invalid_argument("Incompatible device memory for borrowed input " +
                                  std::string(to->attr->name));
    }

    checked_row(link.from, link.from.fp16_row_bytes);
    checked_row(link.to, link.to.fp16_row_bytes);
    if (!same_tensor_layout(*from->attr, *to->attr)) {
      throw std::invalid_argument("Incompatible FP16 layout for borrowed input " +
                                  std::string(to->attr->name));
    }
    binding.mem = from->mem;
  }
};

int specferry_rk1828_open(const char *device, const char *directory, unsigned inputs,
                          unsigned outputs, unsigned first_core, SpecFerryRk1828Graph **graph,
                          char *error) {
  return specferry_rk1828_open_with_output_capacity(device, directory, inputs, outputs, first_core,
                                                    0, graph, error);
}

int specferry_rk1828_open_with_output_capacity(const char *device, const char *directory,
                                               unsigned inputs, unsigned outputs,
                                               unsigned first_core, size_t output_capacity,
                                               SpecFerryRk1828Graph **graph, char *error) {
  *graph = nullptr;
  return invoke_bridge(error, [&] {
    *graph = new SpecFerryRk1828Graph{
        Graph(device, directory, {inputs}, outputs, first_core, output_capacity)};
  });
}

unsigned specferry_rk1828_core_mask(const SpecFerryRk1828Graph *handle) {
  return handle->graph.core_mask();
}

int specferry_rk1828_bind(SpecFerryRk1828Graph *handle, const char *name, int output,
                          SpecFerryRk1828Port *port, char *error) {
  return invoke_bridge(error, [&] {
    auto &tensor = output ? handle->graph.output(name) : handle->graph.input(name);
    *port = {&tensor, fp16_row_bytes(tensor)};
  });
}

int specferry_rk1828_write_row(SpecFerryRk1828Graph *handle, SpecFerryRk1828Port port,
                               const void *source, size_t bytes, char *error) {
  return invoke_bridge(error, [&] {
    auto &tensor = checked_row(port, bytes);
    std::memcpy(tensor.mem->virt_addr, source, bytes);
    handle->graph.sync(tensor, RKNN3_MEMORY_SYNC_TO_DEVICE);
  });
}

int specferry_rk1828_run(SpecFerryRk1828Graph *handle, char *error) {
  return invoke_bridge(error, [&] { handle->graph.run(); });
}

int specferry_rk1828_run_with_rows(SpecFerryRk1828Graph *target,
                                   const SpecFerryRk1828RowLink *links, size_t count, char *error) {
  return invoke_bridge(error, [&] {
    if (!target) {
      throw std::invalid_argument("Missing target graph for borrowed inputs");
    }
    Graph::RowRunner::run(target->graph, links, count);
  });
}

int specferry_rk1828_read_row(SpecFerryRk1828Graph *handle, SpecFerryRk1828Port port,
                              void *destination, size_t bytes, char *error) {
  return invoke_bridge(error, [&] {
    auto &tensor = checked_row(port, bytes);
    handle->graph.sync(tensor, RKNN3_MEMORY_SYNC_FROM_DEVICE);
    std::memcpy(destination, tensor.mem->virt_addr, bytes);
  });
}

int specferry_rk1828_check_fp16_layout(SpecFerryRk1828Port port, int layout, const unsigned *shape,
                                       unsigned rank, char *error) {
  return invoke_bridge(error, [&] {
    const auto &attr = *static_cast<rknn3_tensor *>(port.binding)->attr;
    const bool matches =
        (layout == SPECFERRY_RK1828_NCHW && attr.layout == RKNN3_TENSOR_NCHW) ||
        (layout == SPECFERRY_RK1828_NC1HWC2 && attr.layout == RKNN3_TENSOR_NC1HWC2) ||
        (layout == SPECFERRY_RK1828_UNDEFINED && attr.layout == RKNN3_TENSOR_UNDEFINED);
    if (!matches || !is_compact(attr, rank, RKNN3_TENSOR_FLOAT16, 2) ||
        !std::equal(shape, shape + rank, attr.shape)) {
      throw std::invalid_argument("Unexpected compact FP16 tensor layout");
    }
  });
}

int specferry_rk1828_write_fp16(SpecFerryRk1828Graph *handle, SpecFerryRk1828Port port,
                                const void *source, size_t bytes, char *error) {
  return invoke_bridge(error, [&] {
    auto &tensor = checked_fp16(port, bytes);
    std::memcpy(tensor.mem->virt_addr, source, bytes);
    handle->graph.sync(tensor, RKNN3_MEMORY_SYNC_TO_DEVICE);
  });
}

int specferry_rk1828_read_fp16(SpecFerryRk1828Graph *handle, SpecFerryRk1828Port port,
                               void *destination, size_t bytes, char *error) {
  return invoke_bridge(error, [&] {
    auto &tensor = checked_fp16(port, bytes);
    handle->graph.sync(tensor, RKNN3_MEMORY_SYNC_FROM_DEVICE);
    std::memcpy(destination, tensor.mem->virt_addr, bytes);
  });
}

size_t specferry_rk1828_port_allocation_bytes(SpecFerryRk1828Port port) {
  return static_cast<rknn3_tensor *>(port.binding)->mem->size;
}

int specferry_rk1828_write_fp16_range(SpecFerryRk1828Graph *handle, SpecFerryRk1828Port port,
                                      size_t offset, const void *source, size_t bytes,
                                      char *error) {
  return invoke_bridge(error, [&] {
    auto &tensor = checked_fp16_range(port, offset, bytes);
    std::memcpy(static_cast<unsigned char *>(tensor.mem->virt_addr) + offset, source, bytes);
    handle->graph.sync_range(tensor, RKNN3_MEMORY_SYNC_TO_DEVICE, offset, bytes);
  });
}

int specferry_rk1828_read_fp16_range(SpecFerryRk1828Graph *handle, SpecFerryRk1828Port port,
                                     size_t offset, void *destination, size_t bytes, char *error) {
  return invoke_bridge(error, [&] {
    auto &tensor = checked_fp16_range(port, offset, bytes);
    handle->graph.sync_range(tensor, RKNN3_MEMORY_SYNC_FROM_DEVICE, offset, bytes);
    std::memcpy(destination, static_cast<const unsigned char *>(tensor.mem->virt_addr) + offset,
                bytes);
  });
}

int specferry_rk1828_transfer_row(SpecFerryRk1828Graph *source, SpecFerryRk1828Port output,
                                  SpecFerryRk1828Graph *target, SpecFerryRk1828Port input,
                                  char *error) {
  return invoke_bridge(error, [&] {
    const size_t bytes = output.fp16_row_bytes;
    auto &from = checked_row(output, bytes);
    auto &to = checked_row(input, bytes);
    if (!same_tensor_shape(*from.attr, *to.attr)) {
      throw std::invalid_argument("Incompatible RK1828 handoff tensor layouts");
    }
    copy_tensor(source->graph, from, target->graph, to, bytes);
  });
}

int specferry_rk1828_zero_state(SpecFerryRk1828Graph *handle, SpecFerryRk1828Port input,
                                char *error) {
  return invoke_bridge(error, [&] {
    auto &tensor = *static_cast<rknn3_tensor *>(input.binding);
    if (tensor.attr->qnt_type != RKNN3_TENSOR_QNT_NONE) {
      throw std::invalid_argument("State initialization requires an unquantized input");
    }
    std::memset(tensor.mem->virt_addr, 0, tensor.attr->aligned_size);
    handle->graph.sync(tensor, RKNN3_MEMORY_SYNC_TO_DEVICE);
  });
}

int specferry_rk1828_commit_state(SpecFerryRk1828Graph *handle, SpecFerryRk1828Port output,
                                  SpecFerryRk1828Port input, char *error) {
  return invoke_bridge(error, [&] {
    auto &from = *static_cast<rknn3_tensor *>(output.binding);
    auto &to = *static_cast<rknn3_tensor *>(input.binding);
    const auto &source = *from.attr;
    const auto &target = *to.attr;
    if (pack_recurrent_state(handle->graph, from, to)) {
      return;
    }
    if (!same_tensor_layout(source, target)) {
      throw std::invalid_argument("Incompatible RK1828 state tensor layouts");
    }
    const size_t row_bytes = fp16_row_bytes(from);
    if (row_bytes != 0 && row_bytes == fp16_row_bytes(to)) {
      // The SDK may pad an output row more than its corresponding input.
      copy_tensor(handle->graph, from, handle->graph, to, row_bytes);
    } else if (source.aligned_size == target.aligned_size) {
      copy_tensor(handle->graph, from, handle->graph, to, source.aligned_size);
    } else {
      throw std::invalid_argument("Incompatible RK1828 state tensor allocation sizes");
    }
  });
}

int specferry_rk1828_swap_state(SpecFerryRk1828Graph *handle, SpecFerryRk1828Port output,
                                SpecFerryRk1828Port input, char *error) {
  return invoke_bridge(error, [&] {
    if (!handle) {
      throw std::invalid_argument("Missing graph for RK1828 state exchange");
    }
    Graph::RowRunner::swap_state(handle->graph, output, input);
  });
}

int specferry_rk1828_close(SpecFerryRk1828Graph *handle, char *error) {
  const std::unique_ptr<SpecFerryRk1828Graph> graph(handle);
  return invoke_bridge(error, [&] { graph->graph.close(); });
}
