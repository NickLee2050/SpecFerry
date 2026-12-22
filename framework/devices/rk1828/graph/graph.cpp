#include "devices/rk1828/graph/graph.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace specferry::rk1828 {
namespace {
void check(int status, const char *operation) {
  if (status != RKNN3_SUCCESS) {
    throw std::runtime_error(std::string(operation) + " returned " + std::to_string(status));
  }
}
} // namespace

bool same_tensor_shape(const rknn3_tensor_attr &source, const rknn3_tensor_attr &target) {
  return source.n_elems > 0 && source.n_elems == target.n_elems && source.dtype == target.dtype &&
         source.layout == target.layout && source.qnt_type == RKNN3_TENSOR_QNT_NONE &&
         target.qnt_type == RKNN3_TENSOR_QNT_NONE && source.n_dims > 0 &&
         source.n_dims <= RKNN3_MAX_DIMS && source.n_dims == target.n_dims &&
         std::equal(source.shape, source.shape + source.n_dims, target.shape);
}

bool same_tensor_layout(const rknn3_tensor_attr &source, const rknn3_tensor_attr &target) {
  return same_tensor_shape(source, target) && source.n_stride > 0 &&
         source.n_stride <= RKNN3_MAX_STRIDE_DIMS && source.n_stride == target.n_stride &&
         std::equal(source.stride, source.stride + source.n_stride, target.stride);
}

Graph::Graph(std::string device, const std::filesystem::path &directory,
             std::initializer_list<unsigned> allowed_input_counts, unsigned outputs,
             unsigned first_core, std::size_t output_capacity, bool shape_pair)
    : device_(std::move(device)) {
  const auto model = directory / "model.rknn";
  const auto weights = directory / "model.weight";
  if (!std::filesystem::is_regular_file(model) || !std::filesystem::is_regular_file(weights)) {
    throw std::invalid_argument("Missing model.rknn or model.weight");
  }
  const auto weight_bytes = std::filesystem::file_size(weights);
  if (!weight_bytes || weight_bytes > (1ULL << 30)) {
    throw std::invalid_argument(
        "Compiled RK1828 weights exceed the supported payload or are empty");
  }
  rknn3_init_extend options{};
  options.device_id = device_.data();
  check(rknn3_init(&context_, &options), "rknn3_init");
  open_ = true;
  try {
    check(rknn3_load_model_from_path(context_, model.c_str(), weights.c_str()), "load model");
    rknn3_config config{};
    unsigned cores = 0;
    check(rknn3_query(context_, RKNN3_QUERY_CORE_NUMBER, &cores, sizeof(cores)),
          "query core count");
    if (!cores || cores > 8 || first_core > 8 - cores) {
      throw std::runtime_error("Invalid compiled RK1828 core count");
    }
    core_mask_ = ((1u << cores) - 1) << first_core;
    config.run_core_mask = core_mask_;
    check(rknn3_model_init(context_, &config), "initialize RK1828 model");
    rknn3_input_output_num count{};
    check(rknn3_query(context_, RKNN3_QUERY_IN_OUT_NUM, &count, sizeof(count)), "query ports");
    if (count.n_output != outputs ||
        std::find(allowed_input_counts.begin(), allowed_input_counts.end(), count.n_input) ==
            allowed_input_counts.end()) {
      throw std::invalid_argument("Compiled graph has an unexpected number of ports");
    }
    if (shape_pair) {
      rknn3_shape_config shapes{};
      check(rknn3_query(context_, RKNN3_QUERY_DYNAMIC_SHAPE_CONFIG, &shapes, sizeof(shapes)),
            "query shape count");
      if (shapes.n_shapes != 2 || cores != 1 || output_capacity != 0) {
        throw std::invalid_argument("Expected a single-core graph with two shapes");
      }
      active_shape_ = 0;
    }
    bind(inputs_, count.n_input, RKNN3_QUERY_INPUT_ATTR);
    const bool joined = count.n_input == 3 && count.n_output == 3;
    if (output_capacity && count.n_output != 1 && !joined) {
      throw std::invalid_argument("Unsupported reserved output capacity");
    }
    bind(outputs_, count.n_output, RKNN3_QUERY_OUTPUT_ATTR, output_capacity);
    if (output_capacity && joined &&
        (!outputs_.names.count("output") || !outputs_.names.count("projection") ||
         !outputs_.names.count("next_attn_scales"))) {
      throw std::invalid_argument("Missing a joined consumer output");
    }
  } catch (...) {
    release();
    throw;
  }
}

void Graph::bind(Ports &ports, unsigned count, rknn3_query_cmd command, std::size_t minimum) {
  constexpr std::size_t limit = 1ULL << 30;
  if (!count || count > max_ports) {
    throw std::runtime_error("Invalid RK1828 graph port count");
  }
  ports.attributes.resize(count);
  if (active_shape_ == 0) {
    ports.alternate.resize(count);
    check(rknn3_set_shape(context_, 1), "select alternate shape");
    for (unsigned index = 0; index < count; ++index) {
      auto &attr = ports.alternate[index];
      attr.index = index;
      check(rknn3_query(context_, command, &attr, sizeof(attr)), "query alternate tensor");
    }
    check(rknn3_set_shape(context_, 0), "restore default shape");
  }
  allocations_.reserve(allocations_.size() + count);
  for (unsigned index = 0; index < count; ++index) {
    auto &attr = ports.attributes[index];
    attr.index = index;
    check(rknn3_query(context_, command, &attr, sizeof(attr)), "query tensor");
    if (!std::memchr(attr.name, 0, sizeof(attr.name)) ||
        !ports.names.emplace(attr.name, index).second || !attr.aligned_size ||
        attr.aligned_size > limit - bytes_) {
      throw std::runtime_error("Invalid tensor name, allocation size or duplicate port");
    }
    // A downstream residual can require a larger allocation for the same logical row.
    // Leave the SDK's queried tensor descriptor untouched.
    const bool reserve = count == 1 || std::strcmp(attr.name, "output") == 0;
    auto size = std::max<std::size_t>(attr.aligned_size, reserve ? minimum : 0);
    if (!ports.alternate.empty()) {
      const auto &other = ports.alternate[index];
      if (std::strncmp(attr.name, other.name, sizeof(attr.name)) != 0 ||
          attr.core_id != other.core_id || attr.dtype != other.dtype || !other.aligned_size ||
          other.aligned_size > limit - bytes_) {
        throw std::invalid_argument("Incompatible alternate tensor");
      }
      size = std::max<std::size_t>(size, other.aligned_size);
    }
    if (size > limit - bytes_) {
      throw std::invalid_argument("Output capacity exceeds the tensor payload limit");
    }
    auto *mem = rknn3_create_mem(context_, size, attr.core_id, RKNN3_FLAG_MEMORY_CACHEABLE);
    if (!mem) {
      throw std::runtime_error("Allocation failed for " + std::string(attr.name));
    }
    allocations_.push_back(mem);
    if (!mem->virt_addr || mem->size < size || mem->size > limit - bytes_) {
      throw std::runtime_error("Invalid buffer for " + std::string(attr.name));
    }
    bytes_ += mem->size;
    ports.bindings.push_back({mem, &attr});
  }
}

void Graph::select_shape(unsigned id) {
  if (!open_ || active_shape_ < 0 || id > 1) {
    throw std::invalid_argument("Expected an active graph with two compiled shapes");
  }
  if (active_shape_ == static_cast<int>(id)) {
    return;
  }
  check(rknn3_set_shape(context_, id), "switch graph shape");
  // Keep SDK buffers and tensor handles stable. Only the logical descriptors change.
  for (auto *ports : {&inputs_, &outputs_}) {
    auto &attributes = id == 0 ? ports->attributes : ports->alternate;
    for (std::size_t i = 0; i < attributes.size(); ++i) {
      ports->bindings[i].attr = &attributes[i];
    }
  }
  active_shape_ = static_cast<int>(id);
}

rknn3_tensor &Graph::input(const std::string &name) {
  return inputs_.bindings.at(inputs_.names.at(name));
}

rknn3_tensor &Graph::output(const std::string &name) {
  return outputs_.bindings.at(outputs_.names.at(name));
}

void Graph::sync(const rknn3_tensor &tensor, rknn3_mem_sync_mode mode) {
  // A shape pair reserves the larger port. During Decode the active bundle
  // and result occupy only the first row of that allocation.
  if (active_shape_ >= 0 && tensor.attr->aligned_size < tensor.mem->size) {
    sync_range(tensor, mode, 0, tensor.attr->aligned_size);
    return;
  }
  check(rknn3_mem_sync(context_, tensor.mem, mode), "synchronize tensor");
}

void Graph::sync_range(const rknn3_tensor &tensor, rknn3_mem_sync_mode mode, std::size_t offset,
                       std::size_t bytes) {
  const int status = rknn3_mem_sync_range(context_, tensor.mem, mode, offset, bytes);
  if (status != RKNN3_SUCCESS) {
    const std::string direction = mode == RKNN3_MEMORY_SYNC_TO_DEVICE ? "write" : "read";
    throw std::runtime_error("Range " + direction + " for " + tensor.attr->name + " at " +
                             std::to_string(offset) + " length " + std::to_string(bytes) +
                             " returned " + std::to_string(status));
  }
}

void Graph::run() { run(inputs_.bindings.data()); }

void Graph::run_with_inputs(std::initializer_list<BorrowedInput> links) {
  if (!links.size() || links.size() > input_count()) {
    throw std::invalid_argument("Invalid borrowed RK1828 input count");
  }
  // Keep permanent ports untouched, including when validation or execution fails.
  std::array<rknn3_tensor, max_ports> bindings;
  std::copy(inputs_.bindings.begin(), inputs_.bindings.end(), bindings.begin());
  for (const auto &link : links) {
    bind_borrowed(link, bindings.data());
  }
  run(bindings.data());
}

void Graph::bind_borrowed(const BorrowedInput &link, rknn3_tensor *bindings) const {
  const auto *source = link.source;
  if (!source || source == this || !source->open_ || !open_ || device_.empty() ||
      source->device_ != device_ || !source->core_mask_ ||
      (source->core_mask_ & (source->core_mask_ - 1)) || !(source->core_mask_ & core_mask_)) {
    throw std::invalid_argument(
        "Expected separate RK1828 graphs sharing the source device and core");
  }
  // Verify ownership before reading either caller-supplied descriptor.
  const auto owns = [&](const Ports &ports) {
    return std::any_of(ports.bindings.begin(), ports.bindings.end(),
                       [&](const auto &port) { return &port == link.from; });
  };
  const auto &inputs = inputs_.bindings;
  const auto slot = std::find_if(inputs.begin(), inputs.end(),
                                 [&](const auto &port) { return &port == link.to; });
  if (slot == inputs.end() || (!owns(source->inputs_) && !owns(source->outputs_))) {
    throw std::invalid_argument("Expected a producer port and a consumer input");
  }
  auto &binding = bindings[slot - inputs.begin()];
  if (binding.mem != slot->mem) {
    throw std::invalid_argument("Duplicate borrowed input");
  }
  // A multicore head may consume its single-core decoder row only when both
  // descriptors resolve to the same memory core, with no reshape or conversion.
  const auto &from = *link.from;
  const auto &to = *slot;
  const auto valid = [](const Graph &owner, const rknn3_tensor &port) {
    const auto &allocations = owner.allocations_;
    if (!port.attr || !port.mem ||
        std::find(allocations.begin(), allocations.end(), port.mem) == allocations.end()) {
      return false;
    }
    const auto element_bytes = port.attr->dtype == RKNN3_TENSOR_FLOAT16 ? 2u : 4u;
    return port.attr->n_elems <= port.attr->aligned_size / element_bytes &&
           port.attr->aligned_size <= port.mem->size;
  };
  if (!valid(*source, from) || !valid(*this, to) || !same_tensor_layout(*from.attr, *to.attr) ||
      (from.attr->dtype != RKNN3_TENSOR_FLOAT16 && from.attr->dtype != RKNN3_TENSOR_FLOAT32) ||
      from.attr->core_id != to.attr->core_id || from.mem->core_id != to.mem->core_id ||
      from.mem->mem_type != to.mem->mem_type || from.mem->size < to.attr->aligned_size ||
      from.mem == to.mem) {
    throw std::invalid_argument("Incompatible borrowed RK1828 input " + std::string(to.attr->name));
  }
  binding.mem = from.mem;
}

void Graph::run(const rknn3_tensor *inputs) {
  check(rknn3_run(context_, inputs, inputs_.bindings.size(), outputs_.bindings.data(),
                  outputs_.bindings.size()),
        "execute graph");
}

int Graph::release() noexcept {
  int status = RKNN3_SUCCESS;
  if (open_) {
    for (auto *memory : allocations_) {
      const int result = rknn3_destroy_mem(context_, memory);
      if (result != RKNN3_SUCCESS) {
        status = result;
      }
    }
    const int result = rknn3_destroy(context_);
    open_ = false;
    if (result != RKNN3_SUCCESS) {
      status = result;
    }
  }
  return status;
}

Graph::~Graph() { release(); }

void Graph::close() { check(release(), "release graph"); }
} // namespace specferry::rk1828
