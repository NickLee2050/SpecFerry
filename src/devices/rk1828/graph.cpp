#include "devices/rk1828/graph.hpp"

#include <algorithm>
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

Graph::Graph(std::string device, const std::filesystem::path &directory,
             std::initializer_list<unsigned> allowed_input_counts, unsigned outputs,
             unsigned first_core, std::size_t output_capacity)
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
    bind(inputs_, count.n_input, RKNN3_QUERY_INPUT_ATTR);
    if (output_capacity && count.n_output != 1) {
      throw std::invalid_argument("Reserved output capacity requires a single output");
    }
    bind(outputs_, count.n_output, RKNN3_QUERY_OUTPUT_ATTR, output_capacity);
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
    const auto size = std::max<std::size_t>(attr.aligned_size, minimum);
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

rknn3_tensor &Graph::input(const std::string &name) {
  return inputs_.bindings.at(inputs_.names.at(name));
}

rknn3_tensor &Graph::output(const std::string &name) {
  return outputs_.bindings.at(outputs_.names.at(name));
}

void Graph::sync(const rknn3_tensor &tensor, rknn3_mem_sync_mode mode) {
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
