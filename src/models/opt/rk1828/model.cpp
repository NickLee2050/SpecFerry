#include "models/opt/rk1828/model.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <stdexcept>

namespace specferry::rk1828 {
namespace {
// This runner exchanges linear tensors. Reject a padded or reordered port before dereferencing it.
void require_dense(const rknn3_tensor &port, rknn3_tensor_type type,
                   std::initializer_list<unsigned> shape, unsigned element_bytes) {
  const auto &a = *port.attr;
  const auto invalid = [&]() {
    throw std::runtime_error("Unsupported dtype, shape or stride for " + std::string(a.name) +
                             " (SDK dtype " + std::to_string(a.dtype) + ")");
  };
  if (a.dtype != type || a.qnt_type != RKNN3_TENSOR_QNT_NONE || a.n_dims != shape.size() ||
      !std::equal(shape.begin(), shape.end(), a.shape) ||
      (a.layout != RKNN3_TENSOR_UNDEFINED && a.layout != RKNN3_TENSOR_NCHW &&
       a.layout != RKNN3_TENSOR_NHWC) ||
      (a.orig_layout != RKNN3_TENSOR_UNDEFINED && a.orig_layout != a.layout) ||
      (a.n_stride && a.n_stride != a.n_dims && a.n_stride != a.n_dims + 1)) {
    invalid();
  }
  std::size_t elements = 1;
  for (unsigned i = a.n_dims; i > 0; --i) {
    if (a.n_stride && a.shape[i - 1] > 1 && a.stride[a.n_stride - a.n_dims + i - 1] != elements) {
      invalid();
    }
    elements *= a.shape[i - 1];
  }
  if (elements != a.n_elems || elements * element_bytes > a.aligned_size) {
    invalid();
  }
}

void save(const std::filesystem::path &path, const void *data, std::size_t bytes) {
  std::ofstream file(path, std::ios::binary);
  file.exceptions(std::ios::badbit | std::ios::failbit);
  file.write(static_cast<const char *>(data), bytes);
  file.close();
}
} // namespace

OptModel::OptModel(std::string device, const std::filesystem::path &directory)
    : graph_(std::move(device), directory, {51, 52}, 50),
      capacity_(graph_.input("attention_mask").attr->shape[1]),
      rows_(graph_.input("token").attr->shape[0]) {
  if ((capacity_ != 64 && capacity_ != 128 && capacity_ != 256 && capacity_ != 512) ||
      (rows_ != 1 && rows_ != 4 && rows_ != 8 && rows_ != 16) ||
      graph_.input_count() != (rows_ == 1 ? 51u : 52u)) {
    throw std::invalid_argument("Unsupported OPT graph capacity, row count or port count");
  }
  if (rows_ > 1) {
    require_dense(graph_.input("valid_rows"), RKNN3_TENSOR_FLOAT16, {1, rows_, 1}, 2);
    pending_.reserve(rows_);
  }
  require_dense(graph_.input("token"), RKNN3_TENSOR_INT32, {rows_, 1}, 4);
  require_dense(graph_.input("position"), RKNN3_TENSOR_INT32, {rows_, 1}, 4);
  require_dense(graph_.input("attention_mask"), RKNN3_TENSOR_FLOAT32, {rows_, capacity_}, 4);
  require_dense(graph_.output("selected"), RKNN3_TENSOR_INT32, {1}, 4);
  require_dense(graph_.output("logits"), RKNN3_TENSOR_FLOAT16, {1, 50272}, 2);
  for (unsigned layer = 0; layer < 24; ++layer) {
    const auto prefix = "layer" + std::to_string(layer) + ".";
    for (const auto *part : {"key", "value"}) {
      auto &past = graph_.input(prefix + "past_" + part);
      auto &present = graph_.output(prefix + "present_" + part);
      for (auto *binding : {&past, &present}) {
        require_dense(*binding, RKNN3_TENSOR_FLOAT16, {16, capacity_, 64}, 2);
      }
      if (past.attr->core_id != present.attr->core_id ||
          past.attr->aligned_size != present.attr->aligned_size) {
        throw std::runtime_error("KV bindings require compatible buffers");
      }
      caches_.emplace_back(&past, &present);
    }
  }
}

void OptModel::reset() {
  for (auto &pair : caches_) {
    auto &past = *pair.first;
    std::memset(past.mem->virt_addr, 0, past.attr->aligned_size);
    graph_.sync(past, RKNN3_MEMORY_SYNC_TO_DEVICE);
  }
  pending_.clear();
  position_ = 0;
}

void OptModel::consume(std::int32_t token) { run_rows(&token, 1); }

void OptModel::prefill(const std::vector<std::int32_t> &tokens) {
  for (std::size_t index = 0; index < tokens.size();) {
    const auto count = std::min<std::size_t>(rows_ - pending_.size(), tokens.size() - index);
    run_rows(tokens.data() + index, count);
    index += count;
  }
}

void OptModel::run_rows(const std::int32_t *tokens, unsigned count) {
  if (!count || count > rows_ || count > capacity_ - position_ ||
      std::any_of(tokens, tokens + count, [](auto token) { return token < 0 || token >= 50272; })) {
    throw std::out_of_range("OPT input is outside the graph contract");
  }
  auto &id = graph_.input("token");
  auto &position = graph_.input("position");
  auto &mask = graph_.input("attention_mask");
  const unsigned block_start = position_ - pending_.size();
  if (rows_ > 1) {
    if (count > rows_ - pending_.size()) {
      throw std::logic_error("Input overlaps the end of an OPT block");
    }
    pending_.insert(pending_.end(), tokens, tokens + count);
    tokens = pending_.data();
    auto &valid = graph_.input("valid_rows");
    auto *bits = static_cast<std::uint16_t *>(valid.mem->virt_addr);
    std::fill_n(bits, pending_.size(), 0x3c00); // FP16 one
    std::fill(bits + pending_.size(), bits + rows_, 0);
    graph_.sync(valid, RKNN3_MEMORY_SYNC_TO_DEVICE);
  }
  const unsigned active = rows_ == 1 ? 1 : pending_.size();
  const unsigned padding = capacity_ - block_start - rows_;
  for (unsigned row = 0; row < rows_; ++row) {
    // Repeating the last query lets a fixed final-row head predict after a partial block.
    // Padded K/V rows are explicitly zeroed in the graph and excluded by the causal mask.
    const unsigned index = std::min(row, active - 1);
    static_cast<std::int32_t *>(id.mem->virt_addr)[row] = tokens[index];
    static_cast<std::int32_t *>(position.mem->virt_addr)[row] = block_start + index;
    auto *bias = static_cast<float *>(mask.mem->virt_addr) + row * capacity_;
    auto *end = bias + capacity_ - rows_ + index + 1;
    std::fill(bias, bias + padding, -1e9f);
    std::fill(bias + padding, end, 0.0f);
    std::fill(end, bias + capacity_, -1e9f);
  }
  for (auto *port : {&id, &position, &mask}) {
    graph_.sync(*port, RKNN3_MEMORY_SYNC_TO_DEVICE);
  }
  graph_.run();
  if (active == rows_) {
    for (auto &pair : caches_) {
      std::swap(pair.first->mem, pair.second->mem);
    }
    pending_.clear();
  }
  position_ += count;
}

std::int32_t OptModel::predict() {
  auto &selected = graph_.output("selected");
  graph_.sync(selected, RKNN3_MEMORY_SYNC_FROM_DEVICE);
  return *static_cast<const std::int32_t *>(selected.mem->virt_addr);
}

void OptModel::snapshot(const std::filesystem::path &directory) {
  auto &logits = graph_.output("logits");
  graph_.sync(logits, RKNN3_MEMORY_SYNC_FROM_DEVICE);
  save(directory / "logits.bin", logits.mem->virt_addr, 50272 * 2);
  for (const auto *part : {"key", "value"}) {
    auto &past = pending_.empty() ? graph_.input(std::string("layer23.past_") + part)
                                  : graph_.output(std::string("layer23.present_") + part);
    const unsigned stored_rows = ((position_ + rows_ - 1) / rows_) * rows_;
    graph_.sync(past, RKNN3_MEMORY_SYNC_FROM_DEVICE);
    // Preserve the original acceptance file layout: [head, chronological position, lane].
    const auto *source = static_cast<const std::uint16_t *>(past.mem->virt_addr);
    std::vector<std::uint16_t> ordered(16 * capacity_ * 64);
    for (unsigned head = 0; head < 16; ++head) {
      const auto *begin = source + head * capacity_ * 64;
      std::rotate_copy(begin, begin + (capacity_ - stored_rows) * 64, begin + capacity_ * 64,
                       ordered.begin() + head * capacity_ * 64);
    }
    save(directory / (std::string(part) + ".bin"), ordered.data(), ordered.size() * 2);
  }
}

std::unique_ptr<OptModel> OptModel::switch_to_decode(std::string device,
                                                     const std::filesystem::path &directory) {
  // Keep only the live prefix on the host while swapping graphs. Loading two full
  // weight images at once would exceed the application constant-payload limit.
  std::vector<std::vector<std::uint16_t>> prefix;
  prefix.reserve(caches_.size());
  const unsigned stored_rows = ((position_ + rows_ - 1) / rows_) * rows_;
  for (const auto &[past, present] : caches_) {
    auto &binding = pending_.empty() ? *past : *present;
    graph_.sync(binding, RKNN3_MEMORY_SYNC_FROM_DEVICE);
    const auto *data = static_cast<const std::uint16_t *>(binding.mem->virt_addr);
    auto &tensor = prefix.emplace_back(16 * position_ * 64);
    for (unsigned head = 0; head < 16; ++head) {
      const auto *first = data + (head * capacity_ + capacity_ - stored_rows) * 64;
      std::copy_n(first, position_ * 64, tensor.data() + head * position_ * 64);
    }
  }
  close();
  auto decode = std::make_unique<OptModel>(std::move(device), directory);
  if (decode->capacity_ != capacity_ || decode->rows_ != 1) {
    throw std::invalid_argument("Decode handoff requires an M1 graph of the same capacity");
  }
  for (std::size_t index = 0; index < prefix.size(); ++index) {
    auto &binding = *decode->caches_[index].first;
    auto *data = static_cast<std::uint16_t *>(binding.mem->virt_addr);
    std::fill_n(data, 16 * capacity_ * 64, 0);
    for (unsigned head = 0; head < 16; ++head) {
      const auto *first = prefix[index].data() + head * position_ * 64;
      std::copy_n(first, position_ * 64, data + (head * capacity_ + capacity_ - position_) * 64);
    }
    decode->graph_.sync(binding, RKNN3_MEMORY_SYNC_TO_DEVICE);
  }
  decode->position_ = position_;
  return decode;
}

void OptModel::close() { graph_.close(); }
} // namespace specferry::rk1828
