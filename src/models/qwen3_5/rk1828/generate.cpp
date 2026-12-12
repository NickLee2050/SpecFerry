#include "devices/rk1828/graph.hpp"
#include "inference/generation.hpp"
#include "inference/report.hpp"
#include "inference/request.hpp"
#include "models/qwen3_5/rk1828/generate.hpp"
#include "rknn3_api.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace specferry::rk1828 {
namespace {
constexpr unsigned capacity = 128;
constexpr unsigned vocabulary = 248320;
constexpr unsigned width = 1024;
constexpr unsigned embedding_rows = 128;
constexpr unsigned embedding_shards = 8;
constexpr unsigned rows_per_shard = vocabulary / embedding_shards;
constexpr std::size_t gib = 1ULL << 30;
using HalfBits = std::uint16_t;

HalfBits half(float number) {
  const auto value = static_cast<__fp16>(number);
  HalfBits bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

void require_port(const rknn3_tensor &port, std::size_t count, rknn3_tensor_type type) {
  const auto &a = *port.attr;
  if (a.n_elems != count || a.dtype != type || a.qnt_type != RKNN3_TENSOR_QNT_NONE || !a.n_dims ||
      a.n_dims > RKNN3_MAX_DIMS || a.n_stride > RKNN3_MAX_STRIDE_DIMS ||
      (a.n_stride && a.n_stride < a.n_dims) ||
      port.mem->size < count * (type == RKNN3_TENSOR_FLOAT16 ? 2 : 4)) {
    throw std::runtime_error("Unexpected RK1828 tensor contract for " + std::string(a.name));
  }
  std::size_t stride = 1;
  for (unsigned i = a.n_dims; i > 0; --i) {
    if (a.shape[i - 1] > 1 && a.n_stride && a.stride[a.n_stride - a.n_dims + i - 1] != stride) {
      throw std::runtime_error("Expected dense tensor " + std::string(a.name));
    }
    stride *= a.shape[i - 1];
  }
  if (stride != count) {
    throw std::runtime_error("Unexpected RK1828 tensor shape for " + std::string(a.name));
  }
}

template <std::size_t N>
void upload(Graph &graph, const char *name, const std::array<HalfBits, N> &data) {
  auto &port = graph.input(name);
  require_port(port, N, RKNN3_TENSOR_FLOAT16);
  std::memcpy(port.mem->virt_addr, data.data(), N * sizeof(HalfBits));
  graph.sync(port, RKNN3_MEMORY_SYNC_TO_DEVICE);
}

void read_hidden(Graph &graph, const char *name, std::array<HalfBits, width> &hidden) {
  auto &port = graph.output(name);
  require_port(port, width, RKNN3_TENSOR_FLOAT16);
  graph.sync(port, RKNN3_MEMORY_SYNC_FROM_DEVICE);
  std::memcpy(hidden.data(), port.mem->virt_addr, width * sizeof(HalfBits));
}

void save(const std::filesystem::path &path, const void *data, std::size_t bytes) {
  std::ofstream out(path, std::ios::binary);
  out.exceptions(std::ios::failbit | std::ios::badbit);
  out.write(static_cast<const char *>(data), bytes);
  out.close();
}

std::filesystem::path shard_path(const std::filesystem::path &directory, unsigned index) {
  return directory / ("embed-" + std::to_string(index));
}

class TokenEmbedding {
public:
  TokenEmbedding(const std::string &device, const std::filesystem::path &decoder_root,
                 const std::filesystem::path &shard_root) {
    if (shard_root.empty()) {
      const auto table = decoder_root / "embedding.bin";
      if (std::filesystem::file_size(table) != std::uint64_t(vocabulary) * width * 2) {
        throw std::invalid_argument("Unexpected tied embedding table size");
      }
      weights_.open(table, std::ios::binary);
      weights_.exceptions(std::ios::badbit | std::ios::failbit);
      auto graph = std::make_unique<Graph>(device, decoder_root / "embed",
                                           std::initializer_list<unsigned>{2}, 1, 6);
      require_port(graph->input("weight"), embedding_rows * width, RKNN3_TENSOR_FLOAT16);
      graphs_.push_back(std::move(graph));
    } else {
      for (unsigned i = 0; i < embedding_shards; ++i) {
        auto graph = std::make_unique<Graph>(device, shard_path(shard_root, i),
                                             std::initializer_list<unsigned>{1}, 1, i);
        require_port(graph->input("token"), 1, RKNN3_TENSOR_INT32);
        graphs_.push_back(std::move(graph));
      }
    }
  }

  void lookup(unsigned id, std::array<HalfBits, width> &hidden) {
    auto &graph = *graphs_[weights_.is_open() ? 0 : id / rows_per_shard];
    if (weights_.is_open()) {
      std::array<HalfBits, embedding_rows> selector{};
      selector[id % embedding_rows] = half(1);
      auto &weight = graph.input("weight");
      weights_.seekg(std::streamoff(id / embedding_rows * embedding_rows) * width * 2);
      weights_.read(static_cast<char *>(weight.mem->virt_addr), embedding_rows * width * 2);
      graph.sync(weight, RKNN3_MEMORY_SYNC_TO_DEVICE);
      upload(graph, "selector", selector);
    } else {
      auto &token = graph.input("token");
      *static_cast<std::int32_t *>(token.mem->virt_addr) =
          static_cast<std::int32_t>(id % rows_per_shard);
      graph.sync(token, RKNN3_MEMORY_SYNC_TO_DEVICE);
    }
    graph.run();
    read_hidden(graph, "hidden", hidden);
  }

  std::size_t allocated_bytes() const {
    std::size_t total = 0;
    for (const auto &graph : graphs_) {
      total += graph->allocated_bytes();
    }
    return total;
  }

  void close() {
    for (auto &graph : graphs_) {
      graph->close();
    }
  }

private:
  std::ifstream weights_;
  std::vector<std::unique_ptr<Graph>> graphs_;
};

struct DecoderGroup {
  Graph graph;
  std::vector<std::pair<rknn3_tensor *, rknn3_tensor *>> states;

  DecoderGroup(const std::string &device, const std::filesystem::path &root, unsigned index)
      : graph(device, root / ("stage" + std::to_string(index)), {13}, 9, 2 * (index % 4)) {
    for (unsigned layer = index * 4; layer < (index + 1) * 4; ++layer) {
      const auto prefix = "L" + std::to_string(layer) + "_";
      const auto bind = [&](const char *name, unsigned count, rknn3_tensor_type type) {
        auto &in = graph.input(prefix + "past_" + name);
        auto &out = graph.output(prefix + "present_" + name);
        require_port(in, count, type);
        require_port(out, count, type);
        if (in.attr->core_id != out.attr->core_id || in.mem->size != out.mem->size) {
          throw std::runtime_error("Incompatible state buffers for " + prefix + name);
        }
        states.emplace_back(&in, &out);
      };
      if (layer % 4 == 3) {
        bind("key", 2 * capacity * 256, RKNN3_TENSOR_FLOAT16);
        bind("value", 2 * capacity * 256, RKNN3_TENSOR_FLOAT16);
      } else {
        bind("recurrent", 16 * 128 * 128, RKNN3_TENSOR_FLOAT32);
        bind("convolution", 6144 * 4, RKNN3_TENSOR_FLOAT16);
      }
    }
  }
};
} // namespace

void generate_qwen(const std::string &decoder_device, const std::filesystem::path &root,
                   const std::string &head_device, const std::filesystem::path &head_root,
                   const std::filesystem::path &request, unsigned maximum,
                   const std::filesystem::path &output, const std::filesystem::path &shard_root) {
  if (!maximum || maximum > capacity) {
    throw std::invalid_argument("Invalid C128 output limit");
  }
  const auto prompts = inference::read_requests(request, vocabulary, capacity);
  if (prompts.size() != 1) {
    throw std::invalid_argument("Expected one prompt");
  }
  auto constants = std::filesystem::file_size(head_root / "model.weight");
  if (shard_root.empty()) {
    // Count both the host and device copy of the streamed input tile.
    constants +=
        std::filesystem::file_size(root / "embed/model.weight") + 2ULL * embedding_rows * width * 2;
  } else {
    for (unsigned i = 0; i < embedding_shards; ++i) {
      constants += std::filesystem::file_size(shard_path(shard_root, i) / "model.weight");
    }
  }
  for (unsigned i = 0; i < 6; ++i) {
    constants += std::filesystem::file_size(root / ("stage" + std::to_string(i)) / "model.weight");
  }
  if (constants > 2 * gib) {
    throw std::invalid_argument("Qwen fixed-head constant budget exceeded");
  }
  if (!std::filesystem::create_directory(output)) {
    throw std::invalid_argument("Use a new result directory");
  }
  TokenEmbedding embed(decoder_device, root, shard_root);
  Graph head(head_device, head_root, {1}, 2);
  auto &selected = head.output("id");
  auto &logits = head.output("logits");
  require_port(selected, 1, RKNN3_TENSOR_INT32);
  require_port(logits, vocabulary, RKNN3_TENSOR_FLOAT16);
  std::vector<std::unique_ptr<DecoderGroup>> groups;
  auto bytes = embed.allocated_bytes() + head.allocated_bytes();
  for (unsigned i = 0; i < 6; ++i) {
    groups.push_back(std::make_unique<DecoderGroup>(decoder_device, root, i));
    bytes += groups.back()->graph.allocated_bytes();
    if (2 * bytes + (8ULL << 20) > gib) {
      throw std::invalid_argument("Qwen fixed-head mutable budget exceeded");
    }
  }
  std::array<HalfBits, width> hidden{};
  std::array<HalfBits, capacity> slot{}, mask{};
  std::array<std::array<HalfBits, 64>, capacity> cosine{}, sine{};
  for (unsigned i = 0; i < capacity; ++i) {
    for (unsigned j = 0; j < 64; ++j) {
      const float angle = i / std::pow(10000000.0f, float(2 * (j % 32)) / 64);
      cosine[i][j] = half(std::cos(angle));
      sine[i][j] = half(std::sin(angle));
    }
  }
  unsigned position = 0;
  const auto reset = [&]() {
    for (auto &group : groups) {
      for (auto &pair : group->states) {
        auto &in = *pair.first;
        std::memset(in.mem->virt_addr, 0, in.mem->size);
        group->graph.sync(in, RKNN3_MEMORY_SYNC_TO_DEVICE);
      }
    }
    position = 0;
  };
  const auto consume = [&](std::int32_t id) {
    if (id < 0 || unsigned(id) >= vocabulary || position >= capacity) {
      throw std::out_of_range("Invalid Qwen token or position");
    }
    embed.lookup(static_cast<unsigned>(id), hidden);
    slot.fill(0);
    slot[position] = half(1);
    mask.fill(half(-65504));
    std::fill_n(mask.begin(), position + 1, 0);
    for (auto &group : groups) {
      auto &graph = group->graph;
      upload(graph, "hidden", hidden);
      upload(graph, "cos", cosine[position]);
      upload(graph, "sin", sine[position]);
      upload(graph, "mask", mask);
      upload(graph, "slot", slot);
      graph.run();
      for (auto [in, out] : group->states) {
        std::swap(in->mem, out->mem);
      }
      read_hidden(graph, "next", hidden);
    }
    ++position;
  };
  const auto predict = [&]() {
    upload(head, "hidden", hidden);
    head.run();
    head.sync(selected, RKNN3_MEMORY_SYNC_FROM_DEVICE);
    return *static_cast<const std::int32_t *>(selected.mem->virt_addr);
  };
  const auto result = inference::generate_tokens(
      {vocabulary, capacity, 0, 248044}, {reset, consume, predict}, prompts.front(), maximum);
  head.sync(logits, RKNN3_MEMORY_SYNC_FROM_DEVICE);
  save(output / "logits.bin", logits.mem->virt_addr, vocabulary * 2);
  save(output / "hidden.bin", hidden.data(), width * 2);
  auto &last = groups.back()->graph;
  const auto snapshot = [&](const char *name, const char *filename, unsigned bytes_per_element) {
    auto &port = last.input(name);
    last.sync(port, RKNN3_MEMORY_SYNC_FROM_DEVICE);
    save(output / filename, port.mem->virt_addr, port.attr->n_elems * bytes_per_element);
  };
  snapshot("L22_past_recurrent", "recurrent.bin", 4);
  snapshot("L23_past_key", "keys.bin", 2);
  snapshot("L23_past_value", "values.bin", 2);
  for (auto &group : groups) {
    group->graph.close();
  }
  head.close();
  embed.close();
  std::ofstream report(output / "generation.json");
  report.exceptions(std::ios::badbit | std::ios::failbit);
  report << '{';
  inference::write_generation(report, result);
  report << "}\n";
  report.close();
}
} // namespace specferry::rk1828
