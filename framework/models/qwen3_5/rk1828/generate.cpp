#include "devices/rk1828/generation.hpp"
#include "devices/rk1828/graph/graph.hpp"
#include "devices/rk1828/graph/graph_tensor.hpp"
#include "devices/rk1828/phase_timing.hpp"
#include "devices/rk1828/tensor_io.hpp"
#include "inference/generation.hpp"
#include "inference/report.hpp"
#include "inference/request.hpp"
#include "models/qwen3_5/rk1828/generate.hpp"
#include "models/qwen3_5/rk1828/qwen35_08b.hpp"
#include "models/qwen3_5/rk1828/state.hpp"
#include "rknn3_api.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace specferry::rk1828 {
namespace {
using qwen35::small::vocabulary;
using qwen35::small::width;
constexpr unsigned embedding_rows = 128;
constexpr unsigned embedding_shards = 8;
constexpr unsigned rows_per_shard = vocabulary / embedding_shards;
constexpr std::size_t gib = 1ULL << 30;
using HalfBits = std::uint16_t;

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

  void lookup(unsigned id, std::array<HalfBits, width> &hidden, bool single_row) {
    auto &graph = *graphs_[weights_.is_open() ? 0 : id / rows_per_shard];
    if (weights_.is_open()) {
      std::array<HalfBits, embedding_rows> selector{};
      auto &weight = graph.input("weight");
      const auto bytes = width * sizeof(HalfBits);
      if (single_row) {
        if (!selector_ready_) {
          // Zero unused rows once: a zero selector cannot mask a NaN.
          std::memset(weight.mem->virt_addr, 0, weight.mem->size);
          graph.sync(weight, RKNN3_MEMORY_SYNC_TO_DEVICE);
          selector[0] = float_to_fp16(1);
          upload_fp16(graph, "selector", selector);
          selector_ready_ = true;
        }
        weights_.seekg(std::streamoff(id) * bytes);
        weights_.read(static_cast<char *>(weight.mem->virt_addr), bytes);
        graph.sync_range(weight, RKNN3_MEMORY_SYNC_TO_DEVICE, 0, bytes);
      } else {
        selector[id % embedding_rows] = float_to_fp16(1);
        weights_.seekg(std::streamoff(id / embedding_rows * embedding_rows) * bytes);
        weights_.read(static_cast<char *>(weight.mem->virt_addr), embedding_rows * bytes);
        graph.sync(weight, RKNN3_MEMORY_SYNC_TO_DEVICE);
        upload_fp16(graph, "selector", selector);
      }
    } else {
      auto &token = graph.input("token");
      *static_cast<std::int32_t *>(token.mem->virt_addr) =
          static_cast<std::int32_t>(id % rows_per_shard);
      graph.sync(token, RKNN3_MEMORY_SYNC_TO_DEVICE);
    }
    graph.run();
    download_fp16(graph, "hidden", hidden);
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
  bool selector_ready_ = false;
  std::ifstream weights_;
  std::vector<std::unique_ptr<Graph>> graphs_;
};

struct DecoderGroup {
  Graph graph;
  std::vector<qwen35::State> states;

  DecoderGroup(const std::string &device, const std::filesystem::path &directory, unsigned index,
               const QwenRunOptions &options)
      : graph(device, directory, {options.packed ? 53U : 13U}, options.packed ? 49 : 9,
              options.packed ? 0 : 2 * (index % 4)) {
    const unsigned capacity = options.capacity;
    // The two-core decoder uses a host handoff to the eight-core head.
    if (options.packed && graph.core_mask() != 1 &&
        (graph.core_mask() != 3 || options.direct_head)) {
      throw std::invalid_argument("Packed decoder requires core 0 or cores 0-1 with host handoff");
    }
    require_port(graph.input("hidden"), width, RKNN3_TENSOR_FLOAT16);
    require_port(graph.output("next"), width, RKNN3_TENSOR_FLOAT16);
    require_port(graph.input("mask"), capacity, RKNN3_TENSOR_FLOAT16);
    require_port(graph.input("slot"), capacity, RKNN3_TENSOR_FLOAT16);
    const unsigned layers = options.packed ? 24 : 4;
    for (unsigned layer = index * layers; layer < (index + 1) * layers; ++layer) {
      const auto prefix = "L" + std::to_string(layer) + "_";
      const auto bind = [&](const char *name, unsigned count, rknn3_tensor_type type) {
        states.emplace_back(graph, prefix, name, count, type);
        const auto &state = states.back();
        if (options.packed && !same_tensor_layout(*state.past.attr, *state.present.attr)) {
          throw std::invalid_argument("Packed state layout mismatch for " + prefix + name);
        }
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
                   const std::filesystem::path &output, const std::filesystem::path &shard_root,
                   const QwenRunOptions &options) {
  const auto capacity = options.capacity;
  if ((capacity != 128 && capacity != 512 && capacity != 1024 && capacity != 2048) ||
      (!options.packed && capacity != 128) || maximum == 0 || !options.repeats ||
      options.repeats > 64 ||
      (options.direct_head && (!options.packed || head_device != decoder_device)) ||
      (options.single_row && !shard_root.empty())) {
    throw std::invalid_argument("Invalid decoder capacity, placement or request options");
  }
  const auto prompts = inference::read_requests(request, vocabulary, capacity);
  if (prompts.size() != 1 && !options.independent_prompts) {
    throw std::invalid_argument("Multiple prompts require --independent-prompts");
  }
  const unsigned group_count = options.packed ? 1 : 6;
  const auto directory = [&](unsigned index) {
    return root / (options.packed ? "decoder" : "stage" + std::to_string(index));
  };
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
  for (unsigned i = 0; i < group_count; ++i) {
    constants += std::filesystem::file_size(directory(i) / "model.weight");
  }
  if (constants > (options.packed ? gib : 2 * gib)) {
    throw std::invalid_argument("Qwen fixed-head constant budget exceeded");
  }
  if (!std::filesystem::create_directory(output)) {
    throw std::invalid_argument("Use a new result directory");
  }
  TokenEmbedding embed(decoder_device, root, shard_root);
  Graph head(head_device, head_root, {1}, 2);
  if (options.packed && head.core_mask() != 255) {
    throw std::invalid_argument("Packed deployment requires an eight-core output head");
  }
  auto &selected = head.output("id");
  auto &logits = head.output("logits");
  require_port(selected, 1, RKNN3_TENSOR_INT32);
  require_port(logits, vocabulary, RKNN3_TENSOR_FLOAT16);
  std::vector<std::unique_ptr<DecoderGroup>> groups;
  auto bytes = embed.allocated_bytes() + head.allocated_bytes();
  for (unsigned i = 0; i < group_count; ++i) {
    groups.push_back(std::make_unique<DecoderGroup>(decoder_device, directory(i), i, options));
    bytes += groups.back()->graph.allocated_bytes();
    if (2 * bytes + (8ULL << 20) > gib) {
      throw std::invalid_argument("Qwen fixed-head mutable budget exceeded");
    }
  }
  std::array<HalfBits, width> hidden{};
  std::vector<HalfBits> slot(capacity), mask(capacity);
  std::vector<std::array<HalfBits, 64>> cosine(capacity), sine(capacity);
  for (unsigned i = 0; i < capacity; ++i) {
    for (unsigned j = 0; j < 64; ++j) {
      const float angle = i / std::pow(10000000.0f, float(2 * (j % 32)) / 64);
      cosine[i][j] = float_to_fp16(std::cos(angle));
      sine[i][j] = float_to_fp16(std::sin(angle));
    }
  }
  unsigned position = 0;
  const auto reset = [&]() {
    for (auto &group : groups) {
      for (auto &state : group->states) {
        state.reset();
      }
    }
    position = 0;
  };
  PhaseTiming prefill, decode;
  PhaseTiming *phase = &prefill;
  const auto consume = [&](std::int32_t id) {
    if (id < 0 || unsigned(id) >= vocabulary || position >= capacity) {
      throw std::out_of_range("Invalid Qwen token or position");
    }
    phase->measure(options.profile, PhaseTiming::Embedding,
                   [&] { embed.lookup(static_cast<unsigned>(id), hidden, options.single_row); });
    std::fill(slot.begin(), slot.end(), 0);
    slot[position] = float_to_fp16(1);
    std::fill(mask.begin(), mask.end(), float_to_fp16(-65504));
    std::fill_n(mask.begin(), position + 1, 0);
    for (auto &group : groups) {
      auto &graph = group->graph;
      phase->measure(options.profile, PhaseTiming::Upload, [&] {
        upload_fp16(graph, "hidden", hidden);
        upload_fp16(graph, "cos", cosine[position]);
        upload_fp16(graph, "sin", sine[position]);
        upload_fp16(graph, "mask", mask);
        upload_fp16(graph, "slot", slot);
      });
      phase->measure(options.profile, PhaseTiming::Decoder, [&] { graph.run(); });
      phase->measure(options.profile, PhaseTiming::Handoff, [&] {
        for (auto &state : group->states) {
          state.advance();
        }
        if (!options.direct_head) {
          download_fp16(graph, "next", hidden);
        }
      });
    }
    ++position;
  };
  auto &last = groups.back()->graph;
  const auto predict = [&]() {
    phase->measure(options.profile, PhaseTiming::Head, [&] {
      if (options.direct_head) {
        head.run_with_inputs({{&last, &last.output("next"), &head.input("hidden")}});
      } else {
        upload_fp16(head, "hidden", hidden);
        head.run();
      }
      head.sync(selected, RKNN3_MEMORY_SYNC_FROM_DEVICE);
    });
    phase = &decode;
    return *static_cast<const std::int32_t *>(selected.mem->virt_addr);
  };
  inference::GenerationPolicy policy{vocabulary, capacity, 0, qwen35::small::eos};
  if (options.chat) {
    policy.turn_end = qwen35::small::turn_end;
  }
  const inference::GenerationExecutor executor{reset, consume, predict};
  const bool single = prompts.size() == 1 && options.repeats == 1;
  for (unsigned trial = 0; trial < options.repeats; ++trial) {
    for (std::size_t index = 0; index < prompts.size(); ++index) {
      const auto &prompt = prompts[index];
      prefill = {};
      decode = {};
      phase = &prefill;
      const auto result = inference::generate_tokens(policy, executor, prompt, maximum);
      const auto destination =
          single ? output : output / ("run-" + std::to_string(trial) + "-" + std::to_string(index));
      if (!single && !std::filesystem::create_directory(destination)) {
        throw std::runtime_error("Result already exists");
      }
      // Snapshot only the first pass, after the request timer has stopped.
      if (!trial) {
        head.sync(logits, RKNN3_MEMORY_SYNC_FROM_DEVICE);
        if (options.direct_head) {
          download_fp16(last, "next", hidden);
        }
        write_tensor(destination / "logits.bin", logits.mem->virt_addr, vocabulary * 2);
        write_tensor(destination / "hidden.bin", hidden.data(), width * 2);
        const auto snapshot = [&](const char *name, const char *filename,
                                  unsigned bytes_per_element) {
          auto &port = last.input(name);
          last.sync(port, RKNN3_MEMORY_SYNC_FROM_DEVICE);
          write_tensor(destination / filename, port.mem->virt_addr,
                       port.attr->n_elems * bytes_per_element);
        };
        snapshot("L22_past_recurrent", "recurrent.bin", 4);
        snapshot("L23_past_key", "keys.bin", 2);
        snapshot("L23_past_value", "values.bin", 2);
      }
      std::ofstream report(destination / "generation.json");
      report.exceptions(std::ios::badbit | std::ios::failbit);
      report << "{\"input_tokens\":" << prompt.size() << ",\"max_new_tokens\":" << maximum
             << ",\"context_capacity\":" << capacity << ',';
      inference::write_generation(report, result);
      if (options.profile) {
        report << ",\"prefill_profile\":";
        prefill.write(report);
        report << ",\"decode_profile\":";
        decode.write(report);
      }
      report << "}\n";
      report.close();
      if (options.independent_prompts) {
        write_request(std::cout, index + 1, trial + 1, prompt.size(), result);
      }
    }
  }
  for (auto &group : groups) {
    group->graph.close();
  }
  head.close();
  embed.close();
}
} // namespace specferry::rk1828
