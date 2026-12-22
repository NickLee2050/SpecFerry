#include "devices/rk1828/graph/graph.hpp"
#include "devices/rk1828/graph/graph_tensor.hpp"
#include "devices/rk1828/tensor_io.hpp"
#include "models/qwen3_5/rk1828/mixed/graphs.hpp"
#include "models/qwen3_5/rk1828/state.hpp"
#include "rknn3_api.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>

namespace specferry::rk1828::qwen35::mixed {
namespace {
using Half = std::uint16_t;
using Clock = std::chrono::steady_clock;
constexpr std::size_t row_bytes = width * sizeof(Half);
constexpr std::size_t mib = 1u << 20;

void check(bool condition, const std::string &message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

std::size_t byte_count(const rknn3_tensor &tensor) {
  return tensor.attr->n_elems * (tensor.attr->dtype == RKNN3_TENSOR_FLOAT32 ? 4u : 2u);
}

struct Audit {
  std::ostringstream trace;
  std::map<std::string, std::vector<std::byte>> capture;

  void save(const std::string &name, const void *data, std::size_t bytes) {
    const auto *begin = static_cast<const std::byte *>(data);
    capture.emplace(name, std::vector<std::byte>(begin, begin + bytes));
  }

  void inspect(Graph &graph, rknn3_tensor &port, unsigned layer, unsigned first_row,
               unsigned padding) {
    graph.sync(port, RKNN3_MEMORY_SYNC_FROM_DEVICE);
    const auto *data = port.mem->virt_addr;
    const auto *name = port.attr->name;
    if (layer == 21) {
      save(name, data, byte_count(port));
    }
    float peak = 0;
    for (unsigned i = 0; i < port.attr->n_elems; ++i) {
      const float value = port.attr->dtype == RKNN3_TENSOR_FLOAT16
                              ? fp16_to_float(static_cast<const Half *>(data)[i])
                              : static_cast<const float *>(data)[i];
      if (!std::isfinite(value)) {
        throw std::runtime_error("Nonfinite mixed Prefill layer " + std::to_string(layer) +
                                 " tensor " + name + " block start " + std::to_string(first_row) +
                                 " padding " + std::to_string(padding) + " index " +
                                 std::to_string(i));
      }
      peak = std::max(peak, std::abs(value));
    }
    trace << layer << '\t' << first_row << '\t' << padding << '\t' << name << '\t' << peak << '\n';
  }
};

struct Edge {
  const char *name;
  unsigned elements;
  rknn3_tensor_type type;
};

constexpr std::array<Edge, 6> edges{{
    {"L0_in_proj_z_product", 2048, RKNN3_TENSOR_FLOAT16},
    {"L0_beta_heads", 16, RKNN3_TENSOR_FLOAT32},
    {"L0_decay_heads", 16, RKNN3_TENSOR_FLOAT32},
    {"L0_key_norm_rounded_fp32", 2048, RKNN3_TENSOR_FLOAT32},
    {"L0_scaled_query_fp32", 2048, RKNN3_TENSOR_FLOAT32},
    {"L0_value_fp32", 2048, RKNN3_TENSOR_FLOAT32},
}};

struct DeltaLayer {
  unsigned index;
  unsigned rows;
  Graph front;
  Graph tail;
  State convolution;
  State recurrent;

  DeltaLayer(const std::string &device, const std::filesystem::path &models, unsigned layer,
             unsigned core)
      : index(layer), rows(layer_rows(layer)),
        front(device, models / ("front" + std::to_string(layer)), {2}, 7, core),
        tail(device, models / ("tail" + std::to_string(layer)), {8}, 2, core),
        convolution(front, "L0_", "convolution", convolution_elements, RKNN3_TENSOR_FLOAT16),
        recurrent(tail, "L0_", "recurrent", recurrent_elements, RKNN3_TENSOR_FLOAT32) {
    for (Graph *graph : {&front, &tail}) {
      check(graph->core_mask() == (1u << core) && graph->allocated_bytes() < 9 * mib,
            "Unexpected DeltaNet placement or binding budget");
      require_port(graph->input("hidden"), rows * width, RKNN3_TENSOR_FLOAT16);
    }
    require_port(tail.output("L0_next"), rows * width, RKNN3_TENSOR_FLOAT16);
    for (const auto &edge : edges) {
      require_port(front.output(edge.name), rows * edge.elements, edge.type);
      require_port(tail.input(edge.name), rows * edge.elements, edge.type);
    }
  }

  Graph::BorrowedInput edge_link(unsigned i) {
    const char *name = edges[i].name;
    return {&front, &front.output(name), &tail.input(name)};
  }

  void step(Half *host, Graph *previous, bool return_hidden, unsigned start, unsigned padding,
            Audit &audit) {
    // Layer 21 consumes the two host-visible M64 outputs of layer 20. Preserve
    // its actual front inputs so the variability can be replayed independently.
    if (index == 21) {
      check(!previous, "Expected a host-visible layer 21 input");
      audit.save("hidden", host, rows * row_bytes);
      convolution.read();
      audit.save("history", convolution.past.mem->virt_addr, byte_count(convolution.past));
    }
    Graph *residual = &front;
    auto *hidden = &front.input("hidden");
    if (previous) {
      residual = previous;
      hidden = &previous->output("L0_next");
      front.run_with_inputs({{residual, hidden, &front.input("hidden")}});
    } else {
      upload_fp16(front, "hidden", host, rows * width);
      front.run();
    }
    convolution.advance();
    tail.run_with_inputs({{residual, hidden, &tail.input("hidden")},
                          edge_link(0),
                          edge_link(1),
                          edge_link(2),
                          edge_link(3),
                          edge_link(4),
                          edge_link(5)});
    recurrent.advance();
    if (return_hidden) {
      download_fp16(tail, "L0_next", host, rows * width);
    }
    for (const auto &edge : edges) {
      audit.inspect(front, front.output(edge.name), index, start, padding);
    }
    audit.inspect(front, convolution.past, index, start, padding);
    audit.inspect(tail, recurrent.past, index, start, padding);
    audit.inspect(tail, tail.output("L0_next"), index, start, padding);
  }
};

// A causal graph advances a single attention layer during Prefill. The packed
// decoder consumes the same positional inputs and advances all 24 layers at M1.
struct Stage {
  Graph graph;
  std::vector<State> states;
  AttentionInputs positions;

  Stage(const std::string &device, const std::filesystem::path &models, unsigned group)
      : graph(device, models / (group == groups ? "decoder" : "causal" + std::to_string(group)),
              {group == groups ? 53u : 7u}, group == groups ? 49 : 3, group == groups ? 0 : 7),
        positions(group == groups ? 1 : capacity) {
    const bool packed = group == groups;
    check(graph.core_mask() == (packed ? 1u : 128u), "Unexpected attention placement");
    require_port(graph.output("next"), positions.rows * width, RKNN3_TENSOR_FLOAT16);
    for (unsigned layer = 0; layer < groups * layers_per_group; ++layer) {
      if (!packed && layer != (group + 1) * layers_per_group - 1) {
        continue;
      }
      const auto prefix = "L" + std::to_string(layer) + "_";
      if (layer % layers_per_group == layers_per_group - 1) {
        states.emplace_back(graph, prefix, "key", kv_elements, RKNN3_TENSOR_FLOAT16);
        states.emplace_back(graph, prefix, "value", kv_elements, RKNN3_TENSOR_FLOAT16);
      } else {
        states.emplace_back(graph, prefix, "convolution", convolution_elements,
                            RKNN3_TENSOR_FLOAT16);
        states.emplace_back(graph, prefix, "recurrent", recurrent_elements, RKNN3_TENSOR_FLOAT32);
      }
    }
  }

  void step(Half *rows, unsigned position, unsigned padding, bool keep_hidden) {
    positions.prepare(position, padding);
    upload_fp16(graph, "hidden", rows, positions.rows * width);
    upload_fp16(graph, "cos", positions.cosine.data(), positions.cosine.size());
    upload_fp16(graph, "sin", positions.sine.data(), positions.sine.size());
    upload_fp16(graph, "mask", positions.mask.data(), positions.mask.size());
    upload_fp16(graph, "slot", positions.slots.data(), positions.slots.size());
    graph.run();
    for (auto &state : states) {
      state.advance();
    }
    if (!keep_hidden) {
      download_fp16(graph, "next", rows, positions.rows * width);
    }
  }
};

struct Group {
  unsigned index;
  Stage attention;
  std::array<std::unique_ptr<DeltaLayer>, layers_per_group - 1> layers;

  Group(const std::string &device, const std::filesystem::path &models, unsigned group)
      : index(group), attention(device, models, group) {
    for (unsigned i = 0; i < layers.size(); ++i) {
      layers[i] =
          std::make_unique<DeltaLayer>(device, models, group * layers_per_group + i, group + 1);
    }
  }

  void step(Half *hidden, unsigned padding, Audit &audit) {
    Graph *previous = nullptr;
    for (auto &layer : layers) {
      if (layer->rows < capacity) {
        check(!previous, "Unexpected chunk boundary after a borrowed hidden state");
        // Skip fully padded chunks only. Zero padding inside the first live
        // chunk must traverse the same convolution and recurrence as before.
        for (unsigned start = padding / layer->rows * layer->rows; start < capacity;
             start += layer->rows) {
          layer->step(hidden + start * width, nullptr, true, start, padding, audit);
        }
      } else {
        layer->step(hidden, previous, layer == layers.back(), 0, padding, audit);
        previous = &layer->tail;
      }
    }
    attention.step(hidden, 0, padding, false);
    const auto last = (index + 1) * layers_per_group - 1;
    audit.inspect(attention.graph, attention.graph.output("next"), last, 0, padding);
    for (auto &state : attention.states) {
      audit.inspect(attention.graph, state.past, last, 0, padding);
    }
    std::fill_n(hidden, padding * width, 0);
  }

  std::size_t allocated_bytes() const {
    std::size_t allocated = attention.graph.allocated_bytes();
    for (auto &layer : layers) {
      allocated += layer->front.allocated_bytes() + layer->tail.allocated_bytes();
    }
    return allocated;
  }

  void close() {
    for (auto &layer : layers) {
      layer->tail.close();
      layer->front.close();
    }
    attention.graph.close();
  }
};
} // namespace

struct Graphs::Impl {
  enum class Phase { Loaded, Ready, Prefilled, Predicted, Transferred, Decoding, Closed };

  std::ifstream table;
  Graph embed;
  Graph head;
  Stage decoder;
  std::array<std::unique_ptr<Group>, groups> blocks;
  std::unique_ptr<Graph> lookup;
  std::array<State *, state_count> sources{};
  std::vector<Half> hidden = std::vector<Half>(capacity * width);
  std::vector<Half> batch_selector = std::vector<Half>(capacity * 1024);
  std::size_t allocated;
  Audit audit;
  Phase phase = Phase::Loaded;
  unsigned prompt_size = 0;
  unsigned position = 0;
  bool selector_ready = false;

  Impl(const std::string &device, const std::filesystem::path &root)
      : table(root / "embedding.bin", std::ios::binary),
        embed(device, root / "n1/embed", {2}, 1, 6), head(device, root / "n1/head", {1}, 2, 0),
        decoder(device, root / "n1", groups),
        allocated(embed.allocated_bytes() + head.allocated_bytes() +
                  decoder.graph.allocated_bytes()) {
    table.exceptions(std::ios::badbit | std::ios::failbit);
    check(embed.core_mask() == 64 && head.core_mask() == 255 &&
              decoder.graph.allocated_bytes() == 42668800,
          "Unexpected mixed Decode placement or memory contract");
    require_port(embed.input("weight"), 128 * width, RKNN3_TENSOR_FLOAT16);
    require_port(embed.input("selector"), 128, RKNN3_TENSOR_FLOAT16);
    require_port(embed.output("hidden"), width, RKNN3_TENSOR_FLOAT16);
    require_port(head.input("hidden"), width, RKNN3_TENSOR_FLOAT16);
    require_port(head.output("id"), 1, RKNN3_TENSOR_INT32);
    require_port(head.output("logits"), vocabulary, RKNN3_TENSOR_FLOAT16);
    for (unsigned i = 0; i < groups; ++i) {
      blocks[i] = std::make_unique<Group>(device, root / "n1", i);
      allocated += blocks[i]->allocated_bytes();
      check(allocated < 360 * mib, "Mixed Prefill bindings exceeded their budget");
    }
    // Keep the placement and allocation order of the audited package.
    lookup = std::make_unique<Graph>(device, root / "n1/lookup", std::initializer_list<unsigned>{2},
                                     1, 3);
    allocated += lookup->allocated_bytes();
    check(lookup->core_mask() == 8 && lookup->allocated_bytes() < 3 * mib && allocated < 360 * mib,
          "Unexpected batch embedding placement or memory contract");
    require_port(lookup->input("weight"), 1024 * width, RKNN3_TENSOR_FLOAT16);
    require_port(lookup->input("selector"), batch_selector.size(), RKNN3_TENSOR_FLOAT16);
    require_port(lookup->output("hidden"), hidden.size(), RKNN3_TENSOR_FLOAT16);
    bind_handoff();
  }

  void bind_handoff() {
    check(decoder.states.size() == sources.size(), "Expected 48 packed state ports");
    unsigned next = 0;
    const auto add = [&](State &state, const std::string &name) {
      auto &destination = decoder.states.at(next).past;
      const auto &source = state.past;
      // The wide recurrent port may flatten [16,128,128] to [2048,128].
      // Both are validated dense FP32 tensors. Flat copies preserve head order.
      check(name == destination.attr->name && source.attr->dtype == destination.attr->dtype &&
                source.attr->n_elems == destination.attr->n_elems,
            "Incompatible state transfer for " + name);
      sources.at(next++) = &state;
    };
    for (auto &block : blocks) {
      for (auto &layer : block->layers) {
        const auto prefix = "L" + std::to_string(layer->index) + "_past_";
        add(layer->convolution, prefix + "convolution");
        add(layer->recurrent, prefix + "recurrent");
      }
      for (auto &state : block->attention.states) {
        add(state, state.past.attr->name);
      }
    }
    check(next == sources.size(), "Incomplete Prefill handoff plan");
  }

  void load_rows(unsigned token, unsigned count, char *data) {
    if (!count || count > vocabulary || token > vocabulary - count) {
      throw std::invalid_argument("Invalid Qwen3.5 embedding range");
    }
    table.seekg(std::streamoff(token) * row_bytes);
    table.read(data, count * row_bytes);
  }

  void batch_lookup(const std::vector<std::int32_t> &prompt, unsigned padding) {
    auto &weights = lookup->input("weight");
    std::memset(weights.mem->virt_addr, 0, weights.mem->size);
    for (unsigned i = 0; i < prompt.size(); ++i) {
      const auto id = static_cast<unsigned>(prompt[i]);
      batch_selector[selector_index(padding, i, id)] = float_to_fp16(1);
      load_rows(id - id % 8, 8, static_cast<char *>(weights.mem->virt_addr) + 8 * i * row_bytes);
    }
    lookup->sync(weights, RKNN3_MEMORY_SYNC_TO_DEVICE);
    upload_fp16(*lookup, "selector", batch_selector.data(), batch_selector.size());
    lookup->run();
    download_fp16(*lookup, "hidden", hidden.data(), hidden.size());
  }

  void token_lookup(unsigned id, bool single_row) {
    std::array<Half, 128> selector{};
    auto &tile = embed.input("weight");
    auto *data = static_cast<char *>(tile.mem->virt_addr);
    if (single_row) {
      if (!selector_ready) {
        selector[0] = float_to_fp16(1);
        upload_fp16(embed, "selector", selector.data(), selector.size());
        selector_ready = true;
      }
      load_rows(id, 1, data);
      embed.sync_range(tile, RKNN3_MEMORY_SYNC_TO_DEVICE, 0, row_bytes);
    } else {
      selector[id % 128] = float_to_fp16(1);
      load_rows(id - id % 128, 128, data);
      embed.sync(tile, RKNN3_MEMORY_SYNC_TO_DEVICE);
      upload_fp16(embed, "selector", selector.data(), selector.size());
      selector_ready = false;
    }
    embed.run();
    download_fp16(embed, "hidden", hidden.data(), width);
  }

  std::int32_t predict(const Half *row) {
    if (row) {
      upload_fp16(head, "hidden", row, width);
      head.run();
    } else {
      auto &producer = decoder.graph;
      head.run_with_inputs({{&producer, &producer.output("next"), &head.input("hidden")}});
    }
    auto &selected = head.output("id");
    head.sync(selected, RKNN3_MEMORY_SYNC_FROM_DEVICE);
    std::int32_t token;
    std::memcpy(&token, selected.mem->virt_addr, sizeof(token));
    check(token >= 0 && static_cast<unsigned>(token) < vocabulary, "Invalid mixed head prediction");
    return token;
  }
};

Graphs::Graphs(const std::string &device, const std::filesystem::path &root)
    : impl_(std::make_unique<Impl>(device, root)) {}

Graphs::~Graphs() = default;

std::size_t Graphs::allocated_bytes() const { return impl_->allocated; }

void Graphs::reset() {
  check(impl_->phase == Impl::Phase::Loaded, "Mixed diagnostics allow only one Prefill");
  // A single-row run may be the first continuation. Unselected rows must
  // contain finite values because the embedding lookup multiplies them by 0.
  auto &tile = impl_->embed.input("weight");
  std::memset(tile.mem->virt_addr, 0, tile.mem->size);
  impl_->embed.sync(tile, RKNN3_MEMORY_SYNC_TO_DEVICE);
  for (auto *source : impl_->sources) {
    source->reset();
  }
  impl_->phase = Impl::Phase::Ready;
}

void Graphs::prefill(const std::vector<std::int32_t> &prompt) {
  check(impl_->phase == Impl::Phase::Ready && !prompt.empty() && prompt.size() <= capacity,
        "Expected a single C128 mixed Prefill");
  const unsigned padding = capacity - prompt.size();
  impl_->batch_lookup(prompt, padding);
  for (auto &block : impl_->blocks) {
    block->step(impl_->hidden.data(), padding, impl_->audit);
  }
  impl_->prompt_size = prompt.size();
  impl_->phase = Impl::Phase::Prefilled;
}

std::int32_t Graphs::first_prediction() {
  check(impl_->phase == Impl::Phase::Prefilled, "Missing mixed Prefill output");
  const auto token = impl_->predict(impl_->hidden.data() + (capacity - 1) * width);
  impl_->phase = Impl::Phase::Predicted;
  return token;
}

void Graphs::transfer(TransferOrder order) {
  check(impl_->phase == Impl::Phase::Predicted || impl_->phase == Impl::Phase::Decoding,
        "Missing resolved mixed Prefill");
  auto &decoder = impl_->decoder;
  impl_->selector_ready = false;
  ordered_transfer(
      order, state_count, states_per_group, [&](std::size_t i) { impl_->sources[i]->read(); },
      [&](std::size_t i) {
        auto &from = impl_->sources[i]->past;
        auto &to = decoder.states[i].past;
        std::memcpy(to.mem->virt_addr, from.mem->virt_addr, byte_count(from));
        decoder.graph.sync(to, RKNN3_MEMORY_SYNC_TO_DEVICE);
      });
  impl_->position = impl_->prompt_size;
  impl_->phase = Impl::Phase::Transferred;
}

void Graphs::inspect_transfer() {
  check(impl_->phase == Impl::Phase::Transferred, "Missing mixed state handoff");
  for (unsigned i = 0; i < state_count; ++i) {
    auto &source = *impl_->sources[i];
    auto &target = impl_->decoder.states[i];
    source.read();
    target.read();
    check(!std::memcmp(source.past.mem->virt_addr, target.past.mem->virt_addr,
                       byte_count(source.past)),
          "State copy changed " + std::string(target.past.attr->name));
  }
  impl_->phase = Impl::Phase::Decoding;
}

void Graphs::compare_state(Snapshot &reference, bool capture) {
  check(impl_->phase == Impl::Phase::Decoding, "Missing verified Decode state");
  for (unsigned i = 0; i < state_count; ++i) {
    auto &state = impl_->decoder.states[i];
    state.read();
    const auto size = byte_count(state.past);
    const auto *data = static_cast<const std::byte *>(state.past.mem->virt_addr);
    if (capture) {
      reference[i].assign(data, data + size);
    } else {
      check(reference[i].size() == size && !std::memcmp(data, reference[i].data(), size),
            "Replay state changed at " + std::string(state.past.attr->name));
    }
  }
}

std::int32_t Graphs::decode(std::uint32_t token, unsigned position, const DecodeMode &mode,
                            double &lookup_seconds) {
  check(impl_->phase == Impl::Phase::Decoding && position == impl_->position &&
            position < capacity && token < vocabulary,
        "Invalid mixed Decode step");
  const auto start = Clock::now();
  impl_->token_lookup(token, mode.single_row);
  lookup_seconds += std::chrono::duration<double>(Clock::now() - start).count();
  auto *row = impl_->hidden.data();
  impl_->decoder.step(row, position, 0, mode.direct_head);
  ++impl_->position;
  return impl_->predict(mode.direct_head ? nullptr : row);
}

void Graphs::write_audit(const std::filesystem::path &directory) const {
  std::ofstream stream(directory / "prefill.tsv");
  stream.exceptions(std::ios::failbit | std::ios::badbit);
  stream << "layer\tblock_start\tpadding\ttensor\tpeak\n" << impl_->audit.trace.str();
  stream.close();
  for (const auto &[name, data] : impl_->audit.capture) {
    write_tensor(directory / ("layer21-" + name + ".bin"), data.data(), data.size());
  }
}

void Graphs::close() {
  impl_->phase = Impl::Phase::Closed;
  for (auto &block : impl_->blocks) {
    block->close();
  }
  impl_->decoder.graph.close();
  impl_->head.close();
  impl_->lookup->close();
  impl_->embed.close();
}
} // namespace specferry::rk1828::qwen35::mixed
