#include "devices/rk1828/generation.hpp"
#include "devices/rk1828/tensor_io.hpp"
#include "models/qwen3_5/rk1828/mixed/plan.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace specferry::rk1828::qwen35::mixed {
unsigned effective_limit(const Request &request) {
  if (request.context != capacity) {
    throw std::invalid_argument("The mixed W6A16 graph package requires C128");
  }
  if (request.prompt.empty() || request.prompt.size() > capacity ||
      std::any_of(request.prompt.begin(), request.prompt.end(), [](std::int32_t id) {
        return id < 0 || static_cast<unsigned>(id) >= vocabulary;
      })) {
    throw std::invalid_argument("Invalid mixed Prefill prompt");
  }
  if (request.stop_ids.empty() || std::any_of(request.stop_ids.begin(), request.stop_ids.end(),
                                              [](auto id) { return id >= vocabulary; })) {
    throw std::invalid_argument("Expected in-vocabulary stop IDs");
  }
  // The last prediction has not been consumed into the KV cache.
  const auto available = static_cast<unsigned>(output_slots(request.prompt.size(), capacity));
  const auto limit = std::min(request.maximum, available);
  validate_generation(request.prompt.size(), limit, capacity);
  return limit;
}

std::string_view stop_reason(const Request &request, std::uint32_t last, unsigned count) {
  if (is_stop_token(last, request.stop_ids)) {
    return "eos";
  }
  if (count == request.maximum) {
    return "max_new_tokens";
  }
  if (request.prompt.size() + count - 1 == capacity) {
    return "capacity";
  }
  throw std::logic_error("Unfinished mixed generation");
}

unsigned layer_rows(unsigned layer) {
  if (layer >= groups * layers_per_group || layer % layers_per_group == layers_per_group - 1) {
    throw std::invalid_argument("Expected a Qwen3.5 DeltaNet layer");
  }
  // Layer 8 retains the serial M16 solver. Other first layers use two M64
  // passes. Each remaining M128 tail contains two balanced M64 solves.
  if (layer == 8) {
    return 16;
  }
  return layer % layers_per_group == 0 ? 64 : capacity;
}

std::size_t selector_index(unsigned padding, unsigned row, unsigned token) {
  if (padding >= capacity || row >= capacity - padding || token >= vocabulary) {
    throw std::invalid_argument("Invalid batched embedding row");
  }
  constexpr unsigned tile = 8;
  return (padding + row) * capacity * tile + row * tile + token % tile;
}

AttentionInputs::AttentionInputs(unsigned count) : rows(count) {
  if (count != 1 && count != capacity) {
    throw std::invalid_argument("Expected either packed M1 or causal M128 attention");
  }
  cosine.resize(rows * rotary_width);
  sine.resize(rows * rotary_width);
  mask.resize((rows == 1 ? 1 : 4 * rows) * capacity);
  slots.resize(capacity * rows);
}

void AttentionInputs::prepare(unsigned position, unsigned padding) {
  if (position > capacity - rows || padding >= rows) {
    throw std::invalid_argument("Invalid attention position or padding");
  }
  std::fill(slots.begin(), slots.end(), 0);
  const auto heads = rows == 1 ? 1u : 4u;
  for (unsigned i = 0; i < rows; ++i) {
    const auto absolute = position + (i < padding ? 0 : i - padding);
    for (unsigned j = 0; j < rotary_width; ++j) {
      const float angle = absolute / std::pow(10000000.0f, float(2 * (j % 32)) / rotary_width);
      cosine[rotary_width * i + j] = float_to_fp16(std::cos(angle));
      sine[rotary_width * i + j] = float_to_fp16(std::sin(angle));
    }
    // Padding never occupies KV slots. Attention outputs for these rows are
    // explicitly zeroed before the next recurrent group.
    if (i >= padding) {
      slots[absolute * rows + i] = float_to_fp16(1);
    }
    for (unsigned h = 0; h < heads; ++h) {
      auto begin = mask.begin() + (i * heads + h) * capacity;
      std::fill_n(begin, absolute + 1, 0);
      std::fill(begin + absolute + 1, begin + capacity, float_to_fp16(-65504));
    }
  }
}
} // namespace specferry::rk1828::qwen35::mixed
