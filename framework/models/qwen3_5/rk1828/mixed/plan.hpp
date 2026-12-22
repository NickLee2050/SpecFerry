#pragma once

#include "devices/rk1828/ordered_transfer.hpp"
#include "models/qwen3_5/rk1828/qwen35_08b.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace specferry::rk1828::qwen35::mixed {
using small::vocabulary;
using small::width;

// This particular package has six groups of three recurrent layers followed by
// one attention layer. It has no graph for a second, nonzero-position M128 block.
constexpr unsigned groups = 6;
constexpr unsigned layers_per_group = 4;
constexpr unsigned states_per_group = 2 * layers_per_group;
constexpr unsigned state_count = states_per_group * groups;
constexpr unsigned capacity = 128;
constexpr unsigned rotary_width = 64;
constexpr unsigned kv_elements = 2 * capacity * 256;
constexpr unsigned convolution_elements = 6144 * 4;
constexpr unsigned recurrent_elements = 16 * 128 * 128;

struct Request {
  std::vector<std::int32_t> prompt;
  std::vector<std::uint32_t> stop_ids{small::turn_end, small::eos};
  unsigned maximum = 16;
  unsigned context = capacity;
};

struct DecodeMode {
  std::string_view name;
  bool single_row;
  bool direct_head;
  TransferOrder transfer;
};

// Keep the six measured ablations in their original order.
constexpr std::array<DecodeMode, 6> modes{{
    {"serial", false, false, TransferOrder::Serial},
    {"row", true, false, TransferOrder::Serial},
    {"head", false, true, TransferOrder::Serial},
    {"both", true, true, TransferOrder::Serial},
    {"group", true, true, TransferOrder::Group},
    {"tensor", true, true, TransferOrder::Tensor},
}};

unsigned effective_limit(const Request &request);
std::string_view stop_reason(const Request &request, std::uint32_t last, unsigned count);
unsigned layer_rows(unsigned layer);

// The wide embedding gathers one contiguous tile of eight weights per valid
// token and uses a flattened one-hot selector to left-pad the hidden matrix.
std::size_t selector_index(unsigned padding, unsigned row, unsigned token);

struct AttentionInputs {
  explicit AttentionInputs(unsigned rows);
  void prepare(unsigned position, unsigned padding);
  const unsigned rows;
  std::vector<std::uint16_t> cosine, sine, mask, slots;
};
} // namespace specferry::rk1828::qwen35::mixed
