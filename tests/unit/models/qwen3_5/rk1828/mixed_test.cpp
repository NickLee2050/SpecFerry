#include "devices/rk1828/ordered_transfer.hpp"
#include "models/qwen3_5/rk1828/mixed/plan.hpp"

#include <algorithm>
#include <array>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
using namespace specferry::rk1828::qwen35::mixed;
using specferry::rk1828::ordered_transfer;
using specferry::rk1828::TransferOrder;

void require(bool valid, const std::string &message) {
  if (!valid) {
    throw std::runtime_error(message);
  }
}

template <class Function> void reject(Function operation) {
  try {
    operation();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("invalid argument accepted");
}

void check_limits() {
  Request request;
  reject([&] { effective_limit(request); });
  request.prompt.assign(96, 12);
  require(effective_limit(request) == 16, "legacy request");
  require(stop_reason(request, 248046, 16) == "eos", "chat stop must win a tie");
  require(stop_reason(request, 248044, 1) == "eos", "end-of-text stop");
  require(stop_reason(request, 7, 16) == "max_new_tokens", "length stop");
  request.maximum = 512;
  require(effective_limit(request) == 33, "final prediction consumes no slot");
  require(stop_reason(request, 7, 33) == "capacity", "capacity stop");
  request.prompt.resize(128);
  require(effective_limit(request) == 1, "full prompt still returns one token");
  request.context = 512;
  reject([&] { effective_limit(request); });
  request.context = 128;
  request.maximum = 0;
  reject([&] { effective_limit(request); });
  request.maximum = 1;
  request.prompt[3] = -1;
  reject([&] { effective_limit(request); });
  request.prompt[3] = 1;
  request.stop_ids = {vocabulary};
  reject([&] { effective_limit(request); });
}

void check_mixed_widths() {
  unsigned narrow = 0, half = 0, full = 0;
  for (unsigned i = 0; i < 24; ++i) {
    if (i % 4 == 3) {
      reject([i] { layer_rows(i); });
      continue;
    }
    const auto rows = layer_rows(i);
    narrow += rows == 16;
    half += rows == 64;
    full += rows == 128;
  }
  require(narrow == 1 && half == 5 && full == 12 && layer_rows(8) == 16, "mixed layout");
  require(selector_index(32, 0, 11) == 32 * 1024 + 3, "first real embedding");
  require(selector_index(0, 127, vocabulary - 1) == 128 * 1024 - 1, "final embedding");
  reject([] { selector_index(32, 96, 0); });
}

void check_attention() {
  AttentionInputs wide(128), step(1);
  reject([] { AttentionInputs invalid(64); });
  reject([&] { wide.prepare(1, 0); });
  reject([&] { wide.prepare(0, 128); });
  reject([&] { step.prepare(128, 0); });
  for (const auto padding : {0u, 32u, 63u, 127u}) {
    wide.prepare(0, padding);
    require(std::count(wide.slots.begin(), wide.slots.end(), 0x3c00) == 128 - padding,
            "only real positions should be committed to KV");
    for (unsigned pos = 0; pos < 128 - padding; ++pos) {
      step.prepare(pos, 0);
      const auto row = padding + pos;
      require(step.slots[pos] == 0x3c00 && wide.slots[pos * 128 + row] == 0x3c00,
              "invalid position selector");
      require(std::equal(step.cosine.begin(), step.cosine.end(), wide.cosine.begin() + 64 * row) &&
                  std::equal(step.sine.begin(), step.sine.end(), wide.sine.begin() + 64 * row),
              "batched rotary position differs from M1");
      require(step.mask[pos] == 0 && (pos == 127 || step.mask[pos + 1] == 0xfbff),
              "causal boundary");
      for (unsigned head = 0; head < 4; ++head) {
        require(std::equal(step.mask.begin(), step.mask.end(),
                           wide.mask.begin() + (row * 4 + head) * 128),
                "attention mask changed across heads");
      }
    }
  }
}

void check_transfer() {
  for (const auto order : {TransferOrder::Serial, TransferOrder::Group, TransferOrder::Tensor}) {
    std::array<unsigned, state_count> data{};
    unsigned expected = 0;
    const auto read = [&](unsigned index) { data[index] = index + 1; };
    const auto write = [&](unsigned index) {
      require(index == expected++ && data[index] == index + 1, "unsynchronized state copy");
    };
    ordered_transfer(order, state_count, states_per_group, read, write);
    require(expected == state_count, "incomplete handoff");
    reject([&] { ordered_transfer(order, state_count - 1, states_per_group, read, write); });
    for (bool fail_read : {true, false}) {
      const auto fail = [fail_read](unsigned index, bool reading) {
        if (index == 10 && fail_read == reading) {
          throw std::invalid_argument("transfer failure");
        }
      };
      reject([&] {
        ordered_transfer(
            order, state_count, states_per_group, [&](unsigned i) { fail(i, true); },
            [&](unsigned i) { fail(i, false); });
      });
    }
  }
}
} // namespace

int main() try {
  check_limits();
  check_mixed_widths();
  check_attention();
  check_transfer();
  return 0;
} catch (const std::exception &error) {

  std::cerr << error.what() << '\n';
  return 1;
}
