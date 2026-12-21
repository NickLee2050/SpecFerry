#include "devices/rk1828/tensor_error.hpp"
#include "devices/rk1828/tensor_io.hpp"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;
using specferry::rk1828::read_tensor;
using specferry::rk1828::TensorError;
using Half = std::uint16_t;
constexpr unsigned heads = 2, width = 256, lanes = 16;

std::string digits(unsigned value, unsigned places) {
  auto text = std::to_string(value);
  return std::string(places - text.size(), '0') + text;
}

unsigned number(const char *text, unsigned upper) {
  std::size_t end = 0;
  const auto parsed = std::stoul(text, &end);
  if (text[end] || !parsed || parsed > upper) {
    throw std::invalid_argument("Invalid snapshot geometry");
  }
  return static_cast<unsigned>(parsed);
}

struct Snapshot {
  fs::path directory;
  unsigned capacity;

  std::vector<Half> mask(const std::string &key, unsigned occupied) const {
    auto data = read_tensor<Half>(directory / key, capacity * lanes);
    for (unsigned i = 0; i < data.size(); ++i) {
      const bool hidden = i % lanes == 0 && i / lanes >= occupied && i / lanes < capacity - 1;
      if (data[i] != (hidden ? 0xf0e2 : 0)) {
        throw std::runtime_error("Invalid next-step mask at " + key);
      }
    }
    return data;
  }

  std::vector<Half> kv(const std::string &key, unsigned occupied, bool present) const {
    if (!present) {
      // The blocked input has one fewer row and a fixed lane count.
      auto data = read_tensor<Half>(directory / key, (capacity - 1) * width * lanes);
      data.resize(occupied * width * lanes);
      return data;
    }
    // A dense output stores the current position in the final row of each head.
    const auto data = read_tensor<Half>(directory / key, heads * capacity * width);
    std::vector<Half> rows;
    for (unsigned head = 0; head < heads; ++head) {
      const auto first = data.begin() + head * capacity * width;
      rows.insert(rows.end(), first, first + (occupied - 1) * width);
      rows.insert(rows.end(), first + (capacity - 1) * width, first + capacity * width);
    }
    return rows;
  }
};

struct Comparison {
  Snapshot reference, actual;
  std::map<std::string, TensorError> results;

  template <class T> void same(const std::string &prefix, const std::string &kind, unsigned count) {
    const auto key = prefix + kind;
    const auto left = read_tensor<T>(reference.directory / key, count);
    const auto right = read_tensor<T>(actual.directory / key, count);
    results[kind].compare(left.data(), right.data(), count);
  }

  void attention(const std::string &prefix, unsigned occupied) {
    if (occupied < std::min(reference.capacity, actual.capacity)) {
      const auto key = prefix + "mask.f16";
      const auto left = reference.mask(key, occupied);
      const auto right = actual.mask(key, occupied);
      results["mask.f16"].compare(left.data(), right.data(), occupied * lanes);
    }
    for (std::string kind : {"past-k.f16", "past-v.f16", "present-k.f16", "present-v.f16"}) {
      const bool present = kind.compare(0, 8, "present-") == 0;
      if (!present && occupied == std::min(reference.capacity, actual.capacity)) {
        continue;
      }
      const auto left = reference.kv(prefix + kind, occupied, present);
      const auto right = actual.kv(prefix + kind, occupied, present);
      results[kind].compare(left.data(), right.data(), left.size());
    }
  }

  void compare(unsigned prompt, unsigned outputs) {
    for (unsigned pos = 0; pos < prompt + outputs - 1; ++pos) {
      const auto row = "pos-" + digits(pos, 3) + "-";
      // Paired placement records every worker's output, starting with layer 1.
      for (unsigned layer = 1; layer < 40; layer += 2) {
        same<Half>(row + "layer-" + digits(layer, 2) + "-", "hidden.f16", 8192);
      }
      if (pos + 1 < prompt) {
        continue;
      }
      same<Half>(row, "logits.f16", 248320);
      same<Half>(row, "ple.f16", 73728);
      for (unsigned layer = 0; layer < 40; ++layer) {
        const auto prefix = row + "layer-" + digits(layer, 2) + "-";
        if (layer % 4 == 3) {
          attention(prefix, pos + 1);
        } else {
          same<float>(prefix, "convolution.f32", 32768);
          same<float>(prefix, "recurrent.f32", 524288);
        }
      }
    }
  }
};
} // namespace

int main(int argc, char **argv) try {
  if (argc != 7) {
    std::cerr
        << "Usage: specferry_rk1828_qwen4_state REF_DIR REF_CAP TEST_DIR TEST_CAP INPUTS OUTPUTS\n";
    return 2;
  }
  Comparison comparison{{argv[1], number(argv[2], 512)}, {argv[3], number(argv[4], 512)}, {}};
  const auto limit = std::min(comparison.reference.capacity, comparison.actual.capacity);
  const auto inputs = number(argv[5], limit);
  comparison.compare(inputs, number(argv[6], limit - inputs + 1));
  std::cout << "tensor\telements\tchanged\tpeak\trelative_l2\n";
  bool exact = true;
  for (const auto &[kind, error] : comparison.results) {
    std::cout << kind << '\t' << error.elements << '\t' << error.changed << '\t' << error.peak
              << '\t' << error.relative_l2() << '\n';
    exact &= !error.changed;
  }
  return exact ? 0 : 1;
} catch (const std::exception &error) {

  std::cerr << error.what() << '\n';
  return 2;
}
