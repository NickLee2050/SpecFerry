#pragma once

#include "devices/rk1828/session/session.hpp"

#include <filesystem>
#include <stdexcept>
#include <string>

namespace specferry::rk1828::qwen35 {
inline SessionPackage segment(const std::filesystem::path &root, const std::string &device,
                              unsigned index) {
  if (index > 1) {
    throw std::invalid_argument("Expected the front or tail Qwen3.5-9B segment");
  }
  constexpr unsigned vocabulary = 248320;
  constexpr unsigned hidden_width = 4096;
  constexpr unsigned capacity = 57344;
  constexpr unsigned linefeed = 198;
  constexpr unsigned turn_end = 248046;
  constexpr unsigned eos = 248044;
  constexpr unsigned parts = 5;
  const auto stem = "Qwen3.5-9B-llm_seg" + std::to_string(index);
  SessionPackage result{device,
                        root / (stem + ".rknn"),
                        {},
                        root / "Qwen3.5-9B-llm.embed.bin",
                        vocabulary,
                        hidden_width,
                        capacity,
                        linefeed,
                        {turn_end, eos},
                        0xff};
  result.expected_weight_bytes = index == 0 ? 2419500544ULL : 2511980032ULL;
  for (unsigned i = 0; i < parts; ++i) {
    result.weight_parts.push_back(root / (stem + "-" + std::to_string(i)));
  }
  return result;
}
} // namespace specferry::rk1828::qwen35
