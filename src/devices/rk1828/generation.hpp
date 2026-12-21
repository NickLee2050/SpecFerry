#pragma once

#include "inference/generation.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace specferry::rk1828 {

inline bool is_stop_token(std::uint32_t id, const std::vector<std::uint32_t> &stop_ids) {
  return std::find(stop_ids.begin(), stop_ids.end(), id) != stop_ids.end();
}

// The final prediction is returned to the caller without consuming a KV slot.
inline std::size_t output_slots(std::size_t prompt, std::size_t capacity) {
  if (!prompt || prompt > capacity) {
    throw std::invalid_argument("Invalid prompt length for this context");
  }
  return capacity - prompt + 1;
}

inline void validate_generation(std::size_t prompt, std::size_t maximum, std::size_t capacity) {
  if (!maximum || maximum > output_slots(prompt, capacity)) {
    throw std::invalid_argument("Requested output cannot fit this context");
  }
}

// The Rust and C++ adapters share a line-oriented record for offline comparisons.
// Only call after generation has returned. Keep the raw JSON for phase diagnostics.
inline void write_request(std::ostream &out, std::size_t request, std::size_t repeat,
                          std::size_t input_tokens, const inference::Generation &generation) {
  const auto count = generation.tokens.size();
  const auto first = generation.first_token_seconds;
  const auto wall = generation.total_seconds;
  if (!count || !request || !repeat || !input_tokens || !(first > 0) || !(wall >= first) ||
      (count > 1 && wall == first)) {
    throw std::invalid_argument("Invalid completed generation");
  }
  std::ostringstream record;
  record << std::fixed << std::setprecision(9) << "request=" << request
         << " input_tokens=" << input_tokens << "\nrepeat=" << repeat << " output_tokens=" << count
         << " ttft_s=" << first << " wall_s=" << wall << " output_tok_s=" << count / wall << '\n';
  if (count > 1) {
    record << "post_first_tok_s=" << (count - 1) / (wall - first) << '\n';
  }
  record << "reset_s=" << generation.state_preparation_seconds << "\nids";
  for (const auto id : generation.tokens) {
    record << ' ' << id;
  }
  record << "\nstop_reason=" << generation.stop_reason << '\n';
  out << record.str();
}

} // namespace specferry::rk1828
