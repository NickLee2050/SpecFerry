#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <ostream>

namespace specferry::rk1828 {

// Exclusive, synchronous regions. A graph region includes SDK wait time.
// Keep file IO and aggregation outside measurement and skip clock reads when off.
struct PhaseTiming {
  enum Region : std::size_t { Embedding, Upload, Decoder, Handoff, Head, Count };

  using Clock = std::chrono::steady_clock;
  std::array<Clock::duration, Count> elapsed{};
  std::array<unsigned, Count> calls{};

  template <class Function> void measure(bool enabled, Region region, Function operation) {
    if (!enabled) {
      operation();
      return;
    }
    const auto start = Clock::now();
    operation();
    elapsed[region] += Clock::now() - start;
    ++calls[region];
  }

  void write(std::ostream &out) const {
    static constexpr std::array names{"embedding", "upload", "decoder", "handoff", "head"};
    out << '{';
    for (std::size_t i = 0; i < Count; ++i) {
      out << (i ? "," : "") << '"' << names[i] << "\":{\"calls\":" << calls[i]
          << ",\"seconds\":" << std::chrono::duration<double>(elapsed[i]).count() << '}';
    }
    out << '}';
  }
};
} // namespace specferry::rk1828
