#pragma once

#include "devices/rk1828/tensor_io.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace specferry::rk1828 {

// Aggregate only the logical rows, even when their storage strides differ.
// Keep bitwise comparisons separate from the error norm (e.g. signed zero).
struct TensorError {
  std::size_t elements = 0;
  std::size_t changed = 0;
  double peak = 0;
  double squared_error = 0;
  double squared_reference = 0;

  void compare(const std::uint16_t *reference, const std::uint16_t *actual, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
      observe(fp16_to_float(reference[i]), fp16_to_float(actual[i]), reference[i] != actual[i]);
    }
  }

  void compare(const float *reference, const float *actual, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
      observe(reference[i], actual[i], std::memcmp(reference + i, actual + i, sizeof(float)) != 0);
    }
  }

  double relative_l2() const {
    if (!squared_reference) {
      return squared_error ? std::numeric_limits<double>::infinity() : 0;
    }
    return std::sqrt(squared_error / squared_reference);
  }

private:
  void observe(double reference, double actual, bool different) {
    if (!std::isfinite(reference) || !std::isfinite(actual)) {
      throw std::runtime_error("Non-finite value in tensor comparison");
    }
    const auto distance = std::abs(reference - actual);
    ++elements;
    changed += different;
    peak = std::max(peak, distance);
    squared_reference += reference * reference;
    squared_error += distance * distance;
  }
};
} // namespace specferry::rk1828
