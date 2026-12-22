#pragma once

#include <charconv>
#include <stdexcept>
#include <string_view>
#include <system_error>

namespace specferry::rk1828::cli {
inline unsigned parse_unsigned(std::string_view value) {
  unsigned result{};
  const auto end = value.data() + value.size();
  const auto parsed = std::from_chars(value.data(), end, result);
  if (parsed.ec != std::errc{} || parsed.ptr != end) {
    throw std::invalid_argument("Expected an unsigned integer");
  }
  return result;
}

inline unsigned positive(std::string_view value) {
  const auto result = parse_unsigned(value);
  if (!result) {
    throw std::invalid_argument("Expected a positive integer");
  }
  return result;
}
} // namespace specferry::rk1828::cli
