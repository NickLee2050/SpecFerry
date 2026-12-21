#pragma once

#include "devices/rk1828/ordered_transfer.hpp"
#include "models/qwen3_5/rk1828/mixed/plan.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace specferry::rk1828::qwen35::mixed {
using Snapshot = std::array<std::vector<std::byte>, state_count>;

// All 46 graphs live for one inspected Prefill. Only the packed decoder state
// changes across continuations. Graph ownership never crosses worker boundaries.
class Graphs {
public:
  Graphs(const std::string &device, const std::filesystem::path &root);
  ~Graphs();
  Graphs(const Graphs &) = delete;
  Graphs &operator=(const Graphs &) = delete;

  std::size_t allocated_bytes() const;
  void reset();
  void prefill(const std::vector<std::int32_t> &prompt);
  std::int32_t first_prediction();
  void transfer(TransferOrder order);
  void inspect_transfer();
  void compare_state(Snapshot &reference, bool capture);
  std::int32_t decode(std::uint32_t token, unsigned position, const DecodeMode &mode,
                      double &lookup_seconds);
  void write_audit(const std::filesystem::path &directory) const;
  void close();

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace specferry::rk1828::qwen35::mixed
