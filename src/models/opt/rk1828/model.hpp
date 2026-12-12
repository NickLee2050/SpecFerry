#pragma once

#include "devices/rk1828/graph.hpp"
#include "rknn3_api.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace specferry::rk1828 {
class OptModel {
public:
  OptModel(std::string device, const std::filesystem::path &directory);

  unsigned capacity() const { return capacity_; }

  void reset();
  void prefill(const std::vector<std::int32_t> &tokens);
  void consume(std::int32_t token);
  std::int32_t predict();
  void snapshot(const std::filesystem::path &directory);
  std::unique_ptr<OptModel> switch_to_decode(std::string device,
                                             const std::filesystem::path &directory);
  void close();

private:
  void run_rows(const std::int32_t *tokens, unsigned count);
  Graph graph_;
  unsigned capacity_, rows_;
  std::vector<std::int32_t> pending_;
  std::vector<std::pair<rknn3_tensor *, rknn3_tensor *>> caches_;
  unsigned position_ = 0;
};
} // namespace specferry::rk1828
