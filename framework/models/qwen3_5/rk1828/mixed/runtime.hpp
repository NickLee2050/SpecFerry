#pragma once

#include "models/qwen3_5/rk1828/mixed/deployment.hpp"
#include "models/qwen3_5/rk1828/mixed/plan.hpp"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace specferry::rk1828::qwen35::mixed {
struct Diagnostic {
  std::string device;
  Deployment deployment;
  std::filesystem::path output;
  Request request;
  std::vector<std::int32_t> expected;
  DecodeMode mode = modes.front();
  bool frozen = false;
};

// One inspected Prefill only. The frozen diagnostic reuses its source state
// to compare transfer orders and Decode paths without another Prefill pass.
void run_diagnostic(const Diagnostic &options);
} // namespace specferry::rk1828::qwen35::mixed
