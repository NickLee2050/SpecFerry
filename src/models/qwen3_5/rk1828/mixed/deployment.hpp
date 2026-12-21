#pragma once

#include <filesystem>

namespace specferry::rk1828::qwen35::mixed {
struct Deployment {
  std::filesystem::path root;
  std::filesystem::path records;
};

// Consume a verified mixed-width deployment. This does not perform deployment,
// clear a numerical hold or replace the device supervisor's SDK identity check.
void verify_deployment(const Deployment &deployment);
} // namespace specferry::rk1828::qwen35::mixed
