#pragma once

#include <filesystem>
#include <string>

namespace specferry::rk1828 {

// Execute one independent C128 request with an FP16 vocabulary graph on the same or a separate
// card.
void generate_qwen(const std::string &decoder_device, const std::filesystem::path &decoder_root,
                   const std::string &head_device, const std::filesystem::path &head_root,
                   const std::filesystem::path &request, unsigned maximum,
                   const std::filesystem::path &output,
                   const std::filesystem::path &shard_root = {});

} // namespace specferry::rk1828
