#pragma once

#include <filesystem>
#include <string>

namespace specferry::rk1828 {

struct QwenRunOptions {
  unsigned capacity = 128;
  unsigned repeats = 1;
  bool packed = false;
  bool chat = false;
  bool independent_prompts = false;
  bool profile = false;
  bool single_row = false;
  bool direct_head = false;
};

// Preserve the original six-group C128 runner when no options are supplied.
void generate_qwen(const std::string &decoder_device, const std::filesystem::path &decoder_root,
                   const std::string &head_device, const std::filesystem::path &head_root,
                   const std::filesystem::path &request, unsigned maximum,
                   const std::filesystem::path &output,
                   const std::filesystem::path &shard_root = {},
                   const QwenRunOptions &options = {});

} // namespace specferry::rk1828
