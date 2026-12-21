#include "cli/rk1828_arguments.hpp"
#include "models/qwen3_5/rk1828/generate.hpp"

#include <exception>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string_view>

int main(int argc, char **argv) {
  if (argc < 8) {
    const bool help = argc == 2 && std::string_view(argv[1]) == "--help";
    auto &out = help ? std::cout : std::cerr;
    out << "Usage: specferry_rk1828_qwen_generate DECODER_DEVICE DECODER_DIR "
           "HEAD_DEVICE HEAD_DIR PROMPT_IDS MAX_NEW OUTPUT_DIR [FIXED_EMBEDDING_DIR] "
           "[--packed] [--capacity 128|512|1024|2048] [--chat] [--independent-prompts] "
           "[--repeats N] [--profile] [--single-row] [--direct-head]\n";
    return help ? 0 : 2;
  }
  try {
    specferry::rk1828::QwenRunOptions options;
    std::filesystem::path shards;
    for (int i = 8; i < argc; ++i) {
      const std::string_view flag = argv[i];
      if (flag == "--packed") {
        options.packed = true;
      } else if (flag == "--capacity" && i + 1 < argc) {
        options.capacity = specferry::rk1828::cli::positive(argv[++i]);
      } else if (flag == "--repeats" && i + 1 < argc) {
        options.repeats = specferry::rk1828::cli::positive(argv[++i]);
      } else if (flag == "--chat") {
        options.chat = true;
      } else if (flag == "--independent-prompts") {
        options.independent_prompts = true;
      } else if (flag == "--profile") {
        options.profile = true;
      } else if (flag == "--single-row") {
        options.single_row = true;
      } else if (flag == "--direct-head") {
        options.direct_head = true;
      } else if (i == 8 && !flag.empty() && flag.front() != '-') {
        shards = argv[i];
      } else {
        throw std::invalid_argument("Unknown option or missing argument");
      }
    }
    specferry::rk1828::generate_qwen(argv[1], argv[2], argv[3], argv[4], argv[5],
                                     specferry::rk1828::cli::positive(argv[6]), argv[7], shards,
                                     options);
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
