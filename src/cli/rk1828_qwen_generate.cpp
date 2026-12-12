#include "models/qwen3_5/rk1828/generate.hpp"

#include <charconv>
#include <exception>
#include <iostream>
#include <string_view>

int main(int argc, char **argv) {
  if (argc != 8 && argc != 9) {
    std::cerr << "Usage: specferry_rk1828_qwen_generate DECODER_DEVICE DECODER_DIR "
                 "HEAD_DEVICE HEAD_DIR PROMPT_IDS MAX_NEW OUTPUT_DIR [FIXED_EMBEDDING_DIR]\n";
    return 2;
  }
  const std::string_view argument = argv[6];
  unsigned maximum = 0;
  const auto [end, error] = std::from_chars(argument.begin(), argument.end(), maximum);
  if (error != std::errc{} || end != argument.end() || maximum == 0 || maximum > 128) {
    std::cerr << "MAX_NEW must be an integer from 1 to 128\n";
    return 2;
  }
  try {
    specferry::rk1828::generate_qwen(argv[1], argv[2], argv[3], argv[4], argv[5], maximum, argv[7],
                                     argc == 9 ? argv[8] : "");
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
