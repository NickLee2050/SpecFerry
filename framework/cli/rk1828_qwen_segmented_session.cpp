#include "cli/rk1828_arguments.hpp"
#include "devices/rk1828/generation.hpp"
#include "devices/rk1828/session/session.hpp"
#include "inference/request.hpp"
#include "models/qwen3_5/rk1828/segmented_session.hpp"

#include <exception>
#include <iostream>
#include <string_view>
#include <utility>
#include <vector>

int main(int argc, char **argv) try {
  if (argc != 6) {
    const bool help = argc == 2 && std::string_view(argv[1]) == "--help";
    auto &out = help ? std::cout : std::cerr;
    out << "Usage: specferry_rk1828_qwen_segmented_session FIRST_CARD SECOND_CARD DIRECTORY "
           "PROMPT_IDS MAX_NEW\n"
           "Run two-stage RKNNAI Qwen3.5-9B W4A16 with greedy selection.\n";
    return help ? 0 : 2;
  }
  using namespace specferry::rk1828;
  const auto front = qwen35::segment(argv[3], argv[1], 0);
  const auto tail = qwen35::segment(argv[3], argv[2], 1);
  auto prompts = specferry::inference::read_requests(argv[4], front.vocabulary, front.capacity);
  std::vector<std::size_t> sizes;
  for (const auto &prompt : prompts) {
    sizes.push_back(prompt.size());
  }
  double setup = 0;
  const auto results =
      run_two_stage_sessions(front, tail, std::move(prompts), cli::positive(argv[5]), setup);
  std::cout << "session_setup_s=" << setup << '\n';
  for (std::size_t i = 0; i < results.size(); ++i) {
    std::cout << "callbacks=" << results[i].callbacks << '\n';
    write_request(std::cout, i + 1, 1, sizes[i], results[i].generation);
  }
  return 0;
} catch (const std::exception &error) {

  std::cerr << error.what() << '\n';
  return 1;
}
