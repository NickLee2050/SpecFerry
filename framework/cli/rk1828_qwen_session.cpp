#include "cli/rk1828_arguments.hpp"
#include "devices/rk1828/generation.hpp"
#include "devices/rk1828/session/session.hpp"
#include "inference/request.hpp"
#include "models/qwen3_5/rk1828/qwen35_08b.hpp"

#include <exception>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <utility>

int main(int argc, char **argv) try {
  const bool extended = argc > 1 && std::string_view(argv[1]) == "--c2048";
  if (extended) {
    --argc;
    ++argv;
  }
  if (argc != 7 && argc != 8) {
    const bool help = argc == 2 && std::string_view(argv[1]) == "--help";
    auto &out = help ? std::cout : std::cerr;
    out << "Usage: specferry_rk1828_qwen_session [--c2048] DEVICE MODEL WEIGHT EMBEDDING "
           "PROMPT_IDS MAX_NEW [REQUEST_INDEX]\n"
           "One greedy Qwen3.5-0.8B request per process. Default capacity is 512. "
           "The one-based index selects one line of PROMPT_IDS.\n";
    return help ? 0 : 2;
  }
  using namespace specferry::rk1828;
  namespace model = qwen35::small;
  const SessionPackage package{argv[1],
                               argv[2],
                               argv[3],
                               argv[4],
                               model::vocabulary,
                               model::width,
                               extended ? 2048U : 512U,
                               model::linefeed,
                               {model::turn_end, model::eos},
                               0xff};
  const auto index = argc == 8 ? specferry::rk1828::cli::positive(argv[7]) : 1;
  auto prompts = specferry::inference::read_requests(argv[5], package.vocabulary, package.capacity);
  if (index > prompts.size() || (argc == 7 && prompts.size() != 1)) {
    throw std::invalid_argument("Select one existing request line");
  }
  const auto input = prompts.at(index - 1).size();
  const auto result = run_session(package, std::move(prompts.at(index - 1)),
                                  specferry::rk1828::cli::positive(argv[6]));
  std::cout << "session_reported=" << result.reported_outputs << " callbacks=" << result.callbacks
            << " terminal_id_hidden=" << result.terminal_id_hidden
            << " finish_seen=" << result.finish_seen << " limit_seen=" << result.limit_seen
            << " last_callback_s=" << result.last_callback_seconds << '\n';
  write_request(std::cout, index, 1, input, result.generation);
  return 0;
} catch (const std::exception &error) {

  std::cerr << error.what() << '\n';
  return 1;
}
