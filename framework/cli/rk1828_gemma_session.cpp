#include "cli/rk1828_arguments.hpp"
#include "devices/rk1828/generation.hpp"
#include "inference/request.hpp"
#include "models/gemma4/rk1828/session.hpp"

#include <chrono>
#include <exception>
#include <iostream>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

int main(int argc, char **argv) try {
  const bool local = argc > 1 && std::string_view(argv[1]) == "--local-12b";
  if (local ? argc != 7 : (argc != 5 && argc != 6)) {
    const bool help = argc == 2 && std::string_view(argv[1]) == "--help";
    auto &out = help ? std::cout : std::cerr;
    out << "Usage: specferry_rk1828_gemma_session DEVICE E4B_DIRECTORY PROMPT_IDS MAX_NEW\n"
           "       specferry_rk1828_gemma_session FIRST SECOND 12B_DIRECTORY PROMPT_IDS MAX_NEW\n"
           "       specferry_rk1828_gemma_session --local-12b FIRST SECOND DIRECTORY PROMPT_IDS "
           "MAX_NEW\n"
           "Run greedy requests with Firefly E4B or 12B, or a local C1024 or C2048 12B Session.\n";
    return help ? 0 : 2;
  }
  using namespace specferry::rk1828;
  const auto start = std::chrono::steady_clock::now();
  using Inputs = gemma4::TextInputs;
  const bool segmented = argc != 5;
  const auto deployment = local ? Inputs::Deployment::Local12B : Inputs::Deployment::Firefly;
  const auto first = local ? 2 : 1;
  Inputs inputs(argv[argc - 3], segmented ? Inputs::Stage::Front : Inputs::Stage::E4B, deployment);
  std::optional<Inputs> tail;
  if (segmented) {
    tail.emplace(argv[argc - 3], Inputs::Stage::Tail, deployment);
  }
  const auto package = inputs.package(argv[first]);
  auto prompts =
      specferry::inference::read_requests(argv[argc - 2], package.vocabulary, package.capacity);
  std::vector<std::size_t> sizes;
  for (const auto &prompt : prompts) {
    Inputs::validate_prompt(prompt);
    sizes.push_back(prompt.size());
  }
  const auto host = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  double setup = 0;
  const auto limit = cli::positive(argv[argc - 1]);
  const auto results = tail ? run_two_stage_sessions(package, tail->package(argv[first + 1]),
                                                     std::move(prompts), limit, setup)
                            : run_independent_sessions(package, std::move(prompts), limit, setup);
  std::cout << "host_setup_s=" << host << " session_setup_s=" << setup << '\n';
  for (std::size_t i = 0; i < results.size(); ++i) {
    const auto &r = results[i];
    for (const auto token : r.generation.tokens) {
      inputs.validate_prediction(token);
    }
    // Two-stage generation makes a separate SDK call per prediction. Only
    // the callback count spans the request.
    if (!segmented) {
      std::cout << "session_reported=" << r.reported_outputs << ' ';
    }
    std::cout << "callbacks=" << r.callbacks << " terminal_id_hidden=" << r.terminal_id_hidden
              << '\n';
    write_request(std::cout, i + 1, 1, sizes[i], r.generation);
  }
  return 0;
} catch (const std::exception &error) {

  std::cerr << error.what() << '\n';
  return 1;
}
