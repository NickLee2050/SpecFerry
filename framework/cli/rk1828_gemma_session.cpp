#include "cli/rk1828_arguments.hpp"
#include "devices/rk1828/generation.hpp"
#include "devices/rk1828/session/session.hpp"
#include "inference/request.hpp"
#include "models/gemma4/rk1828/session.hpp"

#include <chrono>
#include <cstdio>
#include <exception>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {
void write_result(std::ostream &out, const specferry::rk1828::SessionResult &result,
                  std::size_t index, std::size_t input, bool segmented) {
  // Only the callback count spans both stages of a segmented request.
  if (!segmented) {
    out << "session_reported=" << result.reported_outputs << ' ';
  }
  out << "callbacks=" << result.callbacks << " terminal_id_hidden=" << result.terminal_id_hidden
      << '\n';
  specferry::rk1828::write_request(out, index + 1, 1, input, result.generation);
}
} // namespace

int main(int argc, char **argv) try {
  const char *progress_path = nullptr;
  if (argc >= 3 && std::string_view(argv[argc - 2]) == "--progress") {
    progress_path = argv[argc - 1];
    argc -= 2;
  }
  const bool local = argc > 1 && std::string_view(argv[1]) == "--local-12b";
  if (local ? argc != 7 : (argc != 5 && argc != 6)) {
    const bool help = argc == 2 && std::string_view(argv[1]) == "--help";
    auto &out = help ? std::cout : std::cerr;
    out << "Usage: specferry_rk1828_gemma_session DEVICE E4B_DIRECTORY PROMPT_IDS MAX_NEW\n"
           "       specferry_rk1828_gemma_session FIRST SECOND 12B_DIRECTORY PROMPT_IDS MAX_NEW\n"
           "       specferry_rk1828_gemma_session --local-12b FIRST SECOND DIRECTORY PROMPT_IDS "
           "MAX_NEW\n"
           "Append --progress FILE to save provisional requests in a new file.\n"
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
  std::unique_ptr<std::FILE, int (*)(std::FILE *)> output(nullptr, std::fclose);
  if (progress_path) {
    output.reset(std::fopen(progress_path, "wx"));
    if (!output) {
      throw std::runtime_error("Cannot create new progress file");
    }
  }
  const SessionProgress progress = [&](std::size_t index, const SessionResult &result) {
    for (const auto token : result.generation.tokens) {
      inputs.validate_prediction(token);
    }
    if (!output) {
      return;
    }
    std::ostringstream record;
    if (index == 0) {
      record << std::setprecision(12) << "host_setup_s=" << host << " session_setup_s=" << setup
             << " max_new_tokens=" << limit << '\n';
    }
    write_result(record, result, index, sizes.at(index), segmented);
    const auto now = std::chrono::system_clock::now().time_since_epoch();
    record << "recorded_unix_ms="
           << std::chrono::duration_cast<std::chrono::milliseconds>(now).count()
           << "\nprovisional_request=" << index + 1 << '\n';
    const auto text = record.str();
    if (std::fwrite(text.data(), 1, text.size(), output.get()) != text.size() ||
        std::fflush(output.get()) != 0) {
      throw std::runtime_error("Cannot write provisional request");
    }
  };
  const auto results =
      tail ? run_two_stage_sessions(package, tail->package(argv[first + 1]), std::move(prompts),
                                    limit, setup, progress)
           : run_independent_sessions(package, std::move(prompts), limit, setup, progress);
  if (output && std::fclose(output.release()) != 0) {
    throw std::runtime_error("Cannot close progress file");
  }
  std::cout << "host_setup_s=" << host << " session_setup_s=" << setup << '\n';
  for (std::size_t i = 0; i < results.size(); ++i) {
    write_result(std::cout, results[i], i, sizes[i], segmented);
  }
  return 0;
} catch (const std::exception &error) {

  std::cerr << error.what() << '\n';
  return 1;
}
