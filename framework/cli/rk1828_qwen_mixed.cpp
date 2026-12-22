#include "cli/rk1828_arguments.hpp"
#include "inference/request.hpp"
#include "models/qwen3_5/rk1828/mixed/deployment.hpp"
#include "models/qwen3_5/rk1828/mixed/plan.hpp"
#include "models/qwen3_5/rk1828/mixed/runtime.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
namespace mixed = specferry::rk1828::qwen35::mixed;

constexpr auto usage = R"(Usage: specferry_rk1828_qwen_mixed
  --plan PROMPT_IDS MAX_NEW [OPTIONS]
  --check PACKAGE RECORDS
  --diagnostic DEVICE PACKAGE RECORDS PROMPT_IDS MAX_NEW REFERENCE_IDS OUTPUT_DIR [OPTIONS]
  --diagnostic-frozen DEVICE PACKAGE RECORDS PROMPT_IDS MAX_NEW REFERENCE_IDS OUTPUT_DIR [OPTIONS]

Options: --capacity 128, --stop-id ID (repeatable, replaces default 248046 and 248044)
         --mode serial|row|head|both|group|tensor (single diagnostic only)

Plan and check are offline. Each ID file must contain one line of integer IDs.
Device modes require a separately supervised, permitted run with verified SDK
identity and W6A16 deployment. They inspect exactly one mixed Prefill. Single-run
wall time includes inspection. Decode loop time includes lookup and excludes
handoff and copy checks. Frozen replay compares all six continuation modes and
the 48 state ports against the same Prefill, without reporting generation rates.
The wide-Prefill hold remains in effect until the repeatability issue is resolved.
)";

std::vector<std::int32_t> ids(const char *path) {
  const auto rows = specferry::inference::read_requests(path, mixed::vocabulary, mixed::capacity);
  if (rows.size() != 1) {
    throw std::invalid_argument("Expected one token sequence per file");
  }
  return rows.front();
}

void parse_options(mixed::Diagnostic &options, int count, char **arguments, bool single) {
  if (count % 2) {
    throw std::invalid_argument("Expected an option and a value");
  }
  bool set_capacity = false, set_mode = false, set_stops = false;
  auto &request = options.request;
  for (int i = 0; i < count; i += 2) {
    const std::string_view name(arguments[i]);
    const std::string_view value(arguments[i + 1]);
    if (name == "--capacity" && !set_capacity) {
      request.context = specferry::rk1828::cli::parse_unsigned(value);
      set_capacity = true;
    } else if (name == "--mode" && single && !set_mode) {
      const auto mode = std::find_if(mixed::modes.begin(), mixed::modes.end(),
                                     [value](const auto &item) { return item.name == value; });
      if (mode == mixed::modes.end()) {
        throw std::invalid_argument("Unknown mixed Decode mode");
      }
      options.mode = *mode;
      set_mode = true;
    } else if (name == "--stop-id") {
      if (!set_stops) {
        request.stop_ids.clear();
        set_stops = true;
      }
      const auto token = specferry::rk1828::cli::parse_unsigned(value);
      if (std::find(request.stop_ids.begin(), request.stop_ids.end(), token) !=
          request.stop_ids.end()) {
        throw std::invalid_argument("Duplicate stop ID");
      }
      request.stop_ids.push_back(token);
    } else {
      throw std::invalid_argument("Unsupported or repeated option " + std::string(name));
    }
  }
}
} // namespace

int main(int argc, char **argv) try {
  const std::string_view command = argc > 1 ? argv[1] : "";
  if (command == "--help") {
    std::cout << usage;
    return 0;
  }
  if (command == "--check" && argc == 4) {
    mixed::verify_deployment({argv[2], argv[3]});
    std::cout << "Mixed C128 package metadata and memory budgets match\n";
    return 0;
  }
  const bool single = command == "--diagnostic";
  const bool frozen = command == "--diagnostic-frozen";
  const bool plan = command == "--plan";
  if ((!plan && !single && !frozen) || argc < (plan ? 4 : 9)) {
    std::cerr << usage;
    return 2;
  }
  mixed::Diagnostic options;
  options.request.prompt = ids(argv[plan ? 2 : 5]);
  options.request.maximum = specferry::rk1828::cli::positive(argv[plan ? 3 : 6]);
  const int begin = plan ? 4 : 9;
  parse_options(options, argc - begin, argv + begin, single);
  if (plan) {
    const auto maximum = mixed::effective_limit(options.request);
    std::cout << "context=" << options.request.context << " input=" << options.request.prompt.size()
              << " padding=" << mixed::capacity - options.request.prompt.size()
              << " maximum=" << maximum << " states=" << mixed::state_count << '\n';
    return 0;
  }
  options.device = argv[2];
  options.deployment = {argv[3], argv[4]};
  options.expected = ids(argv[7]);
  options.output = argv[8];
  options.frozen = frozen;
  mixed::run_diagnostic(options);
  return 0;
} catch (const std::exception &error) {

  std::cerr << error.what() << '\n';
  return 1;
}
