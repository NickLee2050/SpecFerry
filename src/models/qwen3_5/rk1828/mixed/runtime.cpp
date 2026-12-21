#include "devices/rk1828/generation.hpp"
#include "inference/generation.hpp"
#include "inference/report.hpp"
#include "models/qwen3_5/rk1828/mixed/graphs.hpp"
#include "models/qwen3_5/rk1828/mixed/runtime.hpp"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace specferry::rk1828::qwen35::mixed {
namespace {
using Clock = std::chrono::steady_clock;

double seconds(Clock::time_point begin, Clock::time_point end = Clock::now()) {
  return std::chrono::duration<double>(end - begin).count();
}

void check_prediction(const Diagnostic &options, unsigned index, std::int32_t token) {
  if (index >= options.expected.size() || options.expected[index] != token) {
    throw std::runtime_error("Reference mismatch at output " + std::to_string(index) +
                             ", observed " + std::to_string(token));
  }
}

void check_reference(const Diagnostic &options, unsigned limit) {
  const auto &expected = options.expected;
  if (expected.empty()) {
    throw std::invalid_argument("Mixed diagnostics require a reference token sequence");
  }
  if (options.frozen && (limit == 1 || is_stop_token(expected.front(), options.request.stop_ids))) {
    throw std::invalid_argument("Frozen state replay requires at least one Decode interval");
  }
  if (expected.size() < limit && std::none_of(expected.begin(), expected.end(), [&](auto token) {
        return is_stop_token(token, options.request.stop_ids);
      })) {
    throw std::invalid_argument("Reference ends before the requested generation limit");
  }
}

struct Timings {
  double setup;
  double reset;
  double prefill;
  double first;
  double handoff = 0;
  double copy_check = 0;
  double lookup = 0;
  double decode = 0;
};

// An audited run includes all mandatory reads in its wall time. A frozen replay
// reports handoff and Decode collections separately, never a generation rate.
void write_report(std::ostream &out, const Diagnostic &options, const DecodeMode &mode,
                  const Timings &timings, const inference::Generation &result,
                  std::size_t allocation) {
  out << std::setprecision(17) << "{\"scope\":\""
      << (options.frozen ? "frozen_continuation" : "inspected_generation") << "\",\"mode\":\""
      << mode.name << "\",\"capacity\":" << options.request.context
      << ",\"prompt_tokens\":" << options.request.prompt.size()
      << ",\"requested_maximum\":" << options.request.maximum << ",\"stop_ids\":";
  inference::write_array(out, options.request.stop_ids);
  out << ",\"binding_bytes\":" << allocation << ",\"setup_seconds\":" << timings.setup
      << ",\"handoff_seconds\":" << timings.handoff
      << ",\"copy_audit_seconds\":" << timings.copy_check
      << ",\"decode_loop_seconds\":" << timings.decode
      << ",\"decode_lookup_seconds\":" << timings.lookup;
  if (options.frozen) {
    out << ",\"shared_prefill_seconds\":" << timings.prefill
        << ",\"shared_first_token_seconds\":" << timings.first << ",\"stop_reason\":\""
        << result.stop_reason << "\",\"replay_steps\":" << result.token_seconds.size()
        << ",\"checked_tokens\":";
    inference::write_array(out, result.tokens);
  } else {
    out << ',';
    inference::write_generation(out, result);
  }
  out << "}\n";
  out.flush();
  if (!options.frozen) {
    std::ofstream record(options.output / "inspected.requests");
    record.exceptions(std::ios::badbit | std::ios::failbit);
    write_request(record, 1, 1, options.request.prompt.size(), result);
    record.close();
  }
}

struct Inspector {
  Snapshot transferred;
  Snapshot decoded;

  void trial(Graphs &graphs, const Diagnostic &options, const DecodeMode &mode, std::int32_t first,
             unsigned limit, Clock::time_point predicted, Timings timings, std::ostream &out,
             bool capture) {
    inference::Generation result;
    result.tokens.reserve(limit);
    result.token_seconds.reserve(limit - 1);
    result.tokens.push_back(first);
    result.state_preparation_seconds = timings.reset;
    result.prefill_seconds = timings.prefill;
    result.first_token_seconds = timings.first;
    result.consumed = options.request.prompt.size();
    if (limit > 1 && !is_stop_token(first, options.request.stop_ids)) {
      auto start = Clock::now();
      graphs.transfer(mode.transfer);
      timings.handoff = seconds(start);
      start = Clock::now();
      graphs.inspect_transfer();
      if (options.frozen) {
        graphs.compare_state(transferred, capture);
      }
      timings.copy_check = seconds(start);
      start = Clock::now();
      // The first post-first interval includes the phase switch for actual
      // generation. Frozen replay has no new first token.
      auto previous = options.frozen ? start : predicted;
      while (result.tokens.size() < limit) {
        const auto next =
            graphs.decode(result.tokens.back(), result.consumed, mode, timings.lookup);
        const auto now = Clock::now();
        result.token_seconds.push_back(seconds(previous, now));
        previous = now;
        check_prediction(options, result.tokens.size(), next);
        ++result.consumed;
        result.tokens.push_back(next);
        if (is_stop_token(next, options.request.stop_ids)) {
          break;
        }
      }
      timings.decode = seconds(start, previous);
      if (options.frozen) {
        graphs.compare_state(decoded, capture);
      }
    }
    result.stop_reason = stop_reason(options.request, result.tokens.back(), result.tokens.size());
    result.total_seconds = timings.first + seconds(predicted);
    write_report(out, options, mode, timings, result, graphs.allocated_bytes());
  }
};
} // namespace

void run_diagnostic(const Diagnostic &options) {
  const unsigned limit = effective_limit(options.request);
  check_reference(options, limit);
  verify_deployment(options.deployment);
  if (options.device.empty() || !std::filesystem::create_directory(options.output)) {
    throw std::invalid_argument("Specify one device and a new diagnostic output directory");
  }
  std::ofstream out(options.output / "measurements.jsonl");
  out.exceptions(std::ios::badbit | std::ios::failbit);
  const auto opening = Clock::now();
  Graphs graphs(options.device, options.deployment.root);
  const auto reset = Clock::now();
  graphs.reset();
  const auto start = Clock::now();
  try {
    graphs.prefill(options.request.prompt);
    const auto prefilled = Clock::now();
    const auto first = graphs.first_prediction();
    const auto predicted = Clock::now();
    const Timings timings{seconds(opening, reset), seconds(reset, start), seconds(start, prefilled),
                          seconds(start, predicted)};
    check_prediction(options, 0, first);
    Inspector inspector;
    if (options.frozen) {
      for (const auto &mode : modes) {
        inspector.trial(graphs, options, mode, first, limit, predicted, timings, out,
                        &mode == &modes.front());
      }
    } else {
      inspector.trial(graphs, options, options.mode, first, limit, predicted, timings, out, false);
    }
    graphs.close();
  } catch (...) {
    graphs.write_audit(options.output);
    throw;
  }
  graphs.write_audit(options.output);
  out.close();
}
} // namespace specferry::rk1828::qwen35::mixed
