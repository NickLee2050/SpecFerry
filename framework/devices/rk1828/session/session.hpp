#pragma once

#include "inference/generation.hpp"
#include "rknn3_api.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace specferry::rk1828 {

// The adapter owns the storage behind the SDK callbacks until Session destruction.
class SessionInputs {
public:
  virtual ~SessionInputs() = default;
  virtual void bind(rknn3_context context, rknn3_llm_param &params, RKLLMCallback &callbacks) = 0;
};

// One synchronous SDK Session and one independent token-ID request. The model
// adapter supplies the shape and special IDs for its raw FP16 embedding table.
struct SessionPackage {
  std::string device;
  std::filesystem::path model, weights, embedding;
  unsigned vocabulary, width, capacity, linefeed;
  std::vector<std::uint32_t> stop_ids;
  unsigned core_mask;
  // An empty list selects the original single-file loader. Otherwise upload
  // the verified deployment pieces in order, using bounded host memory.
  std::vector<std::filesystem::path> weight_parts{};
  std::uint64_t expected_weight_bytes = 0;
  SessionInputs *inputs = nullptr;
};

struct SessionResult {
  inference::Generation generation;
  unsigned callbacks = 0;
  unsigned reported_outputs = 0;
  double last_callback_seconds = 0;
  bool finish_seen = false;
  bool limit_seen = false;
  bool terminal_id_hidden = false;
};

// Synchronous, zero-based and outside request timing. Records remain provisional until release.
using SessionProgress = std::function<void(std::size_t, const SessionResult &)>;

SessionResult run_session(const SessionPackage &package, std::vector<std::int32_t> prompt,
                          unsigned maximum);

std::vector<SessionResult> run_independent_sessions(const SessionPackage &package,
                                                    std::vector<std::vector<std::int32_t>> prompts,
                                                    unsigned maximum, double &setup_seconds,
                                                    const SessionProgress &progress = {});
std::vector<SessionResult> run_two_stage_sessions(SessionPackage front, SessionPackage tail,
                                                  std::vector<std::vector<std::int32_t>> prompts,
                                                  unsigned maximum, double &setup_seconds,
                                                  const SessionProgress &progress = {});
} // namespace specferry::rk1828
