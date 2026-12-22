#include "devices/rk1828/generation.hpp"
#include "devices/rk1828/session/session.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <unistd.h>
#include <utility>

namespace specferry::rk1828 {
namespace {
using Clock = std::chrono::steady_clock;

void check(int status, const char *operation) {
  if (status != 0) {
    throw std::runtime_error(std::string(operation) + " failed with status " +
                             std::to_string(status));
  }
}

struct Observation {
  SessionResult result;
  Clock::time_point first{}, last{};
  unsigned maximum = 0;
  bool error = false;
};

int receive(void *user, RKLLMResult *packet, LLMCallState phase) {
  auto &observation = *static_cast<Observation *>(user);
  auto &result = observation.result;
  observation.error |= phase == RKLLM_RUN_ERROR || phase == RKLLM_RUN_STOP;
  result.finish_seen |= phase == RKLLM_RUN_FINISH;
  result.limit_seen |= phase == RKLLM_RUN_MAX_NEW_TOKEN_REACHED;
  if (phase != RKLLM_RUN_NORMAL || !packet || packet->num_tokens == 0) {
    return 0;
  }
  auto &tokens = result.generation.tokens;
  if (!packet->token_ids || packet->num_tokens < 0 ||
      static_cast<unsigned>(packet->num_tokens) > observation.maximum - tokens.size()) {
    observation.error = true;
    return -1;
  }
  observation.last = Clock::now();
  if (tokens.empty()) {
    observation.first = observation.last;
  }
  // The caller reserved the entire output budget before entering the C callback.
  tokens.insert(tokens.end(), packet->token_ids, packet->token_ids + packet->num_tokens);
  ++result.callbacks;
  return 0;
}

struct Embedding {
  int fd;
  unsigned vocabulary;
  std::size_t stride;

  ~Embedding() {
    if (fd >= 0) {
      close(fd);
    }
  }
};

int lookup(void *user, std::int32_t *ids, std::uint64_t count, void *output, std::uint64_t size) {
  const auto &table = *static_cast<Embedding *>(user);
  if (!ids || !output || count > size / table.stride || count * table.stride != size) {
    return -1;
  }
  for (std::size_t row = 0; row < count; ++row) {
    if (ids[row] < 0 || static_cast<unsigned>(ids[row]) >= table.vocabulary) {
      return -1;
    }
    auto *to = static_cast<char *>(output) + row * table.stride;
    if (pread(table.fd, to, table.stride, ids[row] * table.stride) !=
        static_cast<ssize_t>(table.stride)) {
      return -1;
    }
  }
  return 0;
}

class Resources {
public:
  Resources() = default;
  Resources(const Resources &) = delete;
  Resources &operator=(const Resources &) = delete;

  ~Resources() { release(); }

  rknn3_context context{};
  rknn3_session *session = nullptr;

  rknn3_tensor_mem *handoff = nullptr;

  int release() {
    const auto closed = session ? rknn3_session_destroy(session) : 0;
    session = nullptr;
    const auto freed = handoff ? rknn3_destroy_mem(context, handoff) : 0;
    handoff = nullptr;
    const auto destroyed = context ? rknn3_destroy(context) : 0;
    context = {};
    return closed ? closed : (freed ? freed : destroyed);
  }
};

void validate(const SessionPackage &package, const std::vector<std::int32_t> &prompt,
              unsigned maximum) {
  const auto valid_id = [&](unsigned id) { return id < package.vocabulary; };
  if (!package.width || !package.core_mask || (package.core_mask & ~0xffU) || !package.capacity ||
      package.capacity > std::numeric_limits<int>::max() ||
      package.vocabulary > std::numeric_limits<int>::max() || !valid_id(package.linefeed) ||
      package.stop_ids.empty() || package.stop_ids.size() > RKNN3_MAX_SPECIAL_EOS_ID_NUM ||
      !std::all_of(package.stop_ids.begin(), package.stop_ids.end(), valid_id) || prompt.empty() ||
      prompt.size() >= package.capacity || !maximum || maximum > package.capacity - prompt.size() ||
      !std::all_of(prompt.begin(), prompt.end(), valid_id)) {
    throw std::invalid_argument("Invalid Session geometry, prompt or generation limit");
  }
  constexpr std::size_t payload_limit = 1ULL << 30;
  const auto stride = package.width * sizeof(std::uint16_t);
  if (std::filesystem::file_size(package.embedding) != package.vocabulary * stride) {
    throw std::invalid_argument("Invalid Session embedding table");
  }
  if (!package.weight_parts.empty()) {
    if (!package.weights.empty() || !package.inputs || !package.expected_weight_bytes) {
      throw std::invalid_argument("Missing streamed Session deployment contract");
    }
    auto remaining = package.expected_weight_bytes;
    for (const auto &part : package.weight_parts) {
      const auto size = std::filesystem::file_size(part);
      if (!size || size >= payload_limit || size > remaining) {
        throw std::invalid_argument("Invalid Session weight part");
      }
      remaining -= size;
    }
    if (remaining) {
      throw std::invalid_argument("Incomplete Session weights");
    }
    return;
  }
  const auto weights = std::filesystem::file_size(package.weights);
  if (weights >= payload_limit || stride > (payload_limit - weights) / package.capacity) {
    throw std::invalid_argument("Invalid Session embedding table or weight budget");
  }
}

void upload_parts(rknn3_context context, const SessionPackage &package) {
  std::vector<char> buffer(8U << 20);
  std::uint64_t offset = 0;
  for (const auto &path : package.weight_parts) {
    std::ifstream part(path, std::ios::binary);
    if (!part) {
      throw std::runtime_error("Cannot open Session weight part");
    }
    while (part) {
      part.read(buffer.data(), buffer.size());
      const auto count = static_cast<std::uint64_t>(part.gcount());
      if (part.bad() || count > package.expected_weight_bytes - offset) {
        throw std::runtime_error("Invalid Session weight transfer");
      }
      if (count) {
        check(rknn3_load_weight_chunk(context, offset, buffer.data(), count), "weight upload");
        offset += count;
      }
    }
  }
  if (offset != package.expected_weight_bytes) {
    throw std::runtime_error("Short Session weight transfer");
  }
}

// The first Session returns FP16 hidden rows. The second consumes them as
// embeddings and is the only Session allowed to sample. One bucket at a time
// avoids hidden queueing in the single-request latency measurement.
class SegmentInputs final : public SessionInputs {
public:
  SegmentInputs(Resources &owner, unsigned width, unsigned bucket, bool first,
                SessionInputs *external)
      : owner(owner), width(width), bucket(bucket), first(first), external(external) {}

  void bind(rknn3_context context, rknn3_llm_param &params, RKLLMCallback &callbacks) override {
    rknn3_llm_config config{};
    check(rknn3_query(context, RKNN3_QUERY_LLM_CONFIG, &config, sizeof(config)),
          "segment configuration");
    if (config.embedding_dim != width || bool(config.rope_cache_host_storage) != bool(external) ||
        config.max_ctx_len != static_cast<unsigned>(params.max_context_len)) {
      throw std::runtime_error("Unexpected segmented LLM geometry or external rotary cache");
    }
    if (external) {
      external->bind(context, params, callbacks);
    }
    if (!first) {
      return;
    }
    check(rknn3_query(context, RKNN3_QUERY_OUTPUT_ATTR, &attributes, sizeof(attributes)),
          "hidden output");
    if (attributes.dtype != RKNN3_TENSOR_FLOAT16 || attributes.n_dims != 3 ||
        attributes.shape[0] != 1 || attributes.shape[1] != bucket || attributes.shape[2] != width ||
        attributes.aligned_size != bucket * width * sizeof(float16)) {
      throw std::runtime_error("Expected a contiguous FP16 hidden output");
    }
    owner.handoff = rknn3_create_mem(context, attributes.aligned_size, attributes.core_id,
                                     RKNN3_FLAG_MEMORY_CACHEABLE);
    if (!owner.handoff) {
      throw std::runtime_error("Cannot allocate segment output");
    }
    output = {owner.handoff, &attributes};
    hidden.resize(bucket * width);
    callbacks.output_tensors = &output;
    callbacks.n_output_tensors = 1;
    callbacks.output_callback = capture;
    callbacks.output_userdata = this;
  }

  void prepare(unsigned rows) {
    expected = rows * width;
    received = false;
  }

  float16 *data() {
    if (!received) {
      throw std::runtime_error("Missing first segment output");
    }
    return hidden.data();
  }

private:
  static int capture(void *user, rknn3_tensor *tensors, std::uint32_t count,
                     LLMOutputCallbackState) {
    auto &self = *static_cast<SegmentInputs *>(user);
    if (!tensors || count != 1 || !tensors->mem || !tensors->mem->virt_addr || !tensors->attr ||
        tensors->attr->dtype != RKNN3_TENSOR_FLOAT16 || self.received || !self.expected ||
        self.expected > self.hidden.size() || tensors->attr->n_elems < self.expected ||
        tensors->mem->size < self.expected * sizeof(float16)) {
      return -1;
    }
    std::memcpy(self.hidden.data(), tensors->mem->virt_addr, self.expected * sizeof(float16));
    self.received = true;
    return 0;
  }

  Resources &owner;
  unsigned width, bucket;
  bool first;
  SessionInputs *external;
  bool received = false;
  std::size_t expected = 0;
  std::vector<float16> hidden;
  rknn3_tensor_attr attributes{};
  rknn3_tensor output{};
};

void configure_greedy(rknn3_llm_param &params, const SessionPackage &package) {
  params.max_context_len = package.capacity;
  params.sampling_param.top_k = 1;
  params.sampling_param.top_p = 1;
  params.sampling_param.temperature = 1;
  params.sampling_param.repeat_penalty = 1;
  params.vocab_info.vocab_size = package.vocabulary;
  params.vocab_info.n_special_eos_id = package.stop_ids.size();
  std::copy(package.stop_ids.begin(), package.stop_ids.end(), params.vocab_info.special_eos_id);
  params.vocab_info.linefeed_id = package.linefeed;
}

void initialize(Resources &resources, const SessionPackage &package, rknn3_llm_param &params,
                RKLLMCallback &callbacks) {
  rknn3_init_extend options{};
  auto device = package.device;
  options.device_id = device.data();
  rknn3_config config{};
  config.run_core_mask = package.core_mask;
  check(rknn3_init(&resources.context, &options), "rknn3_init");
  const auto weight_path = package.weight_parts.empty() ? package.weights.c_str() : nullptr;
  check(rknn3_load_model_from_path(resources.context, package.model.c_str(), weight_path),
        "rknn3_load_model_from_path");
  check(rknn3_model_init(resources.context, &config), "rknn3_model_init");
  if (!package.weight_parts.empty()) {
    upload_parts(resources.context, package);
  }
  if (package.inputs) {
    package.inputs->bind(resources.context, params, callbacks);
  } else if (package.capacity > 512) {
    rknn3_llm_config geometry{};
    check(rknn3_query(resources.context, RKNN3_QUERY_LLM_CONFIG, &geometry, sizeof(geometry)),
          "extended Session configuration");
    if (geometry.max_ctx_len < package.capacity || geometry.embedding_dim != package.width ||
        geometry.vocab_size != package.vocabulary || geometry.rope_cache_host_storage) {
      throw std::invalid_argument("Incompatible extended Session package");
    }
  }
  if (!params.logits_name || !params.logits_name[0]) {
    throw std::invalid_argument("RKCP requires an explicit Session output name");
  }
  resources.session = rknn3_session_init(resources.context, &params, 1);
  if (!resources.session) {
    throw std::runtime_error("rknn3_session_init failed");
  }
  check(rknn3_session_set_callback(resources.session, &callbacks), "rknn3_session_set_callback");
}
} // namespace

std::vector<SessionResult> run_independent_sessions(const SessionPackage &package,
                                                    std::vector<std::vector<std::int32_t>> prompts,
                                                    unsigned maximum, double &setup_seconds,
                                                    const SessionProgress &progress) {
  if (prompts.empty()) {
    throw std::invalid_argument("Expected a Session request");
  }
  for (const auto &prompt : prompts) {
    validate(package, prompt, maximum);
  }
  const auto setup_start = Clock::now();
  Embedding table{open(package.embedding.c_str(), O_RDONLY | O_CLOEXEC), package.vocabulary,
                  package.width * sizeof(std::uint16_t)};
  if (table.fd < 0) {
    throw std::runtime_error("Cannot open the Session embedding table");
  }
  Observation observation;

  RKLLMCallback callbacks{};
  callbacks.result_callback = receive;
  callbacks.result_userdata = &observation;
  callbacks.embed_callback = lookup;
  callbacks.embed_userdata = &table;

  rknn3_llm_param params{};
  char logits[] = "logits";
  params.logits_name = logits;
  configure_greedy(params, package);
  Resources resources;
  initialize(resources, package, params, callbacks);
  setup_seconds = std::chrono::duration<double>(Clock::now() - setup_start).count();
  std::vector<SessionResult> results;
  results.reserve(prompts.size());
  for (auto &prompt : prompts) {
    observation = {};
    observation.maximum = maximum;
    auto &result = observation.result;
    auto &generation = result.generation;
    generation.tokens.reserve(maximum);
    if (!results.empty()) {
      rknn3_kvcache_clear_policy_param clear{};
      const auto reset = Clock::now();
      check(rknn3_session_clear_kvcache(resources.session, RKNN3_KVCACHE_CLEAR_ALL, &clear),
            "Session reset");
      generation.state_preparation_seconds =
          std::chrono::duration<double>(Clock::now() - reset).count();
    }
    rknn3_llm_input input{};
    input.input_type = RKNN3_LLM_INPUT_TOKEN;
    input.llm_input.tokens = prompt.data();
    input.llm_input.n_tokens = prompt.size();
    rknn3_llm_infer_param infer{};
    infer.max_new_tokens = maximum;
    const auto start = Clock::now();
    const auto status = rknn3_session_run(resources.session, &input, 1, &infer);
    const auto end = Clock::now();
    check(status, "rknn3_session_run");
    RKLLMRunState state{};
    check(rknn3_session_query_state(resources.session, &state), "rknn3_session_query_state");
    const auto delivered = generation.tokens.size();
    if (observation.error || !delivered || state.n_input_tokens != prompt.size() ||
        state.n_reuse_tokens || state.n_output_tokens < delivered ||
        state.n_output_tokens > maximum || state.n_output_tokens > delivered + 1 ||
        std::any_of(generation.tokens.begin(), generation.tokens.end(),
                    [&](auto id) { return id < 0 || unsigned(id) >= package.vocabulary; })) {
      throw std::runtime_error("Session counters do not match the request or callbacks");
    }
    result.reported_outputs = state.n_output_tokens;
    result.terminal_id_hidden = delivered < state.n_output_tokens;
    if (state.output_tokens) {
      if (!std::equal(generation.tokens.begin(), generation.tokens.end(), state.output_tokens)) {
        throw std::runtime_error("Session state disagrees with callback IDs");
      }
      if (result.terminal_id_hidden) {
        const auto last = state.output_tokens[delivered];
        if (!is_stop_token(last, package.stop_ids)) {
          throw std::runtime_error("Session omitted a non-terminal token");
        }
        generation.tokens.push_back(last);
      }
    }
    // Never infer an EOS ID from a short response. Only count IDs we observed.
    generation.stop_reason = is_stop_token(generation.tokens.back(), package.stop_ids) ? "eos"
                             : delivered == maximum ? "max_new_tokens"
                                                    : "unreported";
    generation.first_token_seconds =
        std::chrono::duration<double>(observation.first - start).count();
    generation.total_seconds = std::chrono::duration<double>(end - start).count();
    result.last_callback_seconds = std::chrono::duration<double>(observation.last - start).count();
    generation.consumed = prompt.size() + generation.tokens.size() - 1;
    if (progress) {
      progress(results.size(), result);
    }
    results.push_back(std::move(result));
  }
  check(resources.release(), "Session release");
  return results;
}

std::vector<SessionResult> run_two_stage_sessions(SessionPackage front, SessionPackage tail,
                                                  std::vector<std::vector<std::int32_t>> prompts,
                                                  unsigned maximum, double &setup_seconds,
                                                  const SessionProgress &progress) {
  if (prompts.empty() || front.device == tail.device || front.width != tail.width ||
      front.vocabulary != tail.vocabulary || front.embedding != tail.embedding ||
      front.capacity != tail.capacity || front.stop_ids != tail.stop_ids || front.width > 65536) {
    throw std::invalid_argument("Incompatible Session segments");
  }
  constexpr unsigned bucket = 128;
  const auto begin = Clock::now();
  Embedding table{open(front.embedding.c_str(), O_RDONLY | O_CLOEXEC), front.vocabulary,
                  front.width * sizeof(std::uint16_t)};
  if (table.fd < 0) {
    throw std::runtime_error("Cannot open segmented embedding table");
  }
  Observation observation;
  RKLLMCallback head_callbacks{}, tail_callbacks{};
  head_callbacks.embed_callback = lookup;
  head_callbacks.embed_userdata = &table;
  tail_callbacks = head_callbacks;
  // Sampling belongs exclusively to the last segment. A prompt callback
  // without IDs is allowed on the first segment.
  head_callbacks.result_callback = [](void *, RKLLMResult *packet, LLMCallState phase) {
    if (phase == RKLLM_RUN_ERROR || phase == RKLLM_RUN_STOP ||
        (phase == RKLLM_RUN_NORMAL && packet && packet->num_tokens)) {
      return -1;
    }
    return 0;
  };
  tail_callbacks.result_callback = receive;
  tail_callbacks.result_userdata = &observation;
  char output[] = "output";
  rknn3_llm_param params{};
  configure_greedy(params, front);
  params.logits_name = output;
  auto tail_params = params;
  Resources head, last;
  SegmentInputs sender(head, front.width, bucket, true, front.inputs);
  SegmentInputs recipient(last, tail.width, bucket, false, tail.inputs);
  front.inputs = &sender;
  tail.inputs = &recipient;
  for (const auto &prompt : prompts) {
    validate(front, prompt, maximum);
    validate(tail, prompt, maximum);
  }
  try {
    initialize(head, front, params, head_callbacks);
    initialize(last, tail, tail_params, tail_callbacks);
    setup_seconds = std::chrono::duration<double>(Clock::now() - begin).count();
    std::vector<SessionResult> results;
    results.reserve(prompts.size());
    for (auto &prompt : prompts) {
      observation = {};
      observation.maximum = maximum;
      auto &result = observation.result;
      auto &generation = result.generation;
      auto &tokens = generation.tokens;
      tokens.reserve(maximum);
      if (!results.empty()) {
        const auto reset = Clock::now();
        for (auto session : {head.session, last.session}) {
          rknn3_kvcache_clear_policy_param clear{};
          check(rknn3_session_clear_kvcache(session, RKNN3_KVCACHE_CLEAR_ALL, &clear),
                "segment reset");
        }
        generation.state_preparation_seconds =
            std::chrono::duration<double>(Clock::now() - reset).count();
      }
      std::size_t offset = 0;
      const auto start = Clock::now();
      while (tokens.size() < maximum) {
        const auto before = tokens.size();
        const bool prefill = offset < prompt.size();
        const auto rows = prefill ? std::min<std::size_t>(bucket, prompt.size() - offset) : 1;
        rknn3_llm_input input{};
        input.input_type = RKNN3_LLM_INPUT_TOKEN;
        input.llm_input.tokens = prefill ? prompt.data() + offset : &tokens.back();
        input.llm_input.n_tokens = rows;
        rknn3_llm_infer_param infer{};
        infer.keep_history = 1;
        infer.prefill_only = true;
        infer.max_new_tokens = 1;
        infer.disable_sampling = true;
        sender.prepare(rows);
        check(rknn3_session_run(head.session, &input, 1, &infer), "front segment");
        offset += rows;
        rknn3_llm_input embed{};
        embed.input_type = RKNN3_LLM_INPUT_EMBED;
        embed.llm_input.embed = sender.data();
        embed.llm_input.n_tokens = rows;
        infer.disable_sampling = offset < prompt.size();
        check(rknn3_session_run(last.session, &embed, 1, &infer), "tail segment");
        if (!infer.disable_sampling && tokens.size() == before && !observation.error) {
          RKLLMRunState state{};
          check(rknn3_session_query_state(last.session, &state), "tail stop state");
          if (state.n_output_tokens == 1 && state.output_tokens &&
              is_stop_token(state.output_tokens[0], tail.stop_ids)) {
            result.terminal_id_hidden = true;
            observation.last = Clock::now();
            if (tokens.empty()) {
              observation.first = observation.last;
            }
            tokens.push_back(state.output_tokens[0]);
          }
        }
        if (observation.error || tokens.size() != before + (infer.disable_sampling ? 0 : 1) ||
            (!tokens.empty() && static_cast<unsigned>(tokens.back()) >= front.vocabulary)) {
          throw std::runtime_error("Unexpected token count or ID at the segment boundary");
        }
        if (!tokens.empty() && is_stop_token(tokens.back(), front.stop_ids)) {
          break;
        }
      }
      const auto end = Clock::now();
      generation.consumed = offset;
      generation.first_token_seconds =
          std::chrono::duration<double>(observation.first - start).count();
      generation.total_seconds = std::chrono::duration<double>(end - start).count();
      generation.stop_reason =
          is_stop_token(tokens.back(), front.stop_ids) ? "eos" : "max_new_tokens";
      result.last_callback_seconds =
          std::chrono::duration<double>(observation.last - start).count();
      if (progress) {
        progress(results.size(), result);
      }
      results.push_back(std::move(result));
    }
    check(last.release(), "tail Session release");
    check(head.release(), "front Session release");
    return results;
  } catch (...) {
    last.release();
    head.release();
    throw;
  }
}

SessionResult run_session(const SessionPackage &package, std::vector<std::int32_t> prompt,
                          unsigned maximum) {
  double setup = 0;
  std::vector<std::vector<std::int32_t>> prompts;
  prompts.push_back(std::move(prompt));
  auto results = run_independent_sessions(package, std::move(prompts), maximum, setup);
  return std::move(results.front());
}
} // namespace specferry::rk1828
