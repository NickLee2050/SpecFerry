#include "models/gemma4/rk1828/session.hpp"

#include <algorithm>
#include <charconv>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <system_error>

namespace specferry::rk1828::gemma4 {
namespace {
constexpr unsigned vocabulary = 262144;
constexpr unsigned layer_width = 42 * 256;
constexpr unsigned row_bytes = layer_width * sizeof(std::uint16_t);
constexpr std::array<std::string_view, 4> names = {"rope_cos_cache_0", "rope_sin_cache_0",
                                                   "rope_cos_cache_1", "rope_sin_cache_1"};
constexpr std::uint64_t part_bytes = 512ULL << 20;

std::uint64_t byte_count(std::string_view field) {
  std::uint64_t bytes = 0;
  const auto end = field.data() + field.size();
  const auto parsed = std::from_chars(field.data(), end, bytes);
  if (parsed.ec != std::errc{} || parsed.ptr != end || !bytes) {
    throw std::invalid_argument("Invalid Gemma Session byte count");
  }
  return bytes;
}

// The deployment controller verifies digests on staging and checks .deployment
// against live file metadata before launch. Never take paths from a manifest.
struct SegmentSizes {
  std::uint64_t model;
  std::uint64_t weights;
};

unsigned local_capacity(const std::filesystem::path &root) {
  std::ifstream manifest(root / "session.tsv");
  std::string header;
  if (std::getline(manifest, header)) {
    for (const unsigned capacity : {1024U, 2048U}) {
      if (header ==
          "specferry-gemma4-12b-c" + std::to_string(capacity) + "-w4a16-m128-session-v1") {
        return capacity;
      }
    }
  }
  throw std::invalid_argument("Unsupported local Gemma4-12B Session manifest");
}

SegmentSizes local_sizes(const std::filesystem::path &root, bool front, unsigned capacity) {
  std::ifstream manifest(root / "session.tsv");
  std::string line;
  if (!std::filesystem::file_size(root / ".deployment") || !std::getline(manifest, line) ||
      line != "specferry-gemma4-12b-c" + std::to_string(capacity) + "-w4a16-m128-session-v1") {
    throw std::invalid_argument("Expected a verified local Gemma4-12B Session package");
  }
  std::array<SegmentSizes, 2> sizes{};
  for (unsigned i = 0; i < sizes.size(); ++i) {
    if (!std::getline(manifest, line) || line.compare(0, 5, "seg" + std::to_string(i) + "\t")) {
      throw std::invalid_argument("Expected two ordered Gemma Session segments");
    }
    const auto fields = std::string_view(line).substr(5);
    const auto delimiter = fields.find('\t');
    if (delimiter == std::string_view::npos) {
      throw std::invalid_argument("Missing Gemma Session segment sizes");
    }
    sizes[i] = {byte_count(fields.substr(0, delimiter)), byte_count(fields.substr(delimiter + 1))};
    if (sizes[i].model >= (1ULL << 30) || sizes[i].weights >= (5ULL << 30)) {
      throw std::invalid_argument("Oversized Gemma Session segment");
    }
  }
  if (std::getline(manifest, line) || !manifest.eof()) {
    throw std::invalid_argument("Unexpected data in Gemma Session manifest");
  }
  return sizes[front ? 0 : 1];
}

void local_segment(SessionPackage &package, const std::filesystem::path &root, bool front) {
  const auto sizes = local_sizes(root, front, package.capacity);
  const auto directory = root / (front ? "seg0" : "seg1");
  package.model = directory / "model.rknn";
  std::ifstream model(package.model, std::ios::binary);
  char magic[4];
  if (std::filesystem::file_size(package.model) != sizes.model ||
      !model.read(magic, sizeof(magic)) || std::string_view(magic, sizeof(magic)) != "RKNX") {
    throw std::invalid_argument("Invalid local Gemma Session model");
  }
  package.expected_weight_bytes = sizes.weights;
  auto remaining = sizes.weights;
  for (unsigned i = 0; remaining; ++i) {
    const auto path = directory / ("weights-" + std::to_string(i));
    const auto expected = std::min(remaining, part_bytes);
    if (std::filesystem::file_size(path) != expected) {
      throw std::invalid_argument("Wrong size for local Gemma Session weight part");
    }
    package.weight_parts.push_back(path);
    remaining -= expected;
  }
}

int supply(void *user, rknn3_tensor *tensors, std::uint32_t count, LLMInputCallbackParam request) {
  if (!user || !tensors || !count) {
    return -1;
  }
  auto &inputs = *static_cast<TextInputs *>(user);
  for (unsigned i = 0; i < count; ++i) {
    if (!inputs.fill(tensors[i], request)) {
      return -1;
    }
  }
  return 0;
}
} // namespace

TextInputs::TextInputs(const std::filesystem::path &directory, Stage stage, Deployment deployment)
    : root(directory), stage(stage), deployment(deployment),
      capacity(deployment == Deployment::Local12B ? local_capacity(directory)
                                                  : (stage == Stage::E4B ? 16384 : 40960)) {
  auto tables = root;
  if (stage == Stage::E4B) {
    if (deployment != Deployment::Firefly) {
      throw std::invalid_argument("The local two-stage package requires Gemma4-12B");
    }
    const auto path = root / "gemma-4-e4b-it_per_layer_inputs.embed.bin";
    layers.open(path, std::ios::binary);
    if (!layers || std::filesystem::file_size(path) != std::uint64_t{vocabulary} * row_bytes) {
      throw std::invalid_argument("Bad E4B per-layer embedding table");
    }
  } else {
    tables /= stage == Stage::Front ? "seg0" : "seg1";
  }
  for (unsigned i = 0; i < names.size(); ++i) {
    const auto path = tables / (std::string(names[i]) + ".f16");
    auto &table = rotary[i];
    table.resize(capacity * (i < 2 ? 256 : 512));
    const auto bytes = table.size() * sizeof(std::uint16_t);
    std::ifstream file(path, std::ios::binary);
    if (!file || std::filesystem::file_size(path) != bytes ||
        !file.read(reinterpret_cast<char *>(table.data()), bytes)) {
      throw std::invalid_argument("Invalid Gemma rotary table");
    }
  }
}

void TextInputs::validate_prompt(const std::vector<std::int32_t> &prompt) {
  constexpr std::int32_t bos = 2;
  if (prompt.empty() || prompt.front() != bos) {
    throw std::invalid_argument("Expected Gemma text IDs with a leading BOS");
  }
}

void TextInputs::validate_prediction(std::int32_t token) const {
  // Session exposes only the winning ID. A suppressed winner cannot be resampled.
  constexpr std::array<std::int32_t, 2> suppressed{258882, 258883};
  if (stage != Stage::E4B &&
      std::find(suppressed.begin(), suppressed.end(), token) != suppressed.end()) {
    throw std::runtime_error("Session selected a suppressed Gemma4-12B token");
  }
}

SessionPackage TextInputs::package(const std::string &device) {
  if (stage != Stage::E4B) {
    const bool front = stage == Stage::Front;
    SessionPackage result{device,       {},   {},       root / "gemma-4-12b-it.embed.bin",
                          vocabulary,   3840, capacity, 107,
                          {1, 106, 50}, 0xff};
    result.inputs = this;
    if (deployment == Deployment::Local12B) {
      local_segment(result, root, front);
      return result;
    }
    result.model = root / (front ? "gemma-4-12b-it-40960_seg0.rknn" : "gemma-4-12b-it_seg1.rknn");
    result.expected_weight_bytes = front ? 3547235328ULL : 3617473024ULL;
    for (unsigned i = 0; i < 7; ++i) {
      result.weight_parts.push_back(root / (front ? "seg0" : "seg1") /
                                    ("weights-" + std::to_string(i)));
    }
    return result;
  }
  SessionPackage result{device,       root / "llm_gemma-4-e4b-it-16384.rknn",
                        {},           root / "gemma-4-e4b-it.embed.bin",
                        vocabulary,   2560,
                        capacity,     107,
                        {1, 106, 50}, 0xff};
  result.inputs = this;
  result.expected_weight_bytes = 3000512512ULL;
  // The verified vendor stream is staged as six consecutive parts below
  // the file limit. No combined weight allocation is made on the host.
  for (unsigned i = 0; i < 6; ++i) {
    result.weight_parts.push_back(root / ("weights-" + std::to_string(i)));
  }
  return result;
}

void TextInputs::bind(rknn3_context context, rknn3_llm_param &params, RKLLMCallback &callbacks) {
  rknn3_llm_config config{};
  rknn3_input_output_num ports{};
  if (rknn3_query(context, RKNN3_QUERY_LLM_CONFIG, &config, sizeof(config)) ||
      rknn3_query(context, RKNN3_QUERY_IN_OUT_NUM, &ports, sizeof(ports)) ||
      !config.rope_cache_host_storage || config.max_ctx_len != capacity ||
      config.vocab_size != vocabulary ||
      config.embedding_dim != (stage == Stage::E4B ? 2560 : 3840) || ports.n_output != 1) {
    throw std::runtime_error("Unexpected Gemma Session configuration");
  }
  indices.clear();
  std::array<bool, 5> found{};
  for (unsigned i = 0; i < ports.n_input; ++i) {
    rknn3_tensor_attr attr{};
    attr.index = i;
    if (rknn3_query(context, RKNN3_QUERY_INPUT_ATTR, &attr, sizeof(attr))) {
      throw std::runtime_error("Cannot query Session input");
    }
    const auto pos = std::find(names.begin(), names.end(), attr.name);
    if (pos == names.end() && std::string_view(attr.name) != "per_layer_inputs") {
      continue;
    }
    auto &seen = found[pos - names.begin()];
    if (seen || attr.dtype != RKNN3_TENSOR_FLOAT16) {
      throw std::runtime_error("Invalid Gemma input port");
    }
    seen = true;
    indices.push_back(i);
  }
  if (indices.size() != names.size() + (stage == Stage::E4B) ||
      found.back() != (stage == Stage::E4B)) {
    throw std::runtime_error("Missing Gemma external inputs");
  }
  // RKCP 1.2.0 takes strlen even for one output. Keep the queried port
  // name alive until Session destruction.
  logits = {};
  if (rknn3_query(context, RKNN3_QUERY_OUTPUT_ATTR, &logits, sizeof(logits)) ||
      std::string_view(logits.name) != "output") {
    throw std::runtime_error("Unexpected Gemma logits port");
  }
  params.logits_name = logits.name;
  params.vocab_info.n_special_bos_id = 1;
  params.vocab_info.special_bos_id[0] = 2;
  callbacks.input_callback = supply;
  callbacks.input_userdata = this;
  callbacks.input_tensors_index = indices.data();
  callbacks.n_input_tensors = indices.size();
}

bool TextInputs::fill(rknn3_tensor &tensor, const LLMInputCallbackParam &request) {
  if (!tensor.attr || !tensor.mem || !tensor.mem->virt_addr || request.num_tokens <= 0 ||
      request.pos < 0 || request.pos >= int(capacity) ||
      request.num_tokens > int(capacity) - request.pos ||
      tensor.attr->dtype != RKNN3_TENSOR_FLOAT16) {
    return false;
  }
  auto *dst = static_cast<char *>(tensor.mem->virt_addr);
  const auto &attr = *tensor.attr;
  const auto tokens = static_cast<unsigned>(request.num_tokens);
  if (std::string_view(attr.name) == "per_layer_inputs") {
    if (stage != Stage::E4B || !request.tokens || attr.n_dims != 4 || attr.shape[0] != 1 ||
        attr.shape[1] < tokens || attr.shape[2] != 42 || attr.shape[3] != 256 ||
        tensor.mem->size < std::uint64_t{tokens} * row_bytes) {
      return false;
    }
    for (unsigned t = 0; t < tokens; ++t) {
      const auto id = static_cast<unsigned>(request.tokens[t]);
      if (id >= vocabulary || id == 258880 || id == 258881) {
        return false;
      }
      layers.seekg(std::uint64_t{id} * row_bytes);
      if (!layers.read(dst + t * row_bytes, row_bytes)) {
        return false;
      }
    }
    return true;
  }
  const auto it = std::find(names.begin(), names.end(), attr.name);
  if (it == names.end() || attr.n_dims != 5 || attr.shape[0] != 1 || attr.shape[2] != 1 ||
      attr.shape[4] != 16) {
    return false;
  }
  const auto &table = rotary[it - names.begin()];
  const auto width = attr.shape[3];
  const auto channels = table.size() / (capacity * 16);
  if (attr.shape[1] != channels || width < tokens || width > capacity - request.pos ||
      tensor.mem->size < channels * width * 32) {
    return false;
  }
  // NC1HWC2 stores the time axis within each block of 16 channels.
  for (unsigned c = 0; c < channels; ++c) {
    std::memcpy(dst + c * width * 32, table.data() + (c * capacity + request.pos) * 16, width * 32);
  }
  return true;
}
} // namespace specferry::rk1828::gemma4
