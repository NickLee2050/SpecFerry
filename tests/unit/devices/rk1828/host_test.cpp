#include "devices/rk1828/generation.hpp"
#include "devices/rk1828/phase_timing.hpp"
#include "devices/rk1828/tensor_error.hpp"
#include "devices/rk1828/tensor_io.hpp"
#include "inference/generation.hpp"
#include "rknn3_api.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace {
using namespace specferry::rk1828;

void require(bool valid, const char *what) {
  if (!valid) {
    throw std::runtime_error(what);
  }
}

template <class Action> void rejects(Action action) {
  try {
    action();
  } catch (const std::exception &) {
    return;
  }
  throw std::runtime_error("Unexpected acceptance");
}

void tensor_contracts() {
  std::array<std::uint16_t, 8> storage{};
  rknn3_tensor_attr attributes{};
  rknn3_tensor_mem memory{};
  rknn3_tensor tensor{};
  tensor.attr = &attributes;
  tensor.mem = &memory;
  memory.size = sizeof(storage);
  memory.virt_addr = storage.data();
  attributes.n_elems = 6;
  attributes.dtype = RKNN3_TENSOR_FLOAT16;
  attributes.qnt_type = RKNN3_TENSOR_QNT_NONE;
  attributes.n_dims = attributes.n_stride = 2;
  attributes.shape[0] = 2;
  attributes.shape[1] = 3;
  attributes.stride[0] = 3;
  attributes.stride[1] = 1;
  require_port(tensor, 6, RKNN3_TENSOR_FLOAT16);
  attributes.stride[0] = 4;
  rejects([&] { require_port(tensor, 6, RKNN3_TENSOR_FLOAT16); });
  attributes.stride[0] = 3;
  memory.size = 10;
  rejects([&] { require_port(tensor, 6, RKNN3_TENSOR_FLOAT16); });
  require(float_to_fp16(1.5f) == 0x3e00 && fp16_to_float(0xbe00) == -1.5f, "FP16 encoding");
  const std::uint16_t left[]{0, 0x3c00}, right[]{0x8000, 0x4000};
  TensorError errors;
  errors.compare(left, right, 2);
  require(errors.changed == 2 && errors.peak == 1 && errors.relative_l2() == 1,
          "Bitwise inequality and L2 must be independent");
  const auto nonfinite = std::numeric_limits<float>::quiet_NaN();
  rejects([&] { errors.compare(&nonfinite, &nonfinite, 1); });
}

void requests() {
  using namespace specferry::inference;
  GenerationPolicy policy{8, 4, 0, 7, {6}};
  int consumed = 0;
  const GenerationExecutor executor{[&] { consumed = 0; }, [&](int) { ++consumed; },
                                    [&] { return consumed == 3 ? 6 : 4; }};
  const auto request = generate_tokens(policy, executor, {1, 2}, 128);
  require(request.stop_reason == "eos" && request.tokens.size() == 2 && consumed == 3,
          "Chat EOS was consumed");
  const auto full = generate_tokens(policy, executor, {1, 2, 3, 4}, 128);
  require(full.stop_reason == "capacity" && full.tokens.size() == 1 && full.consumed == 4,
          "A full context still returns its first prediction");
  policy.turn_end = 8;
  rejects([&] { generate_tokens(policy, executor, {2}, 1); });

  Generation record;
  record.first_token_seconds = 1;
  record.total_seconds = 2;
  record.stop_reason = "eos";
  record.tokens = {4, 6};
  std::ostringstream text;
  write_request(text, 7, 2, 64, record);
  require(text.str().find("request=7 input_tokens=64\nrepeat=2 output_tokens=2") == 0 &&
              text.str().find("post_first_tok_s=1.") != std::string::npos &&
              text.str().find("ids 4 6\nstop_reason=eos") != std::string::npos,
          "Unexpected request report");
  record.tokens = {6};
  std::ostringstream single;
  write_request(single, 1, 1, 64, record);
  require(single.str().find("post_first_tok_s") == std::string::npos,
          "One output has no Decode rate");
  PhaseTiming timing;
  int executed = 0;
  timing.measure(false, PhaseTiming::Head, [&] { ++executed; });
  timing.measure(true, PhaseTiming::Head, [&] { ++executed; });
  require(executed == 2 && timing.calls[PhaseTiming::Head] == 1,
          "Profiling must execute each operation exactly once");
}
} // namespace

int main() try {
  tensor_contracts();
  requests();
  return 0;
} catch (const std::exception &error) {

  std::cerr << error.what() << '\n';
  return 1;
}
