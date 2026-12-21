#include "models/qwen4/rk1828/delta_m1.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using specferry::models::qwen4::rk1828::advance_delta_m1;
using specferry::models::qwen4::rk1828::DeltaM1Shape;
using specferry::models::qwen4::rk1828::DeltaM1State;
using specferry::models::qwen4::rk1828::DeltaM1Weights;
using Shape = DeltaM1Shape;
using Path = std::filesystem::path;

void require(bool condition, const char *message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void require_close(float actual, double expected, const char *message) {
  require(std::abs(actual - expected) < 1e-6, message);
}

void check_grouped_recurrent_update(bool silu = false) {
  DeltaM1Weights weights{};
  if (silu) {
    weights.gate = DeltaM1Weights::Gate::Silu;
  }
  weights.norm.fill(1.f);
  for (std::size_t channel = 0; channel < Shape::convolution_channels; ++channel) {
    weights.convolution[channel * Shape::convolution_taps + Shape::convolution_taps - 1] = 1.f;
  }
  std::vector<float> projection(Shape::projection_width);
  std::vector<float> output(Shape::value_width, 9.f);
  DeltaM1State state;

  constexpr std::size_t key_head = 3;
  constexpr std::size_t key_coordinate = 17;
  constexpr std::size_t value_coordinate = 5;
  constexpr std::size_t query_index = key_head * Shape::head_width + key_coordinate;
  constexpr std::size_t key_index = Shape::query_key_width + query_index;
  constexpr std::size_t value_gate = Shape::convolution_channels;
  constexpr std::size_t decay_projection = value_gate + Shape::value_width;
  constexpr std::size_t beta_projection = decay_projection + Shape::value_heads;
  projection[query_index] = 2.f;
  projection[key_index] = 3.f;
  state.convolution[query_index * Shape::convolution_taps + 2] = 5.f;

  const auto sigmoid = [](double value) { return 1.0 / (1.0 + std::exp(-value)); };
  const double projected_query = 2.0 * sigmoid(2.0);
  const double projected_key = 3.0 * sigmoid(3.0);
  const double query =
      projected_query / std::sqrt((projected_query * projected_query + 1e-6) * Shape::head_width);
  const double key = projected_key / std::sqrt(projected_key * projected_key + 1e-6);

  constexpr std::size_t first_value_head = 2 * key_head;
  constexpr std::size_t group_size = 2;
  double expected_state[group_size] = {0.25, -0.125};
  for (std::size_t offset = 0; offset < group_size; ++offset) {
    const auto head = first_value_head + offset;
    const auto coordinate = head * Shape::head_width + value_coordinate;
    projection[2 * Shape::query_key_width + coordinate] = offset == 0 ? 1.f : -0.75f;
    projection[value_gate + coordinate] = offset == 0 ? -0.5f : 0.25f;
    projection[decay_projection + head] = offset == 0 ? 0.f : 0.5f;
    projection[beta_projection + head] = offset == 0 ? 0.5f : -0.25f;
    state.recurrent[(head * Shape::head_width + key_coordinate) * Shape::head_width +
                    value_coordinate] = static_cast<float>(expected_state[offset]);
  }

  for (unsigned step = 0; step < 2; ++step) {
    advance_delta_m1(weights, projection, state, output);
    for (std::size_t offset = 0; offset < group_size; ++offset) {
      const auto head = first_value_head + offset;
      const auto coordinate = head * Shape::head_width + value_coordinate;
      const double projected_value = projection[2 * Shape::query_key_width + coordinate];
      const double value = projected_value * sigmoid(projected_value);
      const double decay = sigmoid(-projection[decay_projection + head]);
      const double beta = sigmoid(projection[beta_projection + head]);
      const double decayed_state = expected_state[offset] * decay;
      expected_state[offset] = decayed_state + key * beta * (value - key * decayed_state);
      const double raw_output = expected_state[offset] * query;
      const double expected_output = raw_output /
                                     std::sqrt(raw_output * raw_output / Shape::head_width + 1e-6) *
                                     sigmoid(projection[value_gate + coordinate]) *
                                     (silu ? projection[value_gate + coordinate] : 1.);
      require_close(
          state.recurrent[(head * Shape::head_width + key_coordinate) * Shape::head_width +
                          value_coordinate],
          expected_state[offset], "Incorrect grouped recurrent update");
      require_close(output[coordinate], expected_output, "Incorrect gated mixer output");
    }
    require(output[0] == 0.f, "Unrelated head retained stale output");
    require(state.convolution[query_index * Shape::convolution_taps + 3] == 2.f,
            "Convolution did not insert the newest projection");
    require(state.convolution[query_index * Shape::convolution_taps + 1 - step] == 5.f,
            "Convolution history did not advance");
  }

  const auto saved_state = state.recurrent;
  const auto saved_history = state.convolution;
  output.pop_back();
  try {
    advance_delta_m1(weights, projection, state, output);
    throw std::runtime_error("Invalid mixer output length was accepted");
  } catch (const std::invalid_argument &) {
    require(state.recurrent == saved_state && state.convolution == saved_history,
            "Invalid buffer modified state");
  }
}

template <typename Value> std::vector<Value> read(const Path &path, std::size_t count) {
  if (std::filesystem::file_size(path) != count * sizeof(Value)) {
    throw std::runtime_error("Unexpected archived fixture length: " + path.string());
  }
  std::vector<Value> data(count);
  std::ifstream input(path, std::ios::binary);
  input.exceptions(std::ios::failbit | std::ios::badbit);
  input.read(reinterpret_cast<char *>(data.data()), data.size() * sizeof(Value));
  return data;
}

template <typename Array> void load_bf16(const Path &path, Array &values) {
  const auto bits = read<std::uint16_t>(path, values.size());
  for (std::size_t index = 0; index < bits.size(); ++index) {
    const std::uint32_t expanded = static_cast<std::uint32_t>(bits[index]) << 16;
    std::memcpy(&values[index], &expanded, sizeof(expanded));
  }
}

float decode_fp16(std::uint16_t bits) {
  const auto exponent = (bits >> 10) & 31;
  const auto fraction = bits & 1023;
  require(exponent != 31, "Non-finite archived FP16 value");
  const float value = exponent ? std::ldexp(static_cast<float>(fraction + 1024), exponent - 25)
                               : std::ldexp(static_cast<float>(fraction), -24);
  return bits & 0x8000 ? -value : value;
}

void check_archived_tensor(const std::vector<float> &actual, const Path &golden) {
  const auto expected = read<float>(golden, actual.size());
  double difference = 0.0;
  double magnitude = 0.0;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    const double error = static_cast<double>(actual[i]) - expected[i];
    difference += error * error;
    magnitude += static_cast<double>(expected[i]) * expected[i];
  }
  const double relative_error = std::sqrt(difference / magnitude);
  if (!(relative_error < 2e-6)) {
    throw std::runtime_error("Archived FP32 mismatch for " + golden.string() + ": " +
                             std::to_string(relative_error));
  }
  std::cout << golden.filename().string() << " relative L2 = " << relative_error << '\n';
}

void check_archived_w8a16_projection(const Path &root) {
  const auto split = root / "delta-fp32-host";
  const auto fixture = root / "layer0-state-probe/delta";
  const auto golden = split / "w8a16-host-warm";
  DeltaM1Weights weights;
  load_bf16(split / "weights/conv1d.weight.bf16", weights.convolution);
  load_bf16(split / "weights/dt_bias.bf16", weights.dt_bias);
  load_bf16(split / "weights/A_log.bf16", weights.a_log);
  load_bf16(split / "weights/norm.weight.bf16", weights.norm);
  DeltaM1State state;
  const auto convolution =
      read<std::uint16_t>(fixture / "past_convolution.f16", Shape::convolution_elements);
  for (std::size_t i = 0; i < convolution.size(); ++i) {
    state.convolution[i] = decode_fp16(convolution[i]);
  }
  state.recurrent = read<float>(fixture / "past_recurrent.f32", Shape::recurrent_elements);
  const auto projection =
      read<float>(split / "w8a16-board/projection.f32", Shape::projection_width);
  std::vector<float> output(Shape::value_width);
  advance_delta_m1(weights, projection, state, output);
  check_archived_tensor(output, golden / "pre_output_projection.f32");
  check_archived_tensor(state.convolution, golden / "convolution.f32");
  check_archived_tensor(state.recurrent, golden / "recurrent.f32");
}
} // namespace

int main(int argc, char **argv) {
  try {
    check_grouped_recurrent_update();
    check_grouped_recurrent_update(true);
    if (argc == 2) {
      check_archived_w8a16_projection(argv[1]);
    } else {
      require(argc == 1, "Expected at most one Qwen4 probe cache directory");
    }
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
