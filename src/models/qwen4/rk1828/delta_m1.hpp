#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <vector>

namespace specferry::models::qwen4::rk1828 {

// Qwen4-9B-A3B and Qwen3.5-9B share this shape, but use different output gates.
struct DeltaM1Shape {
  static constexpr std::size_t query_key_heads = 16;
  static constexpr std::size_t value_heads = 32;
  static constexpr std::size_t head_width = 128;
  static constexpr std::size_t convolution_taps = 4;
  static constexpr std::size_t query_key_width = query_key_heads * head_width;
  static constexpr std::size_t value_width = value_heads * head_width;
  static constexpr std::size_t convolution_channels = 2 * query_key_width + value_width;
  static constexpr std::size_t projection_width =
      convolution_channels + value_width + 2 * value_heads;
  static constexpr std::size_t convolution_elements = convolution_channels * convolution_taps;
  static constexpr std::size_t recurrent_elements = value_heads * head_width * head_width;
};

struct DeltaM1Weights {
  enum class Gate { Sigmoid, Silu };
  std::array<float, DeltaM1Shape::convolution_elements> convolution;
  std::array<float, DeltaM1Shape::value_heads> dt_bias;
  std::array<float, DeltaM1Shape::value_heads> a_log;
  std::array<float, DeltaM1Shape::head_width> norm;
  Gate gate = Gate::Sigmoid;
};

struct DeltaM1State {
  // Convolution is [channel, tap], oldest sample first. Recurrent is [value head,
  // key coordinate, value coordinate]. Both are contiguous row-major FP32.
  std::vector<float> convolution = std::vector<float>(DeltaM1Shape::convolution_elements);
  std::vector<float> recurrent = std::vector<float>(DeltaM1Shape::recurrent_elements);
};

// Projection order is Q, K, V, output gate, A and B. Write the gated mixer
// vector before the output projection into the caller's value_width buffer.
// Update the caller's state in place, after checking all buffer lengths.
// The projection, state and output buffers must be disjoint.
void advance_delta_m1(const DeltaM1Weights &weights, const float *projection,
                      std::size_t projection_count, DeltaM1State &state, float *output,
                      std::size_t output_count);
void advance_delta_m1(const DeltaM1Weights &weights, const std::vector<float> &projection,
                      DeltaM1State &state, std::vector<float> &output);

// One synchronous Decode call at a time, including the calling thread.
// Helpers own no graph handles and sleep between submissions.
class DeltaM1Team {
public:
  explicit DeltaM1Team(std::size_t threads);
  ~DeltaM1Team();
  DeltaM1Team(const DeltaM1Team &) = delete;
  DeltaM1Team &operator=(const DeltaM1Team &) = delete;

  void advance(const DeltaM1Weights &weights, const float *projection, std::size_t projection_count,
               DeltaM1State &state, float *output, std::size_t output_count);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace specferry::models::qwen4::rk1828
