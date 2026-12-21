#include "models/qwen4/rk1828/delta_m1.hpp"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>

namespace specferry::models::qwen4::rk1828 {
namespace {

using Shape = DeltaM1Shape;
constexpr float epsilon = 1e-6f;

float sigmoid(float value) { return 1.f / (1.f + std::exp(-value)); }

float softplus(float value) {
  return std::fmax(value, 0.f) + std::log1p(std::exp(-std::abs(value)));
}

void normalize(float *head, float scale) {
  const float square_sum = std::inner_product(head, head + Shape::head_width, head, 0.f);
  const float multiplier = scale / std::sqrt(square_sum + epsilon);
  for (std::size_t index = 0; index < Shape::head_width; ++index) {
    head[index] *= multiplier;
  }
}

void validate(const float *projection, std::size_t projection_count, const DeltaM1State &state,
              float *output, std::size_t output_count) {
  if (projection == nullptr || output == nullptr || projection_count != Shape::projection_width ||
      state.convolution.size() != Shape::convolution_elements ||
      state.recurrent.size() != Shape::recurrent_elements || output_count != Shape::value_width) {
    throw std::invalid_argument("Unexpected Qwen4 M1 DeltaNet buffer length");
  }
}

// Each key head owns its two value heads and the corresponding three
// disjoint Q/K/V channel ranges, including all convolution taps. There is no
// partial reduction across workers. The FP32 update order stays unchanged.
struct HeadTask {
  const DeltaM1Weights &weights;
  const float *projection;
  DeltaM1State &state;
  float *output;

  void run(std::size_t rank, std::size_t count) const noexcept {
    const auto key_heads = Shape::query_key_heads / count;
    const auto first_key = rank * key_heads;
    const auto value_heads = Shape::value_heads / count;
    const auto first_value = rank * value_heads;
    std::array<float, Shape::convolution_channels> filtered;
    auto filter = [&](std::size_t first, std::size_t channels) {
      for (std::size_t channel = first; channel < first + channels; ++channel) {
        auto *history = state.convolution.data() + channel * Shape::convolution_taps;
        const auto *kernel = weights.convolution.data() + channel * Shape::convolution_taps;
        for (std::size_t tap = 1; tap < Shape::convolution_taps; ++tap) {
          history[tap - 1] = history[tap];
        }
        history[Shape::convolution_taps - 1] = projection[channel];
        const float value =
            std::inner_product(history, history + Shape::convolution_taps, kernel, 0.f);
        filtered[channel] = value * sigmoid(value);
      }
    };
    if (count == 1) {
      filter(0, Shape::convolution_channels);
    } else {
      filter(first_key * Shape::head_width, key_heads * Shape::head_width);
      filter(Shape::query_key_width + first_key * Shape::head_width, key_heads * Shape::head_width);
      filter(2 * Shape::query_key_width + first_value * Shape::head_width,
             value_heads * Shape::head_width);
    }
    const float query_scale = 1.f / std::sqrt(static_cast<float>(Shape::head_width));
    for (std::size_t head = first_key; head < first_key + key_heads; ++head) {
      normalize(filtered.data() + head * Shape::head_width, query_scale);
      normalize(filtered.data() + Shape::query_key_width + head * Shape::head_width, 1.f);
    }

    const auto *output_gate = projection + Shape::convolution_channels;
    const auto *projected_a = output_gate + Shape::value_width;
    const auto *projected_b = projected_a + Shape::value_heads;
    constexpr auto value_heads_per_key_head = Shape::value_heads / Shape::query_key_heads;
    std::fill_n(output + first_value * Shape::head_width, value_heads * Shape::head_width, 0.f);
    for (std::size_t head = first_value; head < first_value + value_heads; ++head) {
      const auto *query = filtered.data() + head / value_heads_per_key_head * Shape::head_width;
      const auto *key = query + Shape::query_key_width;
      const auto *value = filtered.data() + 2 * Shape::query_key_width + head * Shape::head_width;
      const auto *gate = output_gate + head * Shape::head_width;
      const float beta = sigmoid(projected_b[head]);
      const float decay = std::exp(-std::exp(weights.a_log[head]) *
                                   softplus(projected_a[head] + weights.dt_bias[head]));

      auto *plane = state.recurrent.data() + head * Shape::head_width * Shape::head_width;
      std::array<float, Shape::head_width> old_value{};
      for (std::size_t i = 0; i < Shape::head_width; ++i) {
        auto *row = plane + i * Shape::head_width;
        for (std::size_t j = 0; j < Shape::head_width; ++j) {
          row[j] *= decay;
          old_value[j] += row[j] * key[i];
        }
      }

      // Form the rank-one update from the decayed state, then read the updated state.
      std::array<float, Shape::head_width> delta;
      for (std::size_t j = 0; j < Shape::head_width; ++j) {
        delta[j] = (value[j] - old_value[j]) * beta;
      }
      auto *result = output + head * Shape::head_width;
      for (std::size_t i = 0; i < Shape::head_width; ++i) {
        auto *row = plane + i * Shape::head_width;
        for (std::size_t j = 0; j < Shape::head_width; ++j) {
          row[j] += key[i] * delta[j];
          result[j] += row[j] * query[i];
        }
      }
      const float square_sum = std::inner_product(result, result + Shape::head_width, result, 0.f);
      const float norm = 1.f / std::sqrt(square_sum / Shape::head_width + epsilon);
      for (std::size_t j = 0; j < Shape::head_width; ++j) {
        const auto activation = sigmoid(gate[j]);
        const auto gain =
            weights.gate == DeltaM1Weights::Gate::Silu ? gate[j] * activation : activation;
        result[j] = result[j] * norm * weights.norm[j] * gain;
      }
    }
  }
};

} // namespace

struct DeltaM1Team::Impl {
  explicit Impl(std::size_t count) : count(count) {
    if (count != 2 && count != 4) {
      throw std::invalid_argument("Use two or four total DeltaNet threads");
    }
    try {
      for (std::size_t index = 1; index < count; ++index) {
        helpers[index - 1] = std::thread([this, index] { serve(index); });
      }
    } catch (...) {
      stop();
      throw;
    }
  }

  ~Impl() { stop(); }

  void stop() {
    {
      std::lock_guard lock(mutex);
      stopping = true;
    }
    ready.notify_all();
    for (auto &helper : helpers) {
      if (helper.joinable()) {
        helper.join();
      }
    }
  }

  void serve(std::size_t index) {
    std::size_t seen = 0;
    std::unique_lock lock(mutex);
    for (;;) {
      ready.wait(lock, [&] { return stopping || sequence != seen; });
      if (stopping) {
        return;
      }
      seen = sequence;
      const auto *task = current;
      lock.unlock();
      task->run(index, count);
      lock.lock();
      if (--pending == 0) {
        finished.notify_one();
      }
    }
  }

  void submit(const HeadTask &task) {
    std::unique_lock lock(mutex);
    if (current || stopping) {
      throw std::logic_error("Concurrent DeltaNet Decode submission");
    }
    // The task borrows the caller's arrays only until the last helper returns.
    current = &task;
    pending = count - 1;
    ++sequence;
    lock.unlock();
    ready.notify_all();
    task.run(0, count);
    lock.lock();
    finished.wait(lock, [&] { return pending == 0; });
    current = nullptr;
  }

  const std::size_t count;
  std::array<std::thread, 3> helpers;
  std::mutex mutex;
  std::condition_variable ready;
  std::condition_variable finished;
  const HeadTask *current = nullptr;
  std::size_t sequence = 0;
  std::size_t pending = 0;
  bool stopping = false;
};

DeltaM1Team::DeltaM1Team(std::size_t threads) : impl_(std::make_unique<Impl>(threads)) {}

DeltaM1Team::~DeltaM1Team() = default;

void DeltaM1Team::advance(const DeltaM1Weights &weights, const float *projection,
                          std::size_t projection_count, DeltaM1State &state, float *output,
                          std::size_t output_count) {
  validate(projection, projection_count, state, output, output_count);
  impl_->submit({weights, projection, state, output});
}

void advance_delta_m1(const DeltaM1Weights &weights, const float *projection,
                      std::size_t projection_count, DeltaM1State &state, float *output,
                      std::size_t output_count) {
  validate(projection, projection_count, state, output, output_count);
  HeadTask{weights, projection, state, output}.run(0, 1);
}

void advance_delta_m1(const DeltaM1Weights &weights, const std::vector<float> &projection,
                      DeltaM1State &state, std::vector<float> &output) {
  advance_delta_m1(weights, projection.data(), projection.size(), state, output.data(),
                   output.size());
}

} // namespace specferry::models::qwen4::rk1828
