#include "devices/rk1828/bridge_error.hpp"
#include "models/qwen4/rk1828/delta_m1.hpp"
#include "models/qwen4/rk1828/delta_m1_c_api.h"

#include <algorithm>
#include <memory>
#include <stdexcept>

using specferry::models::qwen4::rk1828::advance_delta_m1;
using specferry::models::qwen4::rk1828::DeltaM1Shape;
using specferry::models::qwen4::rk1828::DeltaM1State;
using specferry::models::qwen4::rk1828::DeltaM1Team;
using specferry::models::qwen4::rk1828::DeltaM1Weights;
using specferry::rk1828::invoke_bridge;

struct SpecFerryQwen4DeltaM1 {
  DeltaM1Weights weights;
  DeltaM1State state;
};

int specferry_qwen4_delta_open(const float *weights, size_t count, SpecFerryQwen4DeltaM1 **model,
                               char *error) {
  *model = nullptr;
  return invoke_bridge(error, [&] {
    constexpr size_t expected = DeltaM1Shape::convolution_elements + 2 * DeltaM1Shape::value_heads +
                                DeltaM1Shape::head_width;
    if (count != expected) {
      throw std::invalid_argument("Unexpected Qwen4 DeltaNet weight count");
    }
    auto result = std::make_unique<SpecFerryQwen4DeltaM1>();
    auto &packed = result->weights;
    std::copy_n(weights, packed.convolution.size(), packed.convolution.begin());
    weights += packed.convolution.size();
    std::copy_n(weights, packed.dt_bias.size(), packed.dt_bias.begin());
    weights += packed.dt_bias.size();
    std::copy_n(weights, packed.a_log.size(), packed.a_log.begin());
    weights += packed.a_log.size();
    std::copy_n(weights, packed.norm.size(), packed.norm.begin());
    *model = result.release();
  });
}

int specferry_qwen35_9b_delta_open(const float *weights, size_t count,
                                   SpecFerryQwen4DeltaM1 **model, char *error) {
  const int status = specferry_qwen4_delta_open(weights, count, model, error);
  if (status == 0) {
    (*model)->weights.gate = DeltaM1Weights::Gate::Silu;
  }
  return status;
}

void specferry_qwen4_delta_reset(SpecFerryQwen4DeltaM1 *model) {
  std::fill(model->state.convolution.begin(), model->state.convolution.end(), 0.f);
  std::fill(model->state.recurrent.begin(), model->state.recurrent.end(), 0.f);
}

int specferry_qwen4_delta_restore(SpecFerryQwen4DeltaM1 *model, const float *convolution,
                                  size_t convolution_count, const float *recurrent,
                                  size_t recurrent_count, char *error) {
  return invoke_bridge(error, [&] {
    if (convolution_count != model->state.convolution.size() ||
        recurrent_count != model->state.recurrent.size()) {
      throw std::invalid_argument("Unexpected Qwen4 DeltaNet state count");
    }
    std::copy_n(convolution, convolution_count, model->state.convolution.begin());
    std::copy_n(recurrent, recurrent_count, model->state.recurrent.begin());
  });
}

int specferry_qwen4_delta_snapshot(const SpecFerryQwen4DeltaM1 *model, float *convolution,
                                   size_t convolution_count, float *recurrent,
                                   size_t recurrent_count, char *error) {
  return invoke_bridge(error, [&] {
    if (!model || !convolution || !recurrent ||
        convolution_count != model->state.convolution.size() ||
        recurrent_count != model->state.recurrent.size()) {
      throw std::invalid_argument("Invalid Qwen4 DeltaNet snapshot buffers");
    }
    const auto &state = model->state;
    std::copy(state.convolution.begin(), state.convolution.end(), convolution);
    std::copy(state.recurrent.begin(), state.recurrent.end(), recurrent);
  });
}

int specferry_qwen4_delta_advance(SpecFerryQwen4DeltaM1 *model, const float *projection,
                                  size_t projection_count, float *output, size_t output_count,
                                  char *error) {
  return invoke_bridge(error, [&] {
    advance_delta_m1(model->weights, projection, projection_count, model->state, output,
                     output_count);
  });
}

void specferry_qwen4_delta_close(SpecFerryQwen4DeltaM1 *model) { delete model; }

struct SpecFerryQwen4DeltaTeam {
  explicit SpecFerryQwen4DeltaTeam(size_t threads) : team(threads) {}

  DeltaM1Team team;
};

int specferry_qwen4_delta_team_open(size_t threads, SpecFerryQwen4DeltaTeam **team, char *error) {
  return invoke_bridge(error, [&] {
    if (!team) {
      throw std::invalid_argument("Missing DeltaNet team handle");
    }
    *team = nullptr;
    *team = new SpecFerryQwen4DeltaTeam(threads);
  });
}

int specferry_qwen4_delta_team_advance(SpecFerryQwen4DeltaTeam *team, SpecFerryQwen4DeltaM1 *model,
                                       const float *projection, size_t projection_count,
                                       float *output, size_t output_count, char *error) {
  return invoke_bridge(error, [&] {
    if (!team || !model) {
      throw std::invalid_argument("Missing DeltaNet team or layer");
    }
    team->team.advance(model->weights, projection, projection_count, model->state, output,
                       output_count);
  });
}

void specferry_qwen4_delta_team_close(SpecFerryQwen4DeltaTeam *team) { delete team; }
