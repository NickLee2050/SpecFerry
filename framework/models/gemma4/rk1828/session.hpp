#pragma once

#include "devices/rk1828/session/session.hpp"

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace specferry::rk1828::gemma4 {
// Text inputs for E4B and the two-stage 12B deployments. The adapter stays alive
// through the last synchronous callback and owns all backing storage.
class TextInputs final : public SessionInputs {
public:
  enum class Stage { E4B, Front, Tail };
  enum class Deployment { Firefly, Local12B };
  explicit TextInputs(const std::filesystem::path &directory, Stage stage = Stage::E4B,
                      Deployment deployment = Deployment::Firefly);
  TextInputs(const TextInputs &) = delete;
  TextInputs &operator=(const TextInputs &) = delete;
  static void validate_prompt(const std::vector<std::int32_t> &prompt);
  void validate_prediction(std::int32_t token) const;
  SessionPackage package(const std::string &device);
  void bind(rknn3_context context, rknn3_llm_param &params, RKLLMCallback &callbacks) override;
  bool fill(rknn3_tensor &tensor, const LLMInputCallbackParam &request);

private:
  std::filesystem::path root;
  const Stage stage;
  const Deployment deployment;
  const unsigned capacity;
  std::ifstream layers;
  std::array<std::vector<std::uint16_t>, 4> rotary;
  rknn3_tensor_attr logits{};
  std::vector<std::int32_t> indices;
};
} // namespace specferry::rk1828::gemma4
