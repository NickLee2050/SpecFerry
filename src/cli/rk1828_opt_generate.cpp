#include "inference/generation.hpp"
#include "inference/report.hpp"
#include "inference/request.hpp"
#include "models/opt/rk1828/model.hpp"

#include <charconv>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>

int main(int argc, char **argv) {
  if (argc < 6 || argc > 8) {
    std::cerr << "Usage: specferry_rk1828_opt_generate DEVICE MODEL_DIR PROMPT_IDS MAX_NEW "
                 "OUTPUT_DIR [reset [M1_DECODE_DIR]|reuse]\n";
    return 2;
  }
  try {
    const std::string_view value = argv[4];
    unsigned maximum = 0;
    const auto [end, status] = std::from_chars(value.begin(), value.end(), maximum);
    if (status != std::errc{} || end != value.end() || maximum == 0 || maximum > 512) {
      throw std::invalid_argument("MAX_NEW must be an integer from 1 to 512");
    }
    const std::string_view mode = argc >= 7 ? argv[6] : "single";
    if (argc >= 7 && mode != "reset" && mode != "reuse") {
      throw std::invalid_argument("Expected reset or reuse");
    }
    if (argc == 8 && mode != "reset") {
      throw std::invalid_argument("An explicit M1 decode graph requires reset mode");
    }
    using specferry::rk1828::OptModel;
    auto model = std::make_unique<OptModel>(argv[1], argv[2]);
    bool switched = false;
    const auto prompts = specferry::inference::read_requests(argv[3], 50272, model->capacity());
    if ((mode == "single" && prompts.size() != 1) || maximum > model->capacity()) {
      throw std::invalid_argument("Request count or output limit exceeds the selected contract");
    }
    const std::filesystem::path output = argv[5];
    if (!std::filesystem::create_directory(output)) {
      throw std::invalid_argument("Use a new output directory");
    }
    const auto reset = [&]() {
      if (switched) {
        model->close();
        model = std::make_unique<OptModel>(argv[1], argv[2]);
        switched = false;
      }
      model->reset();
    };
    const auto consume = [&](std::int32_t token) {
      if (argc == 8 && !switched) {
        model = model->switch_to_decode(argv[1], argv[7]);
        switched = true;
      }
      model->consume(token);
    };
    specferry::inference::GenerationHistory history;
    for (std::size_t turn = 0; turn < prompts.size(); ++turn) {
      auto directory = output;
      if (mode != "single") {
        directory /= std::to_string(turn);
        std::filesystem::create_directory(directory);
      }
      const auto generation = specferry::inference::generate_tokens(
          {50272, model->capacity(), 2, 2},
          {reset, consume, [&]() { return model->predict(); },
           [&](const auto &tokens) { model->prefill(tokens); }},
          prompts[turn], maximum, {}, {}, mode == "reuse" ? &history : nullptr);
      model->snapshot(directory);
      std::ofstream report(directory / "generation.json");
      report.exceptions(std::ios::badbit | std::ios::failbit);
      report << '{';
      specferry::inference::write_generation(report, generation);
      report << "}\n";
      report.close();
    }
    model->close();
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
