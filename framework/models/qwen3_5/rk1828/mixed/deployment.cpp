#include "models/qwen3_5/rk1828/mixed/deployment.hpp"
#include "models/qwen3_5/rk1828/mixed/plan.hpp"

#include <cstddef>
#include <cstdint>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>

namespace specferry::rk1828::qwen35::mixed {
namespace {
using Files = std::set<std::string>;

Files package_files() {
  Files files;
  const auto add = [&](const std::string &name) {
    const auto directory = "n1/" + name;
    files.insert(directory + "/model.rknn");
    files.insert(directory + "/model.weight");
  };
  for (const auto *name : {"lookup", "head", "embed", "decoder"}) {
    add(name);
  }
  for (unsigned group = 0; group < groups; ++group) {
    add("causal" + std::to_string(group));
    for (unsigned i = 0; i + 1 < layers_per_group; ++i) {
      const auto suffix = std::to_string(group * layers_per_group + i);
      add("front" + suffix);
      add("tail" + suffix);
    }
  }
  return files;
}

void verify_checks(const Deployment &deployment, Files expected) {
  std::ifstream input(deployment.records / "models.ok");
  std::string line;
  while (std::getline(input, line)) {
    if (line.size() <= 4 || line.compare(line.size() - 4, 4, ": OK") != 0 ||
        !expected.erase(line.substr(0, line.size() - 4))) {
      throw std::invalid_argument("Unexpected mixed model verification record");
    }
  }
  if (!input.eof() || !expected.empty()) {
    throw std::invalid_argument("Incomplete mixed model deployment verification");
  }
}

// Match the original board-side GNU stat -c "%s %y %i %n" deployment record.
// Never open a path supplied by metadata before matching it to this package.
std::size_t verify_metadata(const Deployment &deployment, const std::string &record,
                            Files expected) {
  std::ifstream input(deployment.records / record);
  std::size_t constants = 0;
  std::string line;
  while (std::getline(input, line)) {
    const auto name = line.substr(line.find_last_of(' ') + 1);
    if (!expected.erase(name)) {
      throw std::invalid_argument("Unexpected or duplicate path in " + record);
    }
    const auto file = deployment.root / name;
    struct stat info = {};
    std::tm local{};
    if (lstat(file.c_str(), &info) != 0 || !S_ISREG(info.st_mode) || info.st_size <= 0 ||
        !localtime_r(&info.st_mtim.tv_sec, &local)) {
      throw std::runtime_error("Missing or invalid deployed file " + name);
    }
    std::ostringstream actual;
    actual << info.st_size << ' ' << std::put_time(&local, "%Y-%m-%d %H:%M:%S.") << std::setw(9)
           << std::setfill('0') << info.st_mtim.tv_nsec << std::put_time(&local, " %z ")
           << info.st_ino << ' ' << name;
    if (actual.str() != line) {
      throw std::runtime_error("Mixed package changed since deployment: " + name);
    }
    if (file.extension() == ".weight" || name == "embedding.bin") {
      if (static_cast<std::size_t>(info.st_size) > (1ULL << 30) - constants) {
        throw std::invalid_argument("Oversized mixed package constants");
      }
      constants += info.st_size;
    }
  }
  if (!input.eof() || !expected.empty()) {
    throw std::invalid_argument("Incomplete mixed package metadata in " + record);
  }
  return constants;
}

void verify_costs(const Deployment &deployment, std::size_t weights) {
  // Only the two streamed lookup tiles are resident, on the host and device.
  constexpr auto tiles = 2ULL * (1024 + 128) * width * sizeof(std::uint16_t);
  std::ifstream input(deployment.records / "budget");
  std::size_t reported;
  std::string variant;
  char separator;
  if (!(input >> variant >> reported >> separator) || variant != "causal" || separator != '[' ||
      reported != weights || weights + tiles > (1ULL << 30)) {
    throw std::invalid_argument("Unverified mixed package weights or constant payload overflow");
  }
  for (unsigned core = 0; core < 8; ++core) {
    std::size_t cost;
    const auto limit = (core == 0 ? 480u : 180u) << 20;
    if (!(input >> cost >> separator) || separator != (core == 7 ? ']' : ',') || !cost ||
        cost > limit) {
      throw std::invalid_argument("Invalid mixed graph budget for core " + std::to_string(core));
    }
  }
  if (!(input >> std::ws).eof()) {
    throw std::invalid_argument("Unexpected trailing mixed graph budget");
  }
}
} // namespace

void verify_deployment(const Deployment &deployment) {
  const auto files = package_files();
  verify_checks(deployment, files);
  verify_costs(deployment, verify_metadata(deployment, "models.meta", files));
  if (verify_metadata(deployment, "embedding.meta", {"embedding.bin"}) !=
      std::size_t(vocabulary) * width * sizeof(std::uint16_t)) {
    throw std::invalid_argument("Unexpected mixed embedding size");
  }
}
} // namespace specferry::rk1828::qwen35::mixed
