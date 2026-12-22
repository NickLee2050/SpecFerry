#pragma once

#include "devices/np101/api/context.hpp"
#include "devices/np101/api/kv_cache.hpp"
#include "devices/np101/api/tensor.hpp"
#include "devices/np101/api/weights.hpp"
#include "models/qwen3_5/config.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace specferry::np101 {
class WeightBank;
}

namespace specferry::models::qwen3_5 {
struct CompiledBlock;

// Configured Qwen attention mixer, excluding the decoder residual. Input norm may
// be fused into the projection graph; otherwise the caller supplies normalized input.
// A single sequence owns one fixed-capacity KV allocation. Context outlives it.
// Calls are synchronous; reset changes the valid prefix without clearing
// storage. A failed SDK step invalidates the instance, which must be recreated.
using np101::Context;
using np101::TensorBinding;
using np101::WeightStore;

class Attention {
public:
  Attention(Context &context, const WeightStore &weights, const Config &config, unsigned layer);
  Attention(Context &context, const WeightStore &weights, const Config &config, unsigned layer,
            TensorBinding input, TensorBinding output, np101::WeightBank *shared_weights = nullptr,
            bool shared_fcl_projections = false,
            np101::KvWriteMode kv_write_mode = np101::KvWriteMode::CopyGraph,
            bool fuse_input_norm = false);
  ~Attention();
  Attention(const Attention &) = delete;
  Attention &operator=(const Attention &) = delete;

  void step(const std::vector<std::uint8_t> &hidden_fp16);
  void step();
  void enable_block_prefill(Context &context, const CompiledBlock &artifact);
  std::vector<std::uint8_t> prefill_block(const std::vector<std::uint8_t> &hidden_fp16);
  void reset();
  unsigned length() const;
  std::size_t kv_revalidations() const;
  std::vector<std::uint8_t> read(const std::string &name,
                                 np101::TensorReadback method = np101::TensorReadback::SdkCopy);
  void close();

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace specferry::models::qwen3_5
