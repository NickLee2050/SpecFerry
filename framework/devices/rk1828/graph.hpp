#pragma once

#include "rknn3_api.h"

#include <cstddef>
#include <filesystem>
#include <initializer_list>
#include <map>
#include <string>
#include <vector>

namespace specferry::rk1828 {

bool same_tensor_shape(const rknn3_tensor_attr &source, const rknn3_tensor_attr &target);
bool same_tensor_layout(const rknn3_tensor_attr &source, const rknn3_tensor_attr &target);

// Fixed allocations, optionally sized for a pair of compiled shapes.
class Graph {
  static constexpr std::size_t max_ports = 128;

public:
  Graph(std::string device, const std::filesystem::path &directory,
        std::initializer_list<unsigned> allowed_input_counts, unsigned outputs,
        unsigned first_core = 0, std::size_t output_capacity = 0, bool shape_pair = false);
  ~Graph();
  Graph(const Graph &) = delete;
  Graph &operator=(const Graph &) = delete;

  rknn3_tensor &input(const std::string &name);
  rknn3_tensor &output(const std::string &name);

  std::size_t input_count() const { return inputs_.bindings.size(); }

  std::size_t allocated_bytes() const { return bytes_; }

  // Configured from the compiled graph's core count. This does not measure occupancy.
  unsigned core_mask() const { return core_mask_; }

  void sync(const rknn3_tensor &tensor, rknn3_mem_sync_mode mode);
  void sync_range(const rknn3_tensor &tensor, rknn3_mem_sync_mode mode, std::size_t offset,
                  std::size_t bytes);
  void run();
  void select_shape(unsigned id);

  // Temporary bindings apply to a single synchronous call. Each source graph must
  // retain its uploaded input or completed output until the call returns.
  struct BorrowedInput {
    const Graph *source;
    const rknn3_tensor *from;
    const rknn3_tensor *to;
  };

  void run_with_inputs(std::initializer_list<BorrowedInput> links);
  void close();

  // The bridge supplies validated, temporary input descriptors for one synchronous run.
  class RowRunner;

private:
  struct Ports {
    std::vector<rknn3_tensor_attr> attributes;
    std::vector<rknn3_tensor_attr> alternate;
    std::vector<rknn3_tensor> bindings;
    std::map<std::string, std::size_t> names;
  };

  void bind(Ports &ports, unsigned count, rknn3_query_cmd command, std::size_t minimum = 0);
  void bind_borrowed(const BorrowedInput &link, rknn3_tensor *bindings) const;
  void run(const rknn3_tensor *inputs);
  int release() noexcept;

  std::string device_;
  unsigned core_mask_{};
  rknn3_context context_{};
  bool open_ = false;
  int active_shape_ = -1;
  Ports inputs_, outputs_;
  std::vector<rknn3_tensor_mem *> allocations_;
  std::size_t bytes_ = 0;
};

} // namespace specferry::rk1828
