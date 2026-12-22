#include "devices/rk1828/graph/graph.hpp"
#include "rknn3_api.h"

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
using specferry::rk1828::Graph;

struct Mock {
  unsigned cores = 1;
  unsigned calls = 0;
  bool fail = false;
  const rknn3_tensor_mem *expected[2]{};
} sdk;

void require(bool ok, const char *message) {
  if (!ok) {
    throw std::runtime_error(message);
  }
}

struct Fixture {
  std::filesystem::path directory;

  Fixture() {
    auto pattern = (std::filesystem::temp_directory_path() / "specferry-link-XXXXXX").string();
    require(mkdtemp(pattern.data()) != nullptr, "could not create temporary model directory");
    directory = pattern;
    std::ofstream(directory / "model.rknn").put('m');
    std::ofstream(directory / "model.weight").put('w');
  }

  ~Fixture() {
    std::error_code ignored;
    std::filesystem::remove_all(directory, ignored);
  }
};

void check_inputs() {
  Fixture fixture;
  Graph source("device", fixture.directory, {2}, 1);
  Graph other("another-device", fixture.directory, {2}, 1);
  Graph wrong_core("device", fixture.directory, {2}, 1, 2);
  sdk.cores = 2;
  Graph consumer("device", fixture.directory, {2}, 1);
  auto &residual = source.input("residual");
  auto &hidden = source.output("next");
  auto &left = consumer.input("hidden");
  auto &right = consumer.input("residual");
  const auto *original = left.mem;
  const Graph::BorrowedInput link{&source, &hidden, &left};
  const auto reject = [&](std::initializer_list<Graph::BorrowedInput> links) {
    const auto calls = sdk.calls;
    try {
      consumer.run_with_inputs(links);
    } catch (const std::invalid_argument &) {
      require(calls == sdk.calls && original == left.mem, "invalid binding changed graph state");
      return;
    }
    throw std::runtime_error("unexpectedly accepted an invalid borrowed input");
  };
  reject({});
  reject({link, link});
  reject({{&source, &other.output("next"), &left}});
  reject({{&source, &hidden, &source.input("hidden")}});
  reject({{&other, &other.output("next"), &left}});
  reject({{&wrong_core, &wrong_core.output("next"), &left}});
  reject({{&consumer, &consumer.output("next"), &left}});
  reject({{&source, nullptr, &left}});
  hidden.attr->stride[0] = 2;
  reject({link});
  hidden.attr->stride[0] = 1;
  hidden.attr->dtype = RKNN3_TENSOR_FLOAT32;
  reject({link});
  hidden.attr->dtype = RKNN3_TENSOR_FLOAT16;
  auto *saved = hidden.mem;
  hidden.mem = other.output("next").mem;
  reject({link});
  hidden.mem = saved;
  ++hidden.mem->core_id;
  reject({link});
  --hidden.mem->core_id;
  --hidden.mem->size;
  reject({link});
  ++hidden.mem->size;

  sdk.expected[0] = hidden.mem;
  sdk.expected[1] = residual.mem;
  const auto run = [&] { consumer.run_with_inputs({link, {&source, &residual, &right}}); };
  run();
  require(sdk.calls == 1 && left.mem == original, "borrow survived a successful run");
  sdk.fail = true;
  try {
    run();
  } catch (const std::runtime_error &) {
    sdk.fail = false;
  }
  require(!sdk.fail && sdk.calls == 2 && left.mem == original, "borrow survived a failed run");
  sdk.expected[0] = left.mem;
  sdk.expected[1] = right.mem;
  consumer.run();
  source.close();
  reject({link});
  consumer.close();
  other.close();
  wrong_core.close();
}
} // namespace

// Stand in for every SDK call made by Graph. No SDK context or physical device is opened.
extern "C" {
int rknn3_init(rknn3_context *context, rknn3_init_extend *) {
  *context = 1;
  return RKNN3_SUCCESS;
}

int rknn3_load_model_from_path(rknn3_context, const char *, const char *) { return RKNN3_SUCCESS; }

int rknn3_model_init(rknn3_context, rknn3_config *) { return RKNN3_SUCCESS; }

int rknn3_query(rknn3_context, rknn3_query_cmd cmd, void *info, uint64_t) {
  switch (cmd) {
  case RKNN3_QUERY_CORE_NUMBER:
    *static_cast<unsigned *>(info) = sdk.cores;
    break;
  case RKNN3_QUERY_IN_OUT_NUM:
    *static_cast<rknn3_input_output_num *>(info) = {2, 1};
    break;
  case RKNN3_QUERY_INPUT_ATTR:
  case RKNN3_QUERY_OUTPUT_ATTR: {
    auto &attr = *static_cast<rknn3_tensor_attr *>(info);
    const char *input = attr.index ? "residual" : "hidden";
    std::strcpy(attr.name, cmd == RKNN3_QUERY_INPUT_ATTR ? input : "next");
    attr.n_dims = attr.n_stride = 1;
    attr.n_elems = attr.shape[0] = 4;
    attr.stride[0] = 1;
    attr.dtype = RKNN3_TENSOR_FLOAT16;
    attr.layout = RKNN3_TENSOR_UNDEFINED;
    attr.qnt_type = RKNN3_TENSOR_QNT_NONE;
    attr.aligned_size = 8;
    break;
  }
  default:
    return -1;
  }
  return RKNN3_SUCCESS;
}

rknn3_tensor_mem *rknn3_create_mem(rknn3_context, uint64_t size, int32_t core,
                                   rknn3_mem_alloc_flags) {
  auto *memory = new rknn3_tensor_mem{};
  memory->virt_addr = new unsigned char[size]{};
  memory->size = size;
  memory->core_id = core;
  return memory;
}

int rknn3_run(rknn3_context, const rknn3_tensor inputs[], uint32_t count, rknn3_tensor[],
              uint32_t) {
  ++sdk.calls;
  require(count == 2 && inputs[0].mem == sdk.expected[0] && inputs[1].mem == sdk.expected[1],
          "unexpected temporary input bindings");
  return sdk.fail ? -1 : RKNN3_SUCCESS;
}

int rknn3_mem_sync(rknn3_context, rknn3_tensor_mem *, rknn3_mem_sync_mode) { return -1; }

int rknn3_mem_sync_range(rknn3_context, rknn3_tensor_mem *, rknn3_mem_sync_mode, uint64_t,
                         uint64_t) {
  return -1;
}

int rknn3_destroy_mem(rknn3_context, rknn3_tensor_mem *mem) {
  delete[] static_cast<unsigned char *>(mem->virt_addr);
  delete mem;
  return RKNN3_SUCCESS;
}

int rknn3_destroy(rknn3_context) { return RKNN3_SUCCESS; }
}

int main() try {
  check_inputs();
  return 0;
} catch (const std::exception &error) {

  std::cerr << error.what() << '\n';
  return 1;
}
