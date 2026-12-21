#pragma once

#include <atomic>
#include <cstddef>
#include <exception>
#include <future>
#include <stdexcept>
#include <vector>

namespace specferry::rk1828 {
enum class TransferOrder { Serial, Group, Tensor };

// The reader only touches completed producer contexts. A successful read publishes
// an immutable source buffer. The caller is the sole writer to the consuming graph.
// All callbacks finish before return, including when a transfer fails.
template <typename Read, typename Write>
void ordered_transfer(TransferOrder order, std::size_t count, std::size_t group, Read read,
                      Write write) {
  if (!count || !group || count % group) {
    throw std::invalid_argument("Expected a positive number of complete transfer groups");
  }
  if (order == TransferOrder::Serial) {
    for (std::size_t i = 0; i < count; ++i) {
      read(i);
      write(i);
    }
    return;
  }

  std::atomic<bool> cancelled{false};
  if (order == TransferOrder::Group) {
    // Restrict the pipeline to one group of lookahead.
    const auto read_group = [&](std::size_t start) {
      try {
        for (std::size_t i = start; i < start + group && !cancelled.load(); ++i) {
          read(i);
        }
      } catch (...) {
        cancelled = true;
        throw;
      }
    };
    read_group(0);
    for (std::size_t start = 0; start < count; start += group) {
      std::future<void> next;
      if (start + group < count) {
        next = std::async(std::launch::async, read_group, start + group);
      }
      try {
        for (std::size_t i = start; i < start + group && !cancelled.load(); ++i) {
          write(i);
        }
      } catch (...) {
        cancelled = true;
        throw;
      }
      if (next.valid()) {
        next.get();
      }
    }
    return;
  }

  if (order != TransferOrder::Tensor) {
    throw std::invalid_argument("Unknown RK1828 state transfer order");
  }
  std::vector<std::promise<void>> ready(count);
  std::vector<std::future<void>> reads;
  reads.reserve(count);
  for (auto &item : ready) {
    reads.push_back(item.get_future());
  }
  auto producer = std::async(std::launch::async, [&] {
    for (std::size_t i = 0; i < count && !cancelled.load(); ++i) {
      try {
        read(i);
      } catch (...) {
        cancelled = true;
        ready[i].set_exception(std::current_exception());
        return;
      }
      ready[i].set_value();
    }
  });
  try {
    for (std::size_t i = 0; i < count; ++i) {
      // After a read fault, drain only the published futures up to the one
      // carrying the exception, without launching additional writes.
      reads[i].get();
      if (!cancelled.load()) {
        write(i);
      }
    }
  } catch (...) {
    // The async future joins before any borrowed state can go out of scope.
    cancelled = true;
    throw;
  }
  producer.get();
}
} // namespace specferry::rk1828
