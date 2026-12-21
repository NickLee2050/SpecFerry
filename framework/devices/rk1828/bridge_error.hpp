#pragma once

#include "devices/rk1828/bridge_status.h"

#include <cstdio>
#include <exception>

namespace specferry::rk1828 {

template <typename Operation> int invoke_bridge(char *error, Operation operation) noexcept {
  error[0] = '\0';
  try {
    operation();
    return 0;
  } catch (const std::exception &failure) {
    std::snprintf(error, SPECFERRY_RK1828_ERROR_CAPACITY, "%s", failure.what());
  } catch (...) {
    std::snprintf(error, SPECFERRY_RK1828_ERROR_CAPACITY, "Unknown RK1828 backend error");
  }
  return -1;
}

} // namespace specferry::rk1828
