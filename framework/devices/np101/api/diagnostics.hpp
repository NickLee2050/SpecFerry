#pragma once

#include "inference/sdk_timing.hpp"

namespace specferry::np101 {
// Keep the device API and the generation loop on the same thread-local timing session.
using inference::sdk_call;
using inference::SdkScope;
using inference::SdkTimer;
using inference::SdkTimings;
} // namespace specferry::np101
