#pragma once

namespace specferry::rk1828::qwen35::small {
// Checkpoint geometry and chat policy. Graph capacity and weight format belong
// to the deployment, so the same IDs can be replayed across compiled variants.
inline constexpr unsigned width = 1024;
inline constexpr unsigned vocabulary = 248320;
inline constexpr unsigned eos = 248044;
inline constexpr unsigned turn_end = 248046;
inline constexpr unsigned linefeed = 198;
} // namespace specferry::rk1828::qwen35::small
