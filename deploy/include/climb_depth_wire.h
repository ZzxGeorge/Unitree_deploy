#pragma once

#include <cstddef>
#include <cstdint>

namespace climb::wire {
// Local little-endian datagrams. G1D2 retains G1DP fields (size, sequence,
// capture time, session), then adds delivery time in simulation seconds.
inline constexpr std::size_t header=32, timed_header=header+sizeof(double);
inline constexpr char legacy[]="G1DP", timed[]="G1D2";

// Sent back to the publisher's ephemeral port after successful inference.
struct UsedFrame {
    std::uint64_t session, sequence;
};
} // namespace climb::wire
