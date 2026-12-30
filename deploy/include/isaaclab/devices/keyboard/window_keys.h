#pragma once

#include <chrono>
#include <cstdint>
#include <netinet/in.h>

// Host-local protocol shared by the GLFW viewer and the controller. Both
// processes use the same Linux monotonic clock, even while physics is paused.
namespace g1keys {
constexpr std::uint32_t magic = 0x47314b31;  // G1K1
constexpr std::uint32_t W=1, S=2, A=4, D=8, Q=16, E=32;
constexpr std::int64_t timeout_ms = 150;

inline sockaddr_in endpoint() {
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port = htons(15152);
    return address;
}

inline std::int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

// GLFW letter keys have the ASCII values of uppercase characters.
inline std::uint32_t bit(int key) {
    switch (key) {
        case 'W': case 'w': return W;
        case 'S': case 's': return S;
        case 'A': case 'a': return A;
        case 'D': case 'd': return D;
        case 'Q': case 'q': return Q;
        case 'E': case 'e': return E;
        default: return 0;
    }
}

struct Snapshot {
    std::uint32_t tag = magic;
    std::uint32_t held = 0;
    std::int64_t sent_ms = 0;

    void change(std::uint32_t key, bool down) {
        if (down) held |= key;
        else held &= ~key;
    }

    void clear() { held = 0; }

    void receive(const Snapshot& next, std::int64_t now) {
        if (next.tag == magic && next.held < 64 && next.sent_ms >= sent_ms && next.sent_ms <= now)
            *this = next;
    }

    std::uint32_t active(std::int64_t now) const {
        return now - sent_ms < timeout_ms ? held : 0;
    }
};
static_assert(sizeof(Snapshot) == 16);
}  // namespace g1keys
