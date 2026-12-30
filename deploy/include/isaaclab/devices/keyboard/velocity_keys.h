#pragma once

#include "window_keys.h"
#include <algorithm>
#include <vector>
#include <yaml-cpp/yaml.h>

namespace g1keys {
// Resolve all axes from one snapshot. Opposing keys cancel before assigning
// speed, including when the policy has different forward and reverse limits.
inline std::vector<float> velocity(std::uint32_t held, const YAML::Node& command) {
    const auto ranges = command["ranges"];
    const auto speeds = command["keyboard"];
    const auto axis = [&](const char* name, const char* positive, const char* negative) {
        const bool plus = held & bit(*positive);
        const bool minus = held & bit(*negative);
        if (plus == minus) return 0.0f;
        const auto range = ranges[name];
        const float lo = range[0].as<float>(), hi = range[1].as<float>();
        const char* key = plus ? positive : negative;
        if (speeds && speeds[key]) return std::clamp(speeds[key].as<float>(), lo, hi);
        return plus ? hi : lo;
    };
    return {axis("lin_vel_x", "w", "s"), axis("lin_vel_y", "a", "d"), axis("ang_vel_z", "q", "e")};
}
}  // namespace g1keys
