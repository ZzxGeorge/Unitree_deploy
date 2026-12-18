#pragma once

#include <yaml-cpp/yaml.h>
#include <array>
#include <cmath>
#include <stdexcept>

namespace climb {
constexpr int depth_width = 48;
constexpr int depth_height = 32;
constexpr int depth_pixels = depth_width * depth_height;

// A selected proxy pixel uses the training code's integer pixel-center convention.
struct ProxyRay {
    int x = 0, y = 0;
    std::array<double, 3> direction{};
    double optical_cosine = 1.;
    bool valid = true;
};

inline int nearest_even(float value) {
    const int lower = static_cast<int>(std::floor(value));
    const float fraction = value - lower;
    if (fraction < .5f) return lower;
    if (fraction > .5f) return lower + 1;
    return lower % 2 == 0 ? lower : lower + 1;
}

inline std::array<ProxyRay, depth_pixels> training_proxy_rays(const YAML::Node& cfg) {
    const int width = cfg["render_width"].as<int>();
    const int height = cfg["render_height"].as<int>();
    const int source_width = cfg["source_width"].as<int>();
    const int source_height = cfg["source_height"].as<int>();
    const float fx = cfg["fx"].as<float>(), fy = cfg["fy"].as<float>();
    const float cx = cfg["ppx"].as<float>(), cy = cfg["ppy"].as<float>();
    const double focal = cfg["proxy_focal_px"].as<double>();
    if (width <= 1 || height <= 1 || source_width <= 1 || source_height <= 1 ||
        !std::isfinite(focal) || focal <= 0 || !std::isfinite(fx) || !std::isfinite(fy) ||
        fx <= 0 || fy <= 0 || !std::isfinite(cx) || !std::isfinite(cy))
        throw std::runtime_error("Invalid training proxy calibration");
    const float f = static_cast<float>(focal);
    std::array<ProxyRay, depth_pixels> rays{};
    for (int y = 0; y < depth_height; ++y) {
        for (int x = 0; x < depth_width; ++x) {
            const float u = std::floor((x + .5f) * source_width / depth_width);
            const float v = std::floor((y + .5f) * source_height / depth_height);
            // Keep the float32 operations and grid_sample unnormalization.
            const float px = (u - cx) / fx * f + width / 2.f;
            const float py = (v - cy) / fy * f + height / 2.f;
            const float gx = 2.f * (px + .5f) / width - 1.f;
            const float gy = 2.f * (py + .5f) / height - 1.f;
            auto& ray = rays[y * depth_width + x];
            ray.x = nearest_even(((gx + 1.f) * width - 1.f) / 2.f);
            ray.y = nearest_even(((gy + 1.f) * height - 1.f) / 2.f);
            ray.valid = ray.x >= 0 && ray.x < width && ray.y >= 0 && ray.y < height;
            const double rx = (ray.x - width / 2.) / focal;
            const double ry = -(ray.y - height / 2.) / focal;
            ray.optical_cosine = 1. / std::sqrt(rx * rx + ry * ry + 1.);
            ray.direction = {rx * ray.optical_cosine, ry * ray.optical_cosine, -ray.optical_cosine};
        }
    }
    return rays;
}
}
