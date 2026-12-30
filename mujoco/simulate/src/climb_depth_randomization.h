#pragma once

#include "climb_camera_geometry.h"
#include <mujoco/mujoco.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>

namespace climb {
using DepthPixels = std::array<float, depth_pixels>;

// Keep camera calibration and the policy manifest immutable. Only these sensor
// parameters can be replaced by the shared observation-noise profile.
inline YAML::Node randomized_camera(const YAML::Node& camera, const YAML::Node& depth) {
    auto cfg = YAML::Clone(camera);
    for (const char* key : {"noise_std_m", "dropout_prob", "depth_dr", "randomize_capture_phase",
                            "delay_range_s", "delay_jitter_s", "frame_drop_prob"})
        cfg[key] = depth[key];
    return cfg;
}

struct MountOffset {
    std::array<double,3> xyz{}, rpy_deg{};
};

// Call once on the freshly loaded model, after nominal calibration validation
// and before mj_forward. mj_resetData only resets data, not this installation.
inline MountOffset randomize_mount(mjModel* model, int camera, const YAML::Node& cfg, uint32_t seed) {
    std::mt19937 rng(seed ^ 0xc2b2ae35u);  // independent of pixels, timing and proprioception
    const auto sample = [&](const YAML::Node& limits) {
        if (!limits.IsSequence() || limits.size()!=3)
            throw std::invalid_argument("Expected three camera mount half-ranges");
        std::array<double,3> result{};
        for (int i=0; i<3; ++i) {
            const double limit=limits[i].as<double>();
            if (!std::isfinite(limit) || limit<0) throw std::invalid_argument("Invalid camera mount range");
            result[i]=std::uniform_real_distribution<double>(-limit,limit)(rng);
        }
        return result;
    };
    const MountOffset delta{sample(cfg["xyz_m"]),sample(cfg["rpy_deg"])};
    for (int i=0; i<3; ++i) model->cam_pos[3*camera+i]+=delta.xyz[i];
    // stage5a_sensors.install_camera: intrinsic ZYX in D435 link axes.
    // Link forward/left/up are -Z/-X/+Y in the MuJoCo and USD camera frames.
    const double half_rad=std::acos(-1.)/360.;
    const auto [r,p,y]=delta.rpy_deg;
    const double cr=std::cos(r*half_rad), sr=std::sin(r*half_rad);
    const double cp=std::cos(p*half_rad), sp=std::sin(p*half_rad);
    const double cy=std::cos(y*half_rad), sy=std::sin(y*half_rad);
    const mjtNum dq[4]={cr*cp*cy+sr*sp*sy, -(cr*sp*cy+sr*cp*sy),
                         cr*cp*sy-sr*sp*cy, -(sr*cp*cy-cr*sp*sy)};
    mjtNum result[4];
    auto* q=model->cam_quat+4*camera;
    mju_mulQuat(result,q,dq);
    mju_normalize4(result);
    std::copy_n(result,4,q);
    return delta;
}

inline double depth_probability(const YAML::Node& cfg, const char* name) {
    const double p = cfg[name].as<double>();
    if (!(p >= 0 && p <= 1))
        throw std::invalid_argument(std::string(name) + " must be in [0,1]");
    return p;
}

// Equivalent image operations to depth_distillation_utils.preprocess_depth.
// The wire format remains optical Z in metres. DepthReceiver normalizes once.
class DepthRandomizer {
public:
    DepthRandomizer(const YAML::Node& camera, uint32_t seed)
        : rng_(seed), near_(camera["near_m"].as<float>()), far_(camera["far_m"].as<float>()),
          near_sigma_(camera["noise_std_m"].as<float>()), far_sigma_(near_sigma_),
          pixel_drop_(depth_probability(camera, "dropout_prob")) {
        if (!(0 < near_ && near_ < far_ && std::isfinite(far_)) ||
            !std::isfinite(near_sigma_) || near_sigma_ < 0)
            throw std::invalid_argument("Invalid training depth range or noise_std_m");
        const auto dr = camera["depth_dr"];
        if (!dr || !dr["enabled"].as<bool>()) return;  // DAgger pixel noise only
        far_sigma_ = dr["far_noise_std_m"].as<float>();
        threshold_ = dr["edge_threshold_m"].as<float>();
        const double sigma = dr["blur_sigma_px"].as<double>();
        if (!std::isfinite(far_sigma_) || far_sigma_ < 0 ||
            !std::isfinite(threshold_) || threshold_ <= 0 || !std::isfinite(sigma) || sigma <= 0)
            throw std::invalid_argument("Invalid far_noise_std_m, edge_threshold_m or blur_sigma_px");
        edge_drop_ = depth_probability(dr, "edge_dropout_prob");
        patch_drop_ = depth_probability(dr, "patch_dropout_prob");
        blur_ = depth_probability(dr, "blur_prob");
        ood_ = depth_probability(dr, "ood_frame_prob");
        const double a = std::exp(-.5 / (sigma * sigma));
        kernel_ = {1.f, static_cast<float>(a), static_cast<float>(a*a)};
    }

    void apply(DepthPixels& z) {
        Mask valid{};
        for (int i = 0; i < depth_pixels; ++i) {
            valid[i] = std::isfinite(z[i]) && z[i] >= near_ && z[i] <= far_;
            if (!valid[i]) z[i] = far_;
        }
        // Use clean depth on the far side of a horizontal discontinuity.
        // A random decision is shared by three rows of a single column.
        if (edge_drop_ > 0) {
            for (int y = 0; y < depth_height; y += 3)
                for (int x = 0; x < depth_width; ++x) {
                    if (!sample(edge_drop_)) continue;
                    for (int row = y; row < std::min(y+3, depth_height); ++row) {
                        const auto begin = z.begin() + row * depth_width;
                        const float closest = *std::min_element(begin + std::max(0, x-2),
                                                                begin + std::min(depth_width, x+3));
                        const int i = row * depth_width + x;
                        if (z[i] - closest > threshold_) valid[i] = false;
                    }
                }
        }
        if (patch_drop_ > 0) {
            for (int y = 0; y < depth_height; y += 2)
                for (int x = 0; x < depth_width; x += 3)
                    if (sample(patch_drop_))
                        for (int dy = 0; dy < 2; ++dy)
                            for (int dx = 0; dx < 3; ++dx)
                                valid[(y+dy)*depth_width + x+dx] = false;
        }
        if (pixel_drop_ > 0)
            for (auto& keep : valid) if (sample(pixel_drop_)) keep = false;

        DepthPixels gaussian;
        for (int i = 0; i < depth_pixels; ++i) {
            gaussian[i] = normal_(rng_);
            const float sigma = near_sigma_ + (far_sigma_-near_sigma_) * ((z[i]-near_)/(far_-near_));
            z[i] += gaussian[i] * sigma;
        }
        if (sample(blur_)) blur_valid(z, valid);
        const bool failed = sample(ood_);
        for (int i = 0; i < depth_pixels; ++i) {
            // An OOD capture replaces the whole image, including invalid rays.
            if (failed) z[i] = near_ + (far_-near_) * std::clamp(.5f+.25f*gaussian[i], 0.f, 1.f);
            else if (!valid[i]) z[i] = far_;
            // A valid noisy return crossing the near plane saturates at near.
            z[i] = std::clamp(z[i], near_, far_);
        }
    }

private:
    using Mask = std::array<bool, depth_pixels>;
    bool sample(double p) { return p > 0 && std::bernoulli_distribution(p)(rng_); }

    void blur_valid(DepthPixels& z, const Mask& valid) const {
        const DepthPixels original = z;
        for (int y = 0; y < depth_height; ++y)
            for (int x = 0; x < depth_width; ++x) {
                const int i = y * depth_width + x;
                if (!valid[i]) continue;
                float sum = 0, mass = 0;
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (y+dy < 0 || y+dy >= depth_height || x+dx < 0 || x+dx >= depth_width) continue;
                        const int j = i + dy * depth_width + dx;
                        if (!valid[j]) continue;
                        const float weight = kernel_[dx*dx + dy*dy];
                        sum += original[j] * weight;
                        mass += weight;
                    }
                z[i] = sum / mass;  // center weight is one, so mass >= 1
            }
    }

    std::mt19937 rng_;
    std::normal_distribution<float> normal_;
    float near_, far_, near_sigma_, far_sigma_, threshold_ = 0;
    double pixel_drop_, edge_drop_ = 0, patch_drop_ = 0, blur_ = 0, ood_ = 0;
    std::array<float, 3> kernel_{};
};

// Keep timing independent of the number of random draws in the image pipeline.
// One phase per clock, one base delay per reset, one jitter/drop per capture.
class DepthDeliveryRandomizer {
public:
    DepthDeliveryRandomizer(const YAML::Node& camera, uint32_t seed, double period)
        : rng_(seed ^ 0x9e3779b9u), jitter_(camera["delay_jitter_s"].as<double>()),
          drop_(depth_probability(camera, "frame_drop_prob")) {
        const auto range = camera["delay_range_s"];
        if (!range.IsSequence() || range.size() != 2)
            throw std::invalid_argument("delay_range_s requires [min, max]");
        low_ = range[0].as<double>();
        high_ = range[1].as<double>();
        if (!(0 <= low_ && low_ <= high_ && jitter_ >= 0 && std::isfinite(high_ + jitter_)))
            throw std::invalid_argument("Invalid depth delay_range_s or delay_jitter_s");
        if (camera["randomize_capture_phase"].as<bool>())
            phase_ = std::uniform_real_distribution<double>(0, period)(rng_);
        reset();
    }
    void reset() { base_ = std::uniform_real_distribution<double>(low_, high_)(rng_); }
    double phase() const { return phase_; }
    double base() const { return base_; }
    std::optional<double> next_delay() {
        const double delay = base_ + std::uniform_real_distribution<double>(-jitter_, jitter_)(rng_);
        if (std::bernoulli_distribution(drop_)(rng_)) return std::nullopt;
        return std::max(0., delay);
    }
private:
    std::mt19937 rng_;
    double jitter_, drop_, low_, high_, base_, phase_ = 0;
};
} // namespace climb
