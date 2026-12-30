// Copyright (c) 2025, Unitree Robotics Co., Ltd.
// All rights reserved.

#pragma once

#include <eigen3/Eigen/Dense>
#include <yaml-cpp/yaml.h>
#include <unordered_set>
#include "isaaclab/manager/manager_term_cfg.h"
#include <iostream>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>

namespace isaaclab
{

using ObsMap = std::map<std::string, ObsFunc>;

inline ObsMap& observations_map() {
    static ObsMap instance;
    return instance;
}

#define REGISTER_OBSERVATION(name) \
    inline std::vector<float> name(ManagerBasedRLEnv* env, YAML::Node params); \
    inline struct name##_registrar { \
        name##_registrar() { observations_map()[#name] = name; } \
    } name##_registrar_instance; \
    inline std::vector<float> name(ManagerBasedRLEnv* env, YAML::Node params)


class ObservationManager
{
public:
    ObservationManager(YAML::Node cfg, ManagerBasedRLEnv* env)
    :cfg(cfg), env(env)
    {
        _prapare_terms();
    }

    // Per-instance, opt-in measurement noise. The registered observation
    // functions and their underlying robot data remain unchanged.
    void set_uniform_noise(const std::string& group, const std::map<std::string,float>& widths,
                           uint32_t seed)
    {
        auto& terms = group_obs_term_cfgs_.at(group);
        for (const auto& entry : widths) {
            const auto& name = entry.first;
            const float width = entry.second;
            auto it = std::find_if(terms.begin(), terms.end(),
                [&](const auto& t) { return t.name == name; });
            if (it == terms.end() || !std::isfinite(width) || width < 0)
                throw std::invalid_argument("Invalid observation noise for " + group + "." + name);
            it->uniform_noise = width;
            it->prefill_pending = true;
        }
        noise_rng_ = std::make_unique<std::mt19937>(seed);
    }

    void reset()
    {
        for(auto & group : group_obs_term_cfgs_)
        {
            for(auto & term : group.second)
            {
                // The first actual control sample fills the whole noisy history.
                if (term.uniform_noise) term.prefill_pending = true;
                else term.reset(term.func(this->env, term.params));
            }
        }
    }

    std::unordered_map<std::string, std::vector<float>> compute(bool held = false)
    {
        std::unordered_map<std::string, std::vector<float>> obs_map;
        for(const auto & group : group_obs_term_cfgs_)
        {
            const auto group_obs = compute_group(group.first, held);
            obs_map[group.first] = group_obs;
        }
        return obs_map;
    }



    const std::vector<float> compute_group(const std::string& group_name, bool held = false)
    {
        std::vector<float> obs;
        auto& group_terms = group_obs_term_cfgs_.at(group_name);

        for(auto & term : group_terms) {
            if (held && term.uniform_noise) {
                if (!term.prefill_pending) term.hold_last();
                continue;
            }
            auto sample = term.func(this->env, term.params);
            if (term.uniform_noise) {
                const float width = *term.uniform_noise;
                std::uniform_real_distribution<float> uniform(-width, width);
                for (auto& value : sample) value += uniform(*noise_rng_);
            }
            if (term.prefill_pending) {
                term.reset(std::move(sample));
                term.prefill_pending = false;
            } else term.add(std::move(sample));
        }

        if(use_gym_history)
        {
            for(int h = 0; h < group_terms[0].history_length; ++h)
            {
                for(auto & term : group_terms)
                {
                    auto term_obs_scaled = term.get(h);
                    obs.insert(obs.end(), term_obs_scaled.begin(), term_obs_scaled.end());
                }
            }            
        }
        else
        {
            for(const auto & term : group_terms)
            {
                auto obs_ = term.get();
                obs.insert(obs.end(), obs_.begin(), obs_.end());
            }
        }
        return obs;
    }

protected:
    void _prapare_terms()
    {
        // check whether have multiple input
        bool only_one_input = this->cfg.begin()->second["params"].IsDefined(); // trick to check
        if(only_one_input) {
            group_obs_term_cfgs_["obs"] = _prepare_group_terms(this->cfg); // default group name
        } else {
            for(auto group = this->cfg.begin(); group != this->cfg.end(); ++group)
            {
                auto group_name = group->first.as<std::string>();
                group_obs_term_cfgs_[group_name] = _prepare_group_terms(group->second);
            }
        }
    }

    std::vector<ObservationTermCfg> _prepare_group_terms(const YAML::Node & group_cfg)
    {
        std::vector<ObservationTermCfg> terms;
        bool scale_first = false; // isaaclab default: clip first
        for(auto it = group_cfg.begin(); it != group_cfg.end(); ++it)
        {
            std::string key = it->first.as<std::string>();
            if(it->first.as<std::string>() == "scale_first") {
                scale_first = it->second.as<bool>();
                continue;
            }
            if(it->first.as<std::string>() == "use_gym_history") { // set only once
                use_gym_history = it->second.as<bool>();
                continue;
            }

            /*** observation terms ***/
            const auto term_yaml_cfg = it->second;
            ObservationTermCfg term_cfg;
            term_cfg.name = key;
            term_cfg.params = term_yaml_cfg["params"];
            term_cfg.scale_first = scale_first;
            term_cfg.history_length = term_yaml_cfg["history_length"].as<int>(1);

            if(observations_map()[key] == nullptr) {
                throw std::runtime_error("Observation term '" + key + "' is not registered.");
            }

            if(!term_yaml_cfg["scale"].IsNull()) {
                term_cfg.scale = term_yaml_cfg["scale"].as<std::vector<float>>();
            }
            if(!term_yaml_cfg["clip"].IsNull()) {
                term_cfg.clip = term_yaml_cfg["clip"].as<std::vector<float>>();
            }
            term_cfg.func = observations_map()[key];


            auto obs = term_cfg.func(this->env, term_cfg.params);
            term_cfg.reset(obs);

            terms.push_back(term_cfg);
        }
        return terms;
    }

    const YAML::Node cfg;
    ManagerBasedRLEnv* env;

    // whether to use gym type
    bool use_gym_history = false; // Manually set in the configuration file

private:
    std::unique_ptr<std::mt19937> noise_rng_;
    std::unordered_map<std::string, std::vector<ObservationTermCfg>> group_obs_term_cfgs_;
};

};
