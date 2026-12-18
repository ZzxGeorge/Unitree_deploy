// Copyright (c) 2025, Unitree Robotics Co., Ltd.
// All rights reserved.

#pragma once

#include "isaaclab/devices/keyboard/keyboard.h"
#include "isaaclab/envs/manager_based_rl_env.h"

namespace isaaclab
{
namespace mdp
{

REGISTER_OBSERVATION(base_ang_vel)
{
    auto & asset = env->robot;
    auto & data = asset->data.root_ang_vel_b;
    return std::vector<float>(data.data(), data.data() + data.size());
}

REGISTER_OBSERVATION(projected_gravity)
{
    auto & asset = env->robot;
    auto & data = asset->data.projected_gravity_b;
    return std::vector<float>(data.data(), data.data() + data.size());
}

REGISTER_OBSERVATION(joint_pos)
{
    auto & asset = env->robot;
    std::vector<float> data;

    std::vector<int> joint_ids;
    try {
        joint_ids = params["asset_cfg"]["joint_ids"].as<std::vector<int>>();
    } catch(const std::exception& e) {
    }

    if(joint_ids.empty())
    {
        data.resize(asset->data.joint_pos.size());
        for(size_t i = 0; i < asset->data.joint_pos.size(); ++i)
        {
            data[i] = asset->data.joint_pos[i];
        }
    }
    else
    {
        data.resize(joint_ids.size());
        for(size_t i = 0; i < joint_ids.size(); ++i)
        {
            data[i] = asset->data.joint_pos[joint_ids[i]];
        }
    }

    return data;
}

REGISTER_OBSERVATION(joint_pos_rel)
{
    auto & asset = env->robot;
    std::vector<float> data;

    data.resize(asset->data.joint_pos.size());
    for(size_t i = 0; i < asset->data.joint_pos.size(); ++i) {
        data[i] = asset->data.joint_pos[i] - asset->data.default_joint_pos[i];
    }

    try {
        std::vector<int> joint_ids;
        joint_ids = params["asset_cfg"]["joint_ids"].as<std::vector<int>>();
        if(!joint_ids.empty()) {
            std::vector<float> tmp_data;
            tmp_data.resize(joint_ids.size());
            for(size_t i = 0; i < joint_ids.size(); ++i){
                tmp_data[i] = data[joint_ids[i]];
            }
            data = tmp_data;
        }
    } catch(const std::exception& e) {
    
    }

    return data;
}

REGISTER_OBSERVATION(joint_vel_rel)
{
    auto & asset = env->robot;
    auto data = asset->data.joint_vel;

    try {
        const std::vector<int> joint_ids = params["asset_cfg"]["joint_ids"].as<std::vector<int>>();

        if(!joint_ids.empty()) {
            data.resize(joint_ids.size());
            for(size_t i = 0; i < joint_ids.size(); ++i) {
                data[i] = asset->data.joint_vel[joint_ids[i]];
            }
        }
    } catch(const std::exception& e) {
    }
    return std::vector<float>(data.data(), data.data() + data.size());
}

REGISTER_OBSERVATION(last_action)
{
    auto data = env->action_manager->action();
    return std::vector<float>(data.data(), data.data() + data.size());
};

inline std::vector<float> velocity_command_target(ManagerBasedRLEnv* env, YAML::Node params)
{
    std::vector<float> obs(3);
    const auto cfg = env->cfg["commands"]["base_velocity"]["ranges"];

    if(auto keyboard = env->robot->data.keyboard)
    {
        const std::string key = keyboard->key();
        if(key == "w") { obs[0] = cfg["lin_vel_x"][1].as<float>(); return obs; }
        if(key == "s") { obs[0] = cfg["lin_vel_x"][0].as<float>(); return obs; }
        if(key == "a") { obs[1] = cfg["lin_vel_y"][1].as<float>(); return obs; }
        if(key == "d") { obs[1] = cfg["lin_vel_y"][0].as<float>(); return obs; }
        if(key == "q") { obs[2] = cfg["ang_vel_z"][1].as<float>(); return obs; }
        if(key == "e") { obs[2] = cfg["ang_vel_z"][0].as<float>(); return obs; }
    }

    auto & joystick = env->robot->data.joystick;
    obs[0] = std::clamp(joystick->ly(), cfg["lin_vel_x"][0].as<float>(), cfg["lin_vel_x"][1].as<float>());
    obs[1] = std::clamp(-joystick->lx(), cfg["lin_vel_y"][0].as<float>(), cfg["lin_vel_y"][1].as<float>());
    obs[2] = std::clamp(-joystick->rx(), cfg["ang_vel_z"][0].as<float>(), cfg["ang_vel_z"][1].as<float>());

    return obs;
}

// Rate limiting is opt-in; policies without max_acceleration keep their commands.
REGISTER_OBSERVATION(velocity_commands)
{
    const auto target = velocity_command_target(env, params);
    const auto command_name = params["command_name"].as<std::string>("base_velocity");
    const auto acceleration_cfg = env->cfg["commands"][command_name]["max_acceleration"];
    if(!acceleration_cfg) {
        return target;
    }
    const auto acceleration = acceleration_cfg.as<std::vector<float>>();
    if(acceleration.size() != 3 ||
       std::any_of(acceleration.begin(), acceleration.end(),
                   [](float value) { return !std::isfinite(value) || value <= 0.0f; })) {
        throw std::runtime_error("max_acceleration must contain three positive finite values");
    }
    if(env->velocity_command_update_step != env->episode_length) {
        for(std::size_t i = 0; i < target.size(); ++i) {
            const float max_delta = acceleration[i] * env->step_dt;
            env->velocity_command[i] += std::clamp(
                target[i] - env->velocity_command[i], -max_delta, max_delta);
        }
        env->velocity_command_update_step = env->episode_length;
    }
    return {env->velocity_command.begin(), env->velocity_command.end()};
}

REGISTER_OBSERVATION(gait_phase)
{
    float period = params["period"].as<float>();
    float delta_phase = env->step_dt * (1.0f / period);

    env->global_phase += delta_phase;
    env->global_phase = std::fmod(env->global_phase, 1.0f);

    auto cmd = isaaclab::mdp::velocity_commands(env, params);
    float cmd_norm = std::sqrt(
        cmd[0] * cmd[0] +
        cmd[1] * cmd[1] +
        cmd[2] * cmd[2]
    );

    std::vector<float> obs(2);
    obs[0] = std::sin(env->global_phase * 2 * M_PI);
    obs[1] = std::cos(env->global_phase * 2 * M_PI);

    if (cmd_norm < 0.1f)
    {
        obs[0] = 0.0f;
        obs[1] = 0.0f;
    }

    return obs;
}

}
}
