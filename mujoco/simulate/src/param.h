#pragma once

#include <iostream>
#include <boost/program_options.hpp>
#include <yaml-cpp/yaml.h>
#include <filesystem>
#include <vector>
#include <cmath>
#include <cstdint>
#include <optional>
#include <random>

namespace param
{

inline struct SimulationConfig
{
    std::string robot;
    std::filesystem::path robot_scene;

    int domain_id;
    std::string interface;

    int use_joystick;
    std::string joystick_type;
    std::string joystick_device;
    int joystick_bits;

    int print_scene_information;

    int enable_elastic_band;
    int band_attached_link = 0;
    std::filesystem::path depth_config;
    bool require_depth = false;
    YAML::Node depth_deploy;
    double depth_delay_ms = 0.;
    std::string depth_mode;
    bool stage4a = false;
    bool free_camera = false;
    std::optional<uint32_t> depth_seed;  // present iff images are randomized
    std::string obs_noise;  // empty preserves the legacy camera CLI
    std::optional<uint32_t> noise_seed;
    YAML::Node sensor_settings;
    std::vector<double> effort_limits, velocity_limits;

    void load_from_yaml(const std::string &filename)
    {
        auto cfg = YAML::LoadFile(filename);
        try
        {
            robot = cfg["robot"].as<std::string>();
            robot_scene = cfg["robot_scene"].as<std::string>();
            domain_id = cfg["domain_id"].as<int>();
            interface = cfg["interface"].as<std::string>();
            use_joystick = cfg["use_joystick"].as<int>();
            joystick_type = cfg["joystick_type"].as<std::string>();
            joystick_device = cfg["joystick_device"].as<std::string>();
            joystick_bits = cfg["joystick_bits"].as<int>();
            print_scene_information = cfg["print_scene_information"].as<int>();
            enable_elastic_band = cfg["enable_elastic_band"].as<int>();
        }
        catch(const std::exception& e)
        {
            std::cerr << e.what() << '\n';
            exit(EXIT_FAILURE);
        }
    }
} config;

/* ---------- Command Line Parameters ---------- */
namespace po = boost::program_options;

//※ This function must be called at the beginning of main() function
inline po::variables_map helper(int argc, char** argv)
{
    po::options_description desc("Unitree Mujoco");
    desc.add_options()
        ("help,h", "Show help message")
        ("domain_id,i", po::value<int>(&config.domain_id), "DDS domain ID; -i 0")
        ("network,n", po::value<std::string>(&config.interface), "DDS network interface; -n eth0")
        ("robot,r", po::value<std::string>(&config.robot), "Robot type; -r go2")
        ("check", "Load and check the scene and depth settings without GUI, DDS or UDP")
        ("require-depth", po::bool_switch(&config.require_depth), "Require a climb_depth camera in the scene")
        ("depth-config", po::value<std::filesystem::path>(&config.depth_config), "Depth deploy.yaml; required for v2")
        ("depth-delay-ms", po::value<double>(&config.depth_delay_ms), "Fixed delay of 0 or 20 ms (no randomization)")
        ("depth-mode", po::value<std::string>(&config.depth_mode), "Depth camera: clean, play or train")
        ("depth-noise", po::value<std::string>(), "Stage 4A play only: image noise on/off at fixed delay")
        ("depth-seed", po::value<int64_t>(), "Optional uint32 seed for train depth or noisy Stage 4A play")
        ("obs-noise", po::value<std::string>(&config.obs_noise), "Sim2Sim observations: off, depth, proprio or full")
        ("noise-seed", po::value<int64_t>(), "Independent uint32 seed for observation streams")
        ("noise-config", po::value<std::string>(), "Shared Sim2Sim observation noise YAML")
        ("free-camera", po::bool_switch(&config.free_camera), "Start Stage 4A with a free viewer camera")
        ("scene,s", po::value<std::filesystem::path>(&config.robot_scene), "Absolute scene or path relative to mujoco/scenes/<robot>/")
    ;

    po::variables_map vm;
    po::store(po::parse_command_line(argc, argv, desc), vm);
    po::notify(vm);
    
    if (vm.count("help"))
    {
        std::cout << desc << std::endl;
        exit(0);
    }

    if (vm.count("obs-noise")) {
        if (vm.count("depth-delay-ms") || vm.count("depth-mode") || vm.count("depth-noise") || vm.count("depth-seed"))
            throw std::runtime_error("Choose --obs-noise or legacy depth options");
        const auto& mode = config.obs_noise;
        if (mode!="off" && mode!="depth" && mode!="proprio" && mode!="full")
            throw std::runtime_error("Invalid --obs-noise mode");
        if (config.depth_config.empty() || !vm.count("noise-config") || !vm.count("noise-seed"))
            throw std::runtime_error("--obs-noise requires --depth-config, --noise-config and --noise-seed");
        const auto seed = vm["noise-seed"].as<int64_t>();
        if (seed < 0 || seed > UINT32_MAX) throw std::runtime_error("--noise-seed must fit uint32");
        config.noise_seed = static_cast<uint32_t>(seed);
        config.sensor_settings = YAML::LoadFile(vm["noise-config"].as<std::string>());
        config.require_depth = true;
        config.depth_mode = mode=="depth" || mode=="full" ? "train" : "play";
    } else if (vm.count("noise-seed") || vm.count("noise-config")) {
        throw std::runtime_error("Use --noise-seed and --noise-config with --obs-noise");
    }
    if (config.depth_delay_ms != 0. && config.depth_delay_ms != 20.)
        throw std::runtime_error("depth-delay-ms must be 0 or 20");
    if (vm.count("depth-mode")) {
        if (vm.count("depth-delay-ms"))
            throw std::runtime_error("Use either --depth-mode or --depth-delay-ms");
        config.require_depth = true;
        if (config.depth_mode == "play") config.depth_delay_ms = 20.;
        else if (config.depth_mode == "train") {
            if (config.depth_config.empty())
                throw std::runtime_error("train requires --depth-config");
        } else if (config.depth_mode != "clean")
            throw std::runtime_error("--depth-mode must be clean, play or train");
    } else if (config.obs_noise.empty()) config.depth_mode = config.depth_delay_ms == 20. ? "play" : "clean";
    if (!config.depth_config.empty()) {
        config.depth_deploy = YAML::LoadFile(config.depth_config.string());
        const auto contract = config.depth_deploy["policy_contract"];
        config.stage4a = contract && contract["format"].as<std::string>("") == "stage4a_onnx";
        if (!config.obs_noise.empty()) {
            const auto camera = config.depth_deploy["depth_camera"];
            if (contract["observation_dim"].as<int>()!=6612 || contract["proprio_dim"].as<int>()!=468 ||
                contract["depth_taps"].as<std::vector<int>>()!=std::vector<int>{12,6,2,0} ||
                camera["near_m"].as<double>()!=.3 || camera["far_m"].as<double>()!=3. ||
                camera["control_period_s"].as<double>()!=.02)
                throw std::runtime_error("--obs-noise requires the 6612D visual interface at 50 Hz");
            if (config.depth_mode == "play")
                config.depth_delay_ms = 1000.*camera["play_delay_s"].as<double>();
        } else if (config.stage4a) {
            if (contract["proprio_dim"].as<int>() != 468)
                throw std::runtime_error("Stage 4A requires 468D proprioception");
            if (config.depth_mode == "play")
                config.depth_delay_ms = 1000.*config.depth_deploy["depth_camera"]["play_delay_s"].as<double>();
        } else if (config.depth_mode == "train" && (!contract || contract["proprio_dim"].as<int>(0) != 96))
            throw std::runtime_error("train requires a single-frame depth policy or Stage 4A");
        config.effort_limits = config.depth_deploy["effort_limits"].as<std::vector<double>>();
        config.velocity_limits = config.depth_deploy["velocity_limits"].as<std::vector<double>>();
        if (config.effort_limits.size()!=29 || config.velocity_limits.size()!=29)
            throw std::runtime_error("Climb limits require 29 SDK-ordered entries");
        for (int i=0;i<29;++i)
            if (!std::isfinite(config.effort_limits[i]) || config.effort_limits[i]<=0 ||
                !std::isfinite(config.velocity_limits[i]) || config.velocity_limits[i]<=0)
                throw std::runtime_error("Invalid climb torque or velocity limits");
    }
    bool noisy = config.depth_mode == "train";
    if (vm.count("depth-noise")) {
        const auto noise = vm["depth-noise"].as<std::string>();
        if (!config.stage4a || config.depth_mode != "play" || (noise != "on" && noise != "off"))
            throw std::runtime_error("--depth-noise on|off requires Stage 4A play");
        noisy = noise == "on";
    }
    if (vm.count("depth-seed")) {
        if (!noisy)
            throw std::runtime_error("--depth-seed requires train or noisy Stage 4A play");
        const auto seed = vm["depth-seed"].as<int64_t>();
        if (seed < 0 || seed > UINT32_MAX)
            throw std::runtime_error("--depth-seed must be in [0, 4294967295]");
        config.depth_seed = static_cast<uint32_t>(seed);
    } else if (noisy) config.depth_seed = config.noise_seed ? *config.noise_seed : std::random_device{}();
    return vm;
}

}
