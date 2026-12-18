#pragma once

#include <iostream>
#include <boost/program_options.hpp>
#include <yaml-cpp/yaml.h>
#include <filesystem>
#include <vector>
#include <cmath>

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
        ("depth-delay-ms", po::value<double>(&config.depth_delay_ms)->default_value(0.), "Validation mode A=0 ms or B=20 ms")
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

    if (config.depth_delay_ms != 0. && config.depth_delay_ms != 20.)
        throw std::runtime_error("depth-delay-ms must be 0 or 20");
    if (!config.depth_config.empty()) {
        config.depth_deploy = YAML::LoadFile(config.depth_config.string());
        config.effort_limits = config.depth_deploy["effort_limits"].as<std::vector<double>>();
        config.velocity_limits = config.depth_deploy["velocity_limits"].as<std::vector<double>>();
        if (config.effort_limits.size()!=29 || config.velocity_limits.size()!=29)
            throw std::runtime_error("Climb limits require 29 SDK-ordered entries");
        for (int i=0;i<29;++i)
            if (!std::isfinite(config.effort_limits[i]) || config.effort_limits[i]<=0 ||
                !std::isfinite(config.velocity_limits[i]) || config.velocity_limits[i]<=0)
                throw std::runtime_error("Invalid climb torque or velocity limits");
    }
    return vm;
}

}
