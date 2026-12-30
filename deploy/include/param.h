// Copyright (c) 2025, Unitree Robotics Co., Ltd.
// All rights reserved.

#pragma once

#include <stdint.h>
#include <algorithm>
#include <vector>
#include <set>
#include <cassert>
#include <stdexcept>
#include <unistd.h>
#include <chrono>
#include <iostream>
#include <boost/program_options.hpp>
#include <yaml-cpp/yaml.h>
#include <filesystem>
#include <spdlog/spdlog.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/sinks/basic_file_sink.h>
#include <spdlog/sinks/rotating_file_sink.h>
#include <memory>
#include <iomanip>

/* ---------- logger ---------- */
namespace spdlog
{
inline void create_logger(std::string log_path)
{
    auto console_sink = std::make_shared<spdlog::sinks::stdout_color_sink_mt>();
    auto rotating_sink = std::make_shared<spdlog::sinks::rotating_file_sink_mt>(log_path, 5 * 1024 * 1024, 5);

    std::vector<spdlog::sink_ptr> sinks {console_sink, rotating_sink};
    auto logger = std::make_shared<spdlog::logger>("unitree", sinks.begin(), sinks.end());

    logger->set_pattern("[%Y-%m-%d %H:%M:%S] [%^%l%$] %v");
    logger->flush_on(spdlog::level::info);

    spdlog::set_default_logger(logger);
}

} // namespace spdlog


namespace param
{
inline std::string VERSION = "1.0.0.1";
inline std::filesystem::path bin_path;
inline std::filesystem::path proj_dir;
inline std::filesystem::path config_dir;
inline std::filesystem::path config_file;
inline YAML::Node config;
// Runtime Sim2Sim options, kept separate from FSM and exported policy YAML.
inline uint32_t noise_seed = 0;
inline YAML::Node proprio_noise;

inline std::filesystem::path get_bin_path() {
    std::vector<char> path(1024);
    ssize_t len = readlink("/proc/self/exe", &path[0], path.size());
    if (len != -1) {
        path[len] = '\0';  // Null-terminate the result
        return std::filesystem::path(&path[0]);
    } else {
        spdlog::error("Failed to get executable path.");
        exit(1);
    }
}

/* ---------- config.yaml ---------- */
namespace detail
{
// FSM._ iteration order determines the initial state. Replace entries in
// place logically, and append only keys introduced by the derived profile.
inline YAML::Node merge_config(const YAML::Node& base, const YAML::Node& overlay)
{
    if (!base.IsMap() || !overlay.IsMap()) return overlay;
    YAML::Node result(YAML::NodeType::Map);
    for (const auto& entry : base) {
        const auto key = entry.first.as<std::string>();
        const auto override_value = overlay[key];
        result[key] = override_value.IsDefined()
            ? merge_config(entry.second, override_value) : entry.second;
    }
    for (const auto& entry : overlay) {
        const auto key = entry.first.as<std::string>();
        if (!base[key].IsDefined()) result[key] = entry.second;
    }
    return result;
}

// yaml-cpp's default node emitter loses quotes on numeric-looking strings
// such as keyboard: "2". Preserve their types when reloading a config dump.
inline void emit_config(YAML::Emitter& out, const YAML::Node& node)
{
    if (node.IsMap()) {
        out << YAML::BeginMap;
        for (const auto& entry : node) {
            out << YAML::Key << entry.first << YAML::Value;
            emit_config(out, entry.second);
        }
        out << YAML::EndMap;
    } else if (node.IsSequence()) {
        if (node.Style() == YAML::EmitterStyle::Flow) out << YAML::Flow;
        out << YAML::BeginSeq;
        for (const auto& item : node) emit_config(out, item);
        out << YAML::EndSeq;
    } else if (node.IsScalar() && node.Tag() == "!") {
        out << YAML::DoubleQuoted << node.Scalar();
    } else {
        out << node;
    }
}
} // namespace detail

inline YAML::Node read_config(std::filesystem::path path)
{
    std::set<std::filesystem::path> seen;
    std::vector<YAML::Node> layers;
    for (;;) {
        // Resolve symlinks before looking up siblings or comparing identities.
        path = std::filesystem::canonical(path);
        if (!seen.insert(path).second)
            throw std::runtime_error("Configuration extends cycle at " + path.string());
        auto layer = YAML::LoadFile(path.string());
        if (!layer.IsMap())
            throw std::runtime_error("Expected a configuration map in " + path.string());
        const auto parent = static_cast<const YAML::Node&>(layer)["extends"];
        if (!parent.IsDefined()) {
            for (auto it = layers.rbegin(); it != layers.rend(); ++it)
                layer.reset(detail::merge_config(layer, *it));
            return layer;
        }
        if (!parent.IsScalar() || parent.Scalar().empty())
            throw std::runtime_error("Expected a non-empty extends path in " + path.string());
        path = path.parent_path() / parent.Scalar();
        layer.remove("extends");
        layers.push_back(layer);
    }
}

inline void load_config_file(std::filesystem::path requested = "config.yaml", bool quiet = false)
{
    assert(std::filesystem::exists(bin_path)); // run param::helper before this function
    if(bin_path.parent_path().filename() == "bin" || bin_path.parent_path().filename() == "build")
    {
        proj_dir = bin_path.parent_path().parent_path();
        config_dir = proj_dir / "config";
    }
    else
    {
        proj_dir = bin_path.parent_path();
        config_dir = proj_dir;
    }

    try {
        if(requested.is_absolute()) {
            config_file = requested;
        } else if(std::filesystem::is_regular_file(requested)) {
            config_file = std::filesystem::absolute(requested);
        } else if(std::filesystem::is_regular_file(config_dir / requested)) {
            config_file = config_dir / requested;
        } else {
            config_file = proj_dir / requested;
        }
        config_file = std::filesystem::absolute(config_file);
        if(!std::filesystem::is_regular_file(config_file)) {
            throw std::runtime_error("Configuration file not found: " + config_file.string());
        }
        config.reset(read_config(config_file));
        if(!config["FSM"] || !config["FSM"]["_"]) {
            throw std::runtime_error("Configuration requires FSM._: " + config_file.string());
        }
        if (!quiet) spdlog::info("Controller configuration: {}", config_file.string());
    } catch (const std::exception& e) {
        if (quiet) std::cerr << "Failed to load configuration: " << e.what() << std::endl;
        else spdlog::error("Failed to load configuration: {}", e.what());
        exit(1);
    }
}

inline std::filesystem::path parser_policy_dir(std::filesystem::path policy_dir)
{
    // Load Policy
    if (policy_dir.is_relative()) {
        policy_dir = param::proj_dir / policy_dir;
    }

    // If there is no `exported` folder in this folder,
    // then sort all the folders under this folder and take the last folder
    if (!std::filesystem::exists(policy_dir / "exported")) {
        auto dirs = std::filesystem::directory_iterator(policy_dir);
        std::vector<std::filesystem::path> dir_list;
        for (const auto& entry : dirs) {
            if (entry.is_directory()) {
                dir_list.push_back(entry.path());
            }
        }
        if (!dir_list.empty()) {
            std::sort(dir_list.begin(), dir_list.end());
            // Check if there is an `exported` folder starting from the last folder
            for (auto it = dir_list.rbegin(); it != dir_list.rend(); ++it) {
                if (std::filesystem::exists(*it / "exported")) {
                    policy_dir = *it;
                    break;
                }
            }
        }
    }
    spdlog::info("Policy directory: {}", policy_dir.string());
    return policy_dir;
}

/* ---------- Command Line Parameters ---------- */
namespace po = boost::program_options;

//※ This function must be called at the beginning of main() function
inline po::variables_map helper(int argc, char** argv) 
{
    bin_path = get_bin_path();

    po::options_description desc("Unitree Controller");
    desc.add_options()
        ("help,h", "produce help message")
        ("version,v", "show version")
        ("log", "record log file")
        ("dump-config", "print the merged controller YAML and exit before starting DDS")
        ("network,n", po::value<std::string>()->default_value(""), "dds network interface")
        ("obs-noise", po::value<std::string>(), "Sim2Sim observation noise: off, depth, proprio or full")
        ("noise-seed", po::value<int64_t>(), "Sim2Sim observation noise seed (uint32)")
        ("noise-config", po::value<std::string>(), "Sim2Sim observation noise YAML")
        ("config,c", po::value<std::string>()->default_value("config.yaml"), "controller YAML file (absolute, cwd-relative, or robot config directory)")
        ;

    po::variables_map vm;
    po::store(po::parse_command_line(argc, argv, desc), vm);
    po::notify(vm);

    if (vm.count("help"))
    {
        std::cout << desc << std::endl;
        exit(0);
    }
    if (vm.count("version"))
    {
        std::cout << "Version: " << VERSION << std::endl;
        exit(0);
    }

    const bool dump_config = vm.count("dump-config") != 0;
    load_config_file(vm["config"].as<std::string>(), dump_config);
    if (vm.count("obs-noise")) {
        const auto mode = vm["obs-noise"].as<std::string>();
        if (mode != "off" && mode != "depth" && mode != "proprio" && mode != "full")
            throw std::invalid_argument("--obs-noise must be off, depth, proprio or full");
        if (vm["network"].as<std::string>() != "lo")
            throw std::invalid_argument("Observation noise is for local Sim2Sim (-n lo) only");
        const auto seed = vm.count("noise-seed") ? vm["noise-seed"].as<int64_t>() : -1;
        if (seed < 0 || seed > UINT32_MAX)
            throw std::invalid_argument("Specify --noise-seed in [0,4294967295]");
        noise_seed = static_cast<uint32_t>(seed);
        if (mode == "proprio" || mode == "full") {
            if (!vm.count("noise-config"))
                throw std::invalid_argument("Proprioception noise requires --noise-config");
            proprio_noise = YAML::LoadFile(vm["noise-config"].as<std::string>())["proprio"];
            if (!proprio_noise.IsMap())
                throw std::invalid_argument("Missing proprio section in --noise-config");
        }
        if (!dump_config) spdlog::info("Controller obs-noise={} noise-seed={}", mode, noise_seed);
    } else if (vm.count("noise-seed") || vm.count("noise-config")) {
        throw std::invalid_argument("--noise-seed and --noise-config require --obs-noise");
    }
    if (dump_config) {
        YAML::Emitter out;
        detail::emit_config(out, config);
        if (!out.good()) {
            std::cerr << "Failed to emit configuration: " << out.GetLastError() << std::endl;
            exit(1);
        }
        std::cout << out.c_str() << std::endl;
        exit(0);
    }

#ifndef NDEBUG
    spdlog::set_level(spdlog::level::debug);
#else
    spdlog::set_level(spdlog::level::info);
#endif
    if(vm.count("log"))
    {
        std::filesystem::create_directories(proj_dir / "log");
        spdlog::create_logger(proj_dir.string() + "/log/log.txt");
    }

    return vm;
}

}
