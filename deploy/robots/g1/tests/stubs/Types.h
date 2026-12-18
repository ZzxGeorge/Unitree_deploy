#pragma once

// In-memory robot messages only. These tests cannot create a DDS channel.
#include <unitree/common/time/time_tool.hpp>
#include <unitree/dds_wrapper/common/unitree_joystick.hpp>
#include <unitree/idl/hg/LowCmd_.hpp>
#include <unitree/idl/hg/LowState_.hpp>
#include <memory>
#include <mutex>

struct LowState_t {
    using SharedPtr = std::shared_ptr<LowState_t>;
    unitree_hg::msg::dds_::LowState_ msg_;
    unitree::common::UnitreeJoystick joystick;
    std::mutex mutex_;
    bool timeout = false;
    bool isTimeout() const { return timeout; }
    void update() {}
};

struct LowCmd_t {
    unitree_hg::msg::dds_::LowCmd_ msg_;
    void unlockAndPublish() {}
};
