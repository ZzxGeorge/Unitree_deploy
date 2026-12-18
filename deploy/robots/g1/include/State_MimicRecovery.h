#pragma once

#include "FSM/State_RLBase.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <utility>

class State_MimicRecovery : public FSMState
{
public:
    State_MimicRecovery(int state_mode, std::string state_string);
    ~State_MimicRecovery() { exit(); }

    void enter();

    void run();
    
    void exit()
    {
        policy_thread_running = false;
        if (policy_thread.joinable()) {
            policy_thread.join();
        }
    }

    class MotionLoader_;

    static std::shared_ptr<MotionLoader_> motion; // for obs computation

private:
    std::unique_ptr<isaaclab::ManagerBasedRLEnv> env;
    std::shared_ptr<MotionLoader_> motion_; // for saving

    std::thread policy_thread;
    std::atomic<bool> policy_thread_running{false};
    std::array<float, 2> time_range_;
    std::atomic<bool> tracking_finished_{false};
    float recovery_fall_tilt_threshold_ = 0.65f;
    float recovery_release_tilt_threshold_ = 0.20f;
    float recovery_release_joint_position_ = 0.15f;
    float recovery_release_angular_velocity_ = 0.60f;
    float recovery_release_joint_velocity_ = 0.75f;
    float recovery_hold_seconds_ = 1.0f;
    Eigen::VectorXf recovery_joint_pos_sdk_;
};

class State_MimicRecovery::MotionLoader_
{
public:
    MotionLoader_(
        const std::string& motion_file,
        float configured_fps,
        const std::vector<int>& joint_ids_map);

    void update(float time)
    {
        const float sample = std::clamp(time / dt, 0.0f, static_cast<float>(num_frames - 1));
        index_0_ = static_cast<int>(std::floor(sample));
        index_1_ = std::min(index_0_ + 1, num_frames - 1);
        blend_ = std::round((sample - static_cast<float>(index_0_)) * 1e5f) / 1e5f;
    }

    int current_frame() const { return index_0_; }

    void set_recovery_command(const Eigen::VectorXf& joint_pos_sdk,
                              const Eigen::Quaternionf& anchor_quat_w);
    void clear_recovery_command();
    bool recovery_command_active() const { return recovery_command_active_; }

    void reset(const isaaclab::ArticulationData & data, float t = 0.0f)
    {
        update(t);
        auto init_to_anchor = isaaclab::yawQuaternion(this->root_quaternion()).toRotationMatrix();
        auto world_to_anchor = isaaclab::yawQuaternion(data.root_quat_w).toRotationMatrix();
        world_to_init_ = world_to_anchor * init_to_anchor.transpose();
    }

    Eigen::VectorXf joint_pos() {
        if(recovery_command_active_) {
            return recovery_joint_pos_sdk_;
        }
        return dof_positions[index_0_] * (1 - blend_) + dof_positions[index_1_] * blend_;
    }

    Eigen::VectorXf root_position() {
        return root_positions[index_0_] * (1 - blend_) + root_positions[index_1_] * blend_;
    }

    Eigen::VectorXf joint_vel() {
        if(recovery_command_active_) {
            return Eigen::VectorXf::Zero(recovery_joint_pos_sdk_.size());
        }
        return dof_velocities[index_0_] * (1 - blend_) + dof_velocities[index_1_] * blend_;
    }

    Eigen::Quaternionf root_quaternion() {
        return root_quaternions[index_0_].slerp(blend_, root_quaternions[index_1_]);
    }

    Eigen::Quaternionf anchor_quaternion_w() const {
        if(recovery_command_active_) {
            return recovery_anchor_quat_w_;
        }
        // Keep the anchor at the same interpolated sample used by joint_pos()
        // and root_quaternion(). This preserves the exact fall sample when the
        // motion clock is between two recorded frames.
        const auto root_quat = root_quaternions[index_0_].slerp(
            blend_, root_quaternions[index_1_]);
        const auto joint_pos = dof_positions[index_0_] * (1 - blend_) +
                               dof_positions[index_1_] * blend_;
        return (root_quat *
                Eigen::AngleAxisf(joint_pos[12], Eigen::Vector3f::UnitZ()) *
                Eigen::AngleAxisf(joint_pos[13], Eigen::Vector3f::UnitX()) *
                Eigen::AngleAxisf(joint_pos[14], Eigen::Vector3f::UnitY())).normalized();
    }

    float dt = 0.0f;
    int num_frames = 0;
    float duration = 0.0f;

    std::vector<Eigen::VectorXf> root_positions;
    std::vector<Eigen::Quaternionf> root_quaternions;
    std::vector<Eigen::VectorXf> dof_positions;
    std::vector<Eigen::VectorXf> dof_velocities;

    Eigen::Matrix3f world_to_init_ = Eigen::Matrix3f::Identity();
private:
    int index_0_ = 0;
    int index_1_ = 0;
    float blend_ = 0.0f;
    bool recovery_command_active_ = false;
    Eigen::VectorXf recovery_joint_pos_sdk_;
    Eigen::Quaternionf recovery_anchor_quat_w_ = Eigen::Quaternionf::Identity();

    void load_csv_motion(
        const std::string& motion_file,
        float fps,
        const std::vector<int>& joint_ids_map);
    void validate() const;
    std::vector<Eigen::VectorXf> _compute_raw_derivative(const std::vector<Eigen::VectorXf>& data) const;
};

REGISTER_FSM(State_MimicRecovery)
