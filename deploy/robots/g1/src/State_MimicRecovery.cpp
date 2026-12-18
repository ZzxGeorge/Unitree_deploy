#include "State_MimicRecovery.h"
#include "unitree_articulation.h"
#include "isaaclab/envs/mdp/observations/observations.h"
#include "isaaclab/envs/mdp/actions/joint_actions.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <unordered_set>

namespace {
Eigen::Quaternionf init_quat = Eigen::Quaternionf::Identity();

Eigen::Quaternionf torso_quat_w(isaaclab::ManagerBasedRLEnv* env) {
    // Use the joint snapshot taken by robot->update(), together with its IMU
    // snapshot, so a concurrent DDS callback cannot mix two sensor samples.
    const auto& data = env->robot->data;
    Eigen::Vector3f waist = Eigen::Vector3f::Zero();
    for(std::size_t i = 0; i < data.joint_ids_map.size(); ++i) {
        const int id = static_cast<int>(data.joint_ids_map[i]);
        if(id >= 12 && id <= 14) {
            waist[id - 12] = data.joint_pos[i];
        }
    }
    return (data.root_quat_w
        * Eigen::AngleAxisf(waist[0], Eigen::Vector3f::UnitZ())
        * Eigen::AngleAxisf(waist[1], Eigen::Vector3f::UnitX())
        * Eigen::AngleAxisf(waist[2], Eigen::Vector3f::UnitY())).normalized();
}

Eigen::Quaternionf anchor_quat_w(std::shared_ptr<State_MimicRecovery::MotionLoader_> loader)
{
    // This is expressed in motion-file coordinates.  target_anchor() applies
    // the initial yaw alignment before comparing it with the robot.
    return loader->anchor_quaternion_w();
}

} // namespace

std::shared_ptr<State_MimicRecovery::MotionLoader_> State_MimicRecovery::motion = nullptr;

namespace isaaclab
{
namespace mdp
{

REGISTER_OBSERVATION(recovery_motion_command)
{
    auto & robot = env->robot;
    auto & loader = State_MimicRecovery::motion;
    auto & ids = robot->data.joint_ids_map;

    auto pos_dfs = loader->joint_pos();
    Eigen::VectorXf pos_bfs = Eigen::VectorXf::Zero(pos_dfs.size());
    for(int i = 0; i < pos_dfs.size(); ++i) {
        pos_bfs(i) = pos_dfs[ids[i]];
    }
    auto vel_dfs = loader->joint_vel();
    Eigen::VectorXf vel_bfs = Eigen::VectorXf::Zero(vel_dfs.size());
    for(int i = 0; i < vel_dfs.size(); ++i) {
        vel_bfs(i) = vel_dfs[ids[i]];
    }
    std::vector<float> data;
    data.insert(data.end(), pos_bfs.data(), pos_bfs.data() + pos_bfs.size());
    data.insert(data.end(), vel_bfs.data(), vel_bfs.data() + vel_bfs.size());
    return data;
}

REGISTER_OBSERVATION(recovery_motion_anchor_ori_b)
{
    auto real_quat_w = torso_quat_w(env);
    auto ref_quat_w = anchor_quat_w(State_MimicRecovery::motion);

    Eigen::Matrix3f rot =
        (real_quat_w.conjugate() * init_quat * ref_quat_w).toRotationMatrix();

    Eigen::Matrix<float, 6, 1> data;
    data << rot(0, 0), rot(0, 1), rot(1, 0), rot(1, 1), rot(2, 0), rot(2, 1);
    return std::vector<float>(data.data(), data.data() + data.size());
}

REGISTER_OBSERVATION(recovery_time_step)
{
    return {static_cast<float>(env->episode_length)};
}

}
}


State_MimicRecovery::State_MimicRecovery(int state_mode, std::string state_string)
: FSMState(state_mode, state_string)
{
    auto cfg = param::config["FSM"][state_string];
    const auto values = cfg["recovery_joint_pos"].as<std::vector<float>>();
    if(values.size() != 29) {
        throw std::runtime_error("recovery_joint_pos must contain 29 SDK-order joint values");
    }
    recovery_joint_pos_sdk_ = Eigen::VectorXf::Map(values.data(), values.size());
    if(!recovery_joint_pos_sdk_.allFinite()) {
        throw std::runtime_error("recovery_joint_pos must contain finite values");
    }

    const auto policy_dir = param::parser_policy_dir(cfg["policy_dir"].as<std::string>());
    const auto deploy_cfg = YAML::LoadFile(policy_dir / "params" / "deploy.yaml");
    const auto joint_ids_map = deploy_cfg["joint_ids_map"].as<std::vector<int>>();
    auto articulation = std::make_shared<unitree::BaseArticulation<LowState_t::SharedPtr>>(FSMState::lowstate);

    std::filesystem::path motion_file = cfg["motion_file"].as<std::string>();
    if(!motion_file.is_absolute()) {
        motion_file = param::proj_dir / motion_file;
    }

    const float configured_fps = cfg["fps"] ? cfg["fps"].as<float>() : 0.0f;
    motion_ = std::make_shared<MotionLoader_>(motion_file.string(), configured_fps, joint_ids_map);
    spdlog::info("Loaded motion file '{}' with duration {:.2f}s",
                 motion_file.stem().string(), motion_->duration);
    motion = motion_;

    time_range_[0] = cfg["time_start"]
        ? std::clamp(cfg["time_start"].as<float>(), 0.0f, motion_->duration) : 0.0f;
    time_range_[1] = cfg["time_end"]
        ? std::clamp(cfg["time_end"].as<float>(), 0.0f, motion_->duration) : motion_->duration;

    // Values mirror tracking_recovery_stage_II_env_cfg.py.  They are kept in
    // config.yaml as well so the thresholds can be tuned on the robot without
    // rebuilding the controller.
    auto cfg_float = [&cfg](const char* name, float fallback) {
        return cfg[name] ? cfg[name].as<float>() : fallback;
    };
    recovery_fall_tilt_threshold_ = cfg_float("tracking_to_recovery_tilt_threshold", 0.65f);
    recovery_release_tilt_threshold_ = cfg_float("recovery_to_tracking_tilt_threshold", 0.20f);
    recovery_release_joint_position_ = cfg_float("recovery_to_tracking_joint_pos_threshold", 0.15f);
    recovery_release_angular_velocity_ = cfg_float("recovery_to_tracking_ang_vel_threshold", 0.60f);
    recovery_release_joint_velocity_ = cfg_float("recovery_to_tracking_joint_vel_threshold", 0.75f);
    recovery_hold_seconds_ = cfg_float("recovery_to_tracking_time_s", 1.0f);

    env = std::make_unique<isaaclab::ManagerBasedRLEnv>(deploy_cfg, articulation);
    env->alg = std::make_unique<isaaclab::OrtRunner>(policy_dir / "exported" / "policy.onnx");

    // A fall must remain in this state until the recovery command is complete.
    // Operator transitions and the inherited DDS timeout check still apply.
    const std::string end_state = cfg["end_state"].as<std::string>("Velocity");
    this->registered_checks.emplace_back(
        std::make_pair(
            [this]()->bool { return tracking_finished_.load(); },
            FSMStringMap.right.at(end_state)
        )
    );
}

void State_MimicRecovery::enter()
{
    // set gain
    for (int i = 0; i < env->robot->data.joint_stiffness.size(); ++i)
    {
        lowcmd->msg_.motor_cmd()[i].kp() = env->robot->data.joint_stiffness[i];
        lowcmd->msg_.motor_cmd()[i].kd() = env->robot->data.joint_damping[i];
        lowcmd->msg_.motor_cmd()[i].dq() = 0;
        lowcmd->msg_.motor_cmd()[i].tau() = 0;
    }

    motion = motion_; // set for specific motion
    // A previous FSM visit may have been interrupted while recovery was
    // active. Always start a new visit with the normal motion command.
    motion_->clear_recovery_command();
    tracking_finished_.store(false);
    env->robot->update();

    // Start policy thread
    policy_thread_running = true;
    policy_thread = std::thread([this]{
        using clock = std::chrono::high_resolution_clock;
        const std::chrono::duration<double> desiredDuration(env->step_dt);
        const auto dt = std::chrono::duration_cast<clock::duration>(desiredDuration);
        const auto start = clock::now();
        auto sleepTill = start + dt;

        // Initialize the world-yaw alignment before evaluating the first
        // recovery target.  The policy observes the anchor in the robot frame,
        // while the motion file is expressed in its own world frame.
        motion->update(time_range_[0]);
        auto ref_yaw = isaaclab::yawQuaternion(motion->root_quaternion()).toRotationMatrix();
        auto robot_yaw = isaaclab::yawQuaternion(torso_quat_w(env.get())).toRotationMatrix();
        init_quat = Eigen::Quaternionf(robot_yaw * ref_yaw.transpose());
        motion->reset(env->robot->data, time_range_[0]);
        env->reset();

        float motion_time = time_range_[0];
        bool recovery_active = false;
        bool resumed_this_step = false;
        int recovery_ready_steps = 0;
        const int required_ready_steps = std::max(
            1, static_cast<int>(std::ceil(recovery_hold_seconds_ / env->step_dt)));

        auto tilt_between = [](const Eigen::Quaternionf& lhs, const Eigen::Quaternionf& rhs) {
            const Eigen::Vector3f up_lhs = lhs * Eigen::Vector3f::UnitZ();
            const Eigen::Vector3f up_rhs = rhs * Eigen::Vector3f::UnitZ();
            return std::acos(std::clamp(up_lhs.dot(up_rhs), -1.0f, 1.0f));
        };
        auto target_anchor = [this]() {
            return (init_quat * anchor_quat_w(motion_)).normalized();
        };
        auto target_joint_error = [this]() {
            const auto target_sdk = motion_->joint_pos();
            float squared_error = 0.0f;
            for(std::size_t i = 0; i < env->robot->data.joint_ids_map.size(); ++i) {
                const int motor_id = static_cast<int>(env->robot->data.joint_ids_map[i]);
                const float error = env->robot->data.joint_pos[i] - target_sdk[motor_id];
                squared_error += error * error;
            }
            return std::sqrt(squared_error / static_cast<float>(env->robot->data.joint_pos.size()));
        };
        auto joint_velocity_rms = [this]() {
            float squared_velocity = 0.0f;
            for(const float velocity : env->robot->data.joint_vel) {
                squared_velocity += velocity * velocity;
            }
            return std::sqrt(squared_velocity / static_cast<float>(env->robot->data.joint_vel.size()));
        };
        auto recovery_ready = [&]() {
            const auto robot_anchor = torso_quat_w(env.get());
            const auto target = target_anchor();
            const float relative_tilt = tilt_between(robot_anchor, target);
            const float gyro_speed = env->robot->data.root_ang_vel_b.norm();
            return relative_tilt <= recovery_release_tilt_threshold_ &&
                   target_joint_error() <= recovery_release_joint_position_ &&
                   gyro_speed <= recovery_release_angular_velocity_ &&
                   joint_velocity_rms() <= recovery_release_joint_velocity_;
        };

        while (policy_thread_running)
        {
            env->robot->update();
            resumed_this_step = false;

            if(!recovery_active) {
                motion->update(motion_time);
                const auto robot_anchor = torso_quat_w(env.get());
                const auto target = target_anchor();
                const float fall_tilt = tilt_between(robot_anchor, target);
                if(fall_tilt > recovery_fall_tilt_threshold_) {
                    // Freeze this exact fall frame, then replace only the
                    // recovery command with the configured InitialState pose.
                    // The frame itself remains the resume point.
                    const auto recovery_anchor = isaaclab::yawQuaternion(
                        anchor_quat_w(motion_));
                    motion_->set_recovery_command(recovery_joint_pos_sdk_, recovery_anchor);
                    recovery_active = true;
                    recovery_ready_steps = 0;
                    spdlog::warn(
                        "Mimic recovery: fall detected (tilt {:.3f} rad), freezing fall frame {} at {:.3f}s and sending recovery pose command",
                        fall_tilt, motion_->current_frame(), motion_time);
                }
            } else {
                // Do not update the motion loader while the get-up policy
                // stands up. Its current interpolated command is frozen.
                if(recovery_ready()) {
                    ++recovery_ready_steps;
                } else {
                    recovery_ready_steps = 0;
                }
                if(recovery_ready_steps >= required_ready_steps) {
                    motion_->clear_recovery_command();
                    recovery_active = false;
                    resumed_this_step = true;
                    spdlog::info(
                        "Mimic recovery: standing condition held for {:.2f}s; resuming motion at {:.3f}s",
                        recovery_ready_steps * env->step_dt, motion_time);
                }
            }

            env->step();

            if(!recovery_active && !resumed_this_step) {
                motion_time += env->step_dt;
                if(motion_time > time_range_[1]) {
                    tracking_finished_.store(true);
                }
            }

            // Sleep
            std::this_thread::sleep_until(sleepTill);
            sleepTill += dt;
        }
    });
}

void State_MimicRecovery::run()
{
    auto action = env->action_manager->processed_actions();
    last_inference_s = env->last_inference_s.load(std::memory_order_relaxed);

    for(std::size_t i = 0; i < env->robot->data.joint_ids_map.size(); ++i) {
        const int motor_id = static_cast<int>(env->robot->data.joint_ids_map[i]);
        lowcmd->msg_.motor_cmd()[motor_id].q() = action[i];
    }
}

void State_MimicRecovery::MotionLoader_::set_recovery_command(
    const Eigen::VectorXf& joint_pos_sdk, const Eigen::Quaternionf& anchor_quat_w)
{
    if(joint_pos_sdk.size() != 29 || !joint_pos_sdk.allFinite()) {
        throw std::runtime_error("Recovery command must contain 29 finite SDK-order joint values");
    }
    recovery_joint_pos_sdk_ = joint_pos_sdk;
    recovery_anchor_quat_w_ = anchor_quat_w.normalized();
    recovery_command_active_ = true;
}

void State_MimicRecovery::MotionLoader_::clear_recovery_command()
{
    recovery_command_active_ = false;
}

State_MimicRecovery::MotionLoader_::MotionLoader_(
    const std::string& motion_file,
    float configured_fps,
    const std::vector<int>& joint_ids_map)
{
    if(joint_ids_map.size() != 29) {
        throw std::runtime_error("deploy.yaml joint_ids_map must contain 29 G1 motors");
    }
    std::unordered_set<int> mapped_joint_ids;
    for(const int id : joint_ids_map) {
        if(id < 0 || id >= 29 || !mapped_joint_ids.insert(id).second) {
            throw std::runtime_error("deploy.yaml joint_ids_map must be a permutation of motor IDs 0..28");
        }
    }

    std::string extension = std::filesystem::path(motion_file).extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

    if(extension == ".csv") {
        load_csv_motion(motion_file, configured_fps, joint_ids_map);
    } else {
        throw std::runtime_error("Unsupported motion file format: " + extension);
    }

    validate();
    // Keep one control interval for the final recorded frame, matching the
    // training command's time_step_total semantics.
    duration = num_frames * dt;
    update(0.0f);

}

void State_MimicRecovery::MotionLoader_::load_csv_motion(
    const std::string& motion_file,
    float fps,
    const std::vector<int>& joint_ids_map)
{
    if(fps <= 0.0f) {
        throw std::runtime_error("CSV motion requires a positive fps value in config.yaml");
    }
    dt = 1.0f / fps;

    const auto data = isaaclab::load_csv(motion_file);
    num_frames = static_cast<int>(data.size());
    for(const auto& row : data)
    {
        if(row.size() < 8 || row.size() - 7 != 29) {
            throw std::runtime_error(
                "CSV motion rows must contain root pose and exactly 29 Unitree joints");
        }
        root_positions.emplace_back(Eigen::Vector3f(row[0], row[1], row[2]));
        root_quaternions.emplace_back(row[6], row[3], row[4], row[5]);

        // The CSV is produced by csv_to_npz.py with this order:
        // left leg, right leg, waist, left arm, right arm.  That is the
        // Unitree motor order (0..28), while joint_ids_map describes the
        // separate Isaac Lab policy order used by observations/actions.
        // Keep the loader in motor order; motion_joint_pos/motion_joint_vel
        // reorder it to the policy order below.
        (void)joint_ids_map;
        dof_positions.emplace_back(Eigen::VectorXf::Map(row.data() + 7, row.size() - 7));
    }
    dof_velocities = _compute_raw_derivative(dof_positions);
}

void State_MimicRecovery::MotionLoader_::validate() const
{
    if(dt <= 0.0f || num_frames < 2) {
        throw std::runtime_error("Motion must contain at least two frames at a positive fps");
    }
    if(root_positions.size() != static_cast<std::size_t>(num_frames) ||
        root_quaternions.size() != static_cast<std::size_t>(num_frames) ||
        dof_positions.size() != static_cast<std::size_t>(num_frames) ||
        dof_velocities.size() != static_cast<std::size_t>(num_frames))
    {
        throw std::runtime_error("Motion arrays have inconsistent frame counts");
    }

    const auto joint_count = dof_positions.front().size();
    if(joint_count < 15) {
        throw std::runtime_error("Motion must contain the G1 waist joints used by the torso anchor");
    }
    for(int frame = 0; frame < num_frames; ++frame)
    {
        if(dof_positions[frame].size() != joint_count || dof_velocities[frame].size() != joint_count) {
            throw std::runtime_error("Motion arrays have inconsistent joint counts");
        }
        if(!root_positions[frame].allFinite() || !root_quaternions[frame].coeffs().allFinite() ||
            !dof_positions[frame].allFinite() || !dof_velocities[frame].allFinite())
        {
            throw std::runtime_error("Motion contains non-finite values");
        }
    }
}

std::vector<Eigen::VectorXf> State_MimicRecovery::MotionLoader_::_compute_raw_derivative(
    const std::vector<Eigen::VectorXf>& data) const
{
    if(data.size() < 2) {
        return {};
    }

    std::vector<Eigen::VectorXf> derivative;
    derivative.reserve(data.size());
    for(std::size_t i = 0; i + 1 < data.size(); ++i) {
        derivative.push_back((data[i + 1] - data[i]) / dt);
    }
    derivative.push_back(derivative.back());
    return derivative;
}
