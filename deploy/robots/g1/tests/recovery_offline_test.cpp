#include "FSM/CtrlFSM.h"
#include "FSM/State_Passive.h"
#include "FSM/State_FixStand.h"
#include "State_Mimic.h"
#include "State_MimicRecovery.h"
#include "unitree_articulation.h"
#include "isaaclab/envs/mdp/observations/observations.h"
#include <cmath>
#include <stdexcept>

std::unique_ptr<LowCmd_t> FSMState::lowcmd = std::make_unique<LowCmd_t>();
std::shared_ptr<LowState_t> FSMState::lowstate = std::make_shared<LowState_t>();
std::shared_ptr<Keyboard> FSMState::keyboard = nullptr;

static void require(bool ok, const std::string& message) {
    if(!ok) throw std::runtime_error(message);
}

static void near(float actual, float expected, const std::string& message) {
    require(std::fabs(actual - expected) < 1e-5f, message);
}

static void set_pose(const Eigen::Quaternionf& quat, const std::vector<float>& joints) {
    std::lock_guard<std::mutex> lock(FSMState::lowstate->mutex_);
    auto& msg = FSMState::lowstate->msg_;
    msg.imu_state().quaternion() = {quat.w(), quat.x(), quat.y(), quat.z()};
    for(std::size_t i = 0; i < joints.size(); ++i) {
        msg.motor_state()[i].q() = joints[i];
        msg.motor_state()[i].dq() = 0;
    }
}

static void wait_steps(int milliseconds) {
    std::this_thread::sleep_for(std::chrono::milliseconds(milliseconds));
}

int main(int argc, char** argv) {
    try {
        require(argc == 2, "Expected the G1 robot directory");
        param::proj_dir = argv[1];
        param::config = param::read_config(param::proj_dir / "config/config.yaml");
        set_pose(Eigen::Quaternionf::Identity(), std::vector<float>(29, 0));
        CtrlFSM fsm(param::config["FSM"]);
        require(fsm.states.size() == 7, "Expected all five original states and two added states");

        const auto policy = param::parser_policy_dir(param::config["FSM"]["Recovery"]["policy_dir"].as<std::string>());
        require(policy.filename() == "v5", "Recovery must select the lab v5 policy");
        const auto cfg = YAML::LoadFile(policy / "params/deploy.yaml");
        auto robot = std::make_shared<unitree::BaseArticulation<LowState_t::SharedPtr>>(FSMState::lowstate);
        isaaclab::ManagerBasedRLEnv env(cfg, robot);
        env.alg = std::make_unique<isaaclab::OrtRunner>(policy / "exported/policy.onnx");
        env.reset();
        auto obs = env.observation_manager->compute();
        require(obs.at("obs").size() == 480, "Recovery requires 5 x 96 observations");
        require(env.alg->act(obs).size() == 29, "Recovery model must output 29 actions");

        // Acceleration limiting must apply once per step and reset on re-entry.
        auto& joystick = FSMState::lowstate->joystick;
        joystick.ly.smooth = 1;
        joystick.ly(1.0f);
        const auto params = YAML::Load("{command_name: base_velocity}");
        env.episode_length = 1;
        near(isaaclab::mdp::velocity_commands(&env, params)[0], 0.01f, "Recovery acceleration limit");
        near(isaaclab::mdp::velocity_commands(&env, params)[0], 0.01f, "No double update in one step");
        env.episode_length = 2;
        near(isaaclab::mdp::velocity_commands(&env, params)[0], 0.02f, "Second limited step");
        env.reset();
        near(isaaclab::mdp::velocity_commands(&env, params)[0], 0.0f, "Reset limited command");
        env.cfg["commands"]["base_velocity"].remove("max_acceleration");
        near(isaaclab::mdp::velocity_commands(&env, params)[0], 1.0f, "Existing unlimited behavior");
        joystick.ly(0.0f);

        using Loader = State_MimicRecovery::MotionLoader_;
        const auto gangnam = param::proj_dir / "config/policy/mimic/gangnam_style_recovery";
        const auto deploy = YAML::LoadFile(gangnam / "params/deploy.yaml");
        const auto ids = deploy["joint_ids_map"].as<std::vector<int>>();
        const auto csv = gangnam / "params/G1_gangnam_style_V01.bvh_60hz.csv";
        auto loader = std::make_shared<Loader>(csv.string(), 60, ids);
        near(loader->dt, 1.0f / 60, "CSV frequency");
        const auto first = loader->joint_pos();
        loader->update(loader->dt);
        const auto second = loader->joint_pos();
        loader->update(loader->dt / 2);
        require(loader->joint_pos().isApprox((first + second) / 2, 1e-5f), "CSV half-frame interpolation");
        require(loader->joint_vel().allFinite(), "CSV velocity differentiation");
        const auto frozen = loader->joint_pos();
        const auto frozen_anchor = loader->anchor_quaternion_w();
        const auto recovery_values = param::config["FSM"]["Mimic_GangnamRecovery"]["recovery_joint_pos"].as<std::vector<float>>();
        const Eigen::VectorXf recovery_pose = Eigen::VectorXf::Map(recovery_values.data(), 29);
        loader->set_recovery_command(recovery_pose, Eigen::Quaternionf::Identity());
        require(loader->joint_pos().isApprox(recovery_pose), "Recovery pose command");
        require(loader->joint_vel().isZero(), "Recovery target velocities must be zero");
        loader->clear_recovery_command();
        require(loader->joint_pos().isApprox(frozen), "Resume the exact interpolated fall sample");
        require(loader->anchor_quaternion_w().isApprox(frozen_anchor), "Resume the original torso anchor");

        State_MimicRecovery::motion = loader;
        isaaclab::ManagerBasedRLEnv mimic_env(deploy, robot);
        mimic_env.alg = std::make_unique<isaaclab::OrtRunner>(gangnam / "exported/policy.onnx");
        mimic_env.reset();
        const auto mimic_obs = mimic_env.observation_manager->compute();
        require(mimic_obs.at("obs").size() == 154, "Gangnam requires 154 observations");
        require(mimic_obs.at("time_step").size() == 1, "Gangnam time_step input");
        for(std::size_t i = 0; i < ids.size(); ++i) {
            near(mimic_obs.at("obs")[i], frozen[ids[i]], "Motion SDK-to-policy joint mapping");
        }
        const auto actions = mimic_env.alg->act(mimic_obs);
        require(actions.size() == 29, "Gangnam model must output 29 actions");
        for(float value : actions) require(std::isfinite(value), "Finite ONNX action");

        // Existing policies must still enter, infer, and produce motor targets.
        for(auto& state : fsm.states) {
            const auto name = state->getStateString();
            if(name == "Passive" || name == "FixStand") continue;
            state->enter();
            wait_steps(100);
            state->exit();
            state->run();
            for(int i = 0; i < 29; ++i) {
                require(std::isfinite(FSMState::lowcmd->msg_.motor_cmd()[i].q()), name + " finite target");
            }
        }

        // A short motion must not time out while the policy is recovering.
        param::config["FSM"]["Mimic_GangnamRecovery"]["time_end"] = 0.06f;
        State_MimicRecovery recovery(6, "Mimic_GangnamRecovery");
        const Eigen::Quaternionf fallen(Eigen::AngleAxisf(1.2f, Eigen::Vector3f::UnitX()));
        set_pose(fallen, recovery_values);
        recovery.enter();
        wait_steps(220);
        require(!recovery.registered_checks.back().first(), "No motion timeout during get-up");
        recovery.exit();
        require(State_MimicRecovery::motion->recovery_command_active(), "Detect a fall");
        require(State_MimicRecovery::motion->current_frame() == 0, "Freeze the fall frame");
        recovery.enter();
        wait_steps(100);
        set_pose(Eigen::Quaternionf::Identity(), recovery_values);
        wait_steps(300);
        require(!recovery.registered_checks.back().first(), "Require a full second of standing");
        wait_steps(1050);
        recovery.exit();
        require(!State_MimicRecovery::motion->recovery_command_active(), "Resume after stable standing");
        require(recovery.registered_checks.back().first(), "Finish after resumed motion completes");
        FSMState::lowstate->timeout = true;
        bool timeout_to_passive = false;
        for(const auto& check : recovery.registered_checks) {
            if(check.second == 1 && check.first()) timeout_to_passive = true;
        }
        require(timeout_to_passive, "DDS timeout protection remains available");
        std::cout << "PASS: seven states, both new ONNX models, joint mapping, history, command limiting, fall freeze and stable resume\n";
    } catch(const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
