// Companion to test_stage4a_policy.py. Exercise the real observation/action
// managers with in-memory SDK messages and no simulator, DDS or robot.
#include "State_Climb.h"
#include "Stage4APolicy.h"
#include "unitree_articulation.h"
#include "isaaclab/envs/mdp/observations/observations.h"
#include "isaaclab/envs/mdp/actions/joint_actions.h"

std::unique_ptr<LowCmd_t> FSMState::lowcmd;
std::shared_ptr<LowState_t> FSMState::lowstate;
std::shared_ptr<Keyboard> FSMState::keyboard;

int main(int argc, char** argv) {
    try {
        if (argc!=4 && argc!=6)
            throw std::runtime_error("Usage: stage4a_offline_test POLICY_DIR samples.npy outputs.npy [NOISE_YAML SEED]");
        const std::filesystem::path folder=argv[1];
        auto cfg=YAML::LoadFile((folder/"params/deploy.yaml").string());
        const auto samples=cnpy::npy_load(argv[2]);
        // Reset, skipped slots, command, pelvis quaternion, gyro, SDK q, SDK dq, Z.
        constexpr std::size_t columns=2+3+4+3+29+29+climb::kPixels;
        if (samples.dtype!="<f4" || samples.fortran_order || samples.shape.size()!=2 || samples.shape[1]!=columns)
            throw std::runtime_error("Bad Stage 4A sensor fixture");
        auto state=std::make_shared<LowState_t>();
        state->msg_.imu_state().quaternion()={1,0,0,0};
        auto robot=std::make_shared<unitree::BaseArticulation<LowState_t::SharedPtr>>(state,nullptr);
        isaaclab::ManagerBasedRLEnv env(cfg,robot);
        if (argc==6)
            climb::enable_proprio_noise(*env.observation_manager,YAML::LoadFile(argv[4])["proprio"],
                                         static_cast<uint32_t>(std::stoul(argv[5])));
        const auto camera=cfg["depth_camera"];
        const auto near_m=camera["near_m"].as<float>(), far_m=camera["far_m"].as<float>();
        climb::DepthReceiver receiver("127.0.0.1",0,near_m,far_m);
        env.alg=std::make_unique<climb::Stage4APolicy>(folder/"exported",receiver,.5,env);
        auto& policy=static_cast<climb::Stage4APolicy&>(*env.alg);
        constexpr auto width=climb::Stage4APolicy::kInput+2*climb::Stage4APolicy::kActions;
        std::vector<float> result(samples.shape[0]*width);
        uint64_t session=0;
        for (std::size_t i=0; i<samples.shape[0]; ++i) {
            const float* row=samples.data<float>()+i*columns;
            policy.hold_control_steps(static_cast<std::size_t>(row[1]));
            // Test injection only. The deployed YAML leaves fixed_command disabled.
            env.cfg["commands"]["base_velocity"]["fixed_command"]=std::vector<float>(row+2,row+5);
            auto& imu=state->msg_.imu_state();
            std::copy_n(row+5,4,imu.quaternion().begin());
            std::copy_n(row+9,3,imu.gyroscope().begin());
            for (int j=0; j<29; ++j) {
                auto& motor=state->msg_.motor_state()[j];
                motor.q()=row[12+j];
                motor.dq()=row[41+j];
            }
            if (row[0]!=0) {
                ++session;
                env.reset();
                policy.reset_history();
            }
            climb::DepthFrame frame;
            frame.session=session;
            frame.received=std::chrono::steady_clock::now();
            for (std::size_t j=0; j<climb::kPixels; ++j)
                frame.pixels.push_back(climb::normalize_depth(row[70+j],near_m,far_m));
            policy.use_frame(std::move(frame));
            env.step();
            for (int j=0; j<29; ++j) {
                const auto sdk=static_cast<int>(robot->data.joint_ids_map[j]);
                if (robot->data.joint_pos[j]!=row[12+sdk] || robot->data.joint_vel[j]!=row[41+sdk] ||
                    state->msg_.motor_state()[sdk].q()!=row[12+sdk] ||
                    state->msg_.motor_state()[sdk].dq()!=row[41+sdk])
                    throw std::runtime_error("Policy observations modified joint state");
            }
            const auto& obs=policy.last_observation();
            const auto raw=env.action_manager->action();
            LowCmd_t command;
            climb::write_motor_targets(command,robot->data.joint_ids_map,env.action_manager->processed_actions());
            auto dst=std::copy(obs.begin(),obs.end(),result.data()+i*width);
            dst=std::copy(raw.begin(),raw.end(),dst);
            for (int j=0; j<29; ++j) *dst++=command.msg_.motor_cmd()[j].q();
        }
        cnpy::npy_save(argv[3],result.data(),{samples.shape[0],width});
    } catch (const std::exception& error) {
        std::cerr<<"Stage 4A offline test failed: "<<error.what()<<'\n';
        return 1;
    }
    return 0;
}
