// 使用 #include 引入头文件
// 因为这些头文件中包含了类似 REGISTER_FSM(State_Passive), REGISTER_FSM(State_RLBase) 等字段，因此程序进入 main() 之前，这些状态类型会被自动注册
#include "FSM/CtrlFSM.h"
#include "FSM/State_Passive.h"
#include "FSM/State_FixStand.h"
#include "FSM/State_RLBase.h"
#include "State_Mimic.h"
#include "State_MimicRecovery.h"
#include "State_Climb.h"
#include "g1_health_logger.h"

std::unique_ptr<LowCmd_t> FSMState::lowcmd = nullptr;
std::shared_ptr<LowState_t> FSMState::lowstate = nullptr;
std::shared_ptr<Keyboard> FSMState::keyboard = nullptr;

void init_fsm_state()
{
    auto lowcmd_sub = std::make_shared<unitree::robot::g1::subscription::LowCmd>();
    usleep(0.2 * 1e6);
    if(!lowcmd_sub->isTimeout())
    {
        spdlog::critical("The other process is using the lowcmd channel, please close it first.");
        unitree::robot::go2::shutdown();
        // exit(0);
    }
    FSMState::lowcmd = std::make_unique<LowCmd_t>();
    FSMState::lowstate = std::make_shared<LowState_t>();
    spdlog::info("Waiting for connection to robot...");
    FSMState::lowstate->wait_for_connection();
    spdlog::info("Connected to robot.");
}

int main(int argc, char** argv)
{
    // Load parameters
    auto vm = param::helper(argc, argv);
    FSMState::keyboard = std::make_shared<Keyboard>(vm["network"].as<std::string>() == "lo");

    std::cout << " --- Unitree Robotics --- \n";
    std::cout << "     G1-29dof Controller \n";

    // Unitree DDS Config
    unitree::robot::ChannelFactory::Instance()->Init(0, vm["network"].as<std::string>());

    init_fsm_state();

    FSMState::lowcmd->msg_.mode_machine() = 5; // 29dof
    if(!FSMState::lowcmd->check_mode_machine(FSMState::lowstate)) {
        spdlog::critical("Unmatched robot type.");
        exit(-1);
    }

    auto health_log_config = param::config["health_log"];
    if(health_log_config && health_log_config["out_dir"])
    {
        std::filesystem::path out_dir = health_log_config["out_dir"].as<std::string>();
        if(out_dir.is_relative())
        {
            health_log_config["out_dir"] = (param::proj_dir / out_dir).lexically_normal().string();
        }
    }
    g1health::G1HealthLogger::initFromConfig(health_log_config);
    auto* health_logger = &g1health::G1HealthLogger::instance();
    if(health_logger->enabled())
    {
        FSMState::pre_publish_hook = [health_logger, action_by_joint = std::vector<float>(29)]() mutable
        {
            for(size_t i = 0; i < action_by_joint.size(); ++i)
            {
                action_by_joint[i] = FSMState::lowcmd->msg_.motor_cmd()[i].q();
            }
            health_logger->logCycle(
                FSMState::lowstate->msg_, FSMState::lowcmd->msg_, action_by_joint,
                g1health::nanv(), FSMState::last_inference_s, g1health::nanv());
        };
    }

    // Initialize FSM
    auto fsm = std::make_unique<CtrlFSM>(param::config["FSM"]);
    fsm->start();

    std::cout << "Enabled states (see selected YAML for transition keys):\n";
    for(const auto& item:param::config["FSM"]["_"])
        std::cout << "  " << item.first.as<std::string>() << " (id=" << item.second["id"].as<int>() << ")\n";
    std::cout << "Keyboard velocity: [W/S] forward/backward, [A/D] left/right, [Q/E] turn.\n";

    while (true)
    {
        sleep(1);
        FSMState::keyboard->print_velocity();
    }
    
    return 0;
}

