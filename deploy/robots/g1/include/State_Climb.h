#pragma once

#include "FSM/FSMState.h"
#include "isaaclab/envs/manager_based_rl_env.h"
#include "ClimbDepth.h"

class State_Climb : public FSMState {
public:
    State_Climb(int state, std::string name);
    ~State_Climb() { exit(); }
    bool can_enter() const override;
    void enter() override;
    void run() override;
    void exit() override;
private:
    std::unique_ptr<climb::DepthReceiver> depth_;
    std::unique_ptr<isaaclab::ManagerBasedRLEnv> env_;
    climb::DepthPolicy* policy_=nullptr;
    std::thread policy_thread_;
    std::atomic<bool> running_{false}, fault_{false};
    std::mutex target_mutex_;
    std::vector<float> target_;
    double timeout_=0.5;
    bool use_sim_time_=false;
    bool allow_slow_simulation_=false;
    double realtime_error_=0.2;
    uint32_t max_control_lateness_ms_=60;
    unsigned max_skipped_steps_per_second_=3;
};

REGISTER_FSM(State_Climb)
