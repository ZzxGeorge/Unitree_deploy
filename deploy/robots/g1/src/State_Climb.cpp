#include "State_Climb.h"
#include "Stage4APolicy.h"
#include "unitree_articulation.h"
#include "isaaclab/envs/mdp/observations/observations.h"
#include "isaaclab/envs/mdp/actions/joint_actions.h"
#include <set>

namespace isaaclab { namespace mdp {
REGISTER_OBSERVATION(climb_velocity_commands) {
    const auto fixed=env->cfg["commands"]["base_velocity"]["fixed_command"];
    if(fixed && !fixed.IsNull()) {
        auto command=fixed.as<std::vector<float>>();
        if(command.size()!=3 || !std::all_of(command.begin(),command.end(),[](float x){return std::isfinite(x);}))
            throw std::runtime_error("fixed_command requires three finite velocity values");
        return command;
    }
    return velocity_commands(env, params);
}
}}

State_Climb::State_Climb(int state, std::string name) : FSMState(state,name) {
    const auto cfg=param::config["FSM"][name];
    const auto dir=param::parser_policy_dir(cfg["policy_dir"].as<std::string>());
    const auto deploy=YAML::LoadFile((dir/"params/deploy.yaml").string());
    const auto ids=deploy["joint_ids_map"].as<std::vector<int>>();
    if(ids.size()!=29 || std::set<int>(ids.begin(),ids.end()).size()!=29 ||
       *std::min_element(ids.begin(),ids.end())!=0 || *std::max_element(ids.begin(),ids.end())!=28)
        throw std::runtime_error("Climb joint mapping must be a permutation of 0..28");
    env_=std::make_unique<isaaclab::ManagerBasedRLEnv>(deploy,
        std::make_shared<unitree::BaseArticulation<LowState_t::SharedPtr>>(lowstate,keyboard.get()));
    if(std::abs(env_->step_dt-0.02f)>1e-6f) throw std::runtime_error("Climb policy requires 50 Hz control");
    timeout_=cfg["depth"]["timeout_s"].as<double>(0.5);
    if(!std::isfinite(timeout_) || timeout_<=0) throw std::runtime_error("Invalid depth timeout");
    const float near=cfg["depth"]["near_m"].as<float>(.3f);
    const float far=cfg["depth"]["far_m"].as<float>(3.f);
    if (deploy["depth_camera"] &&
        (deploy["depth_camera"]["near_m"].as<float>()!=near || deploy["depth_camera"]["far_m"].as<float>()!=far))
        throw std::runtime_error("Depth preprocessing range differs from the training deployment");
    depth_=std::make_unique<climb::DepthReceiver>(cfg["depth"]["bind"].as<std::string>("127.0.0.1"),
        cfg["depth"]["port"].as<int>(15151),near,far);
    const auto sim=deploy["sim2sim"];
    use_sim_time_=sim && sim["use_sim_time"].as<bool>(false);
    allow_slow_simulation_=sim && sim["allow_slow_simulation"].as<bool>(false);
    realtime_error_=sim ? sim["max_realtime_error"].as<double>(.2) : .2;
    if(sim && sim["clock_timeout_s"]) timeout_=sim["clock_timeout_s"].as<double>();
    if(!std::isfinite(timeout_) || timeout_<=0) throw std::runtime_error("Invalid simulation clock timeout");
    if (!std::isfinite(realtime_error_) || realtime_error_<=0 || realtime_error_>=1)
        throw std::runtime_error("Invalid simulation realtime tolerance");
    const double max_lateness=sim ? sim["max_control_lateness_s"].as<double>(.06) : .06;
    const int max_skipped=sim ? sim["max_skipped_steps_per_second"].as<int>(3) : 3;
    if (!std::isfinite(max_lateness) || max_lateness<0 || max_lateness>=timeout_ ||
        max_skipped<0 || max_skipped>50)
        throw std::runtime_error("Invalid simulation control timing recovery limits");
    max_control_lateness_ms_=static_cast<uint32_t>(std::lround(max_lateness*1000));
    max_skipped_steps_per_second_=static_cast<unsigned>(max_skipped);
    const auto contract=deploy["policy_contract"];
    if (param::proprio_noise.IsMap()) {
        if (!use_sim_time_ || !contract || contract["proprio_dim"].as<int>(0)!=468)
            throw std::invalid_argument("Observation noise requires a 468D sim-clock Climb policy");
        const auto& cfg_noise=param::proprio_noise;
        climb::enable_proprio_noise(*env_->observation_manager,cfg_noise,param::noise_seed);
        spdlog::info("Climb uniform noise half-ranges: gravity={}, gyro={}, joint_pos_rel={}, joint_vel={}",
            cfg_noise["projected_gravity"].as<float>(),cfg_noise["base_ang_vel"].as<float>(),
            cfg_noise["joint_pos_rel"].as<float>(),cfg_noise["joint_vel"].as<float>());
    }
    const bool stage4a=contract && contract["format"].as<std::string>("")=="stage4a_onnx";
    std::unique_ptr<climb::DepthPolicyBase> policy;
    if (stage4a) {
        // Keep manual speed tuning in the profile, outside the hashed export.
        if (cfg["keyboard"]) {
            auto keys=env_->cfg["commands"]["base_velocity"]["keyboard"];
            for (const auto& entry:cfg["keyboard"])
                keys[entry.first.as<std::string>()]=entry.second.as<float>();
        }
        policy=std::make_unique<climb::Stage4APolicy>(dir/"exported",*depth_,timeout_,*env_);
    } else {
        policy=std::make_unique<climb::DepthPolicy>(dir/"exported",*depth_,timeout_,
            contract ? contract["proprio_dim"].as<std::size_t>() : 0);
        if (contract && (contract["observation_dim"].as<std::size_t>()!=policy->observation_dim() ||
            contract["feature_dim"].as<int>()!=64 || contract["action_dim"].as<int>()!=29))
            throw std::runtime_error("Configured depth policy contract differs from actual ONNX");
    }
    policy_=policy.get(); env_->alg=std::move(policy);
    registered_checks.insert(registered_checks.begin(),{
        [this] {
            if (fault_.load()) return true;
            if (depth_->fresh(timeout_)) return false;
            spdlog::warn("Climb: depth stream timed out after {} s; switching to Passive", timeout_);
            return true;
        }, FSMStringMap.right.at("Passive")});
    spdlog::info("Climb: {}, 50 Hz, {}-D proprio, {}-D observation, 4 depth frames, sim clock={}, allow slow simulation={}, port {}",
        stage4a ? "Stage 4A" : "split ONNX",policy_->proprio_dim(),policy_->observation_dim(),use_sim_time_,allow_slow_simulation_,
        cfg["depth"]["port"].as<int>(15151));
}

bool State_Climb::can_enter() const {
    if (depth_->fresh(timeout_)) return true;
    spdlog::warn("Climb entry rejected: no fresh depth UDP frame in the last {} s", timeout_);
    return false;
}

void State_Climb::enter() {
    exit(); fault_=false;
    env_->robot->update();
    { std::lock_guard<std::mutex> lock(target_mutex_);
      target_.assign(env_->robot->data.joint_pos.data(),env_->robot->data.joint_pos.data()+29); }
    for(int i=0;i<29;++i) {
        auto& cmd=lowcmd->msg_.motor_cmd()[i];
        cmd.kp()=env_->robot->data.joint_stiffness[i]; cmd.kd()=env_->robot->data.joint_damping[i];
        cmd.dq()=0; cmd.tau()=0;
    }
    env_->reset(); policy_->reset_history(); running_=true;
    policy_thread_=std::thread([this]{
        auto next=std::chrono::steady_clock::now();
        auto clock_updated=next, metric_wall=next;
        const auto period=std::chrono::duration_cast<std::chrono::steady_clock::duration>(
            std::chrono::duration<double>(env_->step_dt));
        const uint32_t period_ms=static_cast<uint32_t>(std::lround(env_->step_dt*1000));
        const auto read_tick=[this] {
            std::lock_guard<std::mutex> lock(lowstate->mutex_);
            return lowstate->msg_.tick();
        };
        uint32_t previous_tick=read_tick();
        uint32_t next_tick=(previous_tick/period_ms+1)*period_ms;
        uint32_t metric_tick=previous_tick;
        std::deque<uint32_t> missed_steps;
        uint32_t metric_skipped=0, metric_lateness=0, metric_control_steps=0;
        uint64_t session=depth_->latest().session;
        while(running_) {
            try {
                uint32_t tick=read_tick();
                if(use_sim_time_) {
                    const auto now=std::chrono::steady_clock::now();
                    const uint32_t state_gap=tick>=previous_tick ? tick-previous_tick : 0;
                    const double wall_gap=std::chrono::duration<double,std::milli>(now-clock_updated).count();
                    if(tick!=previous_tick) clock_updated=now;
                    if(tick<previous_tick) {
                        const auto deadline=now+std::chrono::duration<double>(timeout_);
                        while(running_ && depth_->latest().session==session &&
                              std::chrono::steady_clock::now()<deadline)
                            std::this_thread::sleep_for(std::chrono::milliseconds(1));
                        if(!running_) break;
                        if(depth_->latest().session==session)
                            throw std::runtime_error("Simulation reset without a new camera session");
                        env_->reset(); policy_->reset_history();
                        {
                            std::lock_guard<std::mutex> lock(target_mutex_);
                            target_.assign(env_->robot->data.joint_pos.data(),
                                           env_->robot->data.joint_pos.data()+29);
                        }
                        session=depth_->latest().session;
                        next_tick=(tick/period_ms+1)*period_ms;
                        metric_tick=tick; metric_wall=now;
                        missed_steps.clear();metric_skipped=0;metric_lateness=0;metric_control_steps=0;
                        spdlog::info("Climb simulation reset: action and observation histories cleared");
                    }
                    previous_tick=tick;
                    if(std::chrono::duration<double>(now-clock_updated).count()>timeout_)
                        throw std::runtime_error("Simulation clock stalled");
                    if(tick<next_tick) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                        continue;
                    }
                    const uint32_t lateness=tick-next_tick;
                    const uint32_t skipped=lateness/period_ms;
                    metric_lateness=std::max(metric_lateness,lateness);
                    if(lateness>max_control_lateness_ms_)
                        throw std::runtime_error(fmt::format(
                            "Simulation control lateness {} ms exceeds {} ms (tick={}, due={}, state_gap={} ms, wall_gap={:.1f} ms)",
                            lateness,max_control_lateness_ms_,tick,next_tick,state_gap,wall_gap));
                    while(!missed_steps.empty() && tick-missed_steps.front()>=1000) missed_steps.pop_front();
                    if(missed_steps.size()+skipped>max_skipped_steps_per_second_)
                        throw std::runtime_error(fmt::format(
                            "Too many skipped simulation control steps: {} in 1 s (limit {})",
                            missed_steps.size()+skipped,max_skipped_steps_per_second_));
                    if(skipped) {
                        for(uint32_t i=0;i<skipped;++i) missed_steps.push_back(tick);
                        metric_skipped+=skipped;
                        policy_->hold_control_steps(skipped);
                        spdlog::warn("Climb timing recovery: late={} ms, held_steps={}, state_gap={} ms, wall_gap={:.1f} ms, last_inference_ms={:.2f}",
                            lateness,skipped,state_gap,wall_gap,env_->last_inference_s.load()*1000);
                    }
                    // Keep the original absolute 20 ms grid. Infer once using
                    // the current state, rather than replaying missed actions.
                    next_tick+=(skipped+1)*period_ms;
                }
                auto frame=use_sim_time_ ? depth_->latest_at(tick*.001) : depth_->latest();
                if(frame.pixels.empty()) throw std::runtime_error("No arrived depth frame at this control timestamp");
                if(session && frame.session!=session) {
                    // The reset UDP image can beat the reset DDS tick. Keep the
                    // previous session until the clock can consume the new one.
                    if (use_sim_time_ && frame.simulation_time==0. && tick>period_ms) continue;
                    env_->reset(); policy_->reset_history();
                }
                session=frame.session;
                policy_->use_frame(frame);
                env_->step();
                ++metric_control_steps;
                auto target=env_->action_manager->processed_actions();
                {
                    std::lock_guard<std::mutex> lock(target_mutex_);
                    target_=std::move(target);
                }
                if(use_sim_time_ && tick-metric_tick>=1000) {
                    const auto now=std::chrono::steady_clock::now();
                    const double ratio=(tick-metric_tick)*.001/
                        std::chrono::duration<double>(now-metric_wall).count();
                    spdlog::info("Climb sim_t={:.3f} RTF={:.3f} frame={} session={} age_ms={:.1f} inference_ms={:.2f} held_steps={} max_lateness_ms={} control_steps={}",
                        tick*.001,ratio,frame.sequence,session,
                        (tick*.001-frame.simulation_time)*1000,env_->last_inference_s.load()*1000,
                        metric_skipped,metric_lateness,metric_control_steps);
                    metric_tick=tick; metric_wall=now;
                    metric_skipped=0;metric_lateness=0;metric_control_steps=0;
                    if(ratio>1.+realtime_error_ || (!allow_slow_simulation_ && ratio<1.-realtime_error_))
                        throw std::runtime_error("Simulation realtime factor outside configured tolerance");
                    if(allow_slow_simulation_ && ratio<1.-realtime_error_)
                        spdlog::warn("Climb slow simulation: RTF={:.3f}; continuing on the 50 Hz simulation clock",ratio);
                }
            } catch(const std::exception& e) {
                spdlog::error("Climb stopped: {}",e.what()); fault_=true; break;
            }
            if(!use_sim_time_) {
                next+=period;
                std::this_thread::sleep_until(next);
            }
        }
    });
}

void State_Climb::run() {
    last_inference_s=env_->last_inference_s.load(std::memory_order_relaxed);
    std::lock_guard<std::mutex> lock(target_mutex_);
    climb::write_motor_targets(*lowcmd,env_->robot->data.joint_ids_map,target_);
}

void State_Climb::exit() { running_=false; if(policy_thread_.joinable()) policy_thread_.join(); }
