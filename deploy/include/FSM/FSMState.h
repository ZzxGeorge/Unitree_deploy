#pragma once

#include "Types.h"
#include "param.h"
#include "FSM/BaseState.h"
#include "isaaclab/devices/keyboard/keyboard.h"
#include "unitree_joystick_dsl.hpp"

#include <exception>
#include <functional>
#include <limits>

class FSMState : public BaseState
{
public:
    FSMState(int state, std::string state_string) 
    : BaseState(state, state_string) 
    {
        spdlog::info("Initializing State_{} ...", state_string);

        auto transitions = param::config["FSM"][state_string]["transitions"];

        if(transitions)
        {
            for(auto it = transitions.begin(); it != transitions.end(); ++it)
            {
                const std::string target_fsm = it->first.as<std::string>();
                if(!FSMStringMap.right.count(target_fsm))
                {
                    spdlog::warn("FSM State_'{}' not found in FSMStringMap!", target_fsm);
                    continue;
                }

                int fsm_id = FSMStringMap.right.at(target_fsm);

                const auto transition = it->second;
                const auto joystick_condition = transition.IsScalar() ? transition : transition["joystick"];
                if(joystick_condition)
                {
                    unitree::common::dsl::Parser p(joystick_condition.as<std::string>());
                    auto ast = p.Parse();
                    auto func = unitree::common::dsl::Compile(*ast);
                    registered_checks.emplace_back(
                        std::make_pair(
                            [func]()->bool{ return func(FSMState::lowstate->joystick); },
                            fsm_id
                        )
                    );
                }

                const auto keyboard_condition = transition.IsMap() ? transition["keyboard"] : YAML::Node();
                if(keyboard_condition)
                {
                    const std::string key = keyboard_condition.as<std::string>();
                    registered_checks.emplace_back(
                        std::make_pair(
                            [key]()->bool{
                                return FSMState::keyboard && FSMState::keyboard->is_pressed(key);
                            },
                            fsm_id
                        )
                    );
                }
            }
        }

        // register for all states
        registered_checks.emplace_back(
            std::make_pair(
                []()->bool{ return lowstate->isTimeout(); },
                FSMStringMap.right.at("Passive")
            )
        );
    }

    void pre_run()
    {
        lowstate->update();
        if(keyboard) keyboard->update();
        last_inference_s = std::numeric_limits<double>::quiet_NaN();
    }

    void post_run()
    {
        if(pre_publish_hook)
        {
            try
            {
                pre_publish_hook();
            }
            catch(const std::exception& e)
            {
                spdlog::error("Pre-publish hook disabled after exception: {}", e.what());
                pre_publish_hook = nullptr;
            }
            catch(...)
            {
                spdlog::error("Pre-publish hook disabled after unknown exception.");
                pre_publish_hook = nullptr;
            }
        }
        lowcmd->unlockAndPublish();
    }

    static std::unique_ptr<LowCmd_t> lowcmd;
    static std::shared_ptr<LowState_t> lowstate;
    static std::shared_ptr<Keyboard> keyboard;
    inline static double last_inference_s = std::numeric_limits<double>::quiet_NaN();
    inline static std::function<void()> pre_publish_hook;
};
