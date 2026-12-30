#pragma once

#include "ClimbDepth.h"
#include "isaaclab/envs/manager_based_rl_env.h"

namespace climb {

// Only the four current sensor terms are perturbed, before history and the
// ONNX graph's internal RMS. The deployed velocity term is called joint_vel_rel.
inline void enable_proprio_noise(isaaclab::ObservationManager& observations,
                                const YAML::Node& cfg, uint32_t seed) {
    observations.set_uniform_noise("proprio", {
        {"projected_gravity", cfg["projected_gravity"].as<float>()},
        {"base_ang_vel", cfg["base_ang_vel"].as<float>()},
        {"joint_pos_rel", cfg["joint_pos_rel"].as<float>()},
        {"joint_vel_rel", cfg["joint_vel"].as<float>()},
    }, seed ^ 0x85ebca6bu);
}

// Only the depth pixels are preprocessed on the host. The single ONNX graph
// contains the 468-D running statistics, four-frame CNN and deterministic actor.
class Stage4APolicy final : public DepthPolicyBase {
public:
    static constexpr std::size_t kProprio=468, kInput=kProprio+kHistory*kPixels, kActions=29;

    Stage4APolicy(const std::filesystem::path& exported, DepthReceiver& receiver, double timeout,
                  isaaclab::ManagerBasedRLEnv& env)
        : DepthPolicyBase(receiver,timeout), observations_(*env.observation_manager) {
        const auto contract=env.cfg["policy_contract"];
        if (contract["proprio_dim"].as<std::size_t>()!=kProprio ||
            contract["observation_dim"].as<std::size_t>()!=kInput ||
            contract["action_dim"].as<std::size_t>()!=kActions)
            throw std::runtime_error("Stage 4A requires 468 proprio, 6612 inputs and 29 actions");
        taps_=contract["depth_taps"].as<std::vector<int>>();
        if (taps_.size()!=kHistory || *std::min_element(taps_.begin(),taps_.end())<0)
            throw std::runtime_error("Stage 4A requires four nonnegative depth taps");
        slots_.resize(1u+*std::max_element(taps_.begin(),taps_.end()));

        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(1);
        options.SetGraphOptimizationLevel(ORT_ENABLE_EXTENDED);
        const auto path=exported/contract["model"].as<std::string>();
        session_=std::make_unique<Ort::Session>(ort_,path.c_str(),options);
        if (session_->GetInputCount()!=1 || session_->GetOutputCount()!=1)
            throw std::runtime_error("Stage 4A requires exactly one ONNX input and output");
        Ort::AllocatorWithDefaultOptions allocator;
        check_tensor(session_->GetInputTypeInfo(0),session_->GetInputNameAllocated(0,allocator).get(),"obs",kInput);
        check_tensor(session_->GetOutputTypeInfo(0),session_->GetOutputNameAllocated(0,allocator).get(),"actions",kActions);
    }

    std::size_t proprio_dim() const override { return kProprio; }
    std::size_t observation_dim() const override { return kInput; }
    const std::array<float,kInput>& last_observation() const { return input_; }

    void hold_control_steps(std::size_t count) override {
        // The robot cache still contains the previous sample and the action
        // manager still holds the last raw action. No sensor read or ONNX run.
        for (std::size_t i=0; i<count; ++i) {
            observations_.compute(/*held=*/true);
            if (filled_) {
                const auto previous=head_;
                head_=(head_+1)%slots_.size();
                slots_[head_]=slots_[previous];
            }
        }
    }

    std::vector<float> act(std::unordered_map<std::string,std::vector<float>> obs) override {
        const auto& proprio=obs.at("proprio");
        if (proprio.size()!=kProprio) throw std::runtime_error("Stage 4A proprio width mismatch");
        const auto frame=take_frame();
        if (filled_) head_=(head_+1)%slots_.size();
        std::copy(frame.pixels.begin(),frame.pixels.end(),slots_[head_].begin());
        if (!filled_) {
            std::fill(slots_.begin(),slots_.end(),slots_[head_]);
            filled_=true;
        }
        auto dst=std::copy(proprio.begin(),proprio.end(),input_.begin());
        for (int tap:taps_) {
            const auto& slot=slots_[(head_+slots_.size()-tap)%slots_.size()];
            dst=std::copy(slot.begin(),slot.end(),dst);
        }
        if (!std::all_of(input_.begin(),input_.end(),[](float x){return std::isfinite(x);}))
            throw std::runtime_error("Non-finite Stage 4A observation");

        // Bind batch 1 explicitly. A symbolic -1 is never part of a buffer size.
        constexpr int64_t input_shape[]={1,kInput}, output_shape[]={1,kActions};
        const char* input_name="obs";
        const char* output_name="actions";
        std::vector<float> result(kActions);
        auto input=Ort::Value::CreateTensor<float>(memory_,input_.data(),input_.size(),input_shape,2);
        auto output=Ort::Value::CreateTensor<float>(memory_,result.data(),result.size(),output_shape,2);
        session_->Run(Ort::RunOptions{nullptr},&input_name,&input,1,&output_name,&output,1);
        if (!std::all_of(result.begin(),result.end(),[](float x){return std::isfinite(x);}))
            throw std::runtime_error("Non-finite Stage 4A action");
        receiver_.confirm(frame);
        std::lock_guard<std::mutex> lock(act_mtx_);
        action=result;
        return result;
    }

private:
    static void check_tensor(const Ort::TypeInfo& type, const std::string& name,
                             const char* expected, int64_t width) {
        const auto tensor=type.GetTensorTypeAndShapeInfo();
        const auto shape=tensor.GetShape();
        if (name!=expected || tensor.GetElementType()!=ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            shape.size()!=2 || (shape[0]!=-1 && shape[0]!=1) || shape[1]!=width)
            throw std::runtime_error(std::string("Stage 4A ONNX contract mismatch for ")+expected);
    }

    void clear_frames() override { filled_=false; head_=0; }

    isaaclab::ObservationManager& observations_;
    std::vector<int> taps_;
    std::vector<std::array<float,kPixels>> slots_;
    std::size_t head_=0;
    bool filled_=false;
    std::array<float,kInput> input_{};
    Ort::Env ort_{ORT_LOGGING_LEVEL_WARNING,"stage4a"};
    Ort::MemoryInfo memory_=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
    std::unique_ptr<Ort::Session> session_;
};
}  // namespace climb
