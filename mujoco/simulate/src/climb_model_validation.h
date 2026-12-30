#pragma once
#include <mujoco/mujoco.h>
#include <yaml-cpp/yaml.h>
#include <cmath>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

inline void validate_climb_model(const mjModel* model,const YAML::Node& deploy) {
    const auto camera = deploy["depth_camera"];
    if (deploy["policy_contract"] && deploy["policy_contract"]["format"].as<std::string>("") == "stage4a_onnx") {
        const int id = mj_name2id(model, mjOBJ_CAMERA, "climb_depth");
        const auto frame = camera["frame"].as<std::string>();
        const auto pos = camera["position"].as<std::vector<double>>();
        const auto optical = camera["optical_quaternion_wxyz"].as<std::vector<double>>();
        if (id < 0 || frame != "torso_link" || model->cam_bodyid[id] != mj_name2id(model, mjOBJ_BODY, frame.c_str()) ||
            model->cam_mode[id] != mjCAMLIGHT_FIXED || pos.size() != 3 || optical.size() != 4)
            throw std::runtime_error("Stage 4A requires a fixed torso_link depth camera");
        for (int i = 0; i < 3; ++i)
            if (std::abs(model->cam_pos[3*id+i]-pos[i]) > 1e-7)
                throw std::runtime_error("Depth camera offset differs from the Stage 4A export");
        // Optical (+Y down, +Z forward) to MuJoCo: postmultiply by Rx(pi).
        const double q[4] = {-optical[1], optical[0], optical[3], -optical[2]};
        double dot = 0.;
        for (int i = 0; i < 4; ++i) dot += q[i]*model->cam_quat[4*id+i];
        if (std::abs(std::abs(dot)-1.) > 1e-8)
            throw std::runtime_error("Depth camera orientation differs from the Stage 4A export");
    }
    const auto sdk=deploy["sdk_joint_names"].as<std::vector<std::string>>();
    const auto policy=deploy["policy_joint_names"].as<std::vector<std::string>>();
    const auto map=deploy["joint_ids_map"].as<std::vector<int>>();
    const auto efforts=deploy["effort_limits"].as<std::vector<double>>();
    const auto armature=deploy["armature"].as<std::vector<double>>();
    if (model->nu!=29 || sdk.size()!=29 || policy.size()!=29 || map.size()!=29 ||
        efforts.size()!=29 || armature.size()!=29 ||
        std::set<std::string>(sdk.begin(),sdk.end()).size()!=29 ||
        std::set<int>(map.begin(),map.end()).size()!=29)
        throw std::runtime_error("Invalid or duplicate climb joint mapping");
    std::cout<<"policy_index policy_joint MuJoCo_joint_name MuJoCo_joint_id SDK_motor MuJoCo_actuator\n";
    for (int i=0;i<29;++i) {
        const int motor=map[i];
        if (motor<0 || motor>=29 || sdk[motor]!=policy[i])
            throw std::runtime_error("Policy-to-SDK mapping differs from joint names");
        const int joint=mj_name2id(model,mjOBJ_JOINT,policy[i].c_str());
        if (joint<0 || model->actuator_trnid[2*motor]!=joint ||
            model->actuator_trntype[motor]!=mjTRN_JOINT ||
            model->actuator_biastype[motor]!=mjBIAS_NONE ||
            std::abs(model->actuator_gainprm[mjNGAIN*motor]-1.)>1e-12 ||
            std::abs(model->actuator_gear[6*motor]-1.)>1e-12)
            throw std::runtime_error("Actuator must be the SDK-ordered direct torque motor; duplicate PD is forbidden");
        if (!model->actuator_ctrllimited[motor] ||
            std::abs(model->actuator_ctrlrange[2*motor]+efforts[motor])>1e-8 ||
            std::abs(model->actuator_ctrlrange[2*motor+1]-efforts[motor])>1e-8 ||
            std::abs(model->dof_armature[model->jnt_dofadr[joint]]-armature[motor])>1e-10)
            throw std::runtime_error("MuJoCo armature or torque range differs from v2 training");
        for (int group=0;group<3;++group) {
            const int sensor=group*29+motor;
            if (model->nsensor<=sensor || model->sensor_adr[sensor]!=sensor ||
                model->sensor_dim[sensor]!=1 || model->sensor_objid[sensor]!=joint)
                throw std::runtime_error("SDK q/dq/tau sensor layout differs from motor order");
        }
        std::cout<<i<<" "<<policy[i]<<" "<<mj_id2name(model,mjOBJ_JOINT,joint)<<" "<<joint<<" "<<motor<<" "<<motor<<"\n";
    }
    const int pelvis=mj_name2id(model,mjOBJ_BODY,"pelvis");
    const int quat=mj_name2id(model,mjOBJ_SENSOR,"imu_quat");
    const int gyro=mj_name2id(model,mjOBJ_SENSOR,"imu_gyro");
    if (pelvis<0 || quat<0 || gyro<0 || model->sensor_type[quat]!=mjSENS_FRAMEQUAT ||
        model->sensor_objtype[quat]!=mjOBJ_SITE || model->sensor_type[gyro]!=mjSENS_GYRO)
        throw std::runtime_error("Missing pelvis IMU sensor contract");
    const int site=model->sensor_objid[quat];
    if (model->sensor_objid[gyro]!=site || model->site_bodyid[site]!=pelvis ||
        std::abs(model->site_quat[4*site]-1.)>1e-10 ||
        std::abs(model->site_quat[4*site+1])+std::abs(model->site_quat[4*site+2])+
            std::abs(model->site_quat[4*site+3])>1e-10)
        throw std::runtime_error("Primary IMU must measure pelvis-frame wxyz and local angular velocity");
    std::cout<<"IMU verified: pelvis frame, quaternion wxyz, gyro local XYZ; gravity is unit [0,0,-1].\n";
}
