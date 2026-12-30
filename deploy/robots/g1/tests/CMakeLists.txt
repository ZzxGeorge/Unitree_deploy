cmake_minimum_required(VERSION 3.16)
project(g1_offline_tests LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
include(../Dependencies.cmake)
enable_testing()

add_executable(window_keys_test window_keys_test.cpp)
target_link_libraries(window_keys_test PRIVATE g1_dependencies)
add_test(NAME window_keys COMMAND window_keys_test)

add_executable(stage4a_offline_test stage4a_offline_test.cpp ${G1_DIR}/src/State_Climb.cpp)
target_include_directories(stage4a_offline_test BEFORE PRIVATE stubs)
target_link_libraries(stage4a_offline_test PRIVATE g1_dependencies rt)
add_test(NAME stage4a_policy COMMAND python3 ${G1_DIR}/tests/test_stage4a_policy.py
    $<TARGET_FILE:stage4a_offline_test> ${G1_DIR}/config/policy/climb/stage4a_7000)
add_test(NAME stage4a_course COMMAND python3 ${G1_DIR}/tests/test_stage4a_course.py)

# Build the real state implementations with in-memory messages instead of DDS.
add_executable(recovery_offline_test
    recovery_offline_test.cpp
    ${G1_DIR}/src/State_MimicRecovery.cpp
    ${G1_DIR}/src/State_Mimic.cpp
    ${G1_DIR}/src/State_RLBase.cpp)
target_include_directories(recovery_offline_test BEFORE PRIVATE stubs)
target_link_libraries(recovery_offline_test PRIVATE g1_dependencies)
add_test(NAME recovery_offline COMMAND recovery_offline_test ${G1_DIR})

# Optional MuJoCo depth/ONNX regression. Sockets use ephemeral loopback ports.
set(MUJOCO_DIR "" CACHE PATH "MuJoCo installation for climb depth tests")
if(MUJOCO_DIR)
    add_executable(climb_depth_offline_test
        climb_depth_offline_test.cpp ${G1_DIR}/src/State_Climb.cpp)
    target_include_directories(climb_depth_offline_test BEFORE PRIVATE
        stubs ${DEPLOY_DIR}/../mujoco ${MUJOCO_DIR}/include)
    target_link_libraries(climb_depth_offline_test PRIVATE
        g1_dependencies ${MUJOCO_DIR}/lib/libmujoco.so)
    add_test(NAME climb_depth_offline COMMAND climb_depth_offline_test ${G1_DIR})
    add_test(NAME climb_depth_ppo_30000_offline COMMAND climb_depth_offline_test
        --policy ${G1_DIR} ${G1_DIR}/config/policy/climb/depth_ppo_30000)
    add_test(NAME climb_control_timing_offline COMMAND climb_depth_offline_test --timing ${G1_DIR})

    add_executable(depth_randomization_test depth_randomization_test.cpp)
    target_include_directories(depth_randomization_test PRIVATE
        ${DEPLOY_DIR}/include ${DEPLOY_DIR}/../mujoco ${MUJOCO_DIR}/include)
    target_link_libraries(depth_randomization_test PRIVATE PkgConfig::G1_DEPS ${MUJOCO_DIR}/lib/libmujoco.so)
    add_test(NAME depth_randomization COMMAND depth_randomization_test
        ${G1_DIR}/config/policy/climb/depth_ppo_30000/params/deploy.yaml
        ${DEPLOY_DIR}/../mujoco/scenes/g1/climb/scene_climb_v2.xml)
    add_test(NAME stage4a_depth COMMAND depth_randomization_test --stage4a
        ${G1_DIR}/config/policy/climb/stage4a_7000/params/deploy.yaml
        ${DEPLOY_DIR}/../mujoco/scenes/g1/climb/scene_climb_stage4a.xml
        ${DEPLOY_DIR}/../mujoco/simulate/observation_noise.yaml)
endif()
