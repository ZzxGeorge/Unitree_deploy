cmake_minimum_required(VERSION 3.16)
project(g1_controller LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
include(Dependencies.cmake)

add_executable(g1_ctrl
    main.cpp
    src/State_Climb.cpp
    src/State_Mimic.cpp
    src/State_MimicRecovery.cpp
    src/State_RLBase.cpp
    ${DEPLOY_DIR}/health_logger/g1_health_logger.cpp)
target_link_libraries(g1_ctrl PRIVATE g1_dependencies rt)
