cmake_minimum_required(VERSION 3.16)
project(unitree_mujoco LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Use the complete MuJoCo distribution. The GUI uses the matching simulate
# sources in addition to the runtime shared library.
set(_mujoco_default "$ENV{HOME}/.mujoco/mujoco-3.11.0")
if(DEFINED ENV{MUJOCO_DIR} AND NOT "$ENV{MUJOCO_DIR}" STREQUAL "")
  set(_mujoco_default "$ENV{MUJOCO_DIR}")
endif()
set(MUJOCO_DIR "${_mujoco_default}" CACHE PATH "MuJoCo distribution root")
set(_viewer "${MUJOCO_DIR}/simulate")
foreach(_required include/mujoco/mujoco.h lib/libmujoco.so simulate/simulate.h
                  simulate/glfw_adapter.cc simulate/glfw_dispatch.cc
                  simulate/platform_ui_adapter.cc simulate/simulate.cc)
  if(NOT EXISTS "${MUJOCO_DIR}/${_required}")
    message(FATAL_ERROR "Missing ${MUJOCO_DIR}/${_required}. Set -DMUJOCO_DIR to the full MuJoCo Linux distribution.")
  endif()
endforeach()

list(APPEND CMAKE_PREFIX_PATH "/opt/unitree_robotics")
find_package(unitree_sdk2 CONFIG REQUIRED)
find_package(Boost REQUIRED COMPONENTS program_options)
find_package(glfw3 CONFIG REQUIRED)
# Take fmt and yaml-cpp from the system toolchain used by SDK2/spdlog.
# A Python environment on PATH may export an incompatible fmt CMake target.
find_package(PkgConfig REQUIRED)
pkg_check_modules(SIM_DEPS REQUIRED IMPORTED_TARGET fmt yaml-cpp)

add_executable(unitree_mujoco
  src/main.cc
  src/joystick/joystick.cc
  src/lodepng/lodepng.cpp
  "${_viewer}/glfw_adapter.cc"
  "${_viewer}/glfw_dispatch.cc"
  "${_viewer}/platform_ui_adapter.cc"
  "${_viewer}/simulate.cc"
)
target_include_directories(unitree_mujoco PRIVATE
  "${MUJOCO_DIR}/include" "${_viewer}" src/lodepng
  "${CMAKE_CURRENT_SOURCE_DIR}/../../deploy/include")
target_link_libraries(unitree_mujoco PRIVATE
  "${MUJOCO_DIR}/lib/libmujoco.so" glfw unitree_sdk2
  PkgConfig::SIM_DEPS Boost::program_options)

add_executable(jstest src/joystick/jstest.cc src/joystick/joystick.cc)
