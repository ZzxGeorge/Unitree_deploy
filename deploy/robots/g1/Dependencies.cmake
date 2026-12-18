# Shared by the controller and the standalone, DDS-free offline tests.
list(APPEND CMAKE_PREFIX_PATH "/opt/unitree_robotics")
find_package(unitree_sdk2 CONFIG REQUIRED)
find_package(Boost REQUIRED COMPONENTS program_options)
find_package(PkgConfig REQUIRED)
pkg_check_modules(G1_DEPS REQUIRED IMPORTED_TARGET eigen3 fmt yaml-cpp)
find_package(ZLIB REQUIRED)

set(G1_DIR "${CMAKE_CURRENT_LIST_DIR}")
get_filename_component(DEPLOY_DIR "${G1_DIR}/../.." ABSOLUTE)
if(CMAKE_SYSTEM_PROCESSOR STREQUAL "aarch64")
    set(ORT_ARCH aarch64)
elseif(CMAKE_SYSTEM_PROCESSOR STREQUAL "x86_64")
    set(ORT_ARCH x64)
else()
    message(FATAL_ERROR "No bundled ONNX Runtime for ${CMAKE_SYSTEM_PROCESSOR}")
endif()
set(ORT_DIR "${DEPLOY_DIR}/thirdparty/onnxruntime-linux-${ORT_ARCH}-1.22.0")
if(NOT EXISTS "${ORT_DIR}/lib/libonnxruntime.so.1")
    message(FATAL_ERROR "Missing ONNX Runtime SONAME link in ${ORT_DIR}/lib. Check Git symlink support.")
endif()

add_library(g1_dependencies STATIC "${DEPLOY_DIR}/thirdparty/cnpy/cnpy.cpp")
target_include_directories(g1_dependencies PUBLIC
    "${G1_DIR}/include" "${DEPLOY_DIR}/include" "${DEPLOY_DIR}/health_logger"
    "${DEPLOY_DIR}/thirdparty/cnpy" "${ORT_DIR}/include")
target_link_libraries(g1_dependencies PUBLIC
    unitree_sdk2 PkgConfig::G1_DEPS Boost::program_options ZLIB::ZLIB
    "${ORT_DIR}/lib/libonnxruntime.so.1.22.0")
