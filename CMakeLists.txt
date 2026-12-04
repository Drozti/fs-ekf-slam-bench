cmake_minimum_required(VERSION 3.16)
project(fs_ekf_slam_bench VERSION 2.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(fs_slam_core STATIC
    src/circuit.cpp
    src/jcbb.cpp
    src/ekf_slam.cpp
)
target_include_directories(fs_slam_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if(MSVC)
    target_compile_options(fs_slam_core PRIVATE /W4 /O2)
else()
    target_compile_options(fs_slam_core PRIVATE -Wall -Wextra -Wpedantic -O3)
endif()

add_executable(fs_slam_bench src/bench_main.cpp)
target_link_libraries(fs_slam_bench PRIVATE fs_slam_core)

add_executable(fs_slam_tests tests/test_ekf_slam.cpp)
target_link_libraries(fs_slam_tests PRIVATE fs_slam_core)

enable_testing()
add_test(NAME fs_slam_unit_tests COMMAND fs_slam_tests)
