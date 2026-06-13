cmake_minimum_required(VERSION 3.16)

project(cortado VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Eigen3 REQUIRED)

add_library(cortado
  src/geometry/half_space.cc
  src/geometry/polygon.cc
  src/geometry/ray_caster.cc
  src/gcs/graph.cc
  src/gcs/solver.cc
  src/cbf/cbf_filter.cc
  src/mpc/ackermann_mpc.cc
  src/st/relative_transform.cc
  src/st/spacetime_region.cc
  src/st/corridor_builder.cc
  src/st/time_allocation.cc
  src/st/spacetime_planner.cc
  src/st/ego_predictor.cc
)

set_target_properties(cortado PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_include_directories(cortado
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(cortado PUBLIC Eigen3::Eigen)

add_subdirectory(bindings/python)

enable_testing()

add_executable(cortado_tests
  tests/test_gcs_solver.cc
  tests/test_geometry.cc
)
target_link_libraries(cortado_tests PRIVATE cortado)
target_compile_features(cortado_tests PRIVATE cxx_std_17)
add_test(NAME cortado_tests COMMAND cortado_tests)

add_executable(cortado_st_tests
  tests/test_spacetime.cc
)
target_link_libraries(cortado_st_tests PRIVATE cortado)
target_compile_features(cortado_st_tests PRIVATE cxx_std_17)
add_test(NAME cortado_st_tests COMMAND cortado_st_tests)
