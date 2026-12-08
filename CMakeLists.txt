cmake_minimum_required(VERSION 3.20)
project(TransientPipeStateFinding LANGUAGES CXX)

include(CTest)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(THERMOGPU_SOURCE_DIR "" CACHE PATH "Path to the ThermoGPU checkout")
set(FRICTION_SOURCE_DIR "" CACHE PATH "Path to the FrictionLibraryCpp20 checkout")
set(ASDOLE_SOURCE_DIR "" CACHE PATH "Path to the ASDoLE-Observability checkout")
set(PIPE_INITIALIZERS_SOURCE_DIR "" CACHE PATH "Path to the PipeSteadyStateInitializers checkout")

if(NOT THERMOGPU_SOURCE_DIR)
    message(FATAL_ERROR "Set THERMOGPU_SOURCE_DIR to the ThermoGPU checkout")
endif()
if(NOT FRICTION_SOURCE_DIR)
    message(FATAL_ERROR "Set FRICTION_SOURCE_DIR to the FrictionLibraryCpp20 checkout")
endif()
if(NOT ASDOLE_SOURCE_DIR)
    message(FATAL_ERROR "Set ASDOLE_SOURCE_DIR to the ASDoLE-Observability checkout")
endif()
if(NOT PIPE_INITIALIZERS_SOURCE_DIR)
    message(FATAL_ERROR "Set PIPE_INITIALIZERS_SOURCE_DIR to the PipeSteadyStateInitializers checkout")
endif()

set(THERMOGPU_ENABLE_OPENMP OFF CACHE BOOL "Disable OpenMP for the scalar EOS dependency" FORCE)
set(THERMOGPU_ENABLE_CUDA OFF CACHE BOOL "Disable CUDA for the scalar EOS dependency" FORCE)
add_subdirectory("${THERMOGPU_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/thermogpu" EXCLUDE_FROM_ALL)

add_library(pipe_state_model
    src/model.cpp
    src/simulator.cpp
    src/steady_state.cpp
    src/initializer_seed.cpp
    ${PIPE_INITIALIZERS_SOURCE_DIR}/src/steady_initializers.cpp
)
target_include_directories(pipe_state_model
    PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${ASDOLE_SOURCE_DIR}/include
    PRIVATE ${PIPE_INITIALIZERS_SOURCE_DIR}/include ${FRICTION_SOURCE_DIR}/include
)
target_link_libraries(pipe_state_model PUBLIC thermomodel::thermomodel)
target_compile_features(pipe_state_model PUBLIC cxx_std_20)
target_compile_options(pipe_state_model PRIVATE -Wall -Wextra -Wpedantic)

add_executable(pipe_transient_truth examples/pipe_transient_truth.cpp)
target_link_libraries(pipe_transient_truth PRIVATE pipe_state_model)
target_compile_options(pipe_transient_truth PRIVATE -Wall -Wextra -Wpedantic)

add_executable(pipe_transient_state_recovery
    examples/pipe_transient_state_recovery.cpp)
target_link_libraries(pipe_transient_state_recovery PRIVATE pipe_state_model)
target_compile_options(pipe_transient_state_recovery
    PRIVATE -Wall -Wextra -Wpedantic)

add_executable(pipe_four_hour_transient_state_recovery
    examples/pipe_four_hour_transient_state_recovery.cpp)
target_link_libraries(pipe_four_hour_transient_state_recovery PRIVATE pipe_state_model)
target_compile_options(pipe_four_hour_transient_state_recovery
    PRIVATE -Wall -Wextra -Wpedantic)

add_executable(pipe_short_transient_state_recovery
    examples/pipe_short_transient_state_recovery.cpp)
target_link_libraries(pipe_short_transient_state_recovery PRIVATE pipe_state_model)
target_compile_options(pipe_short_transient_state_recovery
    PRIVATE -Wall -Wextra -Wpedantic)

add_executable(pipe_initial_error_decay
    examples/pipe_initial_error_decay.cpp)
target_link_libraries(pipe_initial_error_decay PRIVATE pipe_state_model)
target_compile_options(pipe_initial_error_decay
    PRIVATE -Wall -Wextra -Wpedantic)

if(BUILD_TESTING)
    add_executable(pipe_steady_state_recovery_regression
        tests/steady_state_recovery_regression.cpp)
    target_link_libraries(pipe_steady_state_recovery_regression
        PRIVATE pipe_state_model)
    target_compile_options(pipe_steady_state_recovery_regression
        PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME pipe_steady_state_recovery_regression
        COMMAND pipe_steady_state_recovery_regression)

    add_test(NAME pipe_two_hour_steady_state_smoke
        COMMAND pipe_transient_state_recovery)
    set_tests_properties(pipe_two_hour_steady_state_smoke
        PROPERTIES TIMEOUT 90)

    add_test(NAME pipe_transient_forward_smoke
        COMMAND pipe_transient_state_recovery --transient-smoke)
    set_tests_properties(pipe_transient_forward_smoke
        PROPERTIES TIMEOUT 90)

    add_test(NAME pipe_four_hour_transient_state_recovery_regression
        COMMAND pipe_four_hour_transient_state_recovery)
    set_tests_properties(pipe_four_hour_transient_state_recovery_regression
        PROPERTIES TIMEOUT 3600)

    add_test(NAME pipe_short_transient_state_recovery_experiment
        COMMAND pipe_short_transient_state_recovery)
    set_tests_properties(pipe_short_transient_state_recovery_experiment
        PROPERTIES TIMEOUT 300)
endif()

