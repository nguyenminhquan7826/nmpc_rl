cmake_minimum_required(VERSION 3.10)
project(nmpc_deployment_rx LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
add_library(telemetry src/telemetry.cpp src/yaw_kalman.cpp)
target_include_directories(telemetry PUBLIC include)
target_compile_options(telemetry PRIVATE -Wall -Wextra -Wpedantic)
add_executable(telemetry_rx src/telemetry_rx.cpp)
target_link_libraries(telemetry_rx PRIVATE telemetry)
target_compile_options(telemetry_rx PRIVATE -Wall -Wextra -Wpedantic)
enable_testing()
add_executable(test_telemetry tests/test_telemetry.cpp)
target_link_libraries(test_telemetry PRIVATE telemetry)
add_test(NAME telemetry_contract COMMAND test_telemetry)
add_executable(test_yaw_kalman tests/test_yaw_kalman.cpp)
target_link_libraries(test_yaw_kalman PRIVATE telemetry)
add_test(NAME yaw_kalman_contract COMMAND test_yaw_kalman)

# Receiver remains dependency-free; enable the native solver explicitly.
option(BUILD_FIXED_NMPC "Build offline Fixed NMPC parity probe (CasADi required)" OFF)
if(BUILD_FIXED_NMPC)
  find_package(casadi 3.7.2 CONFIG QUIET)
  if(NOT casadi_FOUND)
    # Optional configure-time discovery of a Python wheel's native SDK.
    # An explicit -Dcasadi_DIR or CMAKE_PREFIX_PATH is tried first above.
    find_program(NMPC_CASADI_PYTHON NAMES python3 python)
    if(NMPC_CASADI_PYTHON)
      execute_process(
        COMMAND "${NMPC_CASADI_PYTHON}" -c
          "import pathlib, casadi; print(pathlib.Path(casadi.__file__).parent / 'cmake')"
        RESULT_VARIABLE wheel_result
        OUTPUT_VARIABLE wheel_cmake_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET)
      if(wheel_result EQUAL 0 AND EXISTS "${wheel_cmake_dir}/casadi-config.cmake")
        find_package(casadi 3.7.2 CONFIG QUIET PATHS "${wheel_cmake_dir}" NO_DEFAULT_PATH)
      endif()
    endif()
  endif()
  if(NOT casadi_FOUND)
    message(FATAL_ERROR
      "CasADi 3.7.2 C++ SDK not found. Set -Dcasadi_DIR=/path/to/casadi/cmake, "
      "or install casadi==3.7.2 for Python and select that interpreter with "
      "-DNMPC_CASADI_PYTHON=/path/to/python. "
      "Use -DBUILD_FIXED_NMPC=OFF for telemetry/online-learning core only.")
  endif()
  # Optional override for SDKs whose exported ABI differs from the library.
  # The verified Pi ARM64 CasADi 3.7.2 wheel needs ABI=1.
  set(NMPC_CASADI_ABI "AUTO" CACHE STRING "CasADi GNU C++ ABI: AUTO, 0 or 1")
  set_property(CACHE NMPC_CASADI_ABI PROPERTY STRINGS AUTO 0 1)
  if(NOT NMPC_CASADI_ABI STREQUAL "AUTO")
    if(NOT NMPC_CASADI_ABI MATCHES "^[01]$")
      message(FATAL_ERROR "NMPC_CASADI_ABI must be AUTO, 0 or 1")
    endif()
    get_target_property(_casadi_defs casadi::casadi INTERFACE_COMPILE_DEFINITIONS)
    if(_casadi_defs)
      list(FILTER _casadi_defs EXCLUDE REGEX "_GLIBCXX_USE_CXX11_ABI")
      set_property(TARGET casadi::casadi PROPERTY INTERFACE_COMPILE_DEFINITIONS "${_casadi_defs}")
    endif()
    target_compile_definitions(casadi::casadi INTERFACE _GLIBCXX_USE_CXX11_ABI=${NMPC_CASADI_ABI})
    message(STATUS "CasADi: Using explicit C++ ABI=${NMPC_CASADI_ABI}")
  endif()
  add_library(fixed_nmpc src/fixed_nmpc.cpp)
  target_include_directories(fixed_nmpc PUBLIC include)
  target_link_libraries(fixed_nmpc PUBLIC casadi::casadi)
  target_compile_options(fixed_nmpc PRIVATE -Wall -Wextra -Wpedantic)
  add_executable(fixed_nmpc_probe src/fixed_nmpc_probe.cpp)
  target_link_libraries(fixed_nmpc_probe PRIVATE fixed_nmpc)
endif()

# Standard-library online learning core can also be built without CasADi.
add_library(online_ac src/online_ac.cpp src/online_controller.cpp)
target_include_directories(online_ac PUBLIC include)
target_compile_options(online_ac PRIVATE -Wall -Wextra -Wpedantic)
add_executable(actor_critic_probe src/actor_critic_probe.cpp)
target_link_libraries(actor_critic_probe PRIVATE online_ac)
add_executable(online_controller_probe src/online_controller_probe.cpp)
target_link_libraries(online_controller_probe PRIVATE online_ac)
if(BUILD_FIXED_NMPC)
  # CasADi's GNU ABI selection must agree across linked C++ interfaces.
  target_link_libraries(online_ac PUBLIC casadi::casadi)
  add_executable(four_mode_probe src/four_mode_probe.cpp)
  target_link_libraries(four_mode_probe PRIVATE fixed_nmpc online_ac)
endif()
add_executable(test_online_contract tests/test_online_contract.cpp)
target_link_libraries(test_online_contract PRIVATE online_ac)
# Assertion-based contract checks must remain enabled in Release builds.
target_compile_options(test_online_contract PRIVATE -UNDEBUG)

add_test(NAME online_contract COMMAND test_online_contract)

add_library(reference_path src/reference_path.cpp)
target_include_directories(reference_path PUBLIC include)
target_compile_options(reference_path PRIVATE -Wall -Wextra -Wpedantic)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_executable(tag_start_check src/tag_start_check.cpp)
  target_link_libraries(tag_start_check PRIVATE reference_path)
endif()
add_executable(reference_probe src/reference_probe.cpp)
target_link_libraries(reference_probe PRIVATE reference_path)
add_executable(test_numeric_io tests/test_numeric_io.cpp)
target_link_libraries(test_numeric_io PRIVATE reference_path)
add_test(NAME numeric_io_contract COMMAND test_numeric_io
  "${CMAKE_CURRENT_SOURCE_DIR}/examples/research_v20/B_hairpin_slalom/reference.csv"
  "${CMAKE_CURRENT_BINARY_DIR}/numeric_io_roundtrip.txt")
if(BUILD_FIXED_NMPC)
  # Reference vectors crossing the solver boundary must use CasADi's C++ ABI.
  target_link_libraries(reference_path PUBLIC casadi::casadi)
  add_executable(route_controller src/route_controller.cpp)
  target_link_libraries(route_controller PRIVATE fixed_nmpc online_ac reference_path)
  add_executable(route_controller_calibration src/route_controller_calibration.cpp)
  target_link_libraries(route_controller_calibration PRIVATE fixed_nmpc online_ac reference_path)
  add_executable(route_controller_calibration_observer src/route_controller_calibration_observer.cpp)
  target_link_libraries(route_controller_calibration_observer PRIVATE fixed_nmpc online_ac reference_path)
  add_executable(route_controller_calibration_mismatch src/route_controller_calibration_mismatch.cpp)
  target_link_libraries(route_controller_calibration_mismatch PRIVATE fixed_nmpc online_ac reference_path)
  add_executable(route_controller_calibration_parity src/route_controller_calibration_parity.cpp)
  target_link_libraries(route_controller_calibration_parity PRIVATE fixed_nmpc online_ac reference_path hardware_control)
  add_executable(route_controller_calibration_combined_parity src/route_controller_calibration_combined_parity.cpp)
  target_link_libraries(route_controller_calibration_combined_parity PRIVATE fixed_nmpc online_ac reference_path hardware_control)
  add_executable(route_controller_calibration_noise_parity src/route_controller_calibration_noise_parity.cpp)
  target_link_libraries(route_controller_calibration_noise_parity PRIVATE fixed_nmpc online_ac reference_path hardware_control)
endif()

# Optional host/Pi PTY regression checks; receiver runtime remains Python-free.
find_program(NMPC_RX_TEST_PYTHON NAMES python3)
if(UNIX AND NMPC_RX_TEST_PYTHON)
  add_test(NAME telemetry_serial_replay
    COMMAND "${NMPC_RX_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_rx.py" $<TARGET_FILE:telemetry_rx>)
  add_test(NAME telemetry_serial_startup
    COMMAND "${NMPC_RX_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_rx_startup.py" $<TARGET_FILE:telemetry_rx>)
  add_test(NAME telemetry_gyro_sign
    COMMAND "${NMPC_RX_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_rx_gyro_sign.py" $<TARGET_FILE:telemetry_rx>)
  add_test(NAME telemetry_yaw_kalman
    COMMAND "${NMPC_RX_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_rx_kalman.py" $<TARGET_FILE:telemetry_rx>)
  add_test(NAME sensor_turn_audit
    COMMAND "${NMPC_RX_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_turn_audit.py")
  add_test(NAME telemetry_host_timestamps
    COMMAND "${NMPC_RX_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_rx_host_time.py" $<TARGET_FILE:telemetry_rx>)
  add_test(NAME sensor_clock_audit
    COMMAND "${NMPC_RX_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_clock_audit.py")
  add_test(NAME telemetry_v2_diagnostics
    COMMAND "${NMPC_RX_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_rx_v2.py" $<TARGET_FILE:telemetry_rx>)
  add_test(NAME sensor_pipeline_audit
    COMMAND "${NMPC_RX_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_pipeline_audit.py")
  set_tests_properties(sensor_pipeline_audit telemetry_v2_diagnostics sensor_clock_audit telemetry_host_timestamps sensor_turn_audit telemetry_yaw_kalman telemetry_gyro_sign telemetry_serial_replay telemetry_serial_startup PROPERTIES TIMEOUT 15)
endif()

# Guarded hardware integration: default RX-only shadow, explicit --drive required.
add_library(hardware_control src/hardware_control.cpp src/ground_estimator.cpp)
target_include_directories(hardware_control PUBLIC include)
target_link_libraries(hardware_control PUBLIC telemetry)
add_executable(replay_ground src/replay_ground.cpp)
target_link_libraries(replay_ground PRIVATE hardware_control)
add_executable(test_ground_estimator tests/test_ground_estimator.cpp)
target_link_libraries(test_ground_estimator PRIVATE hardware_control reference_path)
target_compile_options(test_ground_estimator PRIVATE -UNDEBUG -Wall -Wextra -Wpedantic)
set(GROUND_REFS "${CMAKE_CURRENT_SOURCE_DIR}/examples/compact_refs_420x240_footprint_extended/references")
add_test(NAME ground_estimator_contract COMMAND test_ground_estimator
  "${GROUND_REFS}/A_figure_eight.csv" "${GROUND_REFS}/B_hairpin_slalom.csv"
  "${GROUND_REFS}/C_open_racing.csv" "${GROUND_REFS}/D_spiral_slalom.csv")
add_executable(test_hardware_control tests/test_hardware_control.cpp)
target_link_libraries(test_hardware_control PRIVATE hardware_control)
target_compile_options(test_hardware_control PRIVATE -UNDEBUG)
add_test(NAME hardware_control_contract COMMAND test_hardware_control)
add_executable(test_tracking_lifecycle tests/test_tracking_lifecycle.cpp)
target_link_libraries(test_tracking_lifecycle PRIVATE hardware_control)
target_compile_options(test_tracking_lifecycle PRIVATE -UNDEBUG -Wall -Wextra -Wpedantic)
add_test(NAME tracking_lifecycle_contract COMMAND test_tracking_lifecycle)
if(UNIX)
  add_executable(hardware_watchdog_check src/hardware_watchdog_check.cpp)
  target_link_libraries(hardware_watchdog_check PRIVATE hardware_control)
  target_compile_options(hardware_watchdog_check PRIVATE -Wall -Wextra -Wpedantic)
  add_executable(hardware_motor_bench src/hardware_motor_bench.cpp)
  target_link_libraries(hardware_motor_bench PRIVATE hardware_control)
  target_compile_options(hardware_motor_bench PRIVATE -Wall -Wextra -Wpedantic)
  if(NMPC_RX_TEST_PYTHON)
    add_test(NAME hardware_watchdog_contract
      COMMAND "${NMPC_RX_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_hardware_watchdog.py" $<TARGET_FILE:hardware_watchdog_check>)
    set_tests_properties(hardware_watchdog_contract PROPERTIES TIMEOUT 15)
    add_test(NAME hardware_motor_bench_contract
      COMMAND "${NMPC_RX_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_hardware_motor_bench.py" $<TARGET_FILE:hardware_motor_bench>)
    set_tests_properties(hardware_motor_bench_contract PROPERTIES TIMEOUT 15)
  endif()
endif()
if(BUILD_FIXED_NMPC)
  target_link_libraries(telemetry PUBLIC casadi::casadi)
  target_link_libraries(hardware_control PUBLIC casadi::casadi)
  add_library(hardware_session src/hardware_session.cpp)
  target_include_directories(hardware_session PUBLIC include)
  target_link_libraries(hardware_session PUBLIC fixed_nmpc online_ac reference_path hardware_control)
  # Offline-only Stage16 velocity-coordinate replay (no UART).
  add_executable(stage16_session_velocity_replay tools/stage16_session_velocity_replay.cpp)
  target_link_libraries(stage16_session_velocity_replay PRIVATE hardware_session)
  target_compile_options(stage16_session_velocity_replay PRIVATE -Wall -Wextra -Wpedantic)
  add_executable(hse2_closed_loop EXCLUDE_FROM_ALL tests/hse2_closed_loop.cpp)
  target_link_libraries(hse2_closed_loop PRIVATE hardware_session)
  add_executable(ground_closed_loop EXCLUDE_FROM_ALL tests/ground_closed_loop.cpp)
  target_link_libraries(ground_closed_loop PRIVATE hardware_session)
  add_executable(v1159_solver_probe v1159/solver_probe.cpp)
  target_link_libraries(v1159_solver_probe PRIVATE fixed_nmpc reference_path)
  add_executable(hardware_runner src/hardware_runner.cpp)
  target_link_libraries(hardware_runner PRIVATE hardware_session)
  target_compile_options(hardware_runner PRIVATE -Wall -Wextra -Wpedantic)
  add_executable(test_velocity_estimator tests/test_velocity_estimator.cpp)
  target_link_libraries(test_velocity_estimator PRIVATE telemetry)
  target_compile_options(test_velocity_estimator PRIVATE -UNDEBUG)
  add_test(NAME velocity_estimator_contract COMMAND test_velocity_estimator)




  add_executable(test_hardware_session tests/test_hardware_session.cpp)
  target_link_libraries(test_hardware_session PRIVATE hardware_session)
  target_compile_options(test_hardware_session PRIVATE -UNDEBUG)
  add_executable(test_tracking_warm_start tests/test_tracking_warm_start.cpp)
  target_link_libraries(test_tracking_warm_start PRIVATE hardware_session)
  target_compile_options(test_tracking_warm_start PRIVATE -UNDEBUG -Wall -Wextra -Wpedantic)
  add_test(NAME tracking_warm_start_contract COMMAND test_tracking_warm_start
    "${CMAKE_CURRENT_SOURCE_DIR}/tools/stage21_arc_050m_R15.csv")
  set_tests_properties(tracking_warm_start_contract PROPERTIES TIMEOUT 15)
  add_executable(test_tracking_flow tests/test_tracking_flow.cpp)
  target_link_libraries(test_tracking_flow PRIVATE hardware_session)
  target_compile_options(test_tracking_flow PRIVATE -UNDEBUG -Wall -Wextra -Wpedantic)
endif()

if(BUILD_FIXED_NMPC AND NMPC_RX_TEST_PYTHON)
  add_test(NAME hardware_serial_contract COMMAND "${NMPC_RX_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_hardware_runner.py")
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_test(NAME tag_start_pty COMMAND "${NMPC_RX_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_tag_start_pty.py")
    set_tests_properties(tag_start_pty PROPERTIES TIMEOUT 80 ENVIRONMENT "HARDWARE_RUNNER=$<TARGET_FILE:hardware_runner>")
    add_test(NAME tracking_pty_contract COMMAND "${NMPC_RX_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_tracking_pty.py")
    set_tests_properties(tracking_pty_contract PROPERTIES TIMEOUT 800 ENVIRONMENT "HARDWARE_RUNNER=$<TARGET_FILE:hardware_runner>")
  endif()
  add_test(NAME hardware_prepare_contract COMMAND "${NMPC_RX_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_prepare_hardware.py")
  add_test(NAME research_route_settings_contract COMMAND "${NMPC_RX_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_research_route_trial.py")
  set_tests_properties(hardware_serial_contract hardware_prepare_contract PROPERTIES TIMEOUT 30)
  set_tests_properties(hardware_serial_contract PROPERTIES ENVIRONMENT "HARDWARE_RUNNER=$<TARGET_FILE:hardware_runner>")
endif()

if(NMPC_RX_TEST_PYTHON)
  add_test(NAME hardware_trial_cli_contract COMMAND "${NMPC_RX_TEST_PYTHON}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_hardware_trial_cli.py")
endif()


add_executable(test_heading_trial tests/test_heading_trial.cpp)
target_link_libraries(test_heading_trial PRIVATE hardware_control)
target_compile_options(test_heading_trial PRIVATE -UNDEBUG)
add_test(NAME heading_trial_contract COMMAND test_heading_trial "${CMAKE_CURRENT_SOURCE_DIR}/models")
