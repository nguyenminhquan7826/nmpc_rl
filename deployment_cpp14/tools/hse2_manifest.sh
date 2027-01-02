# Sourced from deployment_cpp14. Require the full list even for old two-file stamps.
hse2_digest() {
  sha256sum CMakeLists.txt v1159/{solver_probe.cpp,test_v1159.py,steering_shadow.py,steering_candidate.json} \
    include/fixed_nmpc.hpp include/tracking_warm_start.hpp include/tracking_retry.hpp src/fixed_nmpc.cpp \
    include/{hardware_control,hardware_session,tracking_lifecycle,hse2,hse2_goal,hse2_hardware,tracking_bench_guard}.hpp \
    src/{hardware_runner,hardware_session,hardware_control}.cpp src/tracking_pty_test.inc \
    tools/{hse2_manifest,check_hse2,run_hse2_hardware,run_open_racing}.sh tools/{pty_hse2,audit_hse2,single_hse2}.py \
    hse3/hse3.hpp tests/test_hse_async.cpp \
    tests/test_servo1155.cpp tests/hse2_replay.cpp tests/test_tracking_pty.py build/hardware_runner build/hse2_replay \
    tools/controller_config.py tools/restore_v11.py include/v11_config.generated.hpp \
    models/V11_{fixed,actor_adapt,critic_adapt,full_adapt}.model
}

hse2_verified() {
  local current
  current=$(hse2_digest) || return 1
  printf '%s\n' "$current" | cmp -s - "$1"
}
