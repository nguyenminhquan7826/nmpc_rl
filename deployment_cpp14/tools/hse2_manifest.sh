# Sourced from deployment_cpp14. Require the full list even for old two-file stamps.
hse2_digest() {
  sha256sum build/hardware_runner build/hse2_replay \
    tools/controller_config.py tools/restore_v11.py include/v11_config.generated.hpp \
    models/V11_{fixed,actor_adapt,critic_adapt,full_adapt}.model
}

hse2_verified() {
  local current
  current=$(hse2_digest) || return 1
  printf '%s\n' "$current" | cmp -s - "$1"
}
