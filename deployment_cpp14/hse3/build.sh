#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build
g++ -std=c++14 -O2 -Wall -Wextra -Iinclude hse3/replay.cpp src/{hardware_control,telemetry}.cpp -o build/hse3_replay
g++ -std=c++14 -O2 -Wall -Wextra -Iinclude hse3/tests.cpp src/{hardware_control,telemetry}.cpp -o build/hse3_tests
build/hse3_tests
