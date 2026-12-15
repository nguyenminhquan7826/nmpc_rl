#!/usr/bin/env python3
"""Create an offline-only noise-aware derivative of route_controller; no serial code."""
from pathlib import Path
import argparse


def generate(src):
    def replace(old, new):
        nonlocal src
        if src.count(old) != 1:
            raise ValueError('Source anchor mismatch: '+old[:180])
        src = src.replace(old, new, 1)
    replace('#include <limits>', '#include <limits>\n#include <chrono>')
    replace('  RouteTracker tracker(path);', '''  RouteTracker tracker(path), truth_tracker(path);
    const auto noise = field(config, "measurement_noise", (max_steps + 1) * 6);
    auto measure = [&](const std::vector<double> &truth, int k) {
      auto measured = truth;
      for (int j=0; j<6; ++j) measured[j] += noise[6*k+j];
      measured[2] = std::atan2(std::sin(measured[2]),std::cos(measured[2]));
      // Hardware estimates vy as zero. Never clip noise to make a solver pass.
      measured[1] = 0.;
      return measured;
    };''')
    replace('    state[3] = 0;\n    tracker.project(state[4], state[5]);', '''    state[3] = 0;
    state[0] = scalar(config, "initial_vx");
    auto truth = state;
    auto true_ref = truth_tracker.get(truth[4], truth[5], ts, n);
    state = measure(truth, 0);
    tracker.project(state[4], state[5]);''')
    replace('    double total_reward = 0, discounted_cost = 0, discount = 1, cte_sum = 0, cte_max = 0;', '''    double total_reward = 0, discounted_cost = 0, discount = 1, cte_sum = 0, cte_max = 0;
    double true_reward_sum=0.;''')
    replace('      auto warm_before = guess;', '''      const auto solve_begin = std::chrono::steady_clock::now();
      auto warm_before = guess;''')
    replace('        auto result = solver.evaluate_and_solve();', '''        // Same first-command speed cap algebra as hardware; no actuator mapping.
        const double accel_cap = p[6]*p[7]+(scalar(config,"command_cap")-state[0])/ts;
        auto result = solver.evaluate_and_solve(accel_cap);''')
    replace('      if (success) {\n        fail_streak = 0;', '''      const double solve_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-solve_begin).count();
      if (success) {
        fail_streak = 0;''')
    replace('      auto next = state;\n      try {\n        next = solver.predict(state, control);', '''      auto truth_next = truth;
      try {
        if (success) truth_next = solver.predict(truth, control);''')
    replace('      auto next_ref = tracker.get(next[4], next[5], ts, n);', '''      auto next = measure(truth_next, k+1);
      auto next_ref = tracker.get(next[4], next[5], ts, n);
      auto true_next_ref = truth_tracker.get(truth_next[4], truth_next[5], ts, n);
      auto true_error = state_error(truth, section(true_ref.states,0,6));
      double true_reward=0.;
      for (int j=0;j<6;++j) true_reward -= qe[j]*true_error[j]*true_error[j];
      for (int j=0;j<2;++j) true_reward -= re[j]*du[j]*du[j];''')
    replace('      reached = next_ref.projection.s >= cad_end - .03;\n      catastrophic = invalid || fail_streak >= 3;', '''      // Completion and scoring use the simulated true plant, not noisy odometry.
      reached = true_next_ref.projection.s >= cad_end - .03;
      // Fail-fast offline screening; no continuing on held input after a failed solve.
      catastrophic = invalid || !success;
      if (catastrophic) reached=false;''')
    # Existing loop predicts held input on failure: never report that step as successful.
    replace('      double training_reward =\n          reward - (success ? 0 : solver_penalty) - (catastrophic ? failure_penalty : 0);', '''      double training_reward = reward; // hardware task reward, no training-only penalty
      (void)solver_penalty; (void)failure_penalty;''')
    replace('      auto update = controller.observe(\n          error, next_error, mode == Mode::Fixed ? reward : training_reward, terminated, truncated);', '''      OnlineUpdate update{};
      if (catastrophic) controller.cancel();
      else update = controller.observe(error, next_error, training_reward, terminated, truncated);''')
    replace('      Numbers row{{"state", state},', '''      Numbers row{{"truth", truth}, {"truth_next", truth_next},
                  {"true_cte_m", {true_ref.projection.distance}},
                  {"true_heading_rad", {true_error[2]}},
                  {"true_reward", {true_reward}},
                  {"true_progress_m", {true_next_ref.projection.s}},
                  {"solve_ms", {solve_ms}},
                  {"state", state},''')
    # Skip the existing delayed advantage log bookkeeping on failed transitions.
    replace('      if (ua && h == 1) {','      if (!catastrophic && ua && h == 1) {')
    replace('      if (ua && h > 1) {','      if (!catastrophic && ua && h > 1) {')
    replace('      cte_sum += ref.projection.distance;\n      cte_max = std::max(cte_max, ref.projection.distance);\n      state = next;', '''      cte_sum += true_ref.projection.distance;
      cte_max = std::max(cte_max, true_ref.projection.distance);
      true_reward_sum += true_reward;
      truth=truth_next;
      true_ref=true_next_ref;
      state = next;''')
    replace('{"total_reward", {total_reward}},','{"total_reward", {total_reward}},\n                    {"true_reward_sum", {true_reward_sum}},')
    replace('rows.back().at("s_progress_m")[0] / cad_end','rows.back().at("true_progress_m")[0] / cad_end')
    return src


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path.cwd());a=p.parse_args()
    root=a.root.resolve(); orig=root/'src/route_controller.cpp'; dest=root/'src/route_controller_calibration.cpp'; cm=root/'CMakeLists.txt'
    s=generate(orig.read_text()); c=cm.read_text()
    anchor='  target_link_libraries(route_controller PRIVATE fixed_nmpc online_ac reference_path)'
    block='\n  add_executable(route_controller_calibration src/route_controller_calibration.cpp)\n  target_link_libraries(route_controller_calibration PRIVATE fixed_nmpc online_ac reference_path)'
    if c.count(anchor)!=1: raise ValueError('CMake anchor mismatch')
    if dest.exists() and dest.read_text()!=s: raise ValueError('Refusing to overwrite differing calibration source')
    if 'add_executable(route_controller_calibration ' in c and block not in c: raise ValueError('Existing calibration target differs')
    if block not in c: c=c.replace(anchor,anchor+block,1)
    dest.write_text(s);cm.write_text(c)
    print('Installed offline target:',dest)
    print('Build: cmake --build build --target route_controller_calibration -j4')

if __name__=='__main__':main()
