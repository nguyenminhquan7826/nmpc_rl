#include "hardware_session.hpp"
#include <cassert>
#include <iostream>
using namespace deployment;
int main(int argc, char **argv) {
  assert(argc == 4);
  // Deterministic fake clock/solver test: exercise failure, recovery, budget
  // rejection, rebuild overrun and late success without sleeping.
  auto exercise = [](bool enabled, double first_ms, double rebuild_ms,
                     double second_ms, bool second_success) {
    double now = 0;
    int calls = 0, rebuilds = 0;
    auto r = tracking_retry(enabled, 60, [&]() { return now; },
      [&]() {
        bool success = ++calls == 2 && second_success;
        now += calls == 1 ? first_ms : second_ms;
        return Values{{"success", {success ? 1. : 0.}},
                      {"solver_status_code", {success ? 0. : 4.}},
                      {"max_violation", {success ? 0. : 1.}}};
      }, [&]() { ++rebuilds; now += rebuild_ms; });
    assert(calls == r.attempts && rebuilds <= 1);
    return r;
  };
  auto recovered = exercise(true, 10, 2, 10, true);
  assert(recovered.success && !recovered.primary_success &&
         recovered.attempts == 2 && recovered.primary_status == 4 &&
         recovered.final_status == 0 && recovered.total_ms == 22);
  auto failed = exercise(true, 10, 2, 10, false);
  assert(!failed.success && failed.attempts == 2);
  auto skipped = exercise(true, 30, 0, 1, true);
  assert(!skipped.success && skipped.attempts == 1 && skipped.skipped_budget);
  auto rebuild_late = exercise(true, 10, 40, 1, true);
  assert(!rebuild_late.success && rebuild_late.attempts == 1 &&
         rebuild_late.skipped_budget);
  auto late = exercise(true, 10, 2, 50, true);
  assert(!late.success && late.attempts == 2 && late.exceeded_budget);
  auto legacy = exercise(false, 10, 0, 10, true);
  assert(!legacy.success && legacy.attempts == 1);
  auto m = read_numbers(argv[1], "AC_MODEL_V1"),
       c = read_numbers(argv[3], "NMPC_HARDWARE_V1");
  auto path = ReferencePath::load_csv(argv[2]);
  for (Mode mode :
       {Mode::Fixed, Mode::ActorAdapt, Mode::CriticAdapt, Mode::FullAdapt}) {
    HardwareSession s(m, c, path, mode, 0);
    Pose p;
    p.vx = .1;
    auto before = s.model();
    auto proposal = s.propose(p);
    assert(proposal.state[1] == 0 && proposal.q.size() == 6);
    s.cancel();
    assert(s.model() == before);
    assert(s.actor_updates() == 0 && s.critic_updates() == 0);
    proposal = s.propose(p);
    s.accept();
    p.x = .008;
    auto update = s.feedback(p, false, false);
    (void)update;
    assert(s.actor_updates() ==
           ((mode == Mode::ActorAdapt || mode == Mode::FullAdapt) ? 1U : 0U));
    assert(s.critic_updates() ==
           ((mode == Mode::CriticAdapt || mode == Mode::FullAdapt) ? 1U : 0U));
  }
  {
    auto tracking = c;
    tracking["state_lower"][0] = .05;
    HardwareSession s(m, tracking, path, Mode::CriticAdapt, 0);
    Pose p;
    bool rejected = false;
    try { s.propose(p); } catch (...) { rejected = true; }
    assert(rejected && s.critic_updates() == 0);
    p.vx = .1;
    auto step = s.propose(p);
    assert(step.state[0] == .1 && step.q.size() == 6);
    assert(step.retry.attempts >= 1 && step.retry.attempts <= 2);
    assert(step.retry.primary_ms >= 0);
    s.cancel();
    assert(s.critic_updates() == 0);
  }
  {
    auto tracking = c;
    tracking["state_lower"][0] = .05;
    HardwareSession s(m, tracking, path, Mode::CriticAdapt, 0);
    Pose p;
    p.vx = .08;
    StartupHandoff handoff{.08,.075,75};
    auto before = s.model();
    s.initialize_tracking(p, handoff);
    assert(s.model() == before && s.critic_updates() == 0);
    bool rejected = false;
    try { s.initialize_tracking(p, handoff); } catch (...) { rejected = true; }
    assert(rejected);
    auto proposal = s.propose(p);
    assert(proposal.state[0] == .08 && proposal.q.size() == 6);
    s.cancel();
    assert(s.model() == before && s.critic_updates() == 0);
  }
  bool fail = false;
  try {
    auto bad = c;
    bad["input_upper"][1] = .55;
    HardwareSession s(m, bad, path, Mode::Fixed, 0);
  } catch (...) {
    fail = true;
  }
  assert(fail);
  std::cout << "Hardware session four modes: shadow cancels, accepted "
               "transition updates, limits PASS\n";
}
