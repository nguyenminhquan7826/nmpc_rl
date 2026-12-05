#pragma once
#include <algorithm>
#include <cmath>
namespace deployment {
// Admission policy, not a preemptive timeout. Reserve at least the measured
// first attempt or 5 ms (whichever is larger), plus 5 ms for recovery work.
struct RetryReport {
  int attempts = 0;
  bool primary_success = false, success = false;
  bool skipped_budget = false, exceeded_budget = false;
  double primary_ms = 0, total_ms = 0;
  double primary_status = -1, final_status = -1, max_violation = -1;
};
inline bool retry_has_budget(double elapsed, double first_ms, double budget) {
  return std::isfinite(elapsed) && std::isfinite(first_ms) &&
         std::isfinite(budget) && elapsed >= 0 && first_ms >= 0 &&
         elapsed + std::max(5.0, first_ms) + 5.0 < budget;
}
// Clock is elapsed milliseconds from the beginning of the whole proposal.
// Attempt returns the status of a single solve; rebuild prepares fresh guess.
// No second proposal, RNG draw, or learning update is made by this helper.
template <typename Clock, typename Attempt, typename Rebuild>
RetryReport tracking_retry(bool enabled, double budget, Clock elapsed,
                           Attempt attempt, Rebuild rebuild) {
  RetryReport r;
  const double begin = elapsed();
  if (enabled && begin >= budget) {
    r.exceeded_budget = true;
    return r;
  }
  auto solve = [&]() {
    auto result = attempt();
    ++r.attempts;
    r.final_status = result.at("solver_status_code").at(0);
    r.max_violation = result.at("max_violation").at(0);
    r.success = result.at("success").at(0) == 1;
  };
  solve();
  r.primary_ms = elapsed() - begin;
  r.primary_success = r.success;
  r.primary_status = r.final_status;
  if (enabled && !r.success && elapsed() < budget) {
    if (retry_has_budget(elapsed(), r.primary_ms, budget)) {
      rebuild();
      if (retry_has_budget(elapsed(), r.primary_ms, budget))
        solve();
      else
        r.skipped_budget = true;
    } else {
      r.skipped_budget = true;
    }
  }
  const double finish = elapsed();
  r.total_ms = finish - begin;
  if (enabled && finish >= budget) {
    r.exceeded_budget = true;
    r.success = false;
  }
  return r;
}
} // namespace deployment
