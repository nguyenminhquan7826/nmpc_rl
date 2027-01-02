#pragma once
#include "fixed_nmpc.hpp"
#include "hardware_control.hpp"
#include "online_controller.hpp"
#include "reference_path.hpp"
#include <memory>
#include "tracking_retry.hpp"
#include "tracking_lifecycle.hpp"
namespace deployment {
// Exact inputs of at most two solve attempts in one proposal. Retained in RAM
// and only written after STOP supervision; no disk I/O inside the solver.
struct SolverAttemptTrace {
  Numbers input;
  double elapsed_ms=0, code=-1, violation=-1;
  bool success=false;
  std::string status;
};
struct HardwareStep {
  std::vector<double> state, reference, error, observation, q, r, p, control,
      applied, mu, sigma, latent;
  HardwareCommand command{};
  double progress = 0, cte = 0, solve_ms = 0;
  bool success = false, reached = false;
  RetryReport retry;
  std::vector<SolverAttemptTrace> solver_attempts;
  double reference_ms = 0, feature_ms = 0, actor_proposal_ms = 0,
         command_mapping_ms = 0, warm_start_ms = 0;
};
class HardwareSession {
  Numbers config_;
  ReferencePath path_;
  RouteTracker tracker_;
  OnlineController controller_;
  HardwareLimits limits_;
  std::unique_ptr<FixedNmpc> solver_;
  std::vector<double> previous_, guess_;
  HardwareStep step_;
  double reward_ = 0;
  std::vector<double> next_error_;
  bool proposed_ = false, accepted_ = false, reached_ = false;
  int n_;
  double ts_, end_, drag_, solve_budget_ms_;
  bool tracking_retry_;
  double bench_speed_limit_;
  bool bench_command_constraint_, bench_allow_steering_, wide_steering_, servo25_, servo30_;
  bool session_used_ = false, handoff_initialized_ = false;
  std::vector<double> state(const Pose &p) const;

public:
  HardwareSession(const Numbers &model, const Numbers &settings,
                  const ReferencePath &path, Mode mode, unsigned seed,
                  bool bench_command_constraint = false,
                  bool bench_allow_steering = false, bool wide_steering = false,
                  double bench_speed_limit = .10, bool servo25 = false, bool servo30 = false,
                  bool adaptive_pty_rehearsal = false, bool cg_reference = false,
                  bool lut1155 = false);
  double steering_min() const { return config_.at("input_lower").at(1); }
  double steering_max() const { return config_.at("input_upper").at(1); }
  bool uses_lut1155() const { return limits_.lut1155; }
  // Initialize the first tracking solve from the last acknowledged startup
  // request, rather than pretending the vehicle was already tracking.
  void initialize_tracking(const Pose &p, const StartupHandoff &handoff);
  HardwareStep propose(const Pose &p);
  void accept();
  OnlineUpdate feedback(const Pose &p, bool terminal, bool truncated);
  void cancel();
  Numbers model() const { return controller_.model(); }
  std::size_t actor_updates() const { return controller_.actor_updates(); }
  std::size_t critic_updates() const { return controller_.critic_updates(); }
  double period() const { return ts_; }
  bool reached() const { return reached_; }
  double reward() const { return reward_; }
  const std::vector<double> &next_error() const { return next_error_; }
};
} // namespace deployment
