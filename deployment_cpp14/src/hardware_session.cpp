#include "hardware_session.hpp"
#include "tracking_bench_guard.hpp"
#include "tracking_warm_start.hpp"
#include <algorithm>
#include <chrono>
namespace deployment {
std::vector<double> HardwareSession::state(const Pose &p) const {
  std::vector<double> x{p.vx, p.vy, p.yaw, p.r, p.x, p.y};
  for (double v : x)
    ensure(std::isfinite(v), "Invalid real state");
  return x;
}
HardwareSession::HardwareSession(const Numbers &m, const Numbers &c,
                                 const ReferencePath &path, Mode mode,
                                 unsigned seed, bool bench_command_constraint,
                                 bool bench_allow_steering, bool wide_steering, double bench_speed_limit, bool servo25, bool servo30, bool adaptive_pty_rehearsal, bool cg_reference, bool lut1155)
    : config_(c), path_(path), tracker_(path_), controller_(m, mode, seed),
      bench_speed_limit_(bench_speed_limit),
      bench_command_constraint_(bench_command_constraint),
      bench_allow_steering_(bench_allow_steering), wide_steering_(wide_steering), servo25_(servo25), servo30_(servo30) {
  n_ = integer(c, "N", 1, 200);
  ts_ = scalar(c, "Ts");
  ensure(ts_ >= .04 && ts_ <= .1, "Hardware Ts must be 40..100ms");
  limits_.max_speed = scalar(c, "max_speed");
  limits_.max_steering = scalar(c, "max_steering");
  limits_.servo_sign = integer(c, "servo_sign", -1, 1);
  limits_.lut1155 = lut1155;
  ensure(!lut1155 || (limits_.servo_sign == -1 && servo30 && bench_allow_steering &&
         bench_command_constraint && wide_steering && bench_speed_limit == .20),
         "V1155A requires HSE2 full steering and servo_sign=-1");
  ensure(limits_.servo_sign != 0, "Servo sign required");
  const auto p = field(c, "model", 9);
  drag_ = p[6] * p[7];
  ensure(std::abs(p[4] + p[5] - .25) < 1e-6,
         "Hardware wheelbase must be 0.25m");
  const auto lo = field(c, "input_lower", 2), hi = field(c, "input_upper", 2);
  ensure(lo[1] >= -limits_.max_steering && hi[1] <= limits_.max_steering,
         "Solver steering exceeds hardware limit");
  ensure(config_.at("state_lower").size() == 6 &&
             config_.at("state_upper").size() == 6,
         "Invalid state bound shape");
  const double vx_min = config_.at("state_lower")[0];
  tracking_retry_ = vx_min > 0;
  ensure(!bench_command_constraint_ ||
             ((mode == Mode::Fixed || adaptive_pty_rehearsal) && tracking_retry_),
         "Bench command constraint requires fixed tracking");
  ensure(!bench_allow_steering_ || bench_command_constraint_,
         "Steering bench requires bounded fixed tracking");
  ensure(!wide_steering_ || bench_allow_steering_, "Wide steering requires bounded steering");
  ensure(bench_speed_limit_==bench_request_max ||
         ((bench_speed_limit_==.07 || (bench_speed_limit_==.20&&servo30_&&vx_min==.025&&limits_.max_speed==.24)) && bench_command_constraint_ && wide_steering_),
         "Invalid bounded speed profile");
  ensure(!servo25_ || (wide_steering_ && bench_command_constraint_ && (bench_speed_limit_==.10||bench_speed_limit_==.07||bench_speed_limit_==.20)),
         "Servo25 requires bounded wide tracking");
  ensure(!servo30_ || (servo25_ && wide_steering_ && bench_command_constraint_ &&
         (bench_speed_limit_==.07 || ((bench_speed_limit_==.10||bench_speed_limit_==.20) && vx_min==.025))),
         "Full servo requires bounded low-speed tracking or explicit 0.025 floor at standard speed");
  if (bench_allow_steering_) {
    const double cap=std::abs(wheel_angle(ground_servo_max(wide_steering_,servo25_,servo30_),limits_.servo_sign));
    ensure(!wide_steering_ || cap<=(servo30_?ground_servo30_steering_limit:servo25_?ground_servo25_steering_limit:ground_wide_steering_limit), "Wide steering exceeds selected profile");
    limits_.max_steering=std::min(limits_.max_steering,cap);
    config_["input_lower"][1]=std::max(lo[1],-limits_.max_steering);
    config_["input_upper"][1]=std::min(hi[1],limits_.max_steering);
    if (lut1155) {
      config_["input_lower"][1]=std::max(config_["input_lower"][1],calibrated_angle(105,limits_));
      config_["input_upper"][1]=std::min(config_["input_upper"][1],calibrated_angle(46,limits_));
    }
    ensure(config_["input_lower"][1]<0 && config_["input_upper"][1]>0,
           "Steering bench requires neutral in feasible steering interval");
  }
  solve_budget_ms_ = scalar(c, "solve_budget_ms");
  ensure(solve_budget_ms_ > 0 && solve_budget_ms_ < ts_ * 1000,
         "Invalid solve budget");
  ensure(std::isfinite(vx_min) && vx_min >= 0 &&
             vx_min <= scalar(c, "min_reference_speed") &&
             vx_min < config_.at("state_upper")[0] &&
             (config_.at("state_upper")[0] <= limits_.max_speed ||
              (bench_command_constraint_ && bench_allow_steering_ && wide_steering_ &&
               servo25_ && servo30_ && bench_speed_limit_ == .20 &&
               vx_min == .025 && limits_.max_speed == .24 &&
               config_.at("state_upper")[0] == .30)),
         "Invalid forward-only hardware tracking speed bounds");
  hardware_command(0, drag_, 0, ts_, drag_, limits_);
  field(c, "task_q", 6);
  field(c, "task_r", 2);
  ensure(scalar(c, "feature_length") > 0, "Invalid feature length");
  for (const auto &k : {"task_q", "task_r"})
    for (double v : c.at(k))
      ensure(v > 0, "Invalid task weights");
  path_.validate_cad(scalar(c, "min_reference_speed"), limits_.max_speed, .25,
                     limits_.max_steering);
  end_ = path_.end();
  path_.append_tail(.2);
  if (cg_reference) path_.use_cg_heading(p[5]);
  auto x = path_.rows().front().state;
  std::vector<double> initial(x.begin(), x.end());
  previous_ = {drag_, 0};
  auto ref = tracker_.get(initial[4], initial[5], ts_, n_);
  config_["q"] = m.at("fixed_q");
  config_["r"] = m.at("fixed_r");
  config_["qf"] = m.at("fixed_qf");
  config_["state"] = initial;
  config_["previous"] = previous_;
  config_["reference"] = ref.states;
  config_["guess"] = std::vector<double>(8 * n_, 0);
  solver_.reset(new FixedNmpc(config_, true, tracking_retry_));
  tracker_.reset();
}
void HardwareSession::initialize_tracking(const Pose &p,
                                          const StartupHandoff &h) {
  ensure(tracking_retry_ && !session_used_ && !handoff_initialized_ &&
             !proposed_, "Tracking handoff requires a fresh tracking session");
  state(p);
  ensure(p.vx >= config_.at("state_lower")[0] &&
             p.vx <= std::min(config_.at("state_upper")[0], limits_.max_speed) &&
             std::isfinite(h.vx_before) && h.vx_before >= 0 &&
             h.vx_before <= limits_.max_speed &&
             std::isfinite(h.request) &&
             h.request >= config_.at("state_lower")[0] &&
             h.request <= std::min(config_.at("state_upper")[0], limits_.max_speed) &&
             (limits_.lut1155 ? h.servo==72 : h.servo==75 || (bench_allow_steering_ && wide_steering_ &&
                             (h.servo==75+10*limits_.servo_sign ||
                              h.servo==75+15*limits_.servo_sign ||
                               (servo30_ && bench_speed_limit_==.10 && h.servo==75+20*limits_.servo_sign)))),
         "Invalid startup handoff");
  std::vector<double> prev{(h.request - h.vx_before) / ts_ + drag_,
                           calibrated_angle(h.servo, limits_)};
  for (int j = 0; j < 2; ++j)
    ensure(prev[j] >= config_.at("input_lower")[j] &&
               prev[j] <= config_.at("input_upper")[j],
           "Startup handoff outside input limits");
  previous_ = prev;
  guess_.clear();
  tracker_.reset();
  handoff_initialized_ = true;
}
HardwareStep HardwareSession::propose(const Pose &p) {
  ensure(!proposed_, "Previous real proposal unresolved");
  auto x = state(p);
  // A positive minimum is a tracking-only domain, never a standstill model.
  if (config_.at("state_lower")[0] > 0)
    ensure(p.vx >= config_.at("state_lower")[0] &&
               p.vx <= std::min(config_.at("state_upper")[0], limits_.max_speed),
           "Pose outside tracking speed domain");
  session_used_ = true;
  using Clock = std::chrono::steady_clock;
  auto begin_reference = Clock::now();
  auto ref = tracker_.get(p.x, p.y, ts_, n_);
  auto xr = section(ref.states, 0, 6);
  auto begin_features = Clock::now();
  std::vector<double> meta{ref.projection.s,
                           path_.start(),
                           end_,
                           ref.curvatures.front(),
                           ref.curvatures.back(),
                           path_.rows().front().state[4],
                           path_.rows().front().state[5],
                           path_.rows().front().state[2],
                           scalar(config_, "feature_length")};
  auto obs = actor_features(x, xr, previous_, meta);
  auto begin_actor = Clock::now();
  auto proposal = controller_.propose(obs);
  auto end_actor = Clock::now();
  proposed_ = true;
  accepted_ = false;
  step_ = {};
  auto ms = [](Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  };
  step_.reference_ms = ms(begin_reference, begin_features);
  step_.feature_ms = ms(begin_features, begin_actor);
  step_.actor_proposal_ms = ms(begin_actor, end_actor);
  step_.state = x;
  step_.reference = xr;
  step_.error = state_error(x, xr);
  step_.observation = obs;
  step_.mu = proposal.actor.mu;
  step_.sigma = proposal.actor.sigma;
  step_.latent = proposal.actor.latent;
  step_.q = proposal.q;
  step_.r = proposal.r;
  step_.p = proposal.p;
  step_.progress = ref.projection.s;
  step_.cte = ref.projection.distance;
  step_.reached = ref.projection.s >= end_ - .03;
  if (step_.reached)
    return step_;
  auto begin_warm_start = Clock::now();
  if (guess_.empty()) {
    auto predicted = x;
    std::vector<double> controls;
    for (int i = 0; i < n_; i++) {
      predicted = solver_->predict(predicted, previous_);
      extend(guess_, predicted);
      extend(controls, previous_);
    }
    extend(guess_, controls);
  }
  auto begin = Clock::now();
  step_.warm_start_ms = ms(begin_warm_start, begin);
  // Use exactly one Actor proposal across both attempts. The retry guess
  // follows the offline controller's rate-limited curvature rollout.
  auto attempt_guess = guess_;
  Values result;
  step_.solver_attempts.reserve(2);
  auto attempt = [&]() {
    const auto attempt_begin=Clock::now();
    const double accel_cap=drag_+(bench_speed_limit_-.0001-p.vx)/ts_;
    if(bench_command_constraint_ && bench_allow_steering_)
      project_tracking_guess(*solver_,config_,x,previous_,accel_cap,attempt_guess);
    solver_->set_step(x, previous_, ref.states, attempt_guess, proposal.q,
                      proposal.r, proposal.p);
    if (bench_command_constraint_) {
      result = solver_->evaluate_and_solve(accel_cap, !bench_allow_steering_);
    } else {
      result = solver_->evaluate_and_solve();
    }
    if (tracking_retry_) {
      SolverAttemptTrace trace;
      trace.input=config_;
      trace.input["state"]=x;
      trace.input["previous"]=previous_;
      trace.input["reference"]=ref.states;
      trace.input["guess"]=attempt_guess;
      trace.input["q"]=proposal.q;
      trace.input["r"]=proposal.r;
      trace.input["qf"]=proposal.p;
      trace.input["first_accel_upper"]={bench_command_constraint_?accel_cap:
          std::numeric_limits<double>::infinity()};
      trace.input["lock_steering"]={bench_command_constraint_&&!bench_allow_steering_?1.:0.};
      trace.input["bounded_tracking"]={1.};
      trace.elapsed_ms=ms(attempt_begin,Clock::now());
      trace.code=result.at("solver_status_code").at(0);
      trace.violation=result.at("max_violation").at(0);
      trace.success=result.at("success").at(0)==1.;
      trace.status=solver_->status().substr(0,8192);
      step_.solver_attempts.push_back(std::move(trace));
    }
    return result;
  };
  auto rebuild = [&]() {
    auto predicted = x, prev = previous_;
    std::vector<double> states, controls;
    const auto &model = config_.at("model");
    for (int i = 0; i < n_; ++i) {
      std::vector<double> u{drag_, std::atan((model[4] + model[5]) *
                                           path_.curvature(ref.progress[i]))};
      for (int j = 0; j < 2; ++j) {
        double lo = std::max(config_.at("input_lower")[j],
                             prev[j] + config_.at("du_lower")[j]);
        double hi = std::min(config_.at("input_upper")[j],
                             prev[j] + config_.at("du_upper")[j]);
        ensure(lo <= hi, "Incompatible retry absolute/rate bounds");
        u[j] = std::max(lo, std::min(hi, u[j]));
      }
      predicted = solver_->predict(predicted, u);
      extend(states, predicted);
      extend(controls, u);
      prev = u;
    }
    extend(states, controls);
    attempt_guess = std::move(states);
  };
  step_.retry = tracking_retry(tracking_retry_, solve_budget_ms_,
      [&]() { return ms(begin_reference, Clock::now()); }, attempt, rebuild);
  step_.solve_ms = ms(begin, Clock::now());
  step_.success = step_.retry.success;
  if (step_.success) {
    step_.control = result.at("control");
    auto begin_mapping = Clock::now();
    step_.command = hardware_command(
        p.vx, step_.control[0], step_.control[1], ts_, drag_, limits_,
        std::max(config_.at("input_lower")[1],
                 previous_[1] + config_.at("du_lower")[1]),
        std::min(config_.at("input_upper")[1],
                 previous_[1] + config_.at("du_upper")[1]));
    if (bench_command_constraint_ &&
        (!bench_command_ok(step_.command.speed,step_.command.servo,bench_allow_steering_,wide_steering_,servo25_,servo30_,servo30_&&(bench_speed_limit_==.10||bench_speed_limit_==.20),bench_speed_limit_==.20) ||
         step_.command.speed>bench_speed_limit_-.0001+1e-9 ||
         (!bench_allow_steering_ && std::abs(step_.control[1]) > 1e-6)))
      step_.command.clipped = true;
    step_.applied = {(step_.command.speed - p.vx) / ts_ + drag_,
                     step_.command.steering};
    for (int j = 0; j < 2; j++) {
      double value = step_.applied[j], change = value - previous_[j];
      if (value < config_.at("input_lower")[j] - 1e-5 ||
          value > config_.at("input_upper")[j] + 1e-5 ||
          change < config_.at("du_lower")[j] - 1e-5 ||
          change > config_.at("du_upper")[j] + 1e-5)
        step_.command.clipped = true;
    }
    if (config_.at("state_lower")[0] > 0 &&
        step_.command.speed < config_.at("state_lower")[0] - 1e-5)
      step_.command.clipped = true;
    step_.command_mapping_ms = ms(begin_mapping, Clock::now());
    if (tracking_retry_ && ms(begin_reference, Clock::now()) >= solve_budget_ms_) {
      step_.retry.exceeded_budget = true;
      step_.retry.success = step_.success = false;
    }
    if (step_.success) guess_ = result.at("shifted");
  }
  return step_;
}
void HardwareSession::accept() {
  ensure(proposed_ && !accepted_ && step_.success && !step_.command.clipped,
         "Cannot accept failed/clipped/unproposed command");
  accepted_ = true;
}
OnlineUpdate HardwareSession::feedback(const Pose &p, bool terminal,
                                       bool truncated) {
  ensure(proposed_ && accepted_, "No accepted command for real feedback");
  auto x = state(p);
  if (tracking_retry_)
    ensure(p.vx >= config_.at("state_lower")[0] &&
               p.vx <= std::min(config_.at("state_upper")[0], limits_.max_speed),
           "Feedback outside tracking domain; cancel without learning");
  auto ref = tracker_.get(p.x, p.y, ts_, n_);
  auto next_error = state_error(x, section(ref.states, 0, 6));
  double reward = 0;
  for (int i = 0; i < 6; i++)
    reward -= config_.at("task_q")[i] * step_.error[i] * step_.error[i];
  for (int i = 0; i < 2; i++) {
    double d = step_.applied[i] - previous_[i];
    reward -= config_.at("task_r")[i] * d * d;
  }
  reached_ = ref.projection.s >= end_ - .03;
  terminal = terminal || reached_;
  reward_ = reward;
  next_error_ = next_error;
  auto update =
      controller_.observe(step_.error, next_error, reward, terminal, truncated);
  previous_ = step_.applied;
  proposed_ = accepted_ = false;
  return update;
}
void HardwareSession::cancel() {
  if (proposed_)
    controller_.cancel();
  proposed_ = accepted_ = false;
}
} // namespace deployment
