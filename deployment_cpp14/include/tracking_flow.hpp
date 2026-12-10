#pragma once
#include "hardware_session.hpp"
#include <cmath>
#include <chrono>
namespace deployment {
// Transport-independent coordinator. No serial access. The transport must
// verify ARM, feed fresh selected telemetry/odometry and enforce its own
// scheduler and independent safety guard. Never enables native DRIVE.
class TrackingFlow {
  HardwareSession &session_;
  TrackingLifecycle lifecycle_;
  double ts_, floor_, ceiling_, last_host_ = 0, sent_ = 0, acked_ = 0;
  bool have_clock_ = false, have_pose_ = false;
  // Experimental opt-in, exercised by offline contract only. The transport
  // must continue to check raw TEL and independent encoder guards.
  bool use_velocity_estimate_ = false;
  double sample_host_ = 0, proposed_host_ = 0;
  enum class Transaction { Idle, Proposed, AwaitAck, AwaitFeedback };
  Transaction transaction_ = Transaction::Idle;
  Pose pose_;
  Telemetry sample_{};
  HardwareStep proposal_;
  OnlineUpdate last_update_;
  std::size_t proposal_count_=0;
  double last_feedback_ms_=0;
  std::uint32_t expected_ = 0, ack_ms_ = 0, proposal_imu_ms_ = 0;
  std::uint32_t proposal_enc_ms_ = 0;
  bool sample_used_ = false, finished_ = false;
  std::size_t transitions_ = 0;
  static bool newer(std::uint32_t a, std::uint32_t b) {
    const auto d = a-b;
    return d != 0 && d < 0x80000000U;
  }
  bool pose_matches(const Telemetry &p, const Pose &s) const {
    return std::isfinite(s.x) && std::isfinite(s.y) &&
           std::isfinite(s.yaw) && std::isfinite(s.r) &&
           std::isfinite(s.vx) && std::abs(s.vx-p.speed) <= 1e-9;
  }
  bool select_model_pose(const Pose &raw, double estimate, bool tracking,
                         Pose &model) {
    model=raw;
    if (!use_velocity_estimate_) return true;
    if (!std::isfinite(estimate) || estimate<(tracking?floor_:0.) ||
        estimate>ceiling_) {
      fault("tracking_velocity_estimate_unavailable_or_outside_domain");
      return false;
    }
    model.vx=estimate;
    return true;
  }
  void clear_transaction() {
    session_.cancel();
    transaction_ = Transaction::Idle;
  }
  bool clock(double now) {
    if (!std::isfinite(now) || (have_clock_ && now < last_host_)) {
      fault("flow_clock_invalid");
      return false;
    }
    last_host_ = now;
    have_clock_ = true;
    return true;
  }
public:
  TrackingFlow(HardwareSession &session, double floor = .05,
               double ceiling = .15, bool allow_stop_recoil = false,
               bool use_velocity_estimate = false, int startup_servo_target=75,
               double startup_speed_target=.08,
               double startup_initial_request=.01)
      : session_(session),
        lifecycle_(floor, ceiling, startup_speed_target, .01, session.period(),allow_stop_recoil,startup_servo_target,startup_initial_request),
        ts_(session.period()), floor_(floor), ceiling_(ceiling),
        use_velocity_estimate_(use_velocity_estimate) {}
  TrackingPhase phase() const { return lifecycle_.phase(); }
  const std::string &reason() const { return lifecycle_.reason(); }
  std::size_t transitions() const { return transitions_; }
  std::size_t proposal_count() const { return proposal_count_; }
  const Telemetry &selected_sample() const { return sample_; }
  const OnlineUpdate &last_update() const { return last_update_; }
  double last_feedback_ms() const { return last_feedback_ms_; }
  std::uint32_t feedback_ack_ms() const { return ack_ms_; }
  std::uint32_t feedback_command_seq() const { return expected_; }
  std::uint32_t proposal_encoder_ms() const { return proposal_enc_ms_; }
  std::uint32_t proposal_imu_ms() const { return proposal_imu_ms_; }
  bool needs_stop() const { return lifecycle_.needs_stop(); }
  bool finished() const { return finished_; }
  double startup_request() const { return lifecycle_.request(); }
  int startup_servo() const { return lifecycle_.startup_servo(); }
  unsigned startup_servo_waits() const { return lifecycle_.startup_servo_waits(); }
  void fault(const std::string &why) {
    clear_transaction();
    lifecycle_.fault(why);
  }
  void tick(double now) {
    if (!clock(now)) return;
    lifecycle_.tick(now);
    if (phase()==TrackingPhase::Fault) { clear_transaction(); return; }
    if (transaction_==Transaction::Proposed && now-proposed_host_>=ts_)
      fault("tracking_proposal_expired");
    else if (transaction_==Transaction::AwaitAck && now-sent_>.1)
      fault("tracking_ack_timeout");
    else if (transaction_==Transaction::AwaitFeedback && now-acked_>.12)
      fault("tracking_feedback_timeout");
  }
  bool begin_after_arm(const Telemetry &p, const Pose &s, double now,
                       double estimate=NAN) {
    if (!clock(now)) return false;
    if (!pose_matches(p,s)) { fault("pose_sample_mismatch"); return false; }
    if (!lifecycle_.begin_after_arm(p,now)) return false;
    if (!select_model_pose(s,estimate,false,pose_)) return false;
    sample_=p; have_pose_=true; sample_host_=now;
    return true;
  }
  bool startup_sent(std::uint32_t seq,double now) {
    tick(now);
    if (!have_pose_ || phase()!=TrackingPhase::Start) return false;
    return lifecycle_.startup_sent(seq,pose_.vx,now);
  }
  bool acknowledge(const Ack &a,double now) {
    tick(now);
    if (phase()==TrackingPhase::Start || phase()==TrackingPhase::Stop)
      return lifecycle_.acknowledge(a,now);
    if (phase()!=TrackingPhase::Tracking ||
        transaction_!=Transaction::AwaitAck || a.seq!=expected_) return false;
    if (!a.armed || a.reason!=0 || a.last_seq!=a.seq) {
      fault("tracking_command_rejected"); return false;
    }
    try { session_.accept(); }
    catch (...) { fault("tracking_accept_failed"); return false; }
    ack_ms_=a.ms; acked_=now;
    transaction_=Transaction::AwaitFeedback;
    return true;
  }
  // The caller supplies an odometry snapshot for this exact TEL2 sample.
  // A false return does not necessarily mean fault (duplicates/early samples).
  bool feedback(const Telemetry &p,const Pose &s,double now,
                bool truncated=false, double estimate=NAN) {
    tick(now);
    if (phase()==TrackingPhase::Fault || phase()==TrackingPhase::Stopped)
      return false;
    if (!pose_matches(p,s)) { fault("pose_sample_mismatch"); return false; }
    const auto previous_phase=phase();
    const bool ok=lifecycle_.feedback(p,now);
    if (phase()==TrackingPhase::Fault) { clear_transaction(); return false; }
    if (!ok) return false;
    // Raw pose/TEL agreement and lifecycle are checked above, before using
    // a distinct estimate. STOP always retains the raw physical pose.
    if (phase()==TrackingPhase::Start || phase()==TrackingPhase::Tracking) {
      if (!select_model_pose(s,estimate,phase()==TrackingPhase::Tracking,pose_))
        return false;
    } else pose_=s;
    sample_=p; have_pose_=true; sample_host_=now; sample_used_=false;
    if (previous_phase==TrackingPhase::Start &&
        phase()==TrackingPhase::Tracking) {
      try { session_.initialize_tracking(pose_,lifecycle_.handoff()); }
      catch (...) { fault("tracking_handoff_failed"); return false; }
      return true;
    }
    if (phase()!=TrackingPhase::Tracking ||
        transaction_!=Transaction::AwaitFeedback) return true;
    const double interval=(p.imu_ms-proposal_imu_ms_)*.001;
    const double encoder_interval=(p.enc_ms-proposal_enc_ms_)*.001;
    const double tolerance=std::min(.015,ts_*.2);
    if (interval>ts_+tolerance+1e-9 ||
        encoder_interval>ts_+tolerance+1e-9) {
      fault("tracking_feedback_interval"); return false;
    }
    if (interval+1e-9<ts_-tolerance ||
        encoder_interval+1e-9<ts_-tolerance ||
        !newer(p.enc_ms,ack_ms_) || !newer(p.read_start_ms,ack_ms_) ||
        !newer(p.enc_ms,proposal_enc_ms_)) return false;
    try {
      const auto begin=std::chrono::steady_clock::now();
      last_update_=session_.feedback(pose_,false,truncated);
      last_feedback_ms_=std::chrono::duration<double,std::milli>(
          std::chrono::steady_clock::now()-begin).count();
      ++transitions_;
      transaction_=Transaction::Idle;
      finished_=session_.reached() || truncated;
      return true;
    } catch (...) { fault("tracking_feedback_failed"); return false; }
  }
  // Proposal is not yet transmitted. Caller must check scheduler and send
  // the exact mapped command, then notify tracking_sent.
  bool propose(double now) {
    tick(now);
    if (phase()!=TrackingPhase::Tracking || finished_ || !have_pose_ ||
        sample_used_ || transaction_!=Transaction::Idle) return false;
    if (now-sample_host_>ts_*.5625) {
      fault("tracking_sample_stale"); return false;
    }
    if (pose_.vx<floor_ || pose_.vx>ceiling_) {
      fault("tracking_pose_outside_domain"); return false;
    }
    try { proposal_=session_.propose(pose_); }
    catch (...) { fault("tracking_proposal_failed"); return false; }
    ++proposal_count_;
    sample_used_=true;
    if (proposal_.reached) {
      session_.cancel(); finished_=true; return false;
    }
    if (!proposal_.success || proposal_.command.clipped) {
      fault(proposal_.retry.exceeded_budget ? "tracking_solver_budget_exceeded" :
            proposal_.success ? "tracking_command_clipped" : "tracking_solver_failed");
      return false;
    }
    transaction_=Transaction::Proposed;
    proposed_host_=now;
    proposal_imu_ms_=sample_.imu_ms;
    proposal_enc_ms_=sample_.enc_ms;
    return true;
  }
  const HardwareStep &proposal() const { return proposal_; }
  bool tracking_sent(std::uint32_t seq,double now) {
    tick(now);
    if (phase()!=TrackingPhase::Tracking ||
        transaction_!=Transaction::Proposed) return false;
    expected_=seq; sent_=now;
    transaction_=Transaction::AwaitAck;
    return true;
  }
  bool stop_sent(std::uint32_t seq,double now) {
    tick(now);
    if (!lifecycle_.stop_sent(seq,now)) return false;
    // Operator stop may interrupt a pending command. Do not fabricate a
    // terminal transition or flush delayed Actor samples with STOP data.
    clear_transaction();
    finished_=true;
    return true;
  }
};
} // namespace deployment
