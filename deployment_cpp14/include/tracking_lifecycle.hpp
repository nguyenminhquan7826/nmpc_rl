#pragma once
#include "hardware_control.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
namespace deployment {
// Pure event-driven lifecycle. No serial writes, no solver, no RL updates.
// The integration must provide verified ARM, fresh TEL2 and monotonic host
// time (seconds), and independently handle emergency STOP and watchdog.
enum class TrackingPhase { Idle, Start, Tracking, Stop, Fault, Stopped };
struct StartupHandoff {
  double request = 0, vx_before = 0;
  int servo = 75;
};
class TrackingLifecycle {
  TrackingPhase phase_ = TrackingPhase::Idle;
  std::string reason_;
  double entered_ = 0, last_host_ = 0, sent_ = 0, acked_ = 0;
  double floor_, ceiling_, target_, increment_, ts_, initial_request_;
  bool allow_stop_recoil_;
  int startup_servo_target_;
  int startup_previous_servo_=75;
  bool startup_servo_waited_=false;
  unsigned startup_servo_waits_=0;
  bool pending_ = false, ack_ = false, have_clock_ = false;
  bool have_sample_ = false;
  std::uint32_t expected_ = 0, ack_ms_ = 0, enc_seq_ = 0, imu_seq_ = 0;
  std::uint32_t packet_seq_ = 0, enc_ms_ = 0, imu_ms_ = 0;
  int stable_ = 0;
  double request_ = 0;
  StartupHandoff last_;
  static bool newer(std::uint32_t a, std::uint32_t b) {
    const auto d = a - b;
    return d != 0 && d < 0x80000000U;
  }
  bool clock(double now) {
    if (!std::isfinite(now) || (have_clock_ && now < last_host_)) {
      fault("host_clock_invalid");
      return false;
    }
    last_host_ = now;
    have_clock_ = true;
    return true;
  }
  bool check_sample(const Telemetry &p) {
    if (p.protocol_version != 2 || (p.flags & 3) != 3 ||
        p.system_status != 5 || p.system_error != 0 ||
        p.tx_ms - p.enc_ms > 100 || p.tx_ms - p.imu_ms > 100 ||
        p.imu_ms != p.read_end_ms ||
        p.read_end_ms - p.read_start_ms >= 0x80000000U ||
        (p.enc_ms - p.imu_ms > 50 && p.imu_ms - p.enc_ms > 50) ||
        !std::isfinite(p.speed) || !std::isfinite(p.gyro_dps)) {
      fault("unhealthy_telemetry");
      return false;
    }
    // The optional bench exception is valid only after a matched disarm ACK
    // and fresh post-ACK samples with neutral reported outputs. Never active.
    const bool recoil=allow_stop_recoil_ && phase_==TrackingPhase::Stop &&
      ack_ && newer(p.enc_ms,ack_ms_) && newer(p.read_start_ms,ack_ms_) &&
      p.pwm==0 && p.servo_deg==75 && p.speed>=-.01;
    if ((p.speed < 0 && !recoil) || p.speed > ceiling_) {
      fault("speed_outside_safety_domain");
      return false;
    }
    if (have_sample_ && (!newer(p.sequence, packet_seq_) ||
        !newer(p.enc_sequence, enc_seq_) || !newer(p.imu_sequence, imu_seq_) ||
        !newer(p.enc_ms, enc_ms_) || !newer(p.imu_ms, imu_ms_)))
      return false;
    have_sample_ = true;
    packet_seq_ = p.sequence;
    enc_seq_ = p.enc_sequence;
    imu_seq_ = p.imu_sequence;
    enc_ms_ = p.enc_ms;
    imu_ms_ = p.imu_ms;
    return true;
  }
public:
  // Candidate startup policy for dry-run, not motor-calibrated settings.
  explicit TrackingLifecycle(double floor = .05, double ceiling = .15,
                             double target = .08, double increment = .01,
                             double ts = .08, bool allow_stop_recoil = false,
                             int startup_servo_target = 75,
                             double initial_request = .01)
      : floor_(floor), ceiling_(ceiling), target_(target),
        increment_(increment), ts_(ts),initial_request_(initial_request),allow_stop_recoil_(allow_stop_recoil),
        startup_servo_target_(startup_servo_target) {
    if(startup_servo_target_!=72&&startup_servo_target_!=75&&startup_servo_target_!=65&&startup_servo_target_!=85&&
       startup_servo_target_!=60&&startup_servo_target_!=90&&
        startup_servo_target_!=55&&startup_servo_target_!=95)
      throw std::invalid_argument("Invalid bounded startup steering target");
    if (!(std::isfinite(floor) && std::isfinite(ceiling) &&
          std::isfinite(target) && std::isfinite(increment) &&
          std::isfinite(ts) && floor > 0 && target >= floor + .01 &&
          target + .02 <= ceiling && increment > 0 && increment <= .01 &&
          ts >= .04 && ts <= .1 &&
          std::isfinite(initial_request) &&
          initial_request > 0 && initial_request <= .03 &&
          initial_request <= target))
      throw std::invalid_argument("Invalid startup candidate");
  }
  TrackingPhase phase() const { return phase_; }
  const std::string &reason() const { return reason_; }
  bool pending() const { return pending_; }
  double request() const { return request_; }
  int startup_servo() const { return last_.servo; }
  unsigned startup_servo_waits() const { return startup_servo_waits_; }
  bool needs_stop() const {
    return phase_ == TrackingPhase::Stop || phase_ == TrackingPhase::Fault;
  }
  void fault(const std::string &why) {
    if (phase_ == TrackingPhase::Fault || phase_ == TrackingPhase::Stopped) return;
    phase_ = TrackingPhase::Fault;
    reason_ = why;
    pending_ = ack_ = false;
    request_ = 0;
  }
  // Called only after the transport verified the ARM ACK and stationary pose.
  bool begin_after_arm(const Telemetry &p, double now) {
    if (phase_ != TrackingPhase::Idle || !clock(now)) return false;
    if (!check_sample(p)) return false;
    if (p.speed > .02 || std::abs(p.gyro_dps * pi / 180) > .1 ||
        p.servo_deg != 75 || p.pwm != 0) {
      fault("arm_not_stationary");
      return false;
    }
    entered_ = now;
    phase_ = TrackingPhase::Start;
    return true;
  }
  void tick(double now) {
    if (!clock(now)) return;
    if (phase_ == TrackingPhase::Start && now - entered_ > 5.0)
      fault("startup_timeout");
    else if (phase_ == TrackingPhase::Stop && now - entered_ > 2.0)
      fault("stop_not_stationary");
    else if ((phase_ == TrackingPhase::Start || phase_ == TrackingPhase::Stop) &&
             pending_) {
      if (!ack_ && now - sent_ > .1) fault("lifecycle_ack_timeout");
      else if (ack_ && now - acked_ > .12) fault("lifecycle_feedback_timeout");
    }
  }
  // The caller must send precisely this candidate RUN at a scheduled slot;
  // only one outstanding startup RUN is permitted.
  bool startup_sent(std::uint32_t seq, double vx_before, double now) {
    tick(now);
    if (phase_ != TrackingPhase::Start || pending_) return false;
    if (!std::isfinite(vx_before) || vx_before < 0 || vx_before > ceiling_) {
      fault("invalid_startup_speed");
      return false;
    }
    if (request_ > 0 && now - sent_ + 1e-9 < ts_) return false;
    request_ = request_ == 0
        ? initial_request_
        : std::min(target_, request_ + increment_);
    startup_previous_servo_=last_.servo;
    startup_servo_waited_=false;
    const int next_servo=last_.servo+std::max(-2,std::min(2,startup_servo_target_-last_.servo));
    last_ = {request_, vx_before, next_servo};
    expected_ = seq;
    pending_ = true;
    ack_ = false;
    sent_ = now;
    return true;
  }
  bool acknowledge(const Ack &a, double now) {
    tick(now);
    if ((phase_ != TrackingPhase::Start && phase_ != TrackingPhase::Stop) ||
        !pending_ || ack_ || a.seq != expected_)
      return false;
    if (a.reason != 0 || a.armed != (phase_ == TrackingPhase::Start) ||
        (phase_ == TrackingPhase::Start && a.last_seq != a.seq)) {
      fault("lifecycle_command_rejected");
      return false;
    }
    ack_ = true;
    acked_ = now;
    ack_ms_ = a.ms;
    return true;
  }
  bool feedback(const Telemetry &p, double now) {
    tick(now);
    if (phase_ != TrackingPhase::Start && phase_ != TrackingPhase::Stop &&
        phase_ != TrackingPhase::Tracking) return false;
    if (!check_sample(p)) return false;
    if (phase_ == TrackingPhase::Tracking) {
      if (p.speed < floor_) fault("tracking_speed_outside_domain");
      return phase_ == TrackingPhase::Tracking;
    }
    // Both encoder and IMU acquisition must follow the matching ACK.
    if (!pending_ || !ack_ || !newer(p.enc_ms, ack_ms_) ||
        !newer(p.read_start_ms, ack_ms_)) return false;
    if (phase_ == TrackingPhase::Start) {
      if (p.servo_deg != last_.servo) {
        // The MCU ACK accepts a setpoint before the actuator task applies it.
        // Only one fresh, early report of the last confirmed command may wait.
        // Keep pending ACK, original deadline, and stable count; no new RUN.
        if(startup_servo_target_!=75 && !startup_servo_waited_ &&
           startup_previous_servo_!=last_.servo &&
           p.servo_deg==startup_previous_servo_ &&
           p.tx_ms-ack_ms_<=40U) {
          startup_servo_waited_=true;
          ++startup_servo_waits_;
          return false;
        }
        fault(startup_servo_target_==75?"startup_servo_not_neutral":"startup_servo_mismatch");
        return false;
      }
      pending_ = ack_ = false;
      const bool stable = last_.servo==startup_servo_target_ && request_ >= target_ - 1e-9 &&
                          p.speed >= target_ - .01 && p.speed <= target_ + .02 &&
                          std::abs(p.gyro_dps * pi / 180) <= .1;
      stable_ = stable ? stable_ + 1 : 0;
      if (stable_ >= 3) phase_ = TrackingPhase::Tracking;
    } else {
      const bool stationary = p.speed >= 0 && p.speed <= .01 &&
                              std::abs(p.gyro_dps * pi / 180) <= .1 &&
                              p.servo_deg == 75 && p.pwm == 0;
      stable_ = stationary ? stable_ + 1 : 0;
      // Valid post-ACK samples maintain liveness, but STOP has a 2 s cap.
      acked_ = now;
      if (stable_ >= 3) {
        pending_ = ack_ = false;
        phase_ = TrackingPhase::Stopped;
      }
    }
    return true;
  }
  StartupHandoff handoff() const {
    if (phase_ != TrackingPhase::Tracking)
      throw std::logic_error("Tracking handoff not ready");
    return last_;
  }
  // Normal stop only; fault remains latched and is handled by the transport's
  // emergency STOP path. STOP is a disarm, not a controlled braking ramp.
  bool stop_sent(std::uint32_t seq, double now) {
    tick(now);
    if (phase_ != TrackingPhase::Start && phase_ != TrackingPhase::Tracking)
      return false;
    phase_ = TrackingPhase::Stop;
    entered_ = sent_ = now;
    expected_ = seq;
    pending_ = true;
    ack_ = false;
    request_ = 0;
    stable_ = 0;
    return true;
  }
};
} // namespace deployment
