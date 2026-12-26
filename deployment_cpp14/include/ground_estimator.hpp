#pragma once
#include "telemetry.hpp"
#include <array>
#include <vector>

namespace deployment {
// Feed only accepted, time-ordered Odometry samples. Raw remains available for
// independent limits and STOP verification. Positions are anchored at the tag.
class GroundEstimator {
public:
  using Vector = std::array<double,4>; // vx, vy, continuous yaw, yaw rate
  using Matrix = std::array<Vector,4>;
  static constexpr double imu_x = -.10, imu_y = -.10; // forward, left (m)
  static std::array<double,2> to_center(double ax, double ay, double r, double alpha);
  GroundEstimator(const std::string &mode, const std::vector<double> &model, int sign);
  bool update(const Telemetry &t, const Pose &raw, bool prearm);
  bool ready() const { return !use_accel_ || bias_count_ == 25; }
  const Pose &pose() const { return pose_; }
  const Pose &kinematic() const { return cg_; }
  double ax() const { return ax_; }
  double ay() const { return ay_; }
  double bias_x() const { return bx_; }
  double bias_y() const { return by_; }
  unsigned accel_updates() const { return accel_updates_; }
  void configure_shadow112(bool adaptive) {
    m_[4]=.14; m_[5]=.11;
    adaptive112_=adaptive;
    joseph=true;
  }
  bool joseph=false;
  Vector innovation{}, nis{}, variance{};
  int updates=0;
  const Matrix &covariance() const {return cov_;}
private:
  bool adaptive112_=false;
  bool legacy_, dynamic_, use_accel_, initialized_=false;
  std::vector<double> m_;
  int sign_;
  Pose cg_, pose_, last_;
  Telemetry prev_{};
  Vector z_{};
  Matrix cov_{};
  double slip_x_=0, slip_y_=0;
  double ax_=0, ay_=0, bx_=0, by_=0, alpha_=0;
  unsigned bias_count_=0, accel_updates_=0;
  Vector derivative(const Vector &z, double delta) const;
  void predict(double dt, double delta);
  void observe(Vector h, double innovation, double sigma);
};
}
