#include "ground_estimator.hpp"
#include "hardware_control.hpp"
#include <cmath>
#include <stdexcept>

namespace deployment {
std::array<double,2> GroundEstimator::to_center(double ax, double ay, double r, double alpha) {
  return {{ax + alpha*imu_y + r*r*imu_x, ay - alpha*imu_x + r*r*imu_y}};
}

GroundEstimator::GroundEstimator(const std::string &mode, const std::vector<double> &model,
                                 int sign)
    : legacy_(mode=="legacy"), dynamic_(mode=="ekf" || mode=="ekf-imu"),
      use_accel_(mode=="ekf-imu"), m_(model), sign_(sign) {
  if (legacy_) return;
  if ((!dynamic_ && mode!="cg") || m_.size()!=9 || (sign!=1 && sign!=-1))
    throw std::invalid_argument("Invalid ground estimator configuration");
  for (int i : {0,1,2,3,4,5,8})
    if (!std::isfinite(m_[i]) || m_[i]<=0)
      throw std::invalid_argument("Invalid estimator vehicle parameters");
  for (int i=0;i<4;++i) cov_[i][i]=.0004;
}

// Same restoring tire signs and low-speed denominator as fixed_nmpc.cpp.
// Longitudinal specific acceleration replaces the unknown motor force.
GroundEstimator::Vector GroundEstimator::derivative(const Vector &z, double delta) const {
  const double vx=z[0], vy=z[1], r=z[3], safe=std::hypot(vx,m_[8]);
  const double front=m_[2]*(delta-(vy+m_[4]*r)/safe)*std::cos(delta);
  const double rear=-m_[3]*(vy-m_[5]*r)/safe;
  return {{ax_+vy*r,(front+rear)/m_[0]-vx*r,r,(m_[4]*front-m_[5]*rear)/m_[1]}};
}

void GroundEstimator::predict(double dt, double delta) {
  // Euler substeps with linearization of each nonlinear transition.
  const int n=static_cast<int>(std::ceil(dt/.01));
  const double h=dt/n;
  // Increase yaw-rate process noise smoothly with prior turn rate.
  const double turn=std::fmin(1.,std::abs(z_[3])/.30);
  const Vector q{{.08,.02,.002,adaptive112_ ? .10+.05*turn : .08}}; // process std per sqrt(s)
  for (int step=0;step<n;++step) {
    const auto d=derivative(z_,delta);
    Matrix f{}, fp{}, next{};
    for (int j=0;j<4;++j) {
      auto v=z_;
      v[j]+=1e-6;
      const auto diff=derivative(v,delta);
      for (int i=0;i<4;++i) f[i][j]=(i==j)+h*(diff[i]-d[i])/1e-6;
    }
    for (int i=0;i<4;++i) {
      z_[i]+=h*d[i];
      next[i][i]=h*q[i]*q[i];
      for (int j=0;j<4;++j)
        for (int k=0;k<4;++k) fp[i][j]+=f[i][k]*cov_[k][j];
    }
    for (int i=0;i<4;++i)
      for (int j=0;j<4;++j)
        for (int k=0;k<4;++k) next[i][j]+=fp[i][k]*f[j][k];
    cov_=next;
  }
}

void GroundEstimator::observe(Vector h, double innovation, double sigma) {
  Vector ph{};
  double variance=sigma*sigma;
  for (int i=0;i<4;++i) {
    for (int j=0;j<4;++j) ph[i]+=cov_[i][j]*h[j];
    variance+=ph[i]*h[i];
  }
  if (joseph) {
    if (updates<4) {
      this->innovation[updates]=innovation;
      this->variance[updates]=variance;
      nis[updates++]=innovation*innovation/variance;
    }
    Matrix a{}, ap{}, next{};
    for(int i=0;i<4;++i) {
      const double gain=ph[i]/variance;
      z_[i]+=gain*innovation;
      for(int j=0;j<4;++j) a[i][j]=(i==j)-gain*h[j];
    }
    for(int i=0;i<4;++i) for(int j=0;j<4;++j)
      for(int k=0;k<4;++k) ap[i][j]+=a[i][k]*cov_[k][j];
    for(int i=0;i<4;++i) for(int j=0;j<=i;++j) {
      double v=ph[i]*ph[j]*sigma*sigma/(variance*variance);
      for(int k=0;k<4;++k) v+=ap[i][k]*a[j][k];
      next[i][j]=next[j][i]=v;
    }
    cov_=next;
    return;
  }
  for (int i=0;i<4;++i) {
    z_[i]+=ph[i]*innovation/variance;
    for (int j=0;j<4;++j) cov_[i][j]-=ph[i]*ph[j]/variance;
  }
}

bool GroundEstimator::update(const Telemetry &t, const Pose &raw, bool prearm) {
  updates=0;
  if (legacy_) { pose_=cg_=raw; return true; }
  ax_=ay_=0; // no acceleration measurement on stationary/kinematic frames
  const double lr=m_[5];
  if (initialized_ && (t.enc_ms-prev_.enc_ms==0 || t.enc_ms-prev_.enc_ms>200 ||
      t.imu_ms-prev_.imu_ms==0 || t.imu_ms-prev_.imu_ms>200 ||
      t.imu_sequence==prev_.imu_sequence)) return false;
  if (use_accel_ && !ready()) {
    if (!prearm || t.pwm!=0 || t.speed!=0 || t.delta_ticks!=0 ||
        (initialized_ && t.total_ticks!=prev_.total_ticks) || std::abs(raw.r)>.03 ||
        !std::isfinite(t.ax) || !std::isfinite(t.ay) || std::hypot(t.ax,t.ay)>1.)
      return false;
    ++bias_count_;
    bx_+=(t.ax-bx_)/bias_count_;
    by_+=(t.ay-by_)/bias_count_;
  }
  if (!initialized_) {
    initialized_=true;
    pose_=cg_=last_=raw;
    pose_.vy=cg_.vy=lr*raw.r;
    z_={{raw.vx,pose_.vy,raw.yaw,raw.r}};
    prev_=t;
    return true;
  }
  // Encoder before rear differential. Only add the CHANGE of the lever arm.
  const double ds=raw.travel-last_.travel, dt=(t.enc_ms-prev_.enc_ms)*.001;
  cg_.x+=raw.x-last_.x+lr*(std::cos(raw.yaw)-std::cos(last_.yaw));
  cg_.y+=raw.y-last_.y+lr*(std::sin(raw.yaw)-std::sin(last_.yaw));
  cg_.yaw=raw.yaw; cg_.r=raw.r; cg_.vx=raw.vx; cg_.vy=lr*raw.r; cg_.travel=raw.travel;
  if (!dynamic_ || (ds==0 && t.speed==0 && std::abs(raw.r)<.03)) {
    pose_=cg_;
    // Preserve integrated slip across stops. Never re-anchor XY mid-run.
    if (dynamic_) {
      pose_.x+=slip_x_; pose_.y+=slip_y_;
      z_={{0,pose_.vy,pose_.yaw,pose_.r}};
    }
  } else {
    if (t.servo_deg<45 || t.servo_deg>105) return false;
    const double delta=wheel_angle(t.servo_deg,sign_);
    const double ti=.001*(t.imu_ms-prev_.imu_ms);
    alpha_+=ti/(ti+.10)*((raw.r-last_.r)/ti-alpha_);
    if (use_accel_) {
      const auto a=to_center(t.ax-bx_,t.ay-by_,raw.r,alpha_);
      if (!std::isfinite(a[0]) || !std::isfinite(a[1]) || std::hypot(a[0],a[1])>3.) return false;
      ax_=a[0]; ay_=a[1]; ++accel_updates_;
    }
    const double old_slip=z_[1]-lr*z_[3], old_yaw=z_[2];
    predict(dt,delta);
    observe({{1,0,0,0}},ds/dt-z_[0],.006);
    observe({{0,0,1,0}},std::remainder(raw.yaw-z_[2],2*pi),.007);
    observe({{0,0,0,1}},raw.r-z_[3],.012);
    if (use_accel_) {
      // ay_G = (Fyf*cos(delta)+Fyr)/m. Linearize the specific force.
      auto force=[&](const Vector &v){return derivative(v,delta)[1]+v[0]*v[3];};
      Vector h{};
      const double f=force(z_);
      for (int i=0;i<4;++i) {
        auto v=z_; v[i]+=1e-6; h[i]=(force(v)-f)/1e-6;
      }
      observe(h,ay_-f,.20);
    }
    // Soft no-slip observation, not a direct measurement of vy.
    observe({{0,1,0,-lr}},lr*z_[3]-z_[1],.003);
    for (int i=0;i<4;++i)
      if (!std::isfinite(z_[i]) || !(cov_[i][i]>0)) return false;
    const double mid=.5*(old_yaw+z_[2]);
    const double lateral=.5*dt*(old_slip+z_[1]-lr*z_[3]);
    pose_.x+=ds*std::cos(mid)-lateral*std::sin(mid)+lr*(std::cos(z_[2])-std::cos(old_yaw));
    pose_.y+=ds*std::sin(mid)+lateral*std::cos(mid)+lr*(std::sin(z_[2])-std::sin(old_yaw));
    pose_.yaw=z_[2]; pose_.r=z_[3]; pose_.vy=z_[1];
    pose_.vx=raw.vx; // TrackingFlow independently validates and selects V80.
    pose_.travel=raw.travel;
    slip_x_=pose_.x-cg_.x; slip_y_=pose_.y-cg_.y;
  }
  last_=raw; prev_=t;
  return std::isfinite(pose_.x) && std::isfinite(pose_.y) && std::isfinite(pose_.vy);
}
}
