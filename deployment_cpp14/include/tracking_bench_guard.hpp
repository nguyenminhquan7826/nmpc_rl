#pragma once
#include "hardware_control.hpp"
#include <cmath>
namespace deployment {
constexpr double bench_request_max=.10, bench_measured_max=.12;
constexpr int bench_servo_min=70, bench_servo_max=80;
constexpr double bench_yaw_rate_max=.10, ground_moving_yaw_rate_max=.15;
// First ground test: encoder/IMU odometry envelope, not an independent
// position or collision detector. Physical cutoff and clear space required.
inline bool first_ground_pose_ok(const Pose &p,double x0,double y0,double yaw0) {
  const double dx=p.x-x0, dy=p.y-y0;
  const double along=std::cos(yaw0)*dx+std::sin(yaw0)*dy;
  const double lateral=-std::sin(yaw0)*dx+std::cos(yaw0)*dy;
  const double yaw=std::atan2(std::sin(p.yaw-yaw0),std::cos(p.yaw-yaw0));
  return std::isfinite(along)&&std::isfinite(lateral)&&std::isfinite(yaw)&&
         along>=-.01&&along<=.25&&std::abs(lateral)<=.05&&std::abs(yaw)<=.15;
}
inline bool bench_servo_ok(int servo,bool allow_steering=false) {
  return allow_steering ? servo>=bench_servo_min&&servo<=bench_servo_max : servo==75;
}
inline bool bench_command_ok(double speed,int servo,bool allow_steering=false) {
  return std::isfinite(speed)&&speed>=0&&speed<=bench_request_max&&bench_servo_ok(servo,allow_steering);
}
inline bool bench_wire_ok(const std::string &line,std::uint32_t seq,bool allow_steering=false) {
  if(line==command_frame(seq,"STOP",0,75)||line==command_frame(seq,"ARM",0,75))return true;
  const std::string prefix="CTL,1,"+std::to_string(seq)+",RUN,";
  if(line.compare(0,prefix.size(),prefix)!=0)return false;
  try {
    const auto payload=line.substr(prefix.size());
    std::size_t used=0;
    const double speed=std::stod(payload,&used);
    if(used>=payload.size()||payload[used]!=',')return false;
    const int servo=std::stoi(payload.substr(used+1));
    return bench_command_ok(speed,servo,allow_steering)&&
           line==command_frame(seq,"RUN",speed,servo);
  } catch (...) {return false;}
}
inline std::int64_t bench_tick_delta(std::int32_t a,std::int32_t b) {
  const auto d=static_cast<std::uint32_t>(a)-static_cast<std::uint32_t>(b);
  return d<=0x7fffffffU?static_cast<std::int64_t>(d):static_cast<std::int64_t>(d)-4294967296LL;
}
inline double bench_count_speed(const Telemetry &t) {
  return t.enc_interval_ms?t.delta_ticks*Config{}.metres_per_count/(t.enc_interval_ms*.001):NAN;
}
// Allow a modest transient yaw margin only during START/TRACKING on the
// ground. Standstill, STOP, raised bench and startup handoff stay at .10.
// This is a provisional experimental ceiling, not a validated plant limit.
inline const char *bench_sample_violation(const Telemetry &t,bool post_stop=false,
                                         bool allow_steering=false,bool ground_moving=false) {
  const double v=bench_count_speed(t);
  const double lower=post_stop?-.01:0;
  if(t.enc_interval_ms==0||t.enc_interval_ms>100)return "encoder_interval";
  if(!std::isfinite(t.speed)||t.speed<lower||t.speed>=bench_measured_max)return "raw_speed";
  if(!std::isfinite(v)||v<lower||v>=bench_measured_max)return "count_speed";
  if(std::abs(t.speed-v)>.005)return "speed_count_mismatch";
  if(!bench_servo_ok(t.servo_deg,allow_steering))return "servo_range";
  if(t.pwm<0||(post_stop&&(t.speed<0||v<0)&&t.pwm!=0))return "pwm_or_recoil";
  const double yaw_limit=ground_moving&&!post_stop?ground_moving_yaw_rate_max:bench_yaw_rate_max;
  if(!std::isfinite(t.gyro_dps)||std::abs(t.gyro_dps*pi/180)>yaw_limit)return "yaw_rate";
  return nullptr;
}
inline bool bench_sample_ok(const Telemetry &t,bool post_stop=false,
                            bool allow_steering=false,bool ground_moving=false) {
  return !bench_sample_violation(t,post_stop,allow_steering,ground_moving);
}
inline double bench_window_speed(const Telemetry &t,const Telemetry &prev) {
  const auto dt=t.enc_ms-prev.enc_ms;
  if(!dt||dt>100)return NAN;
  return bench_tick_delta(t.total_ticks,prev.total_ticks)*Config{}.metres_per_count/(dt*.001);
}
}
