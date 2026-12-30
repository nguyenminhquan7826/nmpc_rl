#pragma once
#include "hardware_control.hpp"
#include "reference_path.hpp"
#include <algorithm>
#include <limits>
#include <cmath>
namespace deployment {
constexpr double bench_request_max=.10, bench_measured_max=.12;
// Ground-only transient allowance: one extra 10 ms encoder count.
// The runner must additionally validate fresh 40/80 ms cumulative counts.
constexpr double ground_raw_transient_max=.13;
// Separate opt-in experiment; the 0.10 m/s profile remains unchanged.
constexpr double speed020_request_max=.20, speed020_measured_max=.24;
constexpr double speed020_raw_max=.25, speed020_firmware_ceiling=.26;
constexpr double speed020_yaw_sustained=.45, speed020_yaw_hard=.60;
inline bool ground_speed_windows_ok(double v40,double v80,bool isolated,bool speed020=false) {
  const double limit=speed020?speed020_measured_max:bench_measured_max;
  return isolated&&std::isfinite(v40)&&std::isfinite(v80)&&
         v40>=0&&v40<limit&&v80>=0&&v80<limit;
}
constexpr int bench_servo_min=70, bench_servo_max=80;
// Integer commands 51/99 exceed 20 bicycle degrees with the calibrated cubic.
constexpr int ground_wide_servo_min=52, ground_wide_servo_max=98;
constexpr double ground_wide_steering_limit=20*pi/180;
constexpr int ground_servo25_min=50, ground_servo25_max=100;
constexpr double ground_servo25_steering_limit=21*pi/180;
constexpr int ground_servo30_min=45, ground_servo30_max=105;
constexpr double ground_servo30_steering_limit=22.835397*pi/180;
inline int ground_servo_min(bool wide,bool servo25=false,bool servo30=false) {
  return wide?(servo30?ground_servo30_min:servo25?ground_servo25_min:ground_wide_servo_min):bench_servo_min;
}
inline int ground_servo_max(bool wide,bool servo25=false,bool servo30=false) {
  return wide?(servo30?ground_servo30_max:servo25?ground_servo25_max:ground_wide_servo_max):bench_servo_max;
}
constexpr double bench_yaw_rate_max=.10, ground_moving_yaw_rate_max=.20;
constexpr double ground_sustained_yaw_rate_max=.10;
// Experimental R1/R1.5 TRACKING profile only; never changes hard ceiling.
constexpr double ground_r15_tracking_yaw_rate_max=.15;
// Opt-in low-speed R1 full-calibration experiment, TRACKING only.
constexpr double ground_full_tracking_yaw_rate_max=.30;
constexpr double ground_full_tracking_hard_yaw_rate_max=.40;
// First ground test: encoder/IMU odometry envelope, not an independent
// position or collision detector. Physical cutoff and clear space required.
inline bool first_ground_pose_ok(const Pose &p,double x0,double y0,double yaw0,double along_max=.25) {
  const double dx=p.x-x0, dy=p.y-y0;
  const double along=std::cos(yaw0)*dx+std::sin(yaw0)*dy;
  const double lateral=-std::sin(yaw0)*dx+std::cos(yaw0)*dy;
  const double yaw=std::atan2(std::sin(p.yaw-yaw0),std::cos(p.yaw-yaw0));
  return std::isfinite(along)&&std::isfinite(lateral)&&std::isfinite(yaw)&&
         along>=-.01&&along<=along_max&&std::abs(lateral)<=.05&&std::abs(yaw)<=.15;
}
// Bounded left circular corridor; only used for explicit R2/R1.5/R1 routes.
inline bool ground_arc_pose_ok(const Pose &p,double x0,double y0,double yaw0,
                               double radius,double progress_max) {
  if(!std::isfinite(radius)||radius<=0||!std::isfinite(progress_max)||progress_max<=0||
     !std::isfinite(p.travel)||p.travel<-.01||p.travel>progress_max)return false;
  const double dx=p.x-x0,dy=p.y-y0;
  const double along=std::cos(yaw0)*dx+std::sin(yaw0)*dy;
  const double lateral=-std::sin(yaw0)*dx+std::cos(yaw0)*dy;
  const double turn=std::atan2(along,radius-lateral);
  const double progress=radius*turn;
  const double cte=std::hypot(along,radius-lateral)-radius;
  const double e=p.yaw-yaw0-turn;
  const double yaw_error=std::atan2(std::sin(e),std::cos(e));
  return std::isfinite(progress)&&std::isfinite(cte)&&std::isfinite(yaw_error)&&
         progress>=-.01&&progress<=progress_max&&std::abs(cte)<=.05&&
         std::abs(yaw_error)<=.15;
}
struct CorridorEvidence {
  const char *reason="invalid_pose_or_progress";
  double s=NAN, distance=NAN, travel_error=NAN, yaw_error=NAN;
};
enum class CorridorTrial { Standard, RouteA10cm };
inline double corridor_limit(CorridorTrial trial) {
  return trial==CorridorTrial::RouteA10cm ? .10 : .05;
}
// Independent local corridor: never search a distant segment or jump at a crossing.
inline bool ground_reference_pose_ok(const ReferencePath &path,const Pose &p,
                                     double &progress,double &cte,
                                     CorridorEvidence *out=nullptr,
                                     CorridorTrial trial=CorridorTrial::Standard) {
  const double limit=corridor_limit(trial);
  if(out) *out=CorridorEvidence{};
  if(!std::isfinite(p.x)||!std::isfinite(p.y)||!std::isfinite(p.yaw)||
     !std::isfinite(p.travel)||p.travel<-.01||p.travel>path.end()-path.start()+.10||
     !std::isfinite(progress)||progress<path.start()||progress>path.end())return false;
  const auto &rows=path.rows();
  const double lo=std::max(path.start(),progress-.025);
  const double hi=std::min(path.end(),progress+.025);
  auto it=std::lower_bound(rows.begin(),rows.end(),lo,
      [](const RouteRow &r,double s){return r.s<s;});
  if(it!=rows.begin())--it;
  double best=std::numeric_limits<double>::infinity(),s_best=progress;
  for(;it+1!=rows.end()&&it->s<=hi;++it) {
    const auto &a=*it,&b=*(it+1);
    const double ds=b.s-a.s,dx=b.state[4]-a.state[4],dy=b.state[5]-a.state[5];
    const double den=dx*dx+dy*dy;
    if(ds<=0||den<=0||b.s<lo)continue;
    const double l=std::max(0.,(lo-a.s)/ds),h=std::min(1.,(hi-a.s)/ds);
    if(l>h)continue;
    const double t=std::max(l,std::min(h,((p.x-a.state[4])*dx+(p.y-a.state[5])*dy)/den));
    const double d=std::hypot(p.x-a.state[4]-t*dx,p.y-a.state[5]-t*dy);
    if(d<best){best=d;s_best=a.s+t*ds;}
  }
  const double gap=s_best-path.start()-p.travel;
  if(out){out->s=s_best;out->distance=best;out->travel_error=gap;}
  if(!std::isfinite(best)||best>limit||std::abs(gap)>.30) {
    if(out) out->reason=!std::isfinite(best)?"projection":best>limit?"distance":"travel";
    return false;
  }
  const auto x=path.interpolate(s_best);
  const double e=p.yaw-x[2];
  const double yaw_error=std::atan2(std::sin(e),std::cos(e));
  if(out) out->yaw_error=yaw_error;
  if(!std::isfinite(yaw_error)||std::abs(yaw_error)>.15) {
    if(out) out->reason="yaw";
    return false;
  }
  if(out) out->reason="ok";
  progress=s_best;cte=best;return true;
}
inline bool bench_servo_ok(int servo,bool allow_steering=false,bool wide=false,bool servo25=false,bool servo30=false) {
  if((servo25&&!wide)||(servo30&&(!servo25||!wide)))return false;
  return allow_steering ? servo>=ground_servo_min(wide,servo25,servo30)&&
      servo<=ground_servo_max(wide,servo25,servo30) : servo==75;
}
inline bool bench_command_ok(double speed,int servo,bool allow_steering=false,bool wide=false,bool servo25=false,bool servo30=false,bool full_speed010=false,bool speed020=false) {
  if((full_speed010&&!servo30)||(speed020&&(!full_speed010||!servo30||!allow_steering)))return false;
  return std::isfinite(speed)&&speed>=0&&speed<=(speed020?.1999:servo30?(full_speed010?.0999:.0699):bench_request_max)&&bench_servo_ok(servo,allow_steering,wide,servo25,servo30);
}
inline bool bench_wire_ok(const std::string &line,std::uint32_t seq,bool allow_steering=false,bool wide=false,bool servo25=false,bool servo30=false,bool full_speed010=false,bool speed020=false) {
  if(line==command_frame(seq,"STOP",0,75)||line==command_frame(seq,"ARM",0,75))return true;
  const std::string prefix="CTL,1,"+std::to_string(seq)+",RUN,";
  if(line.compare(0,prefix.size(),prefix)!=0)return false;
  try {
    const auto payload=line.substr(prefix.size());
    std::size_t used=0;
    const double speed=std::stod(payload,&used);
    if(used>=payload.size()||payload[used]!=',')return false;
    const int servo=std::stoi(payload.substr(used+1));
    return bench_command_ok(speed,servo,allow_steering,wide,servo25,servo30,full_speed010,speed020)&&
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
// Provisional hard ceiling during ground START/TRACKING and disarmed
// settling. ARM, startup handoff and confirmed stationarity retain .10.
struct GroundYawPersistence {
  unsigned streak=0;
  int direction=0;
  std::uint32_t last_ms=0,last_seq=0;
  bool have=false;
  bool update(const Telemetry &t,bool r15_tracking_profile=false,bool full_tracking_profile=false,bool speed020=false) {
    const double r=t.gyro_dps*pi/180;
    const double limit=full_tracking_profile?(speed020?speed020_yaw_sustained:ground_full_tracking_yaw_rate_max):r15_tracking_profile?ground_r15_tracking_yaw_rate_max:ground_sustained_yaw_rate_max;
    const int sign=r>limit?1:r<-limit?-1:0;
    if(have) {
      const auto dt=t.imu_ms-last_ms, ds=t.sequence-last_seq;
      if(!dt||dt>=0x80000000U||!ds||ds>=0x80000000U)return false;
      if(dt>60||ds!=1) {streak=0;direction=0;}
    }
    have=true;last_ms=t.imu_ms;last_seq=t.sequence;
    streak=sign?(sign==direction?streak+1:1):0;
    direction=sign;
    return streak>=3;
  }
};
inline const char *bench_sample_violation(const Telemetry &t,bool post_stop=false,
                                         bool allow_steering=false,bool ground_moving=false,
                                         bool ground_speed_candidate=false,bool wide=false,bool servo25=false,
                                         bool servo30=false,bool full_tracking_profile=false,bool speed020=false) {
  const double v=bench_count_speed(t);
  const double lower=post_stop?-.01:0;
  if(t.enc_interval_ms==0||t.enc_interval_ms>100)return "encoder_interval";
  const double raw_limit=ground_speed_candidate&&ground_moving&&!post_stop&&
      t.enc_interval_ms==10?(speed020?speed020_raw_max:ground_raw_transient_max):(speed020?speed020_measured_max:bench_measured_max);
  if(!std::isfinite(t.speed)||t.speed<lower||t.speed>=raw_limit)return "raw_speed";
  if(!std::isfinite(v)||v<lower||v>=raw_limit)return "count_speed";
  if(std::abs(t.speed-v)>.005)return "speed_count_mismatch";
  if(!bench_servo_ok(t.servo_deg,allow_steering,wide,servo25,servo30))return "servo_range";
  if(t.pwm<0||(post_stop&&(t.speed<0||v<0)&&t.pwm!=0))return "pwm_or_recoil";
  const double yaw_limit=ground_moving?(full_tracking_profile&&servo30?(speed020?speed020_yaw_hard:ground_full_tracking_hard_yaw_rate_max):ground_moving_yaw_rate_max):bench_yaw_rate_max;
  if(!std::isfinite(t.gyro_dps)||std::abs(t.gyro_dps*pi/180)>yaw_limit)return "yaw_rate";
  return nullptr;
}
inline bool bench_sample_ok(const Telemetry &t,bool post_stop=false,
                            bool allow_steering=false,bool ground_moving=false,
                            bool ground_speed_candidate=false,bool wide=false,bool servo25=false,
                                         bool servo30=false,bool full_tracking_profile=false,bool speed020=false) {
  return !bench_sample_violation(t,post_stop,allow_steering,ground_moving,ground_speed_candidate,wide,servo25,servo30,full_tracking_profile,speed020);
}
inline double bench_window_speed(const Telemetry &t,const Telemetry &prev) {
  const auto dt=t.enc_ms-prev.enc_ms;
  if(!dt||dt>100)return NAN;
  return bench_tick_delta(t.total_ticks,prev.total_ticks)*Config{}.metres_per_count/(dt*.001);
}
}

