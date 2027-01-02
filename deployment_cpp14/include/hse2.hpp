#pragma once
#include "telemetry.hpp"
#include <array>
#include <cmath>
#include <algorithm>

namespace deployment {
// Planar rear axle EKF, outputs translated to the CG. No Tag feedback.
struct HseCalibration {
  static constexpr double nominal=8.356351650350589e-5;
  static constexpr double encoder=.973;
  static constexpr double heading=1.014;
  static constexpr double lever=.11;
};
// V1155C is a deterministic output calibration, not a second EKF.
// Keep the original EKF speed, bias, yaw and covariance unchanged.
// Correct position and signed travel consistently for route supervision.
struct HseGeometry {
  static constexpr double scale=.97357684;
  static constexpr double turn=-.02229945;
  static constexpr double tag=.100;
};
inline Pose hse_geometry_pose(Pose p,const Pose& initial,bool tag_origin) {
  const double c=std::cos(p.yaw),s=std::sin(p.yaw);
  const double c0=std::cos(initial.yaw),s0=std::sin(initial.yaw);
  const double shift=tag_origin?HseCalibration::lever-HseGeometry::tag:0.;
  p.x+=(HseGeometry::scale-1)*(p.x-initial.x-HseCalibration::lever*(c-c0))
       +HseGeometry::turn*(s-s0)+shift*c0;
  p.y+=(HseGeometry::scale-1)*(p.y-initial.y-HseCalibration::lever*(s-s0))
       +HseGeometry::turn*(c0-c)+shift*s0;
  p.travel=initial.travel+HseGeometry::scale*(p.travel-initial.travel)
           +HseGeometry::turn*(p.yaw-initial.yaw);
  return p;
}
// Modulo-32-bit signed difference, without implementation-defined casts or
// a negative prediction interval. All permitted intervals are <= 200 ms.
inline int64_t hse_signed_ms(uint32_t a,uint32_t b) {
  const uint32_t d=a-b;
  return d<=0x7fffffffU?int64_t(d):int64_t(d)-4294967296LL;
}
struct HseSampleTiming {
  int64_t imu_offset=0; // imu timestamp minus encoder timestamp
  uint32_t epoch=0, first_ms=0, second_ms=0;
  bool imu_first=true;
};
// Retain the historical 50 ms IMU age limit. Accept only the observed
// 1 ms forward skew; the upstream TEL2 age/read/sequence gates are unchanged.
// The filter epoch is the later of the two measurements, not packet TX time.
inline const char* hse_sample_timing(const Telemetry& t,const Telemetry& last,
                                    bool initialized,HseSampleTiming& out) {
  out=HseSampleTiming{};
  out.imu_offset=hse_signed_ms(t.imu_ms,t.enc_ms);
  if(out.imu_offset < -50 || out.imu_offset > 1)return "sensor_skew";
  out.imu_first=out.imu_offset<=0;
  out.epoch=out.imu_first?t.enc_ms:t.imu_ms;
  if(!initialized)return nullptr;
  if(t.sequence-last.sequence!=1)return "packet_sequence";
  const auto de=hse_signed_ms(t.enc_ms,last.enc_ms);
  const auto di=hse_signed_ms(t.imu_ms,last.imu_ms);
  if(de<=0||de>200)return "encoder_interval";
  if(di<=0||di>200)return "imu_interval";
  const uint32_t last_epoch=hse_signed_ms(last.imu_ms,last.enc_ms)>0?last.imu_ms:last.enc_ms;
  const uint32_t first=out.imu_first?t.imu_ms:t.enc_ms;
  const auto d1=hse_signed_ms(first,last_epoch);
  const auto d2=hse_signed_ms(out.epoch,first);
  if(d1<0||d2<0||d1+d2<=0||d1+d2>200)return "measurement_order_or_gap";
  out.first_ms=uint32_t(d1);out.second_ms=uint32_t(d2);
  return nullptr;
}
class Hse2 {
  using V=std::array<double,6>;
  using M=std::array<V,6>;
  V x{}; // Xr,Yr,yaw,v,r,bias
  M P{};
  Telemetry last{};
  double origin=0;
  Pose initial_pose{};
  const bool geometry, tag_origin;
  bool active=false;
  unsigned quiet=0;
  std::array<int32_t,4> ticks{};
  std::array<uint32_t,4> times{};
  static M identity() {
    M a{}; for(int i=0;i<6;i++) a[i][i]=1;
    return a;
  }
  void transform(const M& a) {
    M b{},c{};
    for(int i=0;i<6;i++)for(int j=0;j<6;j++)for(int k=0;k<6;k++)
      b[i][j]+=a[i][k]*P[k][j];
    for(int i=0;i<6;i++)for(int j=0;j<=i;j++){
      for(int k=0;k<6;k++) c[i][j]+=b[i][k]*a[j][k];
      c[j][i]=c[i][j];
    }
    P=c;
  }
  void predict(double dt) {
    const double h=x[2]+.5*dt*x[4], dx=dt*std::cos(h),dy=dt*std::sin(h);
    M f=identity();
    f[0][2]=-dy*x[3]; f[1][2]=dx*x[3];
    f[0][3]=dx; f[1][3]=dy; f[2][4]=dt;
    for(int i=0;i<2;i++) f[i][4]=.5*dt*f[i][2];
    x[0]+=dx*x[3]; x[1]+=dy*x[3]; x[2]+=dt*x[4];
    transform(f);
    M g=identity(); g[0][3]=dx/2;g[1][3]=dy/2;g[2][4]=dt/2;
    const V sd{{0,0,0,.12,.16,.00005}};
    for(int i=0;i<6;i++)for(int j=0;j<6;j++)for(int k=3;k<6;k++)
      P[i][j]+=dt*g[i][k]*sd[k]*sd[k]*g[j][k];
  }
  void observe(int channel,int index,double value,double sd,bool gyro=false) {
    V h{},ph{};h[index]=1;if(gyro)h[5]=1;
    double nu=value,S=sd*sd;
    for(int i=0;i<6;i++){
      nu-=h[i]*x[i];
      for(int j=0;j<6;j++)ph[i]+=P[i][j]*h[j];
      S+=h[i]*ph[i];
    }
    if(index==2)nu=std::remainder(nu,2*pi);
    innovation[channel]=nu;variance[channel]=S;
    nis[channel]=nu*nu/S;
    if(nis[channel]>(index==3?100.:25.)){rejected|=1u<<channel;return;}
    M a=identity();
    for(int i=0;i<6;i++){
      x[i]+=ph[i]*nu/S;
      for(int j=0;j<6;j++) a[i][j]-=ph[i]*h[j]/S;
    }
    transform(a);
    for(int i=0;i<6;i++)for(int j=0;j<6;j++) P[i][j]+=ph[i]*ph[j]*sd*sd/(S*S);
  }
public:
  explicit Hse2(bool geometry_enabled=false,bool manual_tag_origin=false)
      : geometry(geometry_enabled),tag_origin(manual_tag_origin) {}
  unsigned rows=0, rejected=0, zero_rows=0, imu_newer_rows=0;
  const char* fault_reason="none";
  bool rest=false;
  double speed=0,bias=0,filtered_v=0;
  std::array<double,5> nis{}, innovation{}, variance{};
  const M& covariance() const {return P;}
  Pose pose{};
  bool update(const Telemetry& t,const Pose& raw){
    fault_reason="none";
    HseSampleTiming timing;
    if(const char* error=hse_sample_timing(t,last,rows!=0,timing)){
      fault_reason=error;return false;
    }
    if((!rows && (!std::isfinite(raw.x)||!std::isfinite(raw.y)))||
       !std::isfinite(raw.r)||!std::isfinite(raw.yaw)||!std::isfinite(t.speed)){
      fault_reason="nonfinite_input";return false;
    }
    nis.fill(-1);innovation.fill(0);variance.fill(-1);rejected=0;
    if(!rows){
      origin=raw.yaw;
      x={{raw.x-HseCalibration::lever*std::cos(origin),raw.y-HseCalibration::lever*std::sin(origin),origin,0,0,0}};
      initial_pose=raw;initial_pose.travel*=HseCalibration::encoder;
      V sd{{.005,.005,.008,.01,.01,.003}};
      for(int i=0;i<6;i++)P[i][i]=sd[i]*sd[i];
      active=t.pwm!=0||std::abs(t.speed)>=1e-6;
    } else {
      // PWM can be zero when coasting or in a PTY. Never relearn the
      // pre-start bias once motion has been observed.
      active=active||t.pwm!=0||t.total_ticks!=last.total_ticks||std::abs(t.speed)>=1e-6;
      quiet=(!active&&t.total_ticks==last.total_ticks&&std::abs(t.speed)<1e-6&&std::abs(raw.r)<.03)?quiet+1:0;
      rest=quiet>=10;
      // Apply observations at their own timestamp and propagate only forward.
      // Preserve the previous gyro-before-encoder order for coincident samples.
      auto imu_update=[&](){
        if(rest){
          observe(3,4,0,.001);observe(4,5,raw.r,.002);++zero_rows;
        }else observe(0,4,raw.r,.012,true);
        if(rows%5==0)observe(1,2,origin+HseCalibration::heading*(raw.yaw-origin),.020);
      };
      auto encoder_update=[&](){
        const unsigned i=(rows-std::min(rows,3u))%4;
        const uint32_t diff=uint32_t(t.total_ticks)-uint32_t(ticks[i]);
        const int64_t dn=diff<=0x7fffffffU?int64_t(diff):int64_t(diff)-4294967296LL;
        speed=dn*HseCalibration::nominal*HseCalibration::encoder/(.001*(t.enc_ms-times[i]));
        observe(2,3,speed,rest?.001:.006);
      };
      predict(.001*timing.first_ms);
      if(timing.imu_first)imu_update();else encoder_update();
      predict(.001*timing.second_ms);
      if(timing.imu_first)encoder_update();else imu_update();
    }
    ticks[rows%4]=t.total_ticks;times[rows%4]=t.enc_ms;
    last=t;++rows;
    for(int i=0;i<6;i++)if(!std::isfinite(x[i])||!std::isfinite(P[i][i])||P[i][i]<=0){
      fault_reason="nonfinite_state_or_covariance";return false;
    }
    pose=raw;pose.travel*=HseCalibration::encoder;pose.x=x[0]+HseCalibration::lever*std::cos(x[2]);pose.y=x[1]+HseCalibration::lever*std::sin(x[2]);
    pose.yaw=x[2];pose.r=x[4];pose.vy=HseCalibration::lever*x[4];bias=x[5];filtered_v=x[3];
    if(geometry)pose=hse_geometry_pose(pose,initial_pose,tag_origin);
    if(timing.imu_offset>0)++imu_newer_rows;
    return true;
  }
};
}
