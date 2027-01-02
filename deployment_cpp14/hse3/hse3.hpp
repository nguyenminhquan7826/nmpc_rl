#pragma once
#include "hse2.hpp"
#include "hardware_control.hpp"
namespace deployment {
// V11.5.6. No camera input. The two nuisance parameters are frozen
// Schmidt states. No independent reference exists on the car for their means.
// State 3 is nominal shaft speed. output_covariance() maps to physical CG.
struct Hse3Params {
  double scale=.94464, turn=-.02651, bend=-.00282, heading=1.014;
};
class Hse3 {
  Hse3Params cal;
  using V=std::array<double,8>;
  using M=std::array<V,8>;
  V x{}; // rear X,Y,psi, shaft speed, yaw rate, gyro bias, scale, turn
  M P{};
  Telemetry last{};
  double origin=0;

  const bool geometry, tag_origin, diagnostic_lut;
  bool active=false;
  unsigned quiet=0;
  std::array<int32_t,4> ticks{};
  std::array<uint32_t,4> times{};
  static M identity() {
    M a{}; for(int i=0;i<8;i++) a[i][i]=1;
    return a;
  }
  M mapped(const M& a) const {
    M b{},c{};
    for(int i=0;i<8;i++)for(int j=0;j<8;j++)for(int k=0;k<8;k++)
      b[i][j]+=a[i][k]*P[k][j];
    for(int i=0;i<8;i++)for(int j=0;j<=i;j++){
      for(int k=0;k<8;k++) c[i][j]+=b[i][k]*a[j][k];
      c[j][i]=c[i][j];
    }
    return c;
  }
  // Smooth |yaw rate| near rest. This model is for forward runs only.
  double bend_rate() const {return std::hypot(x[4],.01)-.01;}
  double velocity() const {return x[6]*x[3]+x[7]*x[4]+cal.bend*bend_rate();}
  V gradient() const {
    return V{{0,0,0,x[6],x[7]+cal.bend*x[4]/std::hypot(x[4],.01),0,x[3],x[4]}};
  }
  void predict(double dt) {
    const double v=velocity(),h=x[2]+.5*dt*x[4],dx=dt*std::cos(h),dy=dt*std::sin(h);
    const V dv=gradient();
    M f=identity();
    f[0][2]=-dy*v; f[1][2]=dx*v; f[2][4]=dt;
    for(int j=3;j<8;++j){f[0][j]=dx*dv[j];f[1][j]=dy*dv[j];}
    for(int i=0;i<2;++i) f[i][4]+=.5*dt*f[i][2];
    x[0]+=dx*v; x[1]+=dy*v; x[2]+=dt*x[4];
    P=mapped(f);
    M g=identity();
    for(int i=0;i<3;++i)for(int j=3;j<=4;++j)g[i][j]=.5*f[i][j];
    const double curve=std::min(1.,std::abs(x[4])/.3);
    const V sd{{0,0,0,.12+.02*curve,.16+.02*curve,.00005,0,0}};
    for(int i=0;i<8;i++)for(int j=0;j<8;j++)for(int k=3;k<6;k++)
      P[i][j]+=dt*g[i][k]*sd[k]*sd[k]*g[j][k];
  }
  void observe(int channel,int index,double value,double sd,bool gyro=false) {
    V h{},ph{};h[index]=1;if(gyro)h[5]=1;
    double nu=value,S=sd*sd;
    for(int i=0;i<8;i++){
      nu-=h[i]*x[i];
      for(int j=0;j<8;j++)ph[i]+=P[i][j]*h[j];
      S+=h[i]*ph[i];
    }
    if(index==2)nu=std::remainder(nu,2*pi);
    innovation[channel]=nu;variance[channel]=S;
    nis[channel]=nu*nu/S;
    if(nis[channel]>(index==3?100.:25.)){rejected|=1u<<channel;return;}
    ph[6]=ph[7]=0; // zero gain on calibration, retain cross covariance
    M a=identity();
    for(int i=0;i<8;i++){
      x[i]+=ph[i]*nu/S;
      for(int j=0;j<8;j++) a[i][j]-=ph[i]*h[j]/S;
    }
    P=mapped(a);
    for(int i=0;i<8;i++)for(int j=0;j<8;j++) P[i][j]+=ph[i]*ph[j]*sd*sd/(S*S);
  }
public:
  explicit Hse3(bool enabled=true,bool manual_tag_origin=false,Hse3Params cfg={},bool diagnostic_lut1155=true)
      : cal(cfg),geometry(enabled),tag_origin(manual_tag_origin),diagnostic_lut(diagnostic_lut1155) {}
  double travel=0, servo_residual=0;
  bool servo_valid=false;
  M output_covariance() const {
    M j=identity();
    j[0][2]=-HseCalibration::lever*std::sin(x[2]);
    j[1][2]= HseCalibration::lever*std::cos(x[2]);
    j[3]=gradient();
    return mapped(j);
  }
  unsigned rows=0, rejected=0, zero_rows=0, imu_newer_rows=0;
  const char* fault_reason="none";
  bool rest=false;
  double speed=0,bias=0,filtered_v=0;
  std::array<double,5> nis{}, innovation{}, variance{};
  const M& covariance() const {return P;}
  Pose pose{};
  bool update(const Telemetry& t,const Pose& raw){
    if(!geometry || !(cal.scale>.8 && cal.scale<1.1 && std::abs(cal.turn)<.06 && std::abs(cal.bend)<.04 && cal.heading>=.98 && cal.heading<1.05)){fault_reason="configuration";return false;}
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
      if(tag_origin){
        x[0]+=.010*std::cos(origin);x[1]+=.010*std::sin(origin);
      }
      x[6]=cal.scale;x[7]=cal.turn;
      V sd{{.005,.005,.008,.01,.01,.003,.005,.005}};
      for(int i=0;i<8;i++)P[i][i]=sd[i]*sd[i];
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
        if(rows%5==0)observe(1,2,origin+cal.heading*(raw.yaw-origin),.020);
      };
      auto encoder_update=[&](){
        const unsigned i=(rows-std::min(rows,3u))%4;
        const uint32_t diff=uint32_t(t.total_ticks)-uint32_t(ticks[i]);
        const int64_t dn=diff<=0x7fffffffU?int64_t(diff):int64_t(diff)-4294967296LL;
        speed=dn*HseCalibration::nominal/(.001*(t.enc_ms-times[i]));
        observe(2,3,speed,rest?.001:.006+.002*std::min(1.,std::abs(x[4])/.3));
      };
      predict(.001*timing.first_ms);
      if(timing.imu_first)imu_update();else encoder_update();
      predict(.001*timing.second_ms);
      if(timing.imu_first)encoder_update();else imu_update();
      speed=x[6]*speed+x[7]*x[4]+cal.bend*bend_rate();
      travel+=.0005*(timing.first_ms+timing.second_ms)*(filtered_v+velocity());
    }
    ticks[rows%4]=t.total_ticks;times[rows%4]=t.enc_ms;
    last=t;++rows;
    for(int i=0;i<8;i++)if(!std::isfinite(x[i])||!std::isfinite(P[i][i])||P[i][i]<=0){
      fault_reason="nonfinite_state_or_covariance";return false;
    }
    pose=raw;pose.travel=travel;pose.x=x[0]+HseCalibration::lever*std::cos(x[2]);pose.y=x[1]+HseCalibration::lever*std::sin(x[2]);
    pose.yaw=x[2];pose.r=x[4];pose.vy=HseCalibration::lever*x[4];bias=x[5];filtered_v=velocity();
    servo_valid=t.servo_deg>=45 && t.servo_deg<=105 && filtered_v>.08;
    servo_residual=0;
    if(servo_valid){
      HardwareLimits l{};l.lut1155=diagnostic_lut;l.servo_sign=-1;
      servo_residual=pose.r-filtered_v*std::tan(calibrated_angle(t.servo_deg,l))/.25;
    }
    if(!std::isfinite(travel)||!std::isfinite(filtered_v)){fault_reason="nonfinite_output";return false;}
    if(timing.imu_offset>0)++imu_newer_rows;
    return true;
  }
};
}
