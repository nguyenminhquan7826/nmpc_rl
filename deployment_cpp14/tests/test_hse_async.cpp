#include "../hse3/hse3.hpp"
#include <cassert>
#include <iostream>
#include <cstring>
using namespace deployment;

template<class Mat> void positive(Mat a) {
  const size_t n=a.size();
  for(size_t i=0;i<n;++i)for(size_t j=0;j<=i;++j){
    assert(std::isfinite(a[i][j])&&std::abs(a[i][j]-a[j][i])<1e-12);
    double d=a[i][j];for(size_t k=0;k<j;++k)d-=a[i][k]*a[j][k];
    if(i==j)assert(d>0);
    a[i][j]=i==j?std::sqrt(d):d/a[j][j];
  }
}
template<class Filter> void faults(){
  Filter f;
  Telemetry t{};t.sequence=1;t.enc_ms=1000;t.imu_ms=1001;
  Pose p{};assert(f.update(t,p));
  auto reject=[&](Telemetry u,const char* reason){
    const auto rows=f.rows;const auto x=f.pose;const auto cov=f.covariance();
    assert(!f.update(u,p));assert(std::strcmp(f.fault_reason,reason)==0);
    assert(rows==f.rows&&x.x==f.pose.x&&cov==f.covariance());
  };
  Telemetry n=t;n.sequence++;n.enc_ms+=40;n.imu_ms=n.enc_ms+1;
  auto bad=n;bad.imu_ms=bad.enc_ms+2;reject(bad,"sensor_skew");
  bad=n;bad.imu_ms=bad.enc_ms-51;reject(bad,"sensor_skew");
  bad=n;bad.sequence++;reject(bad,"packet_sequence");
  bad=n;bad.enc_ms=t.enc_ms;bad.imu_ms=t.imu_ms;reject(bad,"encoder_interval");
  bad=n;bad.imu_ms=t.imu_ms;reject(bad,"imu_interval");
  bad=n;bad.imu_ms=t.imu_ms-1;reject(bad,"imu_interval");
  bad=n;bad.enc_ms+=200;bad.imu_ms+=200;reject(bad,"encoder_interval");
  // Later IMU sample relative to its previous measurement, but encoder is
  // now older than the previous fused epoch? Reject out-of-sequence events.
  Filter q;Telemetry a{};a.sequence=7;a.enc_ms=100;a.imu_ms=101;
  assert(q.update(a,p));
  Telemetry b=a;b.sequence++;b.enc_ms=102;b.imu_ms=100;
  assert(!q.update(b,p));
  // Prior encoder later than prior IMU, next IMU before previous epoch:
  Filter r;a.imu_ms=80;assert(r.update(a,p));b.enc_ms=120;b.imu_ms=90;
  assert(!r.update(b,p)&&std::strcmp(r.fault_reason,"measurement_order_or_gap")==0);
  assert(f.update(n,p));positive(f.covariance());
}
int main(){
  // Exact original CRC-protected telemetry at the end of the startup fault.
  // Reconstruct stationary raw pose (constant camera heading, signed gyro).
  const char* lines[]={
    "TEL,2,8952,358081,35808,358080,0,0,0.0000,75,0,35555,358080,0.0400,0.0000,0.1250,351.1250,B0,3,0.0000,0.0625,4.1875,-2.4375,358074,358080,10,5,0,A817",
    "TEL,2,8953,358121,35812,358120,0,0,0.0000,75,0,35559,358119,0.0300,-0.0200,0.0625,351.1250,B0,3,-0.1875,0.0625,4.1875,-2.4375,358114,358119,10,5,0,D9CB",
    "TEL,2,8954,358161,35816,358160,0,0,0.0000,75,0,35563,358160,0.0400,-0.0100,-0.1250,351.1250,B0,3,-0.0625,0.1875,4.1875,-2.4375,358154,358160,10,5,0,B95C",
    "TEL,2,8955,358201,35820,358200,0,0,0.0000,75,0,35567,358200,0.0200,-0.0300,-0.0625,351.1250,B0,3,0.0000,-0.1250,4.1875,-2.4375,358194,358200,10,5,0,CB41",
    "TEL,2,8956,358241,35824,358240,0,0,0.0000,75,0,35571,358240,0.0500,-0.0200,0.0000,351.1250,B0,3,-0.1250,0.0000,4.1875,-2.4375,358234,358240,10,5,0,E477",
    "TEL,2,8957,358281,35828,358280,0,0,0.0000,75,0,35575,358280,0.0400,-0.0100,0.1250,351.1250,B0,3,-0.0625,-0.0625,4.1875,-2.4375,358274,358280,10,5,0,D103",
    "TEL,2,8958,358321,35832,358320,0,0,0.0000,75,0,35579,358319,0.0700,0.0100,0.0625,351.1250,B0,3,0.0625,0.1875,4.1875,-2.4375,358314,358319,10,5,0,86FC",
    "TEL,2,8959,358361,35836,358360,0,0,0.0000,75,0,35583,358360,0.0500,-0.0100,0.0625,351.1250,B0,3,0.0625,0.0625,4.1875,-2.4375,358354,358360,10,5,0,BDF2",
    "TEL,2,8960,358401,35840,358400,0,0,0.0000,75,0,35587,358400,0.0500,-0.0200,0.1875,351.1250,B0,3,0.0000,-0.0625,4.1875,-2.4375,358394,358400,10,5,0,6270",
    "TEL,2,8961,358441,35844,358440,0,0,0.0000,75,0,35591,358440,0.0600,-0.0100,0.0625,351.1250,B0,3,0.0000,0.1250,4.1875,-2.4375,358434,358440,10,5,0,3075",
    "TEL,2,8962,358481,35848,358480,0,0,0.0000,75,0,35595,358481,0.0600,0.0000,0.0625,351.1250,B0,3,-0.0625,0.1250,4.1875,-2.4375,358474,358481,10,5,0,0793"};
  Hse2 f;Hse3 g;Pose p{};p.x=.714;p.y=.359;p.yaw=7.1*pi/180;
  Telemetry t{},last{};std::string error;
  for(auto line:lines){
    assert(parse(line,t,error));p.r=-t.gyro_dps*pi/180;
    assert(f.update(t,p)&&g.update(t,p));positive(f.covariance());positive(g.covariance());
    last=t;
  }
  assert(f.rows==11&&g.rows==11&&f.imu_newer_rows==1&&g.imu_newer_rows==1);
  assert(f.rest&&g.rest);
  HseSampleTiming plan;
  t.enc_ms+=40;t.imu_ms=t.enc_ms-1;t.sequence++;
  assert(!hse_sample_timing(t,last,true,plan));
  assert(plan.first_ms==38&&plan.second_ms==1);
  assert(f.update(t,p)&&g.update(t,p));
  std::cout<<"PASS physical packet 8952-8962 CRC + asynchronous order; 8962 no longer rejected\n";
  // Exercise rollover, offset changes, moving straight/turning, SPD and
  // consistency of the epoch increments across alternating sample order.
  Hse2 a;Hse3 b;Telemetry m{};m.sequence=UINT32_MAX-5;m.enc_ms=UINT32_MAX-40;m.total_ticks=0;
  p=Pose{};p.r=.2;m.speed=.2;m.pwm=1;
  uint32_t previous_epoch=0;unsigned elapsed=0;const int offsets[]={-2,1,0,-1,1};
  for(int i=0;i<1000;++i){
    m.sequence++;m.enc_ms+=40;m.imu_ms=m.enc_ms+offsets[i%5];m.total_ticks+=98;p.yaw+=.008;
    if(i){
      assert(!hse_sample_timing(m,last,true,plan));
      elapsed+=plan.first_ms+plan.second_ms;
      assert(plan.first_ms+plan.second_ms==uint32_t(plan.epoch-previous_epoch));
    }else assert(!hse_sample_timing(m,last,false,plan));
    previous_epoch=plan.epoch;last=m;
    assert(a.update(m,p)&&b.update(m,p));
    positive(a.covariance());positive(b.covariance());
  }
  assert(a.imu_newer_rows==400&&b.imu_newer_rows==400);
  assert(elapsed==999*40+1); // initial -2 => epoch encoder; final +1 => +1
  faults<Hse2>();faults<Hse3>();
  std::cout<<"PASS alternating skew, rollover, moving covariance, invalid intervals and sequence rejection\n";
}
