#include "hse3.hpp"
#include <cassert>
#include <iostream>
#include <limits>
using namespace deployment;
int main(){
  Telemetry t{};
  t.sequence=UINT32_MAX-20;t.enc_ms=UINT32_MAX-620;t.imu_ms=t.enc_ms-5;
  t.total_ticks=INT32_MAX-10;t.servo_deg=72;
  Pose p{}; p.x=1;p.y=2;p.yaw=pi/2;p.r=.001;
  Hse3 a(true,true),b(true,true),legacy(true,true,Hse3Params{},false);
  auto step=[&](){
    t.sequence++; t.enc_ms+=40;t.imu_ms+=40;
    p.vx=t.speed;
    assert(a.update(t,p));
    assert(legacy.update(t,p));
    assert(a.pose.x==legacy.pose.x && a.pose.y==legacy.pose.y && a.filtered_v==legacy.filtered_v);
    auto q=t;q.servo_deg=90;
    assert(b.update(q,p));
    assert(a.pose.vx==t.speed);
    assert(a.pose.x==b.pose.x && a.pose.y==b.pose.y && a.filtered_v==b.filtered_v);
  };
  for(int i=0;i<130;i++)step();
  assert(a.rest && std::abs(a.pose.y-2.01)<1e-5 && std::abs(a.bias-.001)<.0001);
  t.speed=.2;t.pwm=1;
  for(int i=0;i<125;i++){
    t.total_ticks=int32_t(uint32_t(t.total_ticks)+96);
    step();
  }
  assert(!a.rest && a.servo_valid && a.servo_residual!=b.servo_residual);
  assert(legacy.servo_valid && legacy.servo_residual!=a.servo_residual);
  assert(std::abs(a.filtered_v-.94464*96*HseCalibration::nominal/.04)<.001);
  assert(std::abs(a.pose.y-2.95)<.03);
  const double straight=a.filtered_v;
  p.r=.201;
  for(int i=0;i<130;i++){t.total_ticks+=96;p.yaw+=.008/1.014;step();}
  assert(a.filtered_v<straight-.004 && a.pose.x<.7);
  p.r=8;step();assert(a.rejected&1);
  p.r=.201;
  while(a.rows%5)step();
  p.yaw+=1;step();assert(a.rejected&2);
  t.sequence+=2;t.enc_ms+=40;t.imu_ms+=40;assert(!a.update(t,p));
  Hse3 c;t.imu_ms=t.enc_ms-51;assert(!c.update(t,p));
  t.imu_ms=t.enc_ms;p.r=NAN;assert(!c.update(t,p));
  std::cout<<"PASS stationary bias, geometry, rollover, speed isolation, independent servo diagnostic, turn, gyro/heading rejection, sequence and time faults\n";
}
