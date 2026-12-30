#include "tracking_lifecycle.hpp"
#include <cassert>
#include <iostream>
using namespace deployment;
int main() {
  HardwareLimits l;
  l.servo_sign=-1;
  assert(hardware_command(.1,0,0,.08,0,l).servo==75);
  l.lut1155=true;
  auto angle=[&](int s){return calibrated_angle(s,l);};
  assert(angle(45)>l.max_steering && angle(46)<l.max_steering);
  assert(angle(72)==0 && std::abs(angle(75)*180/pi+1.986955)<.0001);
  assert(std::abs(angle(105)*180/pi+22.68284)<.0001);
  for(int s=46;s<=105;++s) {
    assert(angle(s)<angle(s-1));
    assert(hardware_command(.1,0,angle(s),.08,0,l).servo==s);
    for(int d=-400;d<=400;++d){
      auto c=hardware_command(.1,0,d*.001,.08,0,l,angle(s)-.12,angle(s)+.12);
      assert(c.servo>=46 && c.servo<=105 && c.steering==angle(c.servo));
      assert(std::abs(c.steering)<=l.max_steering && std::abs(c.steering-angle(s))<=.12+1e-10);
    }
  }
  assert(hardware_command(.1,0,.39,.08,0,l).servo==46);
  l.servo_sign=1;
  try {angle(72); assert(false);} catch(const std::invalid_argument&) {}
  for(auto action:{"STOP","ARM"}){
    command_frame(1,action,0,75);
    try {command_frame(1,action,0,72);assert(false);}catch(const std::invalid_argument&){}
  }
  TrackingLifecycle flow(.025,.25,.08,.01,.08,true,72,.03);
  Telemetry t{};t.protocol_version=2;t.flags=3;t.system_status=5;t.servo_deg=75;
  assert(flow.begin_after_arm(t,0));
  for(unsigned i=1;i<=2;i++){
    double now=i*.09;
    assert(flow.startup_sent(i,0,now));
    assert(flow.startup_servo()==(i==1?73:72));
    Ack ack{};ack.seq=ack.last_seq=i;ack.armed=true;ack.ms=i*90;
    assert(flow.acknowledge(ack,now+.005));
    t.sequence=t.enc_sequence=t.imu_sequence=i;
    t.read_start_ms=ack.ms+10;
    t.tx_ms=t.enc_ms=t.imu_ms=t.read_end_ms=ack.ms+15;
    t.servo_deg=flow.startup_servo();
    flow.feedback(t,now+.02);
    assert(!flow.pending() && flow.phase()==TrackingPhase::Start);
  }
  std::cout<<"PASS V1155A LUT, 48060 bounded commands, startup and protocol neutral\n";
}
