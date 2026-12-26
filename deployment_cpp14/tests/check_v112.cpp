#include "v112.hpp"
#include <cassert>
using namespace deployment;
int main(){
  std::vector<double> m{2.4006116,.044,.4,.35,.130952381,.119047619,.02,9.81,.01};
  for(auto v:{"nan","inf","0.97x","0","1.07"}) {
    bool rejected=false;
    try {Shadow112 bad(m,-1,v,false);}catch(const std::exception&){rejected=true;}
    assert(rejected);
  }
  Shadow112 trial(m,-1,"0.967",true);
  Pose p{};p.x=2;p.y=1;p.travel=3;
  Telemetry t{};t.servo_deg=75;
  assert(trial.update(t,p,true));
  t.enc_ms=t.imu_ms=40;t.imu_sequence=1;t.speed=.2;
  p.travel+=.008;p.x+=.008;p.vx=.2;
  assert(trial.update(t,p,false));
  assert(std::abs(trial.filter.pose().travel-3-.008*.967)<1e-9);
  assert(p.vx==.2 && p.x==2.008);
}
