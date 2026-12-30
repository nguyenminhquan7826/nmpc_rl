#include "heading_trial.hpp"
#include "ground_estimator.hpp"
#include <cassert>
using namespace deployment;
int main(int argc,char **argv) {
  assert(argc==2);
  for(std::string name:{"fixed","actor_adapt","critic_adapt","full_adapt"}) {
    auto m=read_numbers(std::string(argv[1])+"/V11_"+name+".model","AC_MODEL_V1");
    verify_v11(m,name);
    auto wrong=m;
    wrong["transfer_init"]={0};
    try {verify_v11(wrong,name);assert(false);} catch(const std::invalid_argument &) {}
    for(const auto &entry:expected_v11(name)) {
      const auto &key=entry.first;
      auto bad=m;
      bad[key][0]+=1;
      try {verify_v11(bad,name);assert(false);} catch(const std::invalid_argument &) {}
    }
  }
  HeadingTrial h;
  for(auto bad:{"nan","inf","1.014x","0.98","1.1"}) {
    try {h.configure(bad,false);assert(false);} catch(const std::exception &) {}
  }
  h.configure("1.014",true);
  Telemetry t{};Pose p;
  p.r=.001;p.yaw=3.12;
  for(int i=0;i<127;++i) {
    t.imu_ms+=40;t.pwm=i==0;
    h.update(t,p,true);
    assert(h.ready()==(i==126));
  }
  p.yaw+=.2;p.travel=.1;
  auto q=h.update(t,p,false);
  assert(std::abs(q.yaw-3.3228)<1e-12 && std::abs(q.r)<1e-12);
  assert(std::abs(q.x-.1*std::cos(3.2214))<1e-12);
  GroundEstimator e("ekf",{2.4,.044,.4,.35,.131,.119,.02,9.81,.01},-1);
  e.joseph=true;t.servo_deg=75;t.speed=.1;
  for(int i=0;i<500;++i){
    t.enc_ms+=40;t.imu_ms+=40;++t.imu_sequence;q.travel+=.004;
    assert(e.update(t,q,false));
    if(!i)continue;
    assert(e.updates==4);
    const auto &a=e.covariance();
    for(int j=0;j<4;++j){
      assert(std::isfinite(e.nis[j]) && e.nis[j]>=0 && a[j][j]>0);
      for(int k=0;k<4;++k)assert(a[j][k]==a[k][j]);
    }
  }
}
