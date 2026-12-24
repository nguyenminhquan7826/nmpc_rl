#pragma once
#include "telemetry.hpp"
#include "numeric_io.hpp"
#include <cmath>

namespace deployment {
// Opt in per process. All guards still receive the unmodified raw stream.
struct HeadingTrial {
  double scale=1, origin=0, bias=0, mean=0, m2=0;
  unsigned samples=0;
  bool initialized=false, auto_bias=false;
  Pose previous{}, corrected{};
  std::uint32_t last_ms=0;
  int last_ticks=0;

  void configure(const std::string &gain,bool estimate) {
    size_t used=0;
    scale=std::stod(gain,&used);
    ensure(used==gain.size() && scale>=1 && scale<=1.02,
           "Heading trial expects scale in [1,1.020]");
    auto_bias=estimate;
  }
  double sd() const {return samples>1?std::sqrt(m2/(samples-1)):0;}
  bool ready() const {return !auto_bias || samples>=126;}
  Pose update(const Telemetry &t,const Pose &raw,bool prearm) {
    if (!initialized) {origin=raw.yaw; corrected=previous=raw; initialized=true;}
    if (prearm && (!ready() || !auto_bias)) {
      if (t.pwm || t.speed!=0 || t.delta_ticks || std::abs(raw.r)>.03 ||
          (samples && (last_ticks!=t.total_ticks || t.imu_ms-last_ms>60 ||
                        t.imu_ms==last_ms))) {
        samples=0;mean=m2=0;
      } else {
        const double d=raw.r-mean;
        mean+=d/++samples;
        m2+=d*(raw.r-mean);
        if (auto_bias && ready()) {
          ensure(std::abs(mean)<=.005 && sd()<=.01,"Unstable stationary gyro");
          bias=mean;
        }
      }
      last_ms=t.imu_ms;last_ticks=t.total_ticks;
    }
    const double yaw=origin+scale*(raw.yaw-origin);
    const double ds=raw.travel-previous.travel, mid=.5*(yaw+corrected.yaw);
    const double x=corrected.x+ds*std::cos(mid), y=corrected.y+ds*std::sin(mid);
    previous=corrected=raw;
    if(scale!=1){corrected.x=x;corrected.y=y;corrected.yaw=yaw;}
    corrected.r-=bias;
    return corrected;
  }
};
inline void verify_v11(const Numbers &model,const std::string &mode) {
  using V=std::vector<double>;
  int index=mode=="fixed"?0:mode=="actor_adapt"?1:mode=="critic_adapt"?2:mode=="full_adapt"?3:-1;
  const double p=index==0?130:1007.5;
  const V terminal{120,30,500,60,p,p};
  const V trained{359.9197342298196,89.996398524801634,749.82451321158999,
                  179.75855895036668,7711.3810542523033,6959.7693100630449};
  ensure(index>=0 && (model.count("transfer_init")?integer(model,"transfer_init",1,3):0)==index &&
         model.at("fixed_q")==V{12,3,50,6,100.75,100.75} &&
         model.at("fixed_r")==V{5,10} && model.at("fixed_qf")==terminal &&
         model.at("critic_p")==(index>=2?trained:terminal) &&
         model.at("critic_rates")==V{30,30,6,12,240,240} &&
         scalar(model,"actor_lr")==1e-5 && scalar(model,"gamma")==.91,
         "V11.1 mode, Q/R/P or learning parameters mismatch");
}
}
