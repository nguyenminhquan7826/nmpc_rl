#pragma once
#include "telemetry.hpp"
#include "v11_config.generated.hpp"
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
  const auto &expected = expected_v11(mode);
  ensure(model.count("transfer_init") == expected.count("transfer_init"),
         "V11/" + mode + ": transfer_init mismatch");
  for (const auto &entry : expected) {
    const auto actual = model.find(entry.first);
    ensure(actual != model.end() && actual->second == entry.second,
           "V11/" + mode + ": mismatched " + entry.first +
           ". Apply controller_config.py and rebuild with check_hse2.sh --pty");
  }
}
}
