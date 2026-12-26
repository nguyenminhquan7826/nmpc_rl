#pragma once
#include "ground_estimator.hpp"
#include <cmath>
#include <stdexcept>
#include <string>

namespace deployment {
// Experimental estimator. Never supplies the controller or safety guards.
class Shadow112 {
  double scale_, x0_=0, y0_=0, s0_=0;
  bool anchored_=false;
public:
  GroundEstimator filter;
  Shadow112(const std::vector<double>& model, int sign, const std::string& value, bool adaptive)
      : scale_(1), filter("ekf",model,sign) {
    size_t used=0;
    scale_=std::stod(value,&used);
    if (used!=value.size() || !(scale_>=.94 && scale_<=1.06))
      throw std::invalid_argument("V112 encoder scale outside [0.94,1.06]");
    filter.configure_shadow112(adaptive);
  }
  bool update(const Telemetry& t, Pose p, bool prearm) {
    if (!anchored_) { x0_=p.x; y0_=p.y; s0_=p.travel; anchored_=true; }
    p.x=x0_+scale_*(p.x-x0_);
    p.y=y0_+scale_*(p.y-y0_);
    p.travel=s0_+scale_*(p.travel-s0_);
    p.vx*=scale_;
    return filter.update(t,p,prearm);
  }
};
}
