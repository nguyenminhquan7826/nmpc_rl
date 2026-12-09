#pragma once
#include "fixed_nmpc.hpp"
#include <algorithm>
#include <cmath>
namespace deployment {
// Re-anchor the shifted controls to the *applied* previous command,
// then rebuild the entire state trajectory with the current measured state.
// This is only an initial guess, not a feasible-solution certificate.
inline bool project_tracking_guess(const FixedNmpc &solver,const Values &config,
    const std::vector<double> &state,const std::vector<double> &previous,
    double first_accel_upper,std::vector<double> &guess) {
  const int n=static_cast<int>(config.at("N").at(0));
  if(n<=0||guess.size()!=static_cast<std::size_t>(8*n)||state.size()!=6||
      previous.size()!=2||!std::isfinite(first_accel_upper))return false;
  auto predicted=state,prev=previous;
  std::vector<double> states,controls;
  states.reserve(6*n);controls.reserve(2*n);
  for(int i=0;i<n;++i) {
    std::vector<double> u(2);
    for(int j=0;j<2;++j) {
      const double lo=std::max(config.at("input_lower").at(j),
          prev[j]+config.at("du_lower").at(j));
      double hi=std::min(config.at("input_upper").at(j),
          prev[j]+config.at("du_upper").at(j));
      if(i==0&&j==0)hi=std::min(hi,first_accel_upper);
      const double wanted=guess[6*n+2*i+j];
      if(!std::isfinite(wanted)||!std::isfinite(lo)||!std::isfinite(hi)||lo>hi)return false;
      u[j]=std::max(lo,std::min(hi,wanted));
    }
    predicted=solver.predict(predicted,u);
    states.insert(states.end(),predicted.begin(),predicted.end());
    controls.insert(controls.end(),u.begin(),u.end());
    prev=u;
  }
  states.insert(states.end(),controls.begin(),controls.end());
  guess.swap(states);
  return true;
}
} // namespace deployment
