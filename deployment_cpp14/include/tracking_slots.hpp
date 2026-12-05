#pragma once
#include "telemetry.hpp"
#include <cmath>
#include <algorithm>
#include <cstddef>
#include <stdexcept>
namespace deployment {
// Fixed host epoch, bounded phase trim, and MCU sample interval. Pure policy; no sleeping,
// serial I/O or deadline preemption. Never issues catch-up commands.
class TrackingSlots {
  double ts_, epoch_=0, trim_sum_=0, trim_max_=0, last_trim_=0;
  std::size_t index_=0;
  std::uint32_t enc_=0, imu_=0;
  bool active_=false, waiting_=false;
public:
  enum class Sample { Early, Eligible, Invalid };
  explicit TrackingSlots(double ts):ts_(ts) {
    if(!std::isfinite(ts)||ts<.04||ts>.1)
      throw std::invalid_argument("Invalid tracking slot period");
  }
  void begin(const Telemetry &p,double now) {
    if(active_||!std::isfinite(now))throw std::logic_error("Invalid slot epoch");
    active_=true; waiting_=false; index_=0; epoch_=now;
    enc_=p.enc_ms;imu_=p.imu_ms;
  }
  bool active() const {return active_;}
  bool waiting() const {return waiting_;}
  std::size_t index() const {return index_;}
  double due() const {return epoch_+index_*ts_+trim_sum_;}
  double trim_sum() const {return trim_sum_;}
  double trim_max() const {return trim_max_;}
  double last_trim() const {return last_trim_;}
  double lateness(double now) const {return now-due();}
  // 25 ms host tolerance is a candidate for PTY tests, not hard RT.
  bool expired(double now) const {
    return active_&&(!std::isfinite(now)||
      now>due()+(waiting_?ts_:0)+.025+1e-9);
  }
  bool admit(double now) const {
    return active_&&!waiting_&&std::isfinite(now)&&
      now>=due()-.025-1e-9&&now<=due()+.025+1e-9;
  }
  bool mark_sent(double now) {
    // Whole proposal has its own 60 ms budget. Do not send past the
    // sample epoch's next slot; a late solve cannot start a new epoch.
    if(!active_||waiting_||!std::isfinite(now)||
       now<due()-.025-1e-9||now>=due()+ts_)return false;
    waiting_=true;return true;
  }
  Sample classify(const Telemetry &p,double now) const {
    if(!active_||!waiting_||!std::isfinite(now)||expired(now))
      return Sample::Invalid;
    const double e=(p.enc_ms-enc_)*.001, i=(p.imu_ms-imu_)*.001;
    const double tol=std::min(.015,ts_*.2);
    if(e>ts_+tol+1e-9||i>ts_+tol+1e-9)return Sample::Invalid;
    if(e<ts_-tol-1e-9||i<ts_-tol-1e-9)return Sample::Early;
    if(now<due()+ts_-.025-1e-9)return Sample::Invalid;
    return Sample::Eligible;
  }
  void advance(const Telemetry &p,double now) {
    if(classify(p,now)!=Sample::Eligible)
      throw std::logic_error("Invalid tracking slot advance");
    // Correct only a small phase error per accepted transition. A full
    // missed sample can never be hidden by trim because classify runs first.
    const double error=now-(due()+ts_);
    last_trim_=std::max(-.003,std::min(.003,error));
    trim_sum_+=last_trim_;
    trim_max_=std::max(trim_max_,std::abs(last_trim_));
    enc_=p.enc_ms;imu_=p.imu_ms;++index_;waiting_=false;
  }
};
} // namespace deployment
