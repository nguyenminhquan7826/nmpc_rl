#pragma once
#include <cmath>
#include <cstdint>
#include <string>
namespace deployment {
// Two explicit, mutually exclusive transports. Never infer permission from
// the device string alone; hardware_runner also checks the actual device.
inline bool hse2_transport_allowed(const std::string& mode, bool rehearsal,
    bool pty, bool ground, bool raised, bool manual, bool confirmed,
    bool device_ok) {
  if(mode=="control") return rehearsal&&pty&&!ground&&!raised&&!confirmed;
  if(mode=="hardware") return ground&&!rehearsal&&!pty&&!raised&&manual&&confirmed&&device_ok;
  return false;
}
// Relative clock check on live stationary TEL2 after STOP ACK. This rejects
// the measured ~1.7% HSI drift; it cannot identify the physical oscillator.
struct Hse2ClockCheck {
  unsigned samples=0;
  uint32_t first_ms=0, last_ms=0;
  double first_host=0,last_host=0,sx=0,sy=0,sxx=0,sxy=0,ppm=0;
  bool ready=false;
  bool add(uint32_t ms,double host) {
    if(ready)return true;
    if(!std::isfinite(host))return false;
    if(!samples){first_ms=ms;first_host=host;}
    else if(ms-last_ms!=40 || host<last_host)return false;
    last_ms=ms;last_host=host;
    const double x=.001*uint32_t(ms-first_ms), y=host-first_host;
    ++samples;sx+=x;sy+=y;sxx+=x*x;sxy+=x*y;
    if(samples>=101) {
      const double slope=(sxy-sx*sy/samples)/(sxx-sx*sx/samples);
      if(!std::isfinite(slope)||slope<=0)return false;
      ppm=(1/slope-1)*1e6;
      // Screening tolerance, intentionally much wider than measured HSE ppm.
      if(std::abs(ppm)>5000)return false;
      ready=true;
    }
    return true;
  }
};
}
