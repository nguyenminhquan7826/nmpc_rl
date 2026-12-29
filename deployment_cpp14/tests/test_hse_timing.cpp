#include "hse_timing.hpp"
#include "tracking_slots.hpp"
#include <cassert>
#include <cstdio>
#include <iostream>
using namespace deployment;
int main(int argc,char **argv){
  if(argc!=2)return 1;
  Telemetry p{};
  p.imu_ms=17118;p.enc_ms=17120;
  TrackingSlots slot(.08);
  slot.begin(p,16.10533818);
  assert(slot.mark_sent(16.1072));
  p.imu_ms+=80;p.enc_ms+=80;
  // Recorded packet 405 was on time but processing ran past deadline.
  assert(slot.classify(p,16.197142711)==TrackingSlots::Sample::Eligible);
  assert(slot.expired(16.231790649));
  assert(slot.classify(p,16.231790649)==TrackingSlots::Sample::Invalid);
  assert(processing_overdue(TrackingPhase::Tracking,slot,16.231790649));
  // Pi: 1239 was the last tracking feedback. Packet 1240 was a coast
  // sample 40 ms later, after the first STOP had already been sent.
  TrackingSlots finish(.08);
  Telemetry last{};
  last.enc_ms=50480; last.imu_ms=50478;
  finish.begin(last,49.465222918);
  assert(finish.mark_sent(49.468564403));
  last.enc_ms+=80; last.imu_ms+=80;
  assert(!processing_overdue(TrackingPhase::Tracking,finish,49.545362773));
  finish.advance(last,49.545223062);
  const double coast=49.585373920;
  assert(finish.expired(coast));
  assert(processing_overdue(TrackingPhase::Tracking,finish,coast));
  assert(!processing_overdue(TrackingPhase::Stop,finish,coast));
  assert(!processing_overdue(TrackingPhase::Stopped,finish,coast));
  std::cout<<"PASS Pi 1239 -> STOP -> 1240, active deadline retained\n";
  // New packet 233 was already late at read() completion.
  TrackingSlots late(.08);
  late.begin(p,9.225380507);
  assert(late.mark_sent(9.227872474));
  p.imu_ms+=80;p.enc_ms+=80;
  assert(late.classify(p,9.373106549)==TrackingSlots::Sample::Invalid);
  {
    DeferredCsv log(argv[1],true);
    log<<"abc\n";log.flush();
    assert(std::ifstream(argv[1]).peek()==EOF);
    assert(log.finish()&&log.finish());
    std::string line;
    std::ifstream in(argv[1]);
    assert(std::getline(in,line)&&line=="abc"&&in.peek()==EOF);
  }
  {
    DeferredCsv log(argv[1],true);
    log<<std::string((4u<<20)+1,'x');
    assert(!log && !log.finish());
  }
  std::remove(argv[1]);
  std::cout<<"PASS received vs processed deadlines and bounded CSV overflow\n";
}
