#include "tracking_lifecycle.hpp"
#include <cassert>
#include <iostream>
using namespace deployment;
static Telemetry tel(unsigned seq, unsigned ms, double speed) {
  Telemetry t{};
  t.protocol_version = 2;
  t.sequence = t.enc_sequence = t.imu_sequence = seq;
  t.tx_ms = t.enc_ms = t.imu_ms = t.read_end_ms = ms;
  t.read_start_ms = ms - 5;
  t.speed = speed;
  t.servo_deg = 75;
  t.flags = 3; t.system_status = 5;
  return t;
}
static Ack ack(unsigned seq, unsigned ms, bool armed = true) {
  Ack a{};
  a.seq = a.last_seq = seq; a.ms = ms; a.armed = armed;
  return a;
}
int main() {
  TrackingLifecycle l;
  assert(l.begin_after_arm(tel(1, 1000, 0), 0));
  assert(l.phase() == TrackingPhase::Start);
  double before = 0;
  for (unsigned i = 0; i < 10; ++i) {
    double now = .08 * i;
    unsigned seq = 10+i, ms = 1000+80*i;
    assert(l.startup_sent(seq, before, now));
    assert(!l.startup_sent(seq+1, before, now));
    assert(!l.acknowledge(ack(seq+1, ms+1), now+.001));
    assert(l.acknowledge(ack(seq, ms+2), now+.002));
    double speed = l.request();
    // Reject a stale sample even if its sequence is new.
    if (i == 0) assert(!l.feedback(tel(2, ms+1, speed), now+.003));
    assert(l.feedback(tel(i+3, ms+40, speed), now+.04));
    before = speed;
    assert(l.request() <= .08+1e-12);
    if (i < 9) assert(l.phase() == TrackingPhase::Start);
  }
  assert(l.phase() == TrackingPhase::Tracking);
  auto h = l.handoff();
  assert(h.request == .08 && h.servo == 75 && h.vx_before >= .07);
  assert(l.stop_sent(40, .8));
  assert(l.needs_stop());
  assert(l.acknowledge(ack(40, 1801, false), .801));
  assert(l.feedback(tel(20, 1840, .02), .84));
  for (unsigned i=0;i<3;++i)
    assert(l.feedback(tel(21+i,1880+40*i,0),.88+.04*i));
  assert(l.phase()==TrackingPhase::Stopped);
  assert(!l.begin_after_arm(tel(30,2000,0),1.1));

  TrackingLifecycle missing;
  assert(missing.begin_after_arm(tel(1,1000,0),0));
  assert(missing.startup_sent(1,0,0));
  missing.tick(.101);
  assert(missing.phase()==TrackingPhase::Fault && missing.needs_stop());
  assert(missing.reason()=="lifecycle_ack_timeout");
  assert(!missing.startup_sent(2,0,.2));
  TrackingLifecycle stale;
  assert(stale.begin_after_arm(tel(1,1000,0),0));
  assert(stale.startup_sent(1,0,0));
  assert(stale.acknowledge(ack(1,1010),.01));
  stale.tick(.131);
  assert(stale.reason()=="lifecycle_feedback_timeout");
  TrackingLifecycle overspeed;
  assert(overspeed.begin_after_arm(tel(1,1000,0),0));
  assert(!overspeed.feedback(tel(1,1000,.1922),.01));
  assert(overspeed.phase()==TrackingPhase::Fault);
  TrackingLifecycle rejected;
  assert(rejected.begin_after_arm(tel(1,1000,0),0));
  assert(rejected.startup_sent(1,0,0));
  assert(!rejected.acknowledge(ack(1,1001,false),.01));
  assert(rejected.reason()=="lifecycle_command_rejected");
  TrackingLifecycle stopped;
  assert(stopped.begin_after_arm(tel(1,1000,0),0));
  assert(stopped.stop_sent(1,.01));
  assert(stopped.acknowledge(ack(1,1011,false),.011));
  stopped.tick(2.02);
  assert(stopped.phase()==TrackingPhase::Fault);
  TrackingLifecycle stalled;
  assert(stalled.begin_after_arm(tel(1,1000,0),0));
  stalled.tick(5.01);
  assert(stalled.reason()=="startup_timeout");
  std::cout << "Tracking lifecycle dry-run contract PASS\n";
}
