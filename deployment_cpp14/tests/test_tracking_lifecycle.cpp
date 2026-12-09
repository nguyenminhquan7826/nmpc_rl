#include "tracking_lifecycle.hpp"
#include "tracking_slots.hpp"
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
  {
    TrackingSlots s(.08);
    s.begin(tel(1,1000,.08),1);
    assert(s.admit(1.0)&&s.mark_sent(1.005));
    assert(s.classify(tel(2,1040,.08),1.04)==TrackingSlots::Sample::Early);
    assert(s.classify(tel(3,1080,.08),1.08)==TrackingSlots::Sample::Eligible);
    s.advance(tel(3,1080,.08),1.08);
    assert(s.index()==1&&s.admit(1.08)&&s.mark_sent(1.085));
    assert(s.classify(tel(4,1200,.08),1.12)==TrackingSlots::Sample::Invalid);
    assert(s.expired(1.186));
    // A late proposal never shifts the epoch or sends a catch-up RUN.
    TrackingSlots late(.08);late.begin(tel(1,1000,.08),2);
    assert(!late.mark_sent(2.081)&&late.expired(2.081));
    TrackingSlots skew(.08);skew.begin(tel(1,1000,.08),3);
    assert(skew.mark_sent(3.005));
    auto t=tel(2,1080,.08);t.enc_ms=1040;
    assert(skew.classify(t,3.08)==TrackingSlots::Sample::Early);
  }
  // A 2.5% clock-rate offset exceeds the untrimmed 25 ms tolerance
  // after 13 slots. Both directions remain bounded for 1000 slots.
  for(double period:{.078,.082}) {
    TrackingSlots s(.08);s.begin(tel(1,1000,.08),10);
    for(unsigned i=0;i<1000;++i) {
      const double t=10+i*period;
      assert(s.admit(t)&&s.mark_sent(t+.004));
      auto early=tel(2*i+2,1040+80*i,.08);
      auto selected=tel(2*i+3,1080+80*i,.08);
      assert(s.classify(early,t+period/2)==TrackingSlots::Sample::Early);
      assert(s.classify(selected,t+period)==TrackingSlots::Sample::Eligible);
      s.advance(selected,t+period);
      assert(std::abs(s.lateness(t+period))<.004);
      assert(s.trim_max()<=.003000001);
    }
  }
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

  for(int target:{65,85,60,90,55,95}) {
    TrackingLifecycle curved(.05,.15,std::abs(target-75)==20?.065:.08,.01,.08,false,target);
    assert(curved.begin_after_arm(tel(1,1000,0),0));
    for(unsigned i=0;i<(std::abs(target-75)==20?12U:10U);++i) {
      const double now=.08*i;
      const unsigned ms=1000+80*i,seq=10+i;
      assert(curved.startup_sent(seq,0,now));
      const int expect=75+(target<75?-1:1)*std::min(std::abs(target-75),2*static_cast<int>(i+1));
      assert(curved.startup_servo()==expect);
      assert(curved.acknowledge(ack(seq,ms+2),now+.002));
      auto t=tel(i+2,ms+40,curved.request());t.servo_deg=expect;
      assert(curved.feedback(t,now+.04));
    }
    assert(curved.phase()==TrackingPhase::Tracking&&curved.handoff().servo==target);
  }
  {
    TrackingLifecycle curved(.05,.15,.08,.01,.08,false,65);
    assert(curved.begin_after_arm(tel(1,1000,0),0));
    assert(curved.startup_sent(1,0,0));
    assert(curved.acknowledge(ack(1,1002),.002));
    auto wrong=tel(2,1040,.01);wrong.servo_deg=74;
    assert(!curved.feedback(wrong,.04));
    assert(curved.reason()=="startup_servo_mismatch");
  }
  {
    TrackingLifecycle curved(.05,.15,.08,.01,.08,false,65);
    assert(curved.begin_after_arm(tel(1,1000,0),0));
    assert(curved.startup_sent(1,0,0));
    assert(curved.acknowledge(ack(1,1002),.002));
    assert(!curved.feedback(tel(2,1040,.01),.04));
    assert(curved.phase()==TrackingPhase::Start&&curved.pending()&&curved.startup_servo_waits()==1);
    assert(!curved.startup_sent(2,.01,.08));
    auto confirmed=tel(3,1080,.01);confirmed.servo_deg=73;
    assert(curved.feedback(confirmed,.081)&&!curved.pending());
    assert(curved.startup_sent(2,.01,.082)&&curved.startup_servo()==71);
    assert(curved.acknowledge(ack(2,1084),.084));
    auto previous=tel(4,1120,.02);previous.servo_deg=73;
    assert(!curved.feedback(previous,.12)&&curved.pending());
    previous=tel(5,1160,.02);previous.servo_deg=73;
    assert(!curved.feedback(previous,.16));
    assert(curved.reason()=="startup_servo_mismatch");
  }
  {
    TrackingLifecycle late(.05,.15,.08,.01,.08,false,65);
    assert(late.begin_after_arm(tel(1,1000,0),0));
    assert(late.startup_sent(1,0,0));
    assert(late.acknowledge(ack(1,1002),.002));
    assert(!late.feedback(tel(2,1043,.01),.043));
    assert(late.reason()=="startup_servo_mismatch");
  }
  {
    TrackingLifecycle timed(.05,.15,.08,.01,.08,false,65);
    assert(timed.begin_after_arm(tel(1,1000,0),0));
    assert(timed.startup_sent(1,0,0));
    assert(timed.acknowledge(ack(1,1002),.002));
    assert(!timed.feedback(tel(2,1040,.01),.04));
    timed.tick(.123);
    assert(timed.reason()=="lifecycle_feedback_timeout");
  }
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
  // No reverse allowance during START or before a disarm ACK.
  TrackingLifecycle reverse_start(.05,.15,.08,.01,.08,true);
  assert(reverse_start.begin_after_arm(tel(1,1000,0),0));
  assert(!reverse_start.feedback(tel(2,1040,-.0084),.04));
  assert(reverse_start.phase()==TrackingPhase::Fault);
  TrackingLifecycle reverse_pending(.05,.15,.08,.01,.08,true);
  assert(reverse_pending.begin_after_arm(tel(1,1000,0),0));
  assert(reverse_pending.stop_sent(1,.01));
  assert(!reverse_pending.feedback(tel(2,1040,-.0084),.04));
  assert(reverse_pending.phase()==TrackingPhase::Fault);
  TrackingLifecycle recoil_stop(.05,.15,.08,.01,.08,true);
  assert(recoil_stop.begin_after_arm(tel(1,1000,0),0));
  assert(recoil_stop.stop_sent(1,.01));
  assert(recoil_stop.acknowledge(ack(1,1011,false),.011));
  assert(recoil_stop.feedback(tel(2,1040,-.0084),.04));
  for(unsigned i=0;i<3;++i)
    assert(recoil_stop.feedback(tel(3+i,1080+40*i,0),.08+.04*i));
  assert(recoil_stop.phase()==TrackingPhase::Stopped);
  TrackingLifecycle reverse_large(.05,.15,.08,.01,.08,true);
  assert(reverse_large.begin_after_arm(tel(1,1000,0),0));
  assert(reverse_large.stop_sent(1,.01));
  assert(reverse_large.acknowledge(ack(1,1011,false),.011));
  assert(!reverse_large.feedback(tel(2,1040,-.0167),.04));
  assert(reverse_large.phase()==TrackingPhase::Fault);
  TrackingLifecycle stalled;
  assert(stalled.begin_after_arm(tel(1,1000,0),0));
  stalled.tick(5.01);
  assert(stalled.reason()=="startup_timeout");
  std::cout << "Tracking lifecycle dry-run contract PASS\n";
}
