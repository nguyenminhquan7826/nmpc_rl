#include "tracking_flow.hpp"
#include "tracking_bench_guard.hpp"
#include <cassert>
#include <iostream>
using namespace deployment;
static Telemetry tel(unsigned seq,unsigned ms,double v,int servo=75) {
  Telemetry t{};
  t.protocol_version=2; t.sequence=t.enc_sequence=t.imu_sequence=seq;
  t.tx_ms=t.enc_ms=t.imu_ms=t.read_end_ms=ms; t.read_start_ms=ms-5;
  t.flags=3; t.system_status=5; t.speed=v; t.servo_deg=servo;
  return t;
}
static Ack ack(unsigned seq,unsigned ms,bool armed=true) {
  Ack a{}; a.seq=a.last_seq=seq; a.ms=ms; a.armed=armed; return a;
}
static Pose pose(double vx,double x=0) {
  Pose p; p.vx=vx; p.x=x; return p;
}
static void start(TrackingFlow &f,HardwareSession &s) {
  const auto model=s.model();
  assert(f.begin_after_arm(tel(1,1000,0),pose(0),0));
  assert(!f.propose(0));
  for (unsigned i=0;i<10;++i) {
    double now=.08*i;
    unsigned seq=10+i, ms=1000+80*i;
    assert(f.startup_sent(seq,now));
    assert(!f.startup_sent(seq+1,now));
    assert(f.acknowledge(ack(seq,ms+2),now+.002));
    const double speed=f.startup_request();
    assert(f.feedback(tel(i+2,ms+40,speed),pose(speed),now+.04));
    assert(s.model()==model && s.critic_updates()==0 && s.actor_updates()==0);
  }
  assert(f.phase()==TrackingPhase::Tracking);
}
int main(int argc,char **argv) {
  assert(argc==4);
  assert(bench_wire_ok(command_frame(7,"ARM",0,75),7));
  assert(bench_wire_ok(command_frame(7,"STOP",0,75),7));
  assert(bench_wire_ok(command_frame(7,"RUN",.10,75),7));
  assert(!bench_wire_ok(command_frame(7,"RUN",.100001,75),7));
  assert(!bench_wire_ok(command_frame(7,"RUN",.05,76),7));
  assert(!bench_wire_ok(command_frame(8,"RUN",.05,75),7));
  assert(!bench_command_ok(NAN,75));
  auto a=tel(1,1000,0);a.enc_interval_ms=10;
  assert(bench_sample_ok(a));
  auto b=a;b.enc_ms=1040;b.total_ticks=40;b.delta_ticks=10;
  b.speed=bench_count_speed(b);
  assert(bench_sample_ok(b));
  assert(std::abs(bench_window_speed(b,a)-b.speed)<1e-12);
  b.speed=.119;assert(!bench_sample_ok(b));
  b.delta_ticks=15;b.speed=bench_count_speed(b);assert(!bench_sample_ok(b));
  b.enc_ms=1000;assert(!std::isfinite(bench_window_speed(b,a)));
  assert(bench_tick_delta(INT32_MIN,INT32_MAX)==1);
  auto recoil=a;recoil.delta_ticks=-1;recoil.speed=-.0084;
  assert(!bench_sample_ok(recoil));
  assert(bench_sample_ok(recoil,true));
  recoil.pwm=1;assert(!bench_sample_ok(recoil,true));
  recoil.pwm=0;recoil.delta_ticks=-2;recoil.speed=-.0167;
  assert(!bench_sample_ok(recoil,true));
  auto m=read_numbers(argv[1],"AC_MODEL_V1"),
       c=read_numbers(argv[3],"NMPC_HARDWARE_V1");
  c["state_lower"][0]=.05;
  auto path=ReferencePath::load_csv(argv[2]);
  for (Mode mode:{Mode::Fixed,Mode::ActorAdapt,Mode::CriticAdapt,Mode::FullAdapt}) {
    HardwareSession s(m,c,path,mode,0);
    TrackingFlow f(s);
    start(f,s);
    assert(f.propose(.76));
    assert(!f.propose(.76));
    auto u=f.proposal().command;
    assert(f.tracking_sent(30,.761));
    assert(!f.acknowledge(ack(31,1762),.762));
    assert(f.acknowledge(ack(30,1763),.763));
    assert(s.critic_updates()==0 && s.actor_updates()==0);
    // 40 ms sample too early. At 80 ms the selected feedback is valid.
    assert(!f.feedback(tel(12,1800,u.speed,u.servo),pose(u.speed,.003),.80));
    assert(f.transitions()==0);
    assert(f.feedback(tel(13,1840,u.speed,u.servo),pose(u.speed,.007),.84));
    assert(f.transitions()==1);
    assert(s.critic_updates()==((mode==Mode::CriticAdapt||mode==Mode::FullAdapt)?1U:0U));
    assert(s.actor_updates()==((mode==Mode::ActorAdapt||mode==Mode::FullAdapt)?1U:0U));
    const auto learned=s.model();
    // Normal STOP must not be used as a learning transition.
    assert(f.stop_sent(40,.841));
    assert(f.acknowledge(ack(40,1842,false),.842));
    for (unsigned i=0;i<3;++i)
      assert(f.feedback(tel(14+i,1880+40*i,0),pose(0,.007),.88+.04*i));
    assert(f.phase()==TrackingPhase::Stopped);
    assert(s.model()==learned && f.transitions()==1);
    assert(!f.propose(1.0));
  }
  {
    HardwareSession s(m,c,path,Mode::CriticAdapt,0);
    TrackingFlow f(s);start(f,s);
    assert(f.propose(.76));assert(f.tracking_sent(30,.761));
    f.tick(.862);
    assert(f.phase()==TrackingPhase::Fault && f.reason()=="tracking_ack_timeout");
    assert(s.critic_updates()==0 && f.transitions()==0);
  }
  {
    HardwareSession s(m,c,path,Mode::FullAdapt,0);
    TrackingFlow f(s);start(f,s);
    assert(f.propose(.76));assert(f.tracking_sent(30,.761));
    assert(f.acknowledge(ack(30,1763),.763));
    assert(!f.feedback(tel(12,1840,.04),pose(.04),.84));
    assert(f.phase()==TrackingPhase::Fault && f.needs_stop());
    assert(s.critic_updates()==0 && s.actor_updates()==0 && f.transitions()==0);
  }
  std::cout<<"Tracking flow: four modes, ACK-gated learning, fault and STOP PASS\n";
}
