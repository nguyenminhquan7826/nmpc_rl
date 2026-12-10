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
  for(int servo:{52,98}) {
    assert(!bench_command_ok(.1,servo,true));
    assert(bench_command_ok(.1,servo,true,true));
    assert(!bench_command_ok(.1,servo,false,true));
    assert(bench_wire_ok(command_frame(7,"RUN",.1,servo),7,true,true));
    assert(std::abs(wheel_angle(servo))<=ground_wide_steering_limit);
  }
  for(int servo:{51,99}) {
    assert(!bench_command_ok(.1,servo,true,true));
    assert(!bench_wire_ok(command_frame(7,"RUN",.1,servo),7,true,true));
    assert(std::abs(wheel_angle(servo))>ground_wide_steering_limit);
  }
  for(int servo:{50,100}) {
    assert(!bench_command_ok(.1,servo,true,true));
    assert(bench_command_ok(.1,servo,true,true,true));
    assert(bench_wire_ok(command_frame(7,"RUN",.1,servo),7,true,true,true));
    auto t=tel(1,1000,0,servo);t.enc_interval_ms=10;
    assert(bench_sample_ok(t,false,true,true,false,true,true));
    assert(!bench_sample_ok(t,false,true,true,false,true,false));
    assert(!bench_sample_ok(t,false,false,false,false,true,true));
  }
  for(int servo:{49,101}) {
    assert(!bench_command_ok(.1,servo,true,true,true));
    assert(!bench_wire_ok(command_frame(7,"RUN",.1,servo),7,true,true,true));
  }
  assert(!bench_command_ok(.100001,50,true,true,true));
  assert(!bench_command_ok(.100001,52,true,true));
  {
    Pose arc_pose{};
    arc_pose.x=2*std::sin(.25);arc_pose.y=2*(1-std::cos(.25));
    arc_pose.yaw=.25;arc_pose.travel=.5;
    assert(ground_arc_pose_ok(arc_pose,0,0,0,2,.6));
    assert(!first_ground_pose_ok(arc_pose,0,0,0,.6));
    auto outside=arc_pose;outside.y+=.07;
    assert(!ground_arc_pose_ok(outside,0,0,0,2,.6));
    outside=arc_pose;outside.yaw+=.16;
    assert(!ground_arc_pose_ok(outside,0,0,0,2,.6));
    outside=arc_pose;outside.travel=.601;
    assert(!ground_arc_pose_ok(outside,0,0,0,2,.6));
    outside=arc_pose;outside.x=2*std::sin(.31);outside.y=2*(1-std::cos(.31));outside.yaw=.31;
    assert(!ground_arc_pose_ok(outside,0,0,0,2,.6));
    outside=arc_pose;outside.x=NAN;
    assert(!ground_arc_pose_ok(outside,0,0,0,2,.6));
    Pose tight{};tight.x=1.5*std::sin(.5/1.5);tight.y=1.5*(1-std::cos(.5/1.5));tight.yaw=.5/1.5;tight.travel=.5;
    assert(ground_arc_pose_ok(tight,0,0,0,1.5,.6));
    tight.yaw+=.16;assert(!ground_arc_pose_ok(tight,0,0,0,1.5,.6));
    Pose r1{};r1.x=std::sin(.5);r1.y=1-std::cos(.5);r1.yaw=.5;r1.travel=.5;
    assert(ground_arc_pose_ok(r1,0,0,0,1,.6));
    r1.yaw+=.16;assert(!ground_arc_pose_ok(r1,0,0,0,1,.6));
    Pose r08{};r08.x=.8*std::sin(.5/.8);r08.y=.8*(1-std::cos(.5/.8));r08.yaw=.5/.8;r08.travel=.5;
    assert(ground_arc_pose_ok(r08,0,0,0,.8,.6));
    r08.yaw+=.16;assert(!ground_arc_pose_ok(r08,0,0,0,.8,.6));
  }
  // Both directions: original threshold, experimental threshold, hard ceiling.
  for(int direction:{-1,1}) {
    GroundYawPersistence normal,expanded;
    for(unsigned i=1;i<=3;++i) {
      auto t=tel(i,1000+40*i,0);t.gyro_dps=direction*.13*180/pi;
      assert(normal.update(t)==(i==3));
      assert(!expanded.update(t,true));
    }
    for(unsigned i=4;i<=6;++i) {
      auto t=tel(i,1000+40*i,0);t.gyro_dps=direction*.16*180/pi;
      assert(expanded.update(t,true)==(i==6));
    }
    auto hard=tel(7,1280,0);hard.enc_interval_ms=10;
    hard.gyro_dps=direction*.201*180/pi;
    assert(!bench_sample_ok(hard,false,true,true,false,true));
  }
  for(int servo:{45,105}) {
    assert(!bench_command_ok(.0699,servo,true,true,true));
    assert(bench_command_ok(.0699,servo,true,true,true,true));
    assert(!bench_command_ok(.07,servo,true,true,true,true));
    assert(bench_wire_ok(command_frame(7,"RUN",.0699,servo),7,true,true,true,true));
    assert(bench_command_ok(.0999,servo,true,true,true,true,true));
    assert(!bench_command_ok(.1000,servo,true,true,true,true,true));
    assert(!bench_command_ok(.0999,servo,true,true,true,true,false));
    assert(bench_wire_ok(command_frame(7,"RUN",.0999,servo),7,true,true,true,true,true));
    assert(!bench_wire_ok(command_frame(7,"RUN",.0999,servo),7,true,true,true,true,false));
    auto t=tel(1,1000,0,servo);t.enc_interval_ms=10;
    assert(bench_sample_ok(t,false,true,true,false,true,true,true,true));
    assert(!bench_sample_ok(t,false,true,true,false,true,true));
  }
  for(int servo:{44,106}) {
    assert(!bench_command_ok(.0699,servo,true,true,true,true));
    assert(!bench_command_ok(.0999,servo,true,true,true,true,true));
  }
  assert(!bench_command_ok(.0999,75,true,true,true,false,true));
  for(int servo:{45,105}) {
    assert(bench_command_ok(.1999,servo,true,true,true,true,true,true));
    assert(!bench_command_ok(.2000,servo,true,true,true,true,true,true));
    assert(!bench_command_ok(.1999,servo,true,true,true,true,true,false));
    assert(bench_wire_ok(command_frame(7,"RUN",.1999,servo),7,true,true,true,true,true,true));
    assert(!bench_wire_ok(command_frame(7,"RUN",.1999,servo),7,true,true,true,true,true,false));
  }
  assert(!bench_command_ok(.1999,44,true,true,true,true,true,true));
  assert(ground_speed_windows_ok(.23,.23,true,true));
  assert(!ground_speed_windows_ok(.24,.23,true,true));
  assert(!ground_speed_windows_ok(.23,.23,true,false));
  for(int sign:{-1,1}) {
    GroundYawPersistence fast;
    for(unsigned i=1;i<=3;++i) {
      auto t=tel(i,1000+40*i,0,75);t.enc_interval_ms=10;
      t.gyro_dps=sign*.46*180/pi;
      assert(fast.update(t,true,true,true)==(i==3));
      assert(bench_sample_ok(t,false,true,true,false,true,true,true,true,true));
    }
    auto t=tel(4,1160,0,75);t.enc_interval_ms=10;t.gyro_dps=sign*.601*180/pi;
    assert(!bench_sample_ok(t,false,true,true,false,true,true,true,true,true));
  }
  for(int sign:{-1,1}) {
    GroundYawPersistence full;
    for(unsigned i=1;i<=3;++i) {
      auto t=tel(i,1000+40*i,0);t.gyro_dps=sign*.25*180/pi;t.enc_interval_ms=10;
      assert(!full.update(t,true,true));
      assert(!bench_sample_ok(t,false,true,true,false,true,true,true,false));
      assert(bench_sample_ok(t,false,true,true,false,true,true,true,true));
    }
    for(unsigned i=4;i<=6;++i) {
      auto t=tel(i,1000+40*i,0);t.gyro_dps=sign*.32*180/pi;
      assert(full.update(t,true,true)==(i==6));
    }
    auto t=tel(7,1280,0);t.enc_interval_ms=10;t.gyro_dps=sign*.401*180/pi;
    assert(!bench_sample_ok(t,false,true,true,false,true,true,true,true));
  }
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
  {
    double progress=path.start(),cte=0;
    const auto initial=path.interpolate(progress);
    Pose p{};p.x=initial[4];p.y=initial[5];p.yaw=initial[2];
    assert(ground_reference_pose_ok(path,p,progress,cte));
    const double next_s=path.start()+.01;
    const auto next=path.interpolate(next_s);
    p.x=next[4];p.y=next[5];p.yaw=next[2];p.travel=.01;
    assert(ground_reference_pose_ok(path,p,progress,cte));
    assert(std::abs(progress-next_s)<1e-6&&cte<1e-6);
    const double before=progress;
    auto outside=p;outside.x+=.10*std::sin(p.yaw);outside.y-=.10*std::cos(p.yaw);
    assert(!ground_reference_pose_ok(path,outside,progress,cte)&&progress==before);
    outside=p;outside.yaw+=.16;
    assert(!ground_reference_pose_ok(path,outside,progress,cte)&&progress==before);
    outside=p;outside.travel=path.end()-path.start()+.101;
    assert(!ground_reference_pose_ok(path,outside,progress,cte)&&progress==before);
    const auto distant=path.interpolate(path.start()+.50);
    outside=p;outside.x=distant[4];outside.y=distant[5];outside.yaw=distant[2];outside.travel=.50;
    assert(!ground_reference_pose_ok(path,outside,progress,cte)&&progress==before);
  }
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
  // Explicit model velocity: synthetic coordinator contract only, no UART.
  // Raw safety and pose matching stay separate from the solver coordinate.
  auto start_estimated=[&](TrackingFlow& f) {
    assert(f.begin_after_arm(tel(1,1000,0),pose(0),0,0));
    for(unsigned i=0;i<10;++i) {
      const double now=.08*i;
      const unsigned seq=10+i, ms=1000+80*i;
      assert(f.startup_sent(seq,now));
      assert(f.acknowledge(ack(seq,ms+2),now+.002));
      const double raw=f.startup_request();
      const double estimate=(i==8?.079:i==9?.078:raw);
      assert(f.feedback(tel(i+2,ms+40,raw),pose(raw),now+.04,false,estimate));
    }
    assert(f.phase()==TrackingPhase::Tracking);
  };
  {
    HardwareSession s(m,c,path,Mode::Fixed,0,true);
    TrackingFlow f(s,.05,.15,false,true);
    start_estimated(f);
    assert(f.selected_sample().speed==.08);
    assert(f.propose(.76));
    const auto first=f.proposal();
    assert(first.state[0]==.078);
    const auto mdl=field(c,"model",9);
    const double drag=mdl[6]*mdl[7], ts=s.period();
    const double previous=(.08-.079)/ts+drag;
    assert(std::abs(first.applied[0]-previous)<=field(c,"du_upper",2)[0]+1e-5);
    assert(first.applied[0]-previous>=field(c,"du_lower",2)[0]-1e-5);
    assert(bench_command_ok(first.command.speed,first.command.servo));
    assert(std::abs(first.applied[0]-((first.command.speed-.078)/ts+drag))<1e-12);
    assert(f.tracking_sent(30,.761));
    assert(f.acknowledge(ack(30,1763),.763));
    assert(!f.feedback(tel(12,1800,.09),pose(.09,.003),.80,false,.086));
    assert(f.transitions()==0);
    assert(f.feedback(tel(13,1840,.117),pose(.117,.007),.84,false,.095));
    assert(f.transitions()==1 && f.selected_sample().speed==.117);
    assert(std::abs(s.next_error().at(0)-(.095-.1))<1e-9);
    assert(f.propose(.84));
    const auto second=f.proposal();
    assert(second.state[0]==.095 && bench_command_ok(second.command.speed,second.command.servo));
    assert(std::abs(second.applied[0]-((second.command.speed-.095)/ts+drag))<1e-12);
    const double da=second.applied[0]-first.applied[0];
    assert(da>=field(c,"du_lower",2)[0]-1e-5 && da<=field(c,"du_upper",2)[0]+1e-5);
    assert(f.stop_sent(40,.841));
    assert(f.acknowledge(ack(40,1842,false),.842));
    // STOP confirmation must not use the delayed velocity estimate.
    for(unsigned i=0;i<3;++i)
      assert(f.feedback(tel(14+i,1880+40*i,0),pose(0,.007),.88+.04*i,false,.095));
    assert(f.phase()==TrackingPhase::Stopped && f.transitions()==1);
    assert(s.actor_updates()==0 && s.critic_updates()==0);
  }
  for(int fault_case=0;fault_case<3;++fault_case) {
    HardwareSession s(m,c,path,Mode::Fixed,0,true);
    TrackingFlow f(s,.05,.15,false,true);
    start_estimated(f);
    assert(f.propose(.76));assert(f.tracking_sent(30,.761));
    assert(f.acknowledge(ack(30,1763),.763));
    const double raw=fault_case==1?.16:.09;
    const double raw_pose=fault_case==2?.08:raw;
    const double estimate=fault_case==0?NAN:.09;
    assert(!f.feedback(tel(12,1840,raw),pose(raw_pose,.007),.84,false,estimate));
    assert(f.phase()==TrackingPhase::Fault && f.needs_stop());
    assert(f.transitions()==0 && s.actor_updates()==0 && s.critic_updates()==0);
    const char* expected=fault_case==0?"tracking_velocity_estimate_unavailable_or_outside_domain":
        fault_case==1?"speed_outside_safety_domain":"pose_sample_mismatch";
    assert(f.reason()==expected);
  }
  // Reproduce the nonzero yaw rate that formerly requested servo 74.
  // Exact logged state and preceding command; fixture model/weights may differ.
  {
    HardwareSession s(m,c,path,Mode::Fixed,0,true);
    Pose p;
    p.vx=.086697148372387373; p.yaw=.0010908307824964505;
    p.r=.031634092692397225; p.x=.067769971564178993;
    p.y=.000073925600432765907;
    s.initialize_tracking(p,StartupHandoff{.082851,.078340796722036782,75});
    auto candidate=s.propose(p);
    assert(candidate.success && !candidate.command.clipped);
    assert(std::abs(candidate.control.at(1))<=1e-6);
    assert(candidate.command.servo==75 && candidate.applied.at(1)==0);
    assert(bench_command_ok(candidate.command.speed,candidate.command.servo));
    s.cancel();
    assert(s.actor_updates()==0 && s.critic_updates()==0);
    std::cout<<"bench_locked_steering_contract=PASS\n";
  }
  std::cout<<"estimated_velocity_flow_contract=PASS\n";
  std::cout<<"Tracking flow: four modes, ACK-gated learning, fault and STOP PASS\n";
}
