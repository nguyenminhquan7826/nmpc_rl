// Offline integration probe. No serial, no command transmission, no ARM.
// Reconstructs one prior accepted command from a recorded run. Candidate
// estimates are used consistently for state, bounds, mapping and previous a.
#include "hardware_session.hpp"
#include "velocity_shadow.hpp"
#include "tracking_bench_guard.hpp"
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>

using namespace deployment;
using Row=std::map<std::string,std::string>;
static std::vector<std::string> split(std::string s) {
  if(!s.empty() && s.back()=='\r') s.pop_back();
  std::vector<std::string> v;
  std::size_t from=0;
  for(std::size_t i=0;i<=s.size();++i)
    if(i==s.size() || s[i]==',') {v.push_back(s.substr(from,i-from));from=i+1;}
  return v;
}
static std::vector<Row> csv(const std::string& file) {
  std::ifstream in(file); std::string line;
  ensure(bool(std::getline(in,line)),"missing CSV: "+file);
  const auto keys=split(line);std::vector<Row> rows;
  while(std::getline(in,line)) {
    if(line.empty())continue;
    const auto vals=split(line);
    ensure(vals.size()==keys.size(),"CSV shape: "+file);
    Row r;
    for(std::size_t i=0;i<keys.size();++i)r.emplace(keys[i],vals[i]);
    rows.push_back(r);
  }
  return rows;
}
static double num(const Row& r,const std::string& k) {
  const double v=parse_number(r.at(k),k);
  ensure(std::isfinite(v),"nonfinite CSV: "+k);return v;
}
static std::uint32_t seq(const Row& r,const std::string& k) {
  const double v=num(r,k);
  ensure(v>=0 && v<=4294967295. && std::floor(v)==v,"invalid sequence");
  return static_cast<std::uint32_t>(v);
}
struct Sample {
  Telemetry raw;
  velocity_shadow::Estimate estimate;
};
static std::map<std::uint32_t,Sample> samples(const std::string& file) {
  std::ifstream in(file);ensure(bool(in),"missing rx.log");
  std::map<std::uint32_t,Sample> out;
  velocity_shadow::VelocityShadow estimator;
  std::string line,err;
  while(std::getline(in,line)) {
    if(line.compare(0,4,"TEL,")!=0)continue;
    Telemetry t{};
    if(!parse(line,t,err)) {estimator.clear();continue;}
    auto e=estimator.update(t);
    ensure(out.emplace(t.sequence,Sample{t,e}).second,"duplicate packet in run");
  }
  return out;
}
static Pose pose(const Row& r,double vx) {
  Pose p;p.vx=vx;p.yaw=num(r,"state2");p.r=num(r,"state3");
  p.x=num(r,"state4");p.y=num(r,"state5");return p;
}
static void verify_raw(const Sample& s,const Row& r) {
  ensure(s.estimate.valid && bench_sample_ok(s.raw),"raw telemetry failed bench guard");
  ensure(s.raw.enc_ms==seq(r,"enc_ms"),"encoder timestamp mismatch");
  ensure(std::abs(s.raw.speed-num(r,"state0"))<1e-8,"raw speed mismatch");
}
static void replay(const std::string& run) {
  auto m=read_numbers(run+"/initial.model","AC_MODEL_V1");
  auto c=read_numbers(run+"/settings.txt","NMPC_HARDWARE_V1");
  auto path=ReferencePath::load_csv(run+"/reference.csv");
  ensure(scalar(c,"Ts")==.08 && integer(c,"N",1,200)==10 &&
         c.at("state_lower").at(0)==.05 && c.at("state_upper").at(0)==.15,
         "expected Stage16 timing/domain");
  const auto model=field(c,"model",9);
  const double drag=model[6]*model[7],ts=scalar(c,"Ts");
  const auto control=csv(run+"/tracking_control.csv");
  const auto transitions=csv(run+"/tracking_transitions.csv");
  const auto tel=samples(run+"/rx.log");
  unsigned checked=0;
  for(std::size_t i=1;i<control.size();++i) {
    const auto& r=control[i];const auto& prev=control[i-1];
    if(r.at("success")!="0")continue;
    ensure(prev.at("success")=="1","missing preceding successful proposal");
    bool accepted=false;
    for(const auto& tr:transitions)
      if(seq(tr,"command_seq")==seq(prev,"planned_seq")) {
        ensure(seq(tr,"enc_before_ms")==seq(prev,"enc_ms") &&
               seq(tr,"enc_after_ms")==seq(r,"enc_ms"),"transition timestamp mismatch");
        accepted=true;
      }
    ensure(accepted,"previous command not confirmed by transition");
    const auto& a=tel.at(seq(prev,"packet_seq"));
    const auto& b=tel.at(seq(r,"packet_seq"));
    verify_raw(a,prev);verify_raw(b,r);
    ensure(b.raw.enc_ms-a.raw.enc_ms==80,"expected consecutive 80 ms slots");
    // Check every intervening TEL against the unchanged active raw and count
    // guards, including the independent cumulative 40 ms speed guard.
    const Telemetry* last=&a.raw;
    for(std::uint32_t k=1;k<=2;++k) {
      const auto& t=tel.at(a.raw.sequence+k).raw;
      ensure(bench_sample_ok(t) && t.speed>=.05,"intermediate raw guard");
      const double window=bench_window_speed(t,*last);
      ensure(std::isfinite(window)&&window>=0&&window<bench_measured_max,
             "intermediate count-window guard");
      last=&t;
    }
    ensure(last->sequence==b.raw.sequence,"unexpected sample gap");
    const double request=num(prev,"speed_request");
    ensure(num(prev,"servo_request")==75 && bench_command_ok(request,75),
           "previous request outside bench");
    ensure(std::abs((request-a.raw.speed)/ts+drag-num(prev,"applied0"))<1e-8,
           "logged previous acceleration inconsistent");
    std::cout<<"\nrun="<<run<<" proposal="<<r.at("proposal_index")<<"\n";
    for(int w:{10,40,80}) {
      const double before=w==10?a.raw.speed:w==40?a.estimate.v40:a.estimate.v80;
      const double vx=w==10?b.raw.speed:w==40?b.estimate.v40:b.estimate.v80;
      ensure(std::isfinite(before)&&std::isfinite(vx)&&before>=.05&&before<=.15&&
             vx>=.05&&vx<=.15,"missing/out-of-domain estimate");
      HardwareSession s(m,c,path,Mode::Fixed,0,true);
      // Reconstructed handoff, not a new startup or a real actuator command.
      // It gives the fresh session the previously logged speed request
      // expressed in the same velocity coordinate as the next state.
      s.initialize_tracking(pose(r,vx),StartupHandoff{request,before,75});
      auto step=s.propose(pose(r,vx));
      const double previous_a=(request-before)/ts+drag;
      std::cout<<"window="<<w<<" raw="<<b.raw.speed<<" vx="<<vx
               <<" prev_a="<<previous_a<<" success="<<step.success
               <<" status="<<step.retry.final_status<<" attempts="<<step.retry.attempts;
      if(step.success) {
        ensure(!step.reached && step.state.at(0)==vx && step.control.size()==2 &&
               step.applied.size()==2,"unexpected proposal");
        const double expected=vx+(step.control[0]-drag)*ts;
        ensure(std::abs(step.command.speed-expected)<=1e-6,"mapping coordinate mismatch");
        ensure(std::abs(step.applied[0]-((step.command.speed-vx)/ts+drag))<1e-12,
               "applied acceleration coordinate mismatch");
        const bool guard=bench_command_ok(step.command.speed,step.command.servo);
        std::cout<<" command="<<step.command.speed<<" servo="<<step.command.servo
                 <<" applied_a="<<step.applied[0]
                 <<" da="<<step.applied[0]-previous_a
                 <<" clipped="<<step.command.clipped<<" candidate_guard="<<guard;
        ensure(w==10 || (!step.command.clipped && guard),"filtered candidate rejected");
      }
      std::cout<<"\n";
      s.cancel(); // Never accept or learn from an unexecuted proposal.
      ensure(s.actor_updates()==0&&s.critic_updates()==0,"unexpected learning");
      if(w==10)ensure(!step.success,"raw failure not reproduced");
      if(w==80)ensure(step.success,"80ms full session candidate failed");
      // 40ms is a comparison, not a required pass.
    }
    ++checked;
  }
  ensure(checked>0,"no failed proposals with prior confirmed command");
}
int main(int argc,char** argv) {
  try {
    ensure(argc>=2,"Usage: stage16_session_velocity_replay RUN_DIR [...]");
    std::cout<<std::setprecision(12);
    for(int i=1;i<argc;++i)replay(argv[i]);
    std::cout<<"stage16_session_velocity_replay=PASS\n";
    return 0;
  } catch(const std::exception& e) {
    std::cerr<<"FAIL: "<<e.what()<<"\n";return 2;
  }
}
