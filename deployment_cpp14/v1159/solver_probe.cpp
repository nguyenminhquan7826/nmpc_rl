// Offline only: no hardware_session, serial, or actuator access.
#include "fixed_nmpc.hpp"
#include "numeric_io.hpp"
#include "reference_path.hpp"
#include "tracking_warm_start.hpp"
#include "tracking_retry.hpp"
#include <chrono>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
using namespace deployment;
using Clock=std::chrono::steady_clock;
static std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> a;std::stringstream ss(s);std::string w;
  while(std::getline(ss,w,','))a.push_back(w);
  return a;
}
static void print_status(std::string s) {
  for(char &c:s) if(c=='\n'||c=='\r'||c=='\t')c=' ';
  std::cout<<s.substr(0,4096);
}
static double ms(Clock::time_point a){return std::chrono::duration<double,std::milli>(Clock::now()-a).count();}
static Values solve_case(const std::string &file,bool bounded) {
  auto c=read_numbers(file,"NMPC_SOLVER_CASE_V1159");
  ensure(c.count("first_accel_upper")&&c.at("first_accel_upper").size()==1,"Missing accel cap");
  const auto cap=c.at("first_accel_upper")[0];
  bool lock=integer(c,"lock_steering",0,1)!=0;
  FixedNmpc solver(c,true,bounded);
  auto begin=Clock::now();
  auto r=solver.evaluate_and_solve(cap,lock);
  std::cout<<std::setprecision(17)<<"success="<<r.at("success")[0]<<" status_code="<<r.at("solver_status_code")[0]
           <<" violation="<<r.at("max_violation")[0]<<" elapsed_ms="<<ms(begin)<<" status=";
  print_status(solver.status());std::cout<<'\n';return r;
}
static void history(const std::string &dir,bool bounded) {
  // Reconstruct the horizon from logged progress, and warm start from our
  // preceding solution. V1158 did not log the exact historical shift/guess.
  // These are diagnostic replays, not exact reproductions of prior failures.
  auto c=read_numbers(dir+"/effective_settings.txt","NMPC_HARDWARE_V1");
  auto path=ReferencePath::load_csv(dir+"/reference.csv");
  path.append_tail(.2);path.use_cg_heading(c.at("model")[5]);
  RouteTracker tracker(path);
  int n=integer(c,"N",1,200);double ts=scalar(c,"Ts"),drag=c.at("model")[6]*c.at("model")[7];
  std::ifstream in(dir+"/tracking_control.csv");std::string line;
  ensure(bool(std::getline(in,line)),"Missing tracking controls");
  auto header=split(line);std::map<std::string,std::size_t> ix;
  for(std::size_t i=0;i<header.size();++i)ix[header[i]]=i;
  std::vector<double> prev{drag,0}, guess(8*n,0);std::unique_ptr<FixedNmpc> solver;
  std::cout<<"proposal,recorded_success,offline_success,elapsed_ms,status_code,violation,reference_max_error,attempts,first_ms,first_status,first_success,exceeded\n";
  while(std::getline(in,line)){
    auto row=split(line);
    auto val=[&](const std::string &k){return parse_number(row.at(ix.at(k)),k);};
    auto vec=[&](const std::string &p,int count){std::vector<double> r;for(int i=0;i<count;i++)r.push_back(val(p+std::to_string(i)));return r;};
    if(val("reached")!=0)continue;
    auto x=vec("state",6),q=vec("Q",6),r=vec("R",2),p=vec("P",6);
    auto ref=tracker.from_progress(val("progress"),ts,n).states;
    auto logged=vec("reference",6);double error=0;
    for(int i=0;i<6;i++)error=std::max(error,std::abs(logged[i]-ref[i]));
    ensure(error<1e-6,"Reference replay mismatch");
    const double cap=drag+(.20-.0001-x[0])/ts;
    if(!solver) {
      c["state"]=x;c["previous"]=prev;c["reference"]=ref;c["guess"]=guess;
      c["q"]=q;c["r"]=r;c["qf"]=p;
      solver.reset(new FixedNmpc(c,true,bounded));
    }
    auto begin=Clock::now();
    Values result;
    auto attempt=[&]() {
      project_tracking_guess(*solver,c,x,prev,cap,guess);
      solver->set_step(x,prev,ref,guess,q,r,p);
      result=solver->evaluate_and_solve(cap,false);
      return result;
    };
    auto rebuild=[&]() {
      auto predicted=x, previous=prev;
      std::vector<double> states,controls;
      auto rp=tracker.from_progress(val("progress"),ts,n);
      for(int i=0;i<n;++i) {
        std::vector<double> u{drag,std::atan((c.at("model")[4]+c.at("model")[5])*path.curvature(rp.progress[i]))};
        for(int j=0;j<2;++j) {
          const double lo=std::max(c.at("input_lower")[j],previous[j]+c.at("du_lower")[j]);
          const double hi=std::min(c.at("input_upper")[j],previous[j]+c.at("du_upper")[j]);
          ensure(lo<=hi,"bad retry bounds");u[j]=std::max(lo,std::min(hi,u[j]));
        }
        predicted=solver->predict(predicted,u);extend(states,predicted);extend(controls,u);previous=u;
      }
      extend(states,controls);guess=std::move(states);
    };
    auto report=tracking_retry(true,scalar(c,"solve_budget_ms"),[&](){return ms(begin);},attempt,rebuild);
    double elapsed=ms(begin);bool ok=report.success;
    if(ok)guess=result.at("shifted");
    else std::fill(guess.begin(),guess.end(),0);
    std::cout<<std::setprecision(17)<<val("proposal_index")<<','<<val("success")<<','<<ok<<','<<elapsed<<','
      <<report.final_status<<','<<report.max_violation<<','<<error<<','<<report.attempts<<','
      <<report.primary_ms<<','<<report.primary_status<<','<<report.primary_success<<','<<report.exceeded_budget<<'\n';
    if(val("success")==1)prev=vec("applied",2);
    else {std::cerr<<"Recorded failed proposal "<<val("proposal_index")<<": offline ";std::cerr<<solver->status().substr(0,4096)<<'\n';}
  }
}
int main(int argc,char **argv){
  try {
    ensure(argc==3||argc==4,"Usage: v1159_solver_probe --case CASE [--legacy] | --history RUN [--legacy]");
    bool bounded=argc==3;ensure(bounded||std::string(argv[3])=="--legacy","Invalid flag");
    if(std::string(argv[1])=="--case")solve_case(argv[2],bounded);
    else if(std::string(argv[1])=="--history")history(argv[2],bounded);
    else throw std::invalid_argument("Invalid operation");
    return 0;
  }catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 2;}
}
